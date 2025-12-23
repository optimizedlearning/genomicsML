#!/usr/bin/env python3
"""
Step 4: Evaluate model on bin-stratified test subsets using TF-style PearsonR metric.

This version uses the TensorFlow-style PearsonR metric that accumulates statistics
across ALL samples in each bin before computing the final correlation (per-track, 
then averaged). This matches the training-time `validation/validation_PearsonR` metric.

Key difference from step4_evaluate_bins.py:
- Uses global accumulation of statistics across all samples per bin
- Reports both TF-style and per-sample correlations for comparison
"""

import pickle
import numpy as np
import json
from pathlib import Path
import argparse
import sys
import os
from contextlib import nullcontext

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        print(f"{desc}...")
        return iterable

# Plotting
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    print("Warning: matplotlib not available. Plotting will be skipped.")

# PyTorch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. Will use random predictions.")

# Script paths
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_BASE = SCRIPT_DIR


class TFStylePearsonR:
    """
    TensorFlow-style PearsonR metric that accumulates statistics across all samples
    before computing the final correlation.
    
    Correlation is computed per-track (reduce over batch and position dimensions),
    then averaged across tracks.
    """
    
    def __init__(self, num_tracks: int, eps: float = 1e-5):
        self.num_tracks = num_tracks
        self.eps = eps
        self.reset()
    
    def reset(self):
        # Accumulate statistics per track
        self._true_sum = np.zeros(self.num_tracks, dtype=np.float64)
        self._pred_sum = np.zeros(self.num_tracks, dtype=np.float64)
        self._product_sum = np.zeros(self.num_tracks, dtype=np.float64)
        self._true_squared_sum = np.zeros(self.num_tracks, dtype=np.float64)
        self._pred_squared_sum = np.zeros(self.num_tracks, dtype=np.float64)
        self._count = np.zeros(self.num_tracks, dtype=np.float64)
    
    def update(self, y_pred: np.ndarray, y_true: np.ndarray):
        """
        Update running statistics.
        
        Args:
            y_pred: Predictions, shape [positions, tracks] or [batch, positions, tracks]
            y_true: Targets, shape [positions, tracks] or [batch, positions, tracks]
        """
        # Handle both 2D and 3D inputs
        if y_pred.ndim == 2:
            # [positions, tracks] -> sum over positions
            self._true_sum += y_true.sum(axis=0)
            self._pred_sum += y_pred.sum(axis=0)
            self._product_sum += (y_pred * y_true).sum(axis=0)
            self._true_squared_sum += (y_true ** 2).sum(axis=0)
            self._pred_squared_sum += (y_pred ** 2).sum(axis=0)
            self._count += y_true.shape[0]
        else:
            # [batch, positions, tracks] -> sum over batch and positions
            self._true_sum += y_true.sum(axis=(0, 1))
            self._pred_sum += y_pred.sum(axis=(0, 1))
            self._product_sum += (y_pred * y_true).sum(axis=(0, 1))
            self._true_squared_sum += (y_true ** 2).sum(axis=(0, 1))
            self._pred_squared_sum += (y_pred ** 2).sum(axis=(0, 1))
            self._count += y_true.shape[0] * y_true.shape[1]
    
    def result(self) -> float:
        """Compute final Pearson correlation coefficient (mean across tracks)."""
        if self._count[0] == 0:
            return float('nan')
            
        true_mean = self._true_sum / self._count
        pred_mean = self._pred_sum / self._count
        
        covariance = (self._product_sum
                      - true_mean * self._pred_sum
                      - pred_mean * self._true_sum
                      + self._count * true_mean * pred_mean)
        
        true_var = self._true_squared_sum - self._count * (true_mean ** 2)
        pred_var = self._pred_squared_sum - self._count * (pred_mean ** 2)
        
        # Stabilized sqrt (matching TensorFlow's eps scaling)
        tp_var = np.sqrt(true_var + self.eps * self._count) * np.sqrt(pred_var + self.eps * self._count)
        
        correlation = covariance / tp_var
        
        # Filter out NaN values
        valid_corr = correlation[np.isfinite(correlation)]
        return float(np.mean(valid_corr)) if len(valid_corr) > 0 else float('nan')
    
    def result_per_track(self) -> np.ndarray:
        """Return correlation for each track."""
        if self._count[0] == 0:
            return np.full(self.num_tracks, np.nan)
            
        true_mean = self._true_sum / self._count
        pred_mean = self._pred_sum / self._count
        
        covariance = (self._product_sum
                      - true_mean * self._pred_sum
                      - pred_mean * self._true_sum
                      + self._count * true_mean * pred_mean)
        
        true_var = self._true_squared_sum - self._count * (true_mean ** 2)
        pred_var = self._pred_squared_sum - self._count * (pred_mean ** 2)
        
        tp_var = np.sqrt(true_var + self.eps * self._count) * np.sqrt(pred_var + self.eps * self._count)
        
        correlation = covariance / tp_var
        return correlation


def convert45_inplace(seq_tensor: "torch.Tensor") -> "torch.Tensor":
    """
    Match the training-time preprocessing from `model/training_loop_reg.py`:
    replace '.' token (5) with 'N' (4).
    """
    seq_tensor[seq_tensor == 5] = 4
    return seq_tensor


def load_model(checkpoint_path: str, device: str):
    """Load trained model from checkpoint."""
    print(f"Loading model from: {checkpoint_path}")
    
    loaded_model = torch.load(checkpoint_path, map_location='cpu')
    
    # Handle DataParallel wrapper
    if hasattr(loaded_model, 'module'):
        model = loaded_model.module
    else:
        model = loaded_model
    
    model = model.to(device)
    model.eval()
    
    print("✓ Model loaded successfully")
    return model


def forward_predict_batch(model, seq_tensor: "torch.Tensor", organism: str = "human") -> "torch.Tensor":
    """
    Forward pass for predictions.
    Handles both Enformer and BERT_rewrite model signatures.
    Returns tensor shaped [B, bins, tracks].
    """
    out = None
    
    # Try different model signatures
    try:
        # Enformer-style: model(x, head='human')
        out = model(seq_tensor, head=organism)
    except TypeError:
        try:
            # BERT_rewrite style: model(x, 'human')
            out = model(seq_tensor, organism)
        except TypeError:
            try:
                # Alternative: model(x, organism=organism)
                out = model(seq_tensor, organism=organism)
            except TypeError:
                # Plain forward
                out = model(seq_tensor)
    
    # Handle dict output
    if isinstance(out, dict):
        if organism in out:
            out = out[organism]
        elif 'human' in out:
            out = out['human']
        else:
            out = out[next(iter(out.keys()))]
    
    if out.ndim == 2:
        out = out.unsqueeze(0)
    
    return out


def evaluate_bin_tfmetric(
    bin_pickle_path: Path,
    model,
    device: str = "cpu",
    organism: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """
    Evaluate model on a single bin using TF-style PearsonR metric.
    
    Returns dict with both TF-style and per-sample correlation metrics.
    """
    print(f"\nEvaluating: {bin_pickle_path.name}")
    
    # Load data
    with open(bin_pickle_path, 'rb') as f:
        data_list = pickle.load(f)
    
    if max_samples and max_samples > 0:
        data_list = data_list[:max_samples]
    
    print(f"  Loaded {len(data_list)} samples")
    
    if len(data_list) == 0:
        return {
            'num_samples': 0,
            'tf_style_pearsonr': float('nan'),
            'persample_correlation': float('nan'),
        }
    
    # Get dimensions from first sample
    first_target = data_list[0]["target"]
    num_bins, num_tracks = first_target.shape
    
    # Initialize TF-style metric
    tf_metric = TFStylePearsonR(num_tracks)
    
    # For per-sample correlation (for comparison)
    sample_corr_sum = 0.0
    sample_corr_count = 0
    
    n_samples = len(data_list)
    bs = max(1, int(batch_size))
    
    use_model = model is not None and TORCH_AVAILABLE
    if use_model:
        model.eval()
    
    with torch.no_grad() if use_model else nullcontext():
        for start in tqdm(range(0, n_samples, bs), desc="Running predictions"):
            chunk = data_list[start:start + bs]
            
            if use_model:
                # Stack sequences to batch
                seq_batch = np.stack([d["sequence"] for d in chunk], axis=0)
                seq_tensor = torch.from_numpy(seq_batch).to(device=device, dtype=torch.long)
                convert45_inplace(seq_tensor)
                
                out = forward_predict_batch(model, seq_tensor, organism=organism)
            else:
                # Random predictions for testing
                out = None
            
            for i, d in enumerate(chunk):
                target_np = d["target"].astype(np.float32)
                
                if use_model:
                    pred_np = out[i].detach().cpu().float().numpy()
                else:
                    pred_np = np.random.randn(num_bins, num_tracks).astype(np.float32)
                
                # Update TF-style metric (accumulates across all samples)
                tf_metric.update(pred_np, target_np)
                
                # Per-sample correlation (for comparison)
                # Compute correlation across bins for each track, then average
                pred_centered = pred_np - pred_np.mean(axis=0, keepdims=True)
                target_centered = target_np - target_np.mean(axis=0, keepdims=True)
                
                # Cosine similarity per track
                num = (pred_centered * target_centered).sum(axis=0)
                denom = np.sqrt((pred_centered ** 2).sum(axis=0) * (target_centered ** 2).sum(axis=0))
                valid = denom > 0
                if valid.any():
                    corrs = num[valid] / denom[valid]
                    sample_corr = float(np.mean(corrs))
                    if np.isfinite(sample_corr):
                        sample_corr_sum += sample_corr
                        sample_corr_count += 1
    
    # Compute final metrics
    tf_style_corr = tf_metric.result()
    persample_corr = sample_corr_sum / sample_corr_count if sample_corr_count > 0 else float('nan')
    
    print(f"  TF-style PearsonR:        {tf_style_corr:.4f}")
    print(f"  Per-sample correlation:   {persample_corr:.4f}")
    
    return {
        'num_samples': len(data_list),
        'tf_style_pearsonr': tf_style_corr,
        'persample_correlation': persample_corr,
        'num_bins': num_bins,
        'num_tracks': num_tracks,
    }


def evaluate_all_bins(
    bin_config: int,
    output_base: Path,
    model,
    device: str = "cpu",
    organism: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """Evaluate all bins for a given configuration."""
    print(f"\n{'='*80}")
    print(f"Evaluating {bin_config}-bin configuration (TF-style PearsonR)")
    print(f"{'='*80}")
    
    pickles_dir = output_base / f'stratified_pickles_{bin_config}bins'
    
    if not pickles_dir.exists():
        print(f"Error: Directory not found: {pickles_dir}")
        return None
    
    # Get all bin pickle files
    bin_files = sorted(pickles_dir.glob('bin_*.pickle'))
    print(f"Found {len(bin_files)} bin files")
    
    results = {}
    
    for bin_file in bin_files:
        bin_id = bin_file.stem.split('_')[1]
        
        try:
            bin_result = evaluate_bin_tfmetric(
                bin_file,
                model,
                device=device,
                organism=organism,
                batch_size=batch_size,
                max_samples=max_samples,
            )
            results[f'bin_{bin_id}'] = bin_result
        except Exception as e:
            print(f"Error evaluating {bin_file}: {e}")
            import traceback
            traceback.print_exc()
            results[f'bin_{bin_id}'] = {'error': str(e)}
    
    return results


def training_style_pearson_corr_coef(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute correlation EXACTLY as done during training in model_basenji_rewrite.py:
    
    def pearson_corr_coef(x, y, dim = 1, reduce_dims = (-1,)):
        x_centered = x - x.mean(dim = dim, keepdim = True)
        y_centered = y - y.mean(dim = dim, keepdim = True)
        return F.cosine_similarity(x_centered, y_centered, dim = dim).mean(dim = reduce_dims)
    
    This computes correlation across bins (dim=1, 896 positions) for each track,
    then averages across tracks.
    
    Args:
        pred: [batch, bins, tracks] or [bins, tracks]
        target: [batch, bins, tracks] or [bins, tracks]
    
    Returns:
        Mean correlation (scalar)
    """
    if pred.ndim == 2:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    
    # Center across bins dimension (dim=1)
    x_centered = pred - pred.mean(dim=1, keepdim=True)
    y_centered = target - target.mean(dim=1, keepdim=True)
    
    # Cosine similarity across bins (dim=1), gives [batch, tracks]
    corr = torch.nn.functional.cosine_similarity(x_centered, y_centered, dim=1)
    
    # Mean across tracks (dim=-1), gives [batch]
    per_sample_corr = corr.mean(dim=-1)
    
    # Mean across batch
    return float(per_sample_corr.mean().item())


def evaluate_total_validation(
    bin_config: int,
    output_base: Path,
    model,
    device: str = "cpu",
    organism: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """
    Evaluate ALL samples combined (total validation).
    Computes BOTH:
    1. TF-style PearsonR (accumulated across all samples)
    2. Training-style correlation (exactly matching training validation metric)
    """
    print(f"\n{'='*80}")
    print(f"Computing TOTAL VALIDATION (all {bin_config}-bin samples pooled)")
    print(f"{'='*80}")
    
    pickles_dir = output_base / f'stratified_pickles_{bin_config}bins'
    
    if not pickles_dir.exists():
        print(f"Error: Directory not found: {pickles_dir}")
        return None
    
    # Load all data from all bins
    bin_files = sorted(pickles_dir.glob('bin_*.pickle'))
    print(f"Found {len(bin_files)} bin files")
    
    all_data = []
    for bin_file in bin_files:
        with open(bin_file, 'rb') as f:
            data_list = pickle.load(f)
            all_data.extend(data_list)
    
    if max_samples > 0:
        all_data = all_data[:max_samples]
    
    print(f"Total samples for validation: {len(all_data)}")
    
    if len(all_data) == 0:
        return {'num_samples': 0, 'tf_style_pearsonr': float('nan'), 'training_style_corr': float('nan')}
    
    # Get shapes from first sample
    first_target = all_data[0]["target"]
    num_bins, num_tracks = first_target.shape
    
    # Initialize TF-style metric (accumulates across ALL samples)
    tf_metric = TFStylePearsonR(num_tracks)
    
    # Training-style correlations (per-sample, then averaged)
    training_style_corrs = []
    
    n_samples = len(all_data)
    use_model = model is not None and TORCH_AVAILABLE
    
    if use_model:
        model.eval()
    
    with torch.no_grad() if use_model else nullcontext():
        for start in tqdm(range(0, n_samples, batch_size), desc="Total validation predictions"):
            chunk = all_data[start:start + batch_size]
            
            if use_model:
                # Stack sequences for batch processing
                seq_batch = np.stack([d["sequence"] for d in chunk], axis=0)
                seq_tensor = torch.from_numpy(seq_batch).to(device=device, dtype=torch.long)
                
                # Apply convert45 preprocessing
                seq_tensor = seq_tensor.clone()
                seq_tensor[seq_tensor == 5] = 4
                seq_tensor.clamp_(min=0, max=4)
                
                # Forward pass
                out = None
                try:
                    out = model(seq_tensor, head=organism)
                except TypeError:
                    try:
                        out = model(seq_tensor, organism)
                    except TypeError:
                        out = model(seq_tensor)
                
                # Handle output dict
                if isinstance(out, dict):
                    out = out.get(organism, out[next(iter(out.keys()))])
                
                pred_tensor = out  # Keep as tensor for training-style corr
                pred_batch = out.cpu().numpy()
            else:
                pred_batch = np.random.randn(len(chunk), num_bins, num_tracks).astype(np.float32)
                pred_tensor = torch.from_numpy(pred_batch)
            
            target_batch = np.stack([d["target"] for d in chunk], axis=0)
            target_tensor = torch.from_numpy(target_batch).to(device=device, dtype=torch.float32)
            
            # Update TF-style metric (accumulates across ALL samples)
            tf_metric.update(pred_batch, target_batch)
            
            # Compute training-style correlation (EXACTLY as in training)
            # This matches: pearson_corr_coef(x, y, dim=1, reduce_dims=(-1,))
            for i in range(len(chunk)):
                pred_sample = pred_tensor[i] if pred_tensor.ndim == 3 else pred_tensor
                target_sample = target_tensor[i] if target_tensor.ndim == 3 else target_tensor
                
                # Center across bins (dim=0 for single sample which is [bins, tracks])
                x_centered = pred_sample - pred_sample.mean(dim=0, keepdim=True)
                y_centered = target_sample - target_sample.mean(dim=0, keepdim=True)
                
                # Cosine similarity across bins (dim=0)
                corr = torch.nn.functional.cosine_similarity(x_centered, y_centered, dim=0)
                
                # Mean across tracks
                sample_corr = corr.mean().item()
                if np.isfinite(sample_corr):
                    training_style_corrs.append(sample_corr)
    
    # Compute final metrics
    tf_style_corr = tf_metric.result()
    training_style_corr = float(np.mean(training_style_corrs)) if training_style_corrs else float('nan')
    
    print(f"\n  TF-style PearsonR:              {tf_style_corr:.4f}")
    print(f"  Training-style correlation:     {training_style_corr:.4f}  <-- Should match ~0.56")
    
    return {
        'num_samples': len(all_data),
        'tf_style_pearsonr': tf_style_corr,
        'training_style_corr': training_style_corr,
        'num_bins': num_bins,
        'num_tracks': num_tracks,
    }


def plot_bin_results(results: dict, output_path: Path, bin_config: int):
    """Create visualization of results across bins."""
    if not PLOTTING_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    # Extract metrics
    bin_ids = []
    tf_corrs = []
    persample_corrs = []
    num_samples = []
    
    for bin_name in sorted(results.keys(), key=lambda x: int(x.split('_')[1])):
        bin_result = results[bin_name]
        if 'error' not in bin_result:
            bin_id = int(bin_name.split('_')[1])
            bin_ids.append(bin_id)
            tf_corrs.append(bin_result['tf_style_pearsonr'])
            persample_corrs.append(bin_result['persample_correlation'])
            num_samples.append(bin_result['num_samples'])
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: TF-style correlation by bin
    ax = axes[0]
    bars = ax.bar(bin_ids, tf_corrs, color='steelblue', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Bin ID (0=low similarity, higher=high similarity)', fontsize=11)
    ax.set_ylabel('TF-style PearsonR', fontsize=11)
    ax.set_title(f'TF-style PearsonR Across {bin_config} Bins', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(bin_ids)
    
    # Add trend line
    if len(bin_ids) > 2:
        z = np.polyfit(bin_ids, tf_corrs, 1)
        p = np.poly1d(z)
        ax.plot(bin_ids, p(bin_ids), "r--", alpha=0.7, linewidth=2, label=f'Trend')
        ax.legend()
    
    # Plot 2: Comparison of TF-style vs per-sample
    ax = axes[1]
    x = np.arange(len(bin_ids))
    width = 0.35
    ax.bar(x - width/2, tf_corrs, width, label='TF-style', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, persample_corrs, width, label='Per-sample', color='coral', alpha=0.8)
    ax.set_xlabel('Bin ID', fontsize=11)
    ax.set_ylabel('Correlation', fontsize=11)
    ax.set_title('TF-style vs Per-sample Correlation', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(bin_ids)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot 3: Sample distribution
    ax = axes[2]
    ax.bar(bin_ids, num_samples, color='forestgreen', edgecolor='black', alpha=0.8)
    ax.set_xlabel('Bin ID', fontsize=11)
    ax.set_ylabel('Number of Samples', fontsize=11)
    ax.set_title(f'Sample Distribution ({bin_config} Bins)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_xticks(bin_ids)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model on bin-stratified test subsets using TF-style PearsonR'
    )
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--bin-config', type=int, default=20,
                        help='Number of bins to evaluate (default: 20)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device to run on')
    parser.add_argument('--organism', type=str, default='human',
                        help='Organism/head tag (default: human)')
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Batch size for model forward passes (default: 1)')
    parser.add_argument('--max-samples', type=int, default=0,
                        help='If >0, only evaluate first N samples per bin (debugging)')
    parser.add_argument('--output-tag', type=str, default='tfmetric',
                        help='Tag appended to output filenames')
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip plotting')
    parser.add_argument('--pickles-dir', type=str, default=None,
                        help='Override directory containing stratified_pickles_*bins folders')
    parser.add_argument('--total-only', action='store_true',
                        help='Only compute total validation (skip per-bin evaluation)')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("EVALUATING MODEL ON BIN-STRATIFIED TEST SETS (TF-STYLE PEARSONR)")
    print("=" * 80)
    
    # Determine output base
    if args.pickles_dir:
        output_base = Path(args.pickles_dir)
    else:
        output_base = OUTPUT_BASE / "blast_out_20251126_190657_scc-yj3"
    
    print(f"\nOutput directory: {output_base}")
    print(f"Model checkpoint: {args.checkpoint}")
    print(f"Bin configuration: {args.bin_config}")
    print(f"Device: {args.device}")
    print(f"Organism: {args.organism}")
    print(f"Batch size: {args.batch_size}")
    if args.max_samples:
        print(f"Max samples per bin: {args.max_samples}")
    
    # Load model
    if not TORCH_AVAILABLE:
        print("Error: PyTorch not available")
        sys.exit(1)
    
    print("\nLoading model...")
    model = load_model(args.checkpoint, args.device)
    
    # Handle --total-only mode
    if args.total_only:
        # Only compute total validation (all samples pooled)
        total_result = evaluate_total_validation(
            args.bin_config,
            output_base,
            model,
            device=args.device,
            organism=args.organism,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
        
        if total_result is None:
            print("Error: Total validation failed")
            sys.exit(1)
        
        # Build output filename suffix
        suffix_parts = [args.output_tag]
        if args.max_samples and args.max_samples > 0:
            suffix_parts.append(f"debug{args.max_samples}")
        suffix = f"_{'_'.join(suffix_parts)}"
        
        # Save results
        results_path = output_base / f'results_{args.bin_config}bins_total{suffix}.json'
        with open(results_path, 'w') as f:
            json.dump({'total_validation': total_result}, f, indent=2)
        print(f"\n✓ Saved total validation results to: {results_path}")
        
        print(f"\n{'='*80}")
        print("TOTAL VALIDATION SUMMARY")
        print(f"{'='*80}")
        print(f"Total samples: {total_result['num_samples']}")
        print(f"TF-style PearsonR:          {total_result['tf_style_pearsonr']:.4f}")
        print(f"Training-style correlation: {total_result['training_style_corr']:.4f}  <-- Should match ~0.56")
        print(f"\n✓ Evaluation complete!")
        sys.exit(0)
    
    # Evaluate bins (default mode)
    results = evaluate_all_bins(
        args.bin_config,
        output_base,
        model,
        device=args.device,
        organism=args.organism,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )
    
    if results is None:
        print("Error: No results generated")
        sys.exit(1)
    
    # Build output filename suffix
    suffix_parts = [args.output_tag]
    if args.max_samples and args.max_samples > 0:
        suffix_parts.append(f"debug{args.max_samples}")
    suffix = f"_{'_'.join(suffix_parts)}"
    
    # Save results
    results_path = output_base / f'results_{args.bin_config}bins{suffix}.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Saved results to: {results_path}")
    
    # Create plots
    if not args.no_plot:
        plot_path = output_base / f'performance_{args.bin_config}bins{suffix}.png'
        plot_bin_results(results, plot_path, args.bin_config)
    
    # Print summary table
    print(f"\n{'='*80}")
    print("PERFORMANCE SUMMARY (TF-STYLE PEARSONR)")
    print(f"{'='*80}")
    print(f"\n{'Bin ID':<8} {'Samples':<10} {'TF-style':<12} {'Per-sample':<12}")
    print("-" * 45)
    
    total_samples = 0
    tf_corr_sum = 0.0
    persample_corr_sum = 0.0
    valid_bins = 0
    
    for bin_name in sorted(results.keys(), key=lambda x: int(x.split('_')[1])):
        bin_result = results[bin_name]
        if 'error' not in bin_result:
            bin_id = bin_name.split('_')[1]
            n_samples = bin_result['num_samples']
            tf_corr = bin_result['tf_style_pearsonr']
            ps_corr = bin_result['persample_correlation']
            
            print(f"{bin_id:<8} {n_samples:<10} {tf_corr:<12.4f} {ps_corr:<12.4f}")
            
            total_samples += n_samples
            if np.isfinite(tf_corr):
                tf_corr_sum += tf_corr
                valid_bins += 1
            if np.isfinite(ps_corr):
                persample_corr_sum += ps_corr
    
    print("-" * 45)
    avg_tf = tf_corr_sum / valid_bins if valid_bins > 0 else float('nan')
    avg_ps = persample_corr_sum / valid_bins if valid_bins > 0 else float('nan')
    print(f"{'MEAN':<8} {total_samples:<10} {avg_tf:<12.4f} {avg_ps:<12.4f}")
    
    print(f"\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
