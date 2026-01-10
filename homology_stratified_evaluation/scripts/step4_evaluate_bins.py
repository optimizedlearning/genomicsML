#!/usr/bin/env python3
"""
Step 4: Evaluate model on bin-stratified test subsets.

This version matches the inference pathway used by the training script when
`--metric_type enformer_pytorch` was used (see `model/training_loop_reg.py`):

- Feed integer-encoded sequence indices directly to the model (no manual one-hot).
- Apply the same "convert45" behavior: map padding '.' (5) -> N (4).
- Use Enformer head selection via `head='human'`.
- Do NOT apply an extra Softplus in evaluation (Enformer heads already include it).

It also computes correlations in a truly streaming way (no storing all predictions),
so memory stays bounded even for large bins.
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
    import seaborn as sns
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

# Enformer
SCRIPT_DIR = Path(__file__).resolve().parent
# Make repo modules importable (e.g. enformer_pytorch_2, model/, loader/)
REPO_ROOT = SCRIPT_DIR.parents[2] if len(SCRIPT_DIR.parents) >= 3 else SCRIPT_DIR
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from enformer_pytorch_2.enformer_pytorch.modeling_enformer import Enformer
    ENFORMER_AVAILABLE = True
except ImportError:
    ENFORMER_AVAILABLE = False
    print("Warning: Enformer not available. Will use random predictions.")

OUTPUT_BASE = SCRIPT_DIR


def convert45_inplace(seq_tensor: "torch.Tensor") -> "torch.Tensor":
    """
    Match the training-time preprocessing from `model/training_loop_reg.py`:
    replace '.' token (5) with 'N' (4).

    `seq_tensor` is expected to be integer-encoded with shape [B, L] or [L].
    """
    seq_tensor[seq_tensor == 5] = 4
    # guard against any unexpected values outside 0..4
    seq_tensor.clamp_(min=0, max=4)
    return seq_tensor


def load_enformer_model(checkpoint_path, device='cpu', num_features=5313):
    """
    Load trained Enformer model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        num_features: Number of output tracks (default 5313 for human)
    
    Returns:
        Loaded Enformer model in eval mode
    """
    print(f"Loading Enformer checkpoint from: {checkpoint_path}")
    print(f"Model configuration:")
    print(f"  dim: 1536")
    print(f"  depth: 11")
    print(f"  heads: 8")
    print(f"  output tracks: {num_features}")
    print(f"  target_length: 896")
    
    try:
        # Load the checkpoint
        loaded_model = torch.load(checkpoint_path, map_location='cpu')
        
        # Check if it's a DataParallel model
        if hasattr(loaded_model, 'module'):
            model = loaded_model.module
        else:
            model = loaded_model
        
        # Move to device and set to eval mode
        model = model.to(device)
        model.eval()
        
        print("✓ Model loaded successfully")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying to load as state dict...")
        
        try:
            # Initialize model
            model = Enformer(
                dim=1536,
                depth=11,
                heads=8,
                output_heads={'human': num_features},
                target_length=896
            )
            
            # Load state dict
            if isinstance(loaded_model, dict) and 'model_state_dict' in loaded_model:
                model.load_state_dict(loaded_model['model_state_dict'])
            else:
                model.load_state_dict(loaded_model)
            
            model = model.to(device)
            model.eval()
            
            print("✓ Model loaded successfully from state dict")
            return model
            
        except Exception as e2:
            print(f"Error loading model from state dict: {e2}")
            raise RuntimeError(f"Could not load model from {checkpoint_path}")


def _select_head_from_output(output, head: str):
    if isinstance(output, dict):
        if head in output:
            return output[head]
        if head == "human" and "human" in output:
            return output["human"]
        # fallback to first available head
        return output[next(iter(output.keys()))]
    return output


def forward_predict_batch(model, seq_tensor: "torch.Tensor", head: str = "human") -> "torch.Tensor":
    """
    Forward pass for predictions that matches how training called models.

    Supports both:
    - enformer_pytorch_2.Enformer: model(x, head='human')
    - model_basenji_rewrite.BERT_rewrite: model(x, 'human')
    and falls back to other common signatures.

    Returns tensor shaped [B, bins, tracks].
    """
    out = None
    # 1) Enformer-style
    try:
        out = model(seq_tensor, head=head)
    except TypeError:
        # 2) Rewrite model expects organism positional argument
        try:
            out = model(seq_tensor, head)
        except TypeError:
            # 3) Some wrappers accept organism as keyword
            try:
                out = model(seq_tensor, organism=head)
            except TypeError:
                # 4) plain forward
                out = model(seq_tensor)

    out = _select_head_from_output(out, head=head)
    if out.ndim == 2:
        out = out.unsqueeze(0)
    return out


def predict_enformer_training_compatible(
    model,
    seq_indices: np.ndarray,
    device: str,
    head: str = "human",
):
    """
    Predict using the training-compatible pathway:
    indices -> convert45 -> model(..., head=head).

    Returns a torch tensor of shape [bins, tracks] on `device`.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for model predictions.")

    # sequence indices, shape [L] -> [1, L]
    seq_tensor = torch.from_numpy(seq_indices).to(device=device, dtype=torch.long)
    if seq_tensor.ndim == 1:
        seq_tensor = seq_tensor.unsqueeze(0)

    # avoid mutating numpy-backed tensor in place
    seq_tensor = seq_tensor.clone()
    convert45_inplace(seq_tensor)

    # forward pass
    out = None
    try:
        out = model(seq_tensor, head=head)
    except TypeError:
        # some model wrappers may not accept `head`
        out = model(seq_tensor)

    out = _select_head_from_output(out, head=head)

    # out expected: [B, bins, tracks] or [bins, tracks]
    if out.ndim == 3:
        out = out.squeeze(0)
    return out


def _update_running_track_sums(
    *,
    pred_bt: torch.Tensor,
    target_bt: torch.Tensor,
    sums: dict,
):
    # pred_bt / target_bt: [bins, tracks]
    sums["n_total"] += int(pred_bt.shape[0])
    sums["sum_x"] += pred_bt.sum(dim=0, dtype=torch.float64)
    sums["sum_y"] += target_bt.sum(dim=0, dtype=torch.float64)
    sums["sum_x2"] += (pred_bt * pred_bt).sum(dim=0, dtype=torch.float64)
    sums["sum_y2"] += (target_bt * target_bt).sum(dim=0, dtype=torch.float64)
    sums["sum_xy"] += (pred_bt * target_bt).sum(dim=0, dtype=torch.float64)


def _mean_corr_across_tracks_for_sample(pred_bt: torch.Tensor, target_bt: torch.Tensor) -> float | None:
    """
    For a single sample, compute the mean Pearson correlation across tracks.
    Correlation is computed across bins for each track, then averaged across tracks,
    skipping tracks with zero variance (matching the previous implementation).
    """
    n = pred_bt.shape[0]
    # sums across bins, per-track
    sx = pred_bt.sum(dim=0, dtype=torch.float64)
    sy = target_bt.sum(dim=0, dtype=torch.float64)
    sx2 = (pred_bt * pred_bt).sum(dim=0, dtype=torch.float64)
    sy2 = (target_bt * target_bt).sum(dim=0, dtype=torch.float64)
    sxy = (pred_bt * target_bt).sum(dim=0, dtype=torch.float64)

    cov = sxy - (sx * sy) / n
    var_x = sx2 - (sx * sx) / n
    var_y = sy2 - (sy * sy) / n
    denom = torch.sqrt(var_x * var_y)
    valid = denom > 0
    if not bool(valid.any()):
        return None
    corr = cov[valid] / denom[valid]
    return float(corr.mean().item())


def evaluate_bin(
    bin_pickle_path,
    model,
    device: str = "cpu",
    head: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
):
    """Evaluate model on a single bin (streaming, training-compatible inference)."""
    print(f"\nEvaluating: {bin_pickle_path.name}")
    
    # Load data
    with open(bin_pickle_path, 'rb') as f:
        data_list = pickle.load(f)
    
    if max_samples and max_samples > 0:
        data_list = data_list[:max_samples]

    print(f"  Loaded {len(data_list)} samples")

    if len(data_list) == 0:
        return {'num_samples': 0, 'metrics': {}, 'prediction_sample_shape': None, 'target_sample_shape': None}

    # shapes from the first sample
    first_target = data_list[0]["target"]
    num_bins, num_tracks = first_target.shape

    # Running sums for global (across-samples) per-track correlations
    sums = {
        "n_total": 0,
        "sum_x": torch.zeros((num_tracks,), device=device, dtype=torch.float64),
        "sum_y": torch.zeros((num_tracks,), device=device, dtype=torch.float64),
        "sum_x2": torch.zeros((num_tracks,), device=device, dtype=torch.float64),
        "sum_y2": torch.zeros((num_tracks,), device=device, dtype=torch.float64),
        "sum_xy": torch.zeros((num_tracks,), device=device, dtype=torch.float64),
    }

    # Running mean across samples (each sample -> mean corr across tracks)
    sample_corr_sum = 0.0
    sample_corr_count = 0

    # iterate samples in small batches for faster model throughput
    n_samples = len(data_list)
    bs = max(1, int(batch_size))

    use_model = model is not None and TORCH_AVAILABLE
    if use_model:
        model.eval()

    with torch.no_grad() if use_model else nullcontext():
        for start in tqdm(range(0, n_samples, bs), desc="Running Enformer predictions"):
            chunk = data_list[start:start + bs]

            if use_model:
                # stack sequences to a batch [B, L]
                seq_batch = np.stack([d["sequence"] for d in chunk], axis=0)
                seq_tensor = torch.from_numpy(seq_batch).to(device=device, dtype=torch.long)
                convert45_inplace(seq_tensor)

                out = forward_predict_batch(model, seq_tensor, head=head)  # [B, bins, tracks]
            else:
                # random predictions shaped like targets
                out = None

            for i, d in enumerate(chunk):
                target_np = d["target"]
                target_t = torch.from_numpy(target_np).to(device=device, dtype=torch.float32)

                if use_model:
                    pred_bt = out[i]
                else:
                    pred_bt = torch.randn((num_bins, num_tracks), device=device, dtype=torch.float32)

                # Update global per-track sums
                _update_running_track_sums(pred_bt=pred_bt, target_bt=target_t, sums=sums)

                # Per-sample mean corr across tracks
                m = _mean_corr_across_tracks_for_sample(pred_bt, target_t)
                if m is not None and np.isfinite(m):
                    sample_corr_sum += float(m)
                    sample_corr_count += 1

    # Finalize track correlations (across ALL samples and bins, per track)
    n_total = sums["n_total"]
    if n_total == 0:
        track_corrs = np.full((num_tracks,), np.nan, dtype=np.float64)
    else:
        sx = sums["sum_x"]
        sy = sums["sum_y"]
        sx2 = sums["sum_x2"]
        sy2 = sums["sum_y2"]
        sxy = sums["sum_xy"]

        cov = sxy - (sx * sy) / n_total
        var_x = sx2 - (sx * sx) / n_total
        var_y = sy2 - (sy * sy) / n_total
        denom = torch.sqrt(var_x * var_y)
        corr = torch.full_like(denom, float("nan"))
        valid = denom > 0
        corr[valid] = cov[valid] / denom[valid]
        track_corrs = corr.detach().cpu().numpy()

    valid_corrs = track_corrs[np.isfinite(track_corrs)]

    metrics = {
        "mean_across_tracks": float(np.mean(valid_corrs)) if valid_corrs.size else 0.0,
        "median_across_tracks": float(np.median(valid_corrs)) if valid_corrs.size else 0.0,
        "mean_across_samples": float(sample_corr_sum / sample_corr_count) if sample_corr_count else 0.0,
        "num_valid_tracks": int(valid_corrs.size),
    }
    
    print(f"  Mean correlation (across tracks): {metrics['mean_across_tracks']:.4f}")
    print(f"  Mean correlation (across samples): {metrics['mean_across_samples']:.4f}")
    
    return {
        'num_samples': len(data_list),
        'metrics': metrics,
        'prediction_sample_shape': [num_bins, num_tracks],
        'target_sample_shape': [num_bins, num_tracks],
    }


def evaluate_bin_config(
    bin_config,
    output_base,
    model,
    device: str = "cpu",
    head: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
):
    """Evaluate all bins for a given bin configuration."""
    print(f"\n{'='*80}")
    print(f"Evaluating {bin_config}-bin configuration")
    print(f"{'='*80}")
    
    pickles_dir = output_base / f'stratified_pickles_{bin_config}bins'
    
    if not pickles_dir.exists():
        print(f"Warning: Directory not found: {pickles_dir}")
        return None
    
    # Get all bin pickle files
    bin_files = sorted(pickles_dir.glob('bin_*.pickle'))
    print(f"Found {len(bin_files)} bin files")
    
    results = {}
    
    for bin_file in bin_files:
        bin_id = bin_file.stem.split('_')[1]
        
        try:
            bin_result = evaluate_bin(
                bin_file,
                model,
                device=device,
                head=head,
                batch_size=batch_size,
                max_samples=max_samples,
            )
            results[f'bin_{bin_id}'] = bin_result
        except Exception as e:
            print(f"Error evaluating {bin_file}: {e}")
            results[f'bin_{bin_id}'] = {'error': str(e)}
    
    return results


def plot_bin_results(results, output_path, bin_config):
    """Create visualization of results across bins."""
    if not PLOTTING_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    # Extract metrics
    bin_ids = []
    mean_corrs = []
    num_samples = []
    
    for bin_name in sorted(results.keys(), key=lambda x: int(x.split('_')[1])):
        bin_result = results[bin_name]
        if 'error' not in bin_result:
            bin_id = int(bin_name.split('_')[1])
            bin_ids.append(bin_id)
            mean_corrs.append(bin_result['metrics']['mean_across_tracks'])
            num_samples.append(bin_result['num_samples'])
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Correlation by bin
    ax = axes[0]
    ax.bar(bin_ids, mean_corrs, color='steelblue', edgecolor='black')
    ax.set_xlabel('Bin ID', fontsize=12)
    ax.set_ylabel('Mean Correlation (Across Tracks)', fontsize=12)
    ax.set_title(f'Performance Across {bin_config} Bins', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (bid, corr) in enumerate(zip(bin_ids, mean_corrs)):
        ax.text(bid, corr + 0.01, f'{corr:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Sample count by bin
    ax = axes[1]
    ax.bar(bin_ids, num_samples, color='coral', edgecolor='black')
    ax.set_xlabel('Bin ID', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title(f'Sample Distribution ({bin_config} Bins)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add count labels
    for i, (bid, count) in enumerate(zip(bin_ids, num_samples)):
        ax.text(bid, count + max(num_samples)*0.01, str(count), ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate model on bin-stratified test subsets'
    )
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (optional, uses random predictions if not provided)')
    parser.add_argument('--bin-configs', type=int, nargs='+', default=[5, 10, 20],
                        help='Bin configurations to evaluate (default: 5 10 20)')
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help='Device to run on')
    parser.add_argument('--head', type=str, default='human',
                        help="Model head / organism tag to use (default: human). "
                             "For Enformer this maps to `head=...`; for BERT_rewrite it maps to the positional `organism`.")
    parser.add_argument('--batch-size', type=int, default=1,
                        help="Batch size for model forward passes (default: 1)")
    parser.add_argument('--max-samples', type=int, default=0,
                        help="If >0, only evaluate the first N samples per bin (debugging)")
    parser.add_argument('--output-tag', type=str, default='',
                        help="Optional tag appended to output filenames (e.g. 'bert_rewrite').")
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip plotting')
    
    args = parser.parse_args()
    
    print("="*80)
    print("STEP 4: EVALUATING MODEL ON BIN-STRATIFIED TEST SETS")
    print("="*80)
    print(f"\nOutput directory: {OUTPUT_BASE}")
    print(f"Model checkpoint: {args.checkpoint or 'None (using random predictions)'}")
    print(f"Bin configurations: {args.bin_configs}")
    print(f"Device: {args.device}")
    print(f"Head: {args.head}")
    print(f"Batch size: {args.batch_size}")
    if args.output_tag:
        print(f"Output tag: {args.output_tag}")
    if args.max_samples:
        print(f"Max samples per bin: {args.max_samples}")
    
    # Load model if checkpoint provided
    model = None
    if args.checkpoint and TORCH_AVAILABLE and ENFORMER_AVAILABLE:
        print("\nLoading model...")
        try:
            model = load_enformer_model(args.checkpoint, device=args.device)
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Will use random predictions for testing")
    elif not args.checkpoint:
        print("\nNo checkpoint provided, using random predictions")
    
    # Evaluate each bin configuration
    all_results = {}
    suffix_parts = []
    if args.output_tag:
        suffix_parts.append(args.output_tag)
    if args.max_samples and args.max_samples > 0:
        suffix_parts.append(f"debug{args.max_samples}")
    suffix = f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
    
    for bin_config in args.bin_configs:
        results = evaluate_bin_config(
            bin_config,
            OUTPUT_BASE,
            model,
            device=args.device,
            head=args.head,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
        
        if results:
            all_results[f'{bin_config}_bins'] = results
            
            # Save results for this bin config
            results_path = OUTPUT_BASE / f'results_{bin_config}bins{suffix}.json'
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Saved results to: {results_path}")
            
            # Create plots
            if not args.no_plot:
                plot_path = OUTPUT_BASE / f'performance_{bin_config}bins{suffix}.png'
                plot_bin_results(results, plot_path, bin_config)
    
    # Save overall summary
    summary_path = OUTPUT_BASE / f'evaluation_summary{suffix}.json'
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n{'='*80}")
    print("EVALUATION COMPLETE")
    print(f"{'='*80}")
    print(f"\nOverall summary saved to: {summary_path}")
    print("\nResults files:")
    for bin_config in args.bin_configs:
        print(f"  - results_{bin_config}bins.json")
        if not args.no_plot:
            print(f"  - performance_{bin_config}bins.png")
    
    # Print summary table
    print(f"\n{'='*80}")
    print("PERFORMANCE SUMMARY")
    print(f"{'='*80}")
    
    for bin_config in args.bin_configs:
        if f'{bin_config}_bins' in all_results:
            print(f"\n{bin_config} Bins:")
            print(f"{'Bin ID':<10} {'Samples':<10} {'Mean Corr':<12}")
            print("-" * 35)
            
            results = all_results[f'{bin_config}_bins']
            for bin_name in sorted(results.keys(), key=lambda x: int(x.split('_')[1])):
                bin_result = results[bin_name]
                if 'error' not in bin_result:
                    bin_id = bin_name.split('_')[1]
                    n_samples = bin_result['num_samples']
                    corr = bin_result['metrics']['mean_across_tracks']
                    print(f"{bin_id:<10} {n_samples:<10} {corr:.4f}")


if __name__ == "__main__":
    main()

