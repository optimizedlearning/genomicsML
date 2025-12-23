#!/usr/bin/env python3
"""
Step 4: Evaluate OFFICIAL DeepMind Enformer (TensorFlow Hub) on bin-stratified test subsets.

This version loads the pretrained Enformer model from TensorFlow Hub:
  https://tfhub.dev/deepmind/enformer/1

Key differences from PyTorch version:
- Uses TensorFlow and TensorFlow Hub
- Model expects one-hot encoded input (batch, 393216, 4)
- Output is dict with 'human' (5313 tracks) and 'mouse' (1643 tracks) keys
- No checkpoint needed - uses official pretrained weights

Computes:
1. Binned evaluation: Per-bin performance metrics
2. Total validation average: Overall performance across all bins
"""

import pickle
import numpy as np
import json
from pathlib import Path
import argparse
import sys
import os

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

# TensorFlow
try:
    import tensorflow as tf
    import tensorflow_hub as hub
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow/TensorFlow Hub not available. Will use random predictions.")

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_BASE = SCRIPT_DIR

# Sequence encoding constants
NUCLEOTIDE_TO_IDX = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
IDX_TO_ONEHOT = np.array([
    [1, 0, 0, 0],  # A
    [0, 1, 0, 0],  # C
    [0, 0, 1, 0],  # G
    [0, 0, 0, 1],  # T
    [0.25, 0.25, 0.25, 0.25],  # N (ambiguous)
], dtype=np.float32)

# Official Enformer expects 393,216 bp input
OFFICIAL_ENFORMER_SEQ_LENGTH = 393_216
# Data prepared with 196,608 bp sequences
DATA_SEQ_LENGTH = 196_608
# Padding needed on each side
PAD_EACH_SIDE = (OFFICIAL_ENFORMER_SEQ_LENGTH - DATA_SEQ_LENGTH) // 2  # 98,304


def load_enformer_tf_hub():
    """
    Load the pretrained Enformer model from TensorFlow Hub.
    
    Returns:
        Loaded Enformer model callable
    """
    if not TF_AVAILABLE:
        raise RuntimeError("TensorFlow is required for TF Hub model.")
    
    print("Loading Enformer from TensorFlow Hub...")
    print("  URL: https://tfhub.dev/deepmind/enformer/1")
    
    # Disable JIT compilation to avoid CuDNN version issues
    tf.config.optimizer.set_jit(False)
    
    # Set memory growth to avoid OOM
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"  Found {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"  GPU config error: {e}")
            print("  Falling back to CPU")
            # Force CPU if GPU setup fails
            tf.config.set_visible_devices([], 'GPU')
    
    loaded_model = hub.load('https://tfhub.dev/deepmind/enformer/1')
    
    # Debug: Check model structure
    print(f"  Model type: {type(loaded_model)}")
    print(f"  Model attributes: {[attr for attr in dir(loaded_model) if not attr.startswith('_')][:10]}")
    
    # TF Hub Enformer has a 'model' attribute that is the actual Keras model
    if hasattr(loaded_model, 'model'):
        model = loaded_model.model
        print("  Using loaded_model.model")
    elif callable(loaded_model):
        model = loaded_model
        print("  Using loaded_model directly (callable)")
    else:
        # Try to find the callable model
        if hasattr(loaded_model, 'signatures'):
            print("  Model has signatures, will use serving_default")
            model = loaded_model
        else:
            model = loaded_model
            print("  Using loaded_model directly")
    
    print("✓ Enformer model loaded successfully")
    print("  Input: (batch, 393216, 4) one-hot encoded")
    print("  Output: dict with 'human' (896, 5313) and 'mouse' (896, 1643)")
    print(f"  NOTE: Will pad {DATA_SEQ_LENGTH} bp data to {OFFICIAL_ENFORMER_SEQ_LENGTH} bp")
    print(f"        Padding {PAD_EACH_SIDE} bp with N's on each side")
    
    return model


def indices_to_onehot(seq_indices: np.ndarray) -> np.ndarray:
    """
    Convert integer-encoded sequence to one-hot encoding.
    
    Args:
        seq_indices: Integer-encoded sequence, shape [L] or [B, L]
                     Values: 0=A, 1=C, 2=G, 3=T, 4=N, 5=padding
    
    Returns:
        One-hot encoded sequence, shape [..., L, 4]
    """
    # Handle padding token (5) -> N (4)
    seq_indices = np.clip(seq_indices, 0, 4)
    seq_indices = np.where(seq_indices == 5, 4, seq_indices)
    
    # Convert to one-hot
    onehot = IDX_TO_ONEHOT[seq_indices]
    return onehot


def pad_sequence_to_official_length(onehot: np.ndarray) -> np.ndarray:
    """
    Pad one-hot encoded sequence from 196,608 bp to 393,216 bp.
    
    Pads with N's (0.25, 0.25, 0.25, 0.25) on both sides.
    
    Args:
        onehot: One-hot encoded sequence, shape [B, L, 4] where L=196,608
    
    Returns:
        Padded sequence, shape [B, 393216, 4]
    """
    batch_size = onehot.shape[0]
    current_len = onehot.shape[1]
    
    if current_len == OFFICIAL_ENFORMER_SEQ_LENGTH:
        return onehot  # Already correct length
    
    if current_len != DATA_SEQ_LENGTH:
        print(f"Warning: Unexpected sequence length {current_len}, expected {DATA_SEQ_LENGTH}")
    
    # Create N padding (0.25 for each nucleotide)
    n_pad = np.full((batch_size, PAD_EACH_SIDE, 4), 0.25, dtype=np.float32)
    
    # Pad on both sides: [N_pad | original | N_pad]
    padded = np.concatenate([n_pad, onehot, n_pad], axis=1)
    
    assert padded.shape[1] == OFFICIAL_ENFORMER_SEQ_LENGTH, \
        f"Padded length {padded.shape[1]} != expected {OFFICIAL_ENFORMER_SEQ_LENGTH}"
    
    return padded


def predict_enformer_tf(model, seq_indices: np.ndarray, head: str = "human") -> np.ndarray:
    """
    Run Enformer prediction using TF Hub model.
    
    Automatically pads 196,608 bp sequences to 393,216 bp required by official Enformer.
    
    Args:
        model: TF Hub Enformer model
        seq_indices: Integer-encoded sequence, shape [L] or [B, L]
        head: 'human' or 'mouse'
    
    Returns:
        Predictions array, shape [bins, tracks] or [B, bins, tracks]
    """
    # Convert to one-hot
    onehot = indices_to_onehot(seq_indices)
    
    # Ensure batch dimension
    if onehot.ndim == 2:
        onehot = onehot[np.newaxis, ...]
    
    # Pad sequence to 393,216 bp (official Enformer input length)
    onehot = pad_sequence_to_official_length(onehot)
    
    # Run prediction
    onehot_tf = tf.constant(onehot, dtype=tf.float32)
    
    # Try different ways to call the model (TF Hub API varies by version)
    output = None
    
    # First, try if model has signatures (TF Hub SavedModel format)
    if hasattr(model, 'signatures') and 'serving_default' in model.signatures:
        try:
            # TF Hub SavedModel uses 'sequence' as input key
            output = model.signatures['serving_default'](sequence=onehot_tf)
        except Exception as e:
            # Try without keyword
            try:
                output = model.signatures['serving_default'](onehot_tf)
            except Exception:
                pass
    
    # If signatures didn't work, try direct call
    if output is None:
        try:
            # Standard Keras model call
            output = model(onehot_tf)
        except (TypeError, AttributeError) as e1:
            try:
                # Some TF Hub models need predict_on_batch
                if hasattr(model, 'predict_on_batch'):
                    output = model.predict_on_batch(onehot_tf)
                else:
                    raise RuntimeError(f"Model not callable. Error: {e1}")
            except Exception as e2:
                raise RuntimeError(f"Could not call Enformer model. Errors: {e1}, {e2}")
    
    # Get requested head
    if isinstance(output, dict):
        pred = output[head]
    else:
        pred = output
    
    # Convert to numpy if needed
    if hasattr(pred, 'numpy'):
        pred = pred.numpy()
    
    return pred


class RunningStats:
    """Track running statistics for correlation computation."""
    
    def __init__(self, num_tracks: int):
        self.num_tracks = num_tracks
        self.n_total = 0
        self.sum_x = np.zeros(num_tracks, dtype=np.float64)
        self.sum_y = np.zeros(num_tracks, dtype=np.float64)
        self.sum_x2 = np.zeros(num_tracks, dtype=np.float64)
        self.sum_y2 = np.zeros(num_tracks, dtype=np.float64)
        self.sum_xy = np.zeros(num_tracks, dtype=np.float64)
        
        # For per-sample mean correlation
        self.sample_corr_sum = 0.0
        self.sample_corr_count = 0
    
    def update(self, pred: np.ndarray, target: np.ndarray):
        """
        Update running statistics with a batch of predictions.
        
        Args:
            pred: Predictions, shape [bins, tracks] or [B, bins, tracks]
            target: Targets, shape [bins, tracks] or [B, bins, tracks]
        """
        # Ensure 3D
        if pred.ndim == 2:
            pred = pred[np.newaxis, ...]
            target = target[np.newaxis, ...]
        
        batch_size = pred.shape[0]
        
        for i in range(batch_size):
            p = pred[i].astype(np.float64)  # [bins, tracks]
            t = target[i].astype(np.float64)
            
            n_bins = p.shape[0]
            self.n_total += n_bins
            
            # Per-track sums across bins
            self.sum_x += p.sum(axis=0)
            self.sum_y += t.sum(axis=0)
            self.sum_x2 += (p * p).sum(axis=0)
            self.sum_y2 += (t * t).sum(axis=0)
            self.sum_xy += (p * t).sum(axis=0)
            
            # Per-sample mean correlation across tracks
            sample_corr = self._compute_sample_corr(p, t)
            if sample_corr is not None and np.isfinite(sample_corr):
                self.sample_corr_sum += sample_corr
                self.sample_corr_count += 1
    
    def _compute_sample_corr(self, pred: np.ndarray, target: np.ndarray) -> float:
        """Compute mean correlation across tracks for a single sample."""
        n = pred.shape[0]  # bins
        
        sx = pred.sum(axis=0)
        sy = target.sum(axis=0)
        sx2 = (pred * pred).sum(axis=0)
        sy2 = (target * target).sum(axis=0)
        sxy = (pred * target).sum(axis=0)
        
        cov = sxy - (sx * sy) / n
        var_x = sx2 - (sx * sx) / n
        var_y = sy2 - (sy * sy) / n
        denom = np.sqrt(var_x * var_y)
        
        valid = denom > 0
        if not valid.any():
            return None
        
        corr = cov[valid] / denom[valid]
        return float(np.mean(corr))
    
    def finalize(self) -> dict:
        """Compute final correlation metrics."""
        if self.n_total == 0:
            return {
                'mean_across_tracks': 0.0,
                'median_across_tracks': 0.0,
                'mean_across_samples': 0.0,
                'num_valid_tracks': 0,
                'track_correlations': []
            }
        
        # Per-track correlations (across all bins and samples)
        cov = self.sum_xy - (self.sum_x * self.sum_y) / self.n_total
        var_x = self.sum_x2 - (self.sum_x * self.sum_x) / self.n_total
        var_y = self.sum_y2 - (self.sum_y * self.sum_y) / self.n_total
        denom = np.sqrt(var_x * var_y)
        
        track_corrs = np.full(self.num_tracks, np.nan)
        valid = denom > 0
        track_corrs[valid] = cov[valid] / denom[valid]
        
        valid_corrs = track_corrs[np.isfinite(track_corrs)]
        
        return {
            'mean_across_tracks': float(np.mean(valid_corrs)) if valid_corrs.size else 0.0,
            'median_across_tracks': float(np.median(valid_corrs)) if valid_corrs.size else 0.0,
            'mean_across_samples': float(self.sample_corr_sum / self.sample_corr_count) if self.sample_corr_count else 0.0,
            'num_valid_tracks': int(valid_corrs.size),
            'track_correlations': track_corrs.tolist()
        }


def evaluate_bin(
    bin_pickle_path: Path,
    model,
    head: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """
    Evaluate model on a single bin.
    
    Args:
        bin_pickle_path: Path to bin pickle file
        model: TF Hub Enformer model (or None for random predictions)
        head: 'human' or 'mouse'
        batch_size: Batch size for predictions
        max_samples: Max samples to evaluate (0 = all)
    
    Returns:
        Dictionary with evaluation results
    """
    print(f"\nEvaluating: {bin_pickle_path.name}")
    
    with open(bin_pickle_path, 'rb') as f:
        data_list = pickle.load(f)
    
    if max_samples > 0:
        data_list = data_list[:max_samples]
    
    print(f"  Loaded {len(data_list)} samples")
    
    if len(data_list) == 0:
        return {
            'num_samples': 0,
            'metrics': {},
            'prediction_sample_shape': None,
            'target_sample_shape': None
        }
    
    # Get shapes from first sample
    first_target = data_list[0]["target"]
    num_bins, num_tracks = first_target.shape
    
    # Initialize running stats
    stats = RunningStats(num_tracks)
    
    n_samples = len(data_list)
    use_model = model is not None and TF_AVAILABLE
    
    for start in tqdm(range(0, n_samples, batch_size), desc="Running Enformer predictions"):
        chunk = data_list[start:start + batch_size]
        
        if use_model:
            # Stack sequences for batch prediction
            seq_batch = np.stack([d["sequence"] for d in chunk], axis=0)
            pred_batch = predict_enformer_tf(model, seq_batch, head=head)
        else:
            # Random predictions for testing
            pred_batch = np.random.randn(len(chunk), num_bins, num_tracks).astype(np.float32)
        
        # Get targets
        target_batch = np.stack([d["target"] for d in chunk], axis=0)
        
        # Update stats
        stats.update(pred_batch, target_batch)
    
    # Finalize metrics
    metrics = stats.finalize()
    
    # Remove track_correlations from summary (too large)
    track_corrs = metrics.pop('track_correlations')
    
    print(f"  Mean correlation (across tracks): {metrics['mean_across_tracks']:.4f}")
    print(f"  Mean correlation (across samples): {metrics['mean_across_samples']:.4f}")
    
    return {
        'num_samples': len(data_list),
        'metrics': metrics,
        'prediction_sample_shape': [num_bins, num_tracks],
        'target_sample_shape': [num_bins, num_tracks],
    }


def evaluate_bin_config(
    bin_config: int,
    output_base: Path,
    model,
    head: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """Evaluate all bins for a given bin configuration."""
    print(f"\n{'='*80}")
    print(f"Evaluating {bin_config}-bin configuration")
    print(f"{'='*80}")
    
    pickles_dir = output_base / f'stratified_pickles_{bin_config}bins'
    
    if not pickles_dir.exists():
        print(f"Warning: Directory not found: {pickles_dir}")
        return None
    
    bin_files = sorted(pickles_dir.glob('bin_*.pickle'))
    print(f"Found {len(bin_files)} bin files")
    
    results = {}
    
    # Also accumulate total validation stats
    total_stats = None
    total_samples = 0
    
    for bin_file in bin_files:
        bin_id = bin_file.stem.split('_')[1]
        
        try:
            bin_result = evaluate_bin(
                bin_file,
                model,
                head=head,
                batch_size=batch_size,
                max_samples=max_samples,
            )
            results[f'bin_{bin_id}'] = bin_result
            total_samples += bin_result['num_samples']
            
        except Exception as e:
            print(f"Error evaluating {bin_file}: {e}")
            import traceback
            traceback.print_exc()
            results[f'bin_{bin_id}'] = {'error': str(e)}
    
    return results


def evaluate_all_combined(
    bin_config: int,
    output_base: Path,
    model,
    head: str = "human",
    batch_size: int = 1,
    max_samples: int = 0,
) -> dict:
    """
    Evaluate all samples combined (total validation average).
    Loads all bin data and computes a single overall correlation.
    """
    print(f"\n{'='*80}")
    print(f"Computing TOTAL VALIDATION AVERAGE ({bin_config}-bin configuration)")
    print(f"{'='*80}")
    
    pickles_dir = output_base / f'stratified_pickles_{bin_config}bins'
    
    if not pickles_dir.exists():
        print(f"Warning: Directory not found: {pickles_dir}")
        return None
    
    bin_files = sorted(pickles_dir.glob('bin_*.pickle'))
    print(f"Found {len(bin_files)} bin files")
    
    # Load all data
    all_data = []
    for bin_file in bin_files:
        with open(bin_file, 'rb') as f:
            data_list = pickle.load(f)
            all_data.extend(data_list)
    
    if max_samples > 0:
        all_data = all_data[:max_samples]
    
    print(f"Total samples for validation: {len(all_data)}")
    
    if len(all_data) == 0:
        return {'num_samples': 0, 'metrics': {}}
    
    # Get shapes
    first_target = all_data[0]["target"]
    num_bins, num_tracks = first_target.shape
    
    # Initialize running stats
    stats = RunningStats(num_tracks)
    
    n_samples = len(all_data)
    use_model = model is not None and TF_AVAILABLE
    
    for start in tqdm(range(0, n_samples, batch_size), desc="Total validation predictions"):
        chunk = all_data[start:start + batch_size]
        
        if use_model:
            seq_batch = np.stack([d["sequence"] for d in chunk], axis=0)
            pred_batch = predict_enformer_tf(model, seq_batch, head=head)
        else:
            pred_batch = np.random.randn(len(chunk), num_bins, num_tracks).astype(np.float32)
        
        target_batch = np.stack([d["target"] for d in chunk], axis=0)
        stats.update(pred_batch, target_batch)
    
    metrics = stats.finalize()
    track_corrs = metrics.pop('track_correlations')
    
    print(f"\n  TOTAL Mean correlation (across tracks): {metrics['mean_across_tracks']:.4f}")
    print(f"  TOTAL Mean correlation (across samples): {metrics['mean_across_samples']:.4f}")
    
    return {
        'num_samples': len(all_data),
        'metrics': metrics
    }


def plot_bin_results(results: dict, output_path: Path, bin_config: int):
    """Create visualization of results across bins."""
    if not PLOTTING_AVAILABLE:
        print("Skipping plots (matplotlib not available)")
        return
    
    bin_ids = []
    mean_corrs = []
    num_samples = []
    
    for bin_name in sorted(results.keys(), key=lambda x: int(x.split('_')[1]) if '_' in x else 0):
        if not bin_name.startswith('bin_'):
            continue
        bin_result = results[bin_name]
        if 'error' not in bin_result:
            bin_id = int(bin_name.split('_')[1])
            bin_ids.append(bin_id)
            mean_corrs.append(bin_result['metrics']['mean_across_tracks'])
            num_samples.append(bin_result['num_samples'])
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Correlation by bin
    ax = axes[0]
    ax.bar(bin_ids, mean_corrs, color='steelblue', edgecolor='black')
    ax.set_xlabel('Bin ID', fontsize=12)
    ax.set_ylabel('Mean Correlation (Across Tracks)', fontsize=12)
    ax.set_title(f'Original Enformer Performance ({bin_config} Bins)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bid, corr in zip(bin_ids, mean_corrs):
        ax.text(bid, corr + 0.01, f'{corr:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 2: Sample count by bin
    ax = axes[1]
    ax.bar(bin_ids, num_samples, color='coral', edgecolor='black')
    ax.set_xlabel('Bin ID', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_title(f'Sample Distribution ({bin_config} Bins)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bid, count in zip(bin_ids, num_samples):
        ax.text(bid, count + max(num_samples)*0.01, str(count), ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved plot: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate ORIGINAL DeepMind Enformer (TensorFlow Hub) on bin-stratified test subsets'
    )
    parser.add_argument('--bin-configs', type=int, nargs='+', default=[5, 10, 20],
                        help='Bin configurations to evaluate (default: 5 10 20)')
    parser.add_argument('--head', type=str, default='human',
                        choices=['human', 'mouse'],
                        help="Model head to use (default: human)")
    parser.add_argument('--batch-size', type=int, default=1,
                        help="Batch size for model forward passes (default: 1)")
    parser.add_argument('--max-samples', type=int, default=0,
                        help="If >0, only evaluate the first N samples per bin (debugging)")
    parser.add_argument('--output-tag', type=str, default='official_enformer',
                        help="Tag appended to output filenames (default: 'official_enformer')")
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip plotting')
    parser.add_argument('--skip-total', action='store_true',
                        help='Skip total validation average computation')
    parser.add_argument('--total-only', action='store_true',
                        help='Only run total validation (skip per-bin evaluation)')
    parser.add_argument('--random-baseline', action='store_true',
                        help='Use random predictions instead of model (for testing)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("EVALUATING ORIGINAL DEEPMIND ENFORMER (TensorFlow Hub)")
    print("="*80)
    print(f"\nOutput directory: {OUTPUT_BASE}")
    print(f"Bin configurations: {args.bin_configs}")
    print(f"Head: {args.head}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output tag: {args.output_tag}")
    if args.max_samples:
        print(f"Max samples per bin: {args.max_samples}")
    if args.total_only:
        print("Mode: TOTAL VALIDATION ONLY (skipping per-bin evaluation)")
    if args.random_baseline:
        print("Using RANDOM BASELINE (no model)")
    
    # Load model
    model = None
    if not args.random_baseline:
        if TF_AVAILABLE:
            print("\nLoading Enformer model...")
            try:
                model = load_enformer_tf_hub()
            except Exception as e:
                print(f"Warning: Could not load model: {e}")
                print("Will use random predictions for testing")
        else:
            print("\nTensorFlow not available, using random predictions")
    
    # Evaluate
    all_results = {}
    suffix_parts = [args.output_tag]
    if args.max_samples > 0:
        suffix_parts.append(f"debug{args.max_samples}")
    suffix = f"_{'_'.join(suffix_parts)}"
    
    for bin_config in args.bin_configs:
        results = {}
        
        # Binned evaluation (skip if --total-only)
        if not args.total_only:
        results = evaluate_bin_config(
            bin_config,
            OUTPUT_BASE,
            model,
            head=args.head,
            batch_size=args.batch_size,
            max_samples=args.max_samples,
        )
            if results is None:
                results = {}
        
        # Total validation average (skip if --skip-total)
            if not args.skip_total:
                total_result = evaluate_all_combined(
                    bin_config,
                    OUTPUT_BASE,
                    model,
                    head=args.head,
                    batch_size=args.batch_size,
                max_samples=args.max_samples * max(len(results), 1) if args.max_samples else 0,
                )
            if total_result:
                results['total_validation'] = total_result
            
        if results:
            all_results[f'{bin_config}_bins'] = results
            
            # Save results
            results_path = OUTPUT_BASE / f'results_{bin_config}bins{suffix}.json'
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n✓ Saved results to: {results_path}")
            
            # Create plots (skip if total-only since no bin data)
            if not args.no_plot and not args.total_only:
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
    
    # Print summary table
    print(f"\n{'='*80}")
    print("PERFORMANCE SUMMARY - ORIGINAL ENFORMER")
    print(f"{'='*80}")
    
    for bin_config in args.bin_configs:
        if f'{bin_config}_bins' in all_results:
            print(f"\n{bin_config} Bins:")
            print(f"{'Bin ID':<10} {'Samples':<10} {'Mean Corr':<12}")
            print("-" * 35)
            
            results = all_results[f'{bin_config}_bins']
            for bin_name in sorted(
                [k for k in results.keys() if k.startswith('bin_')],
                key=lambda x: int(x.split('_')[1])
            ):
                bin_result = results[bin_name]
                if 'error' not in bin_result:
                    bin_id = bin_name.split('_')[1]
                    n_samples = bin_result['num_samples']
                    corr = bin_result['metrics']['mean_across_tracks']
                    print(f"{bin_id:<10} {n_samples:<10} {corr:.4f}")
            
            # Print total validation
            if 'total_validation' in results:
                total = results['total_validation']
                print("-" * 35)
                print(f"{'TOTAL':<10} {total['num_samples']:<10} {total['metrics']['mean_across_tracks']:.4f}")


if __name__ == "__main__":
    main()
