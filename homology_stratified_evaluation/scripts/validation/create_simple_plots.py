#!/usr/bin/env python3
"""
Create simplified bar plots for homology-stratified validation evaluation.
Shows only bar chart without trend line.
"""

import json
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def create_simple_bar_plot(results_file: str, output_file: str, model_name: str):
    """Create a simple bar plot without trend line."""
    
    # Set plot style
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    
    # Load results
    with open(results_file) as f:
        results = json.load(f)
    
    # Extract bin data in order
    bin_ids = []
    tf_pearsonr = []
    num_samples = []
    
    for i in range(20):
        bin_key = f"bin_{i}"
        if bin_key in results:
            bin_ids.append(i)
            tf_pearsonr.append(results[bin_key]['tf_style_pearsonr'])
            num_samples.append(results[bin_key]['num_samples'])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bar plot
    x = np.arange(len(bin_ids))
    bars = ax.bar(x, tf_pearsonr, color='steelblue', edgecolor='navy', alpha=0.8, width=0.7)
    
    # Customize
    ax.set_xlabel('Similarity Bin (Low → High)', fontsize=14)
    ax.set_ylabel('TF-style Pearson R', fontsize=14)
    ax.set_title(f'{model_name} - Validation Set\nPerformance by Homology Bin', fontsize=16, fontweight='bold')
    
    # Set x-axis ticks
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in bin_ids], fontsize=10)
    
    # Set y-axis limits
    ax.set_ylim(0, 1.0)
    
    # Add horizontal line for mean
    mean_val = np.mean(tf_pearsonr)
    ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.4f}')
    
    # Add legend
    ax.legend(loc='upper right', fontsize=12)
    
    # Add grid
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)
    
    # Tight layout
    plt.tight_layout()
    
    # Save
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    print(f"✓ Saved: {output_file}")
    print(f"  Mean TF-style PearsonR: {mean_val:.4f}")
    print(f"  Total samples: {sum(num_samples)}")


def main():
    parser = argparse.ArgumentParser(description='Create simple bar plots for validation results')
    parser.add_argument('--results-dir', type=str, required=True,
                        help='Directory containing results JSON files')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for plots (default: same as results-dir)')
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define models and their display names
    models = {
        'results_20bins_bert_rewrite_tfmetric_validation.json': ('Reduced Enformer', 'performance_20bins_reduced_enformer_simple.png'),
        'results_20bins_enformer_pretrained_tfmetric_validation.json': ('Enformer Pretrained', 'performance_20bins_enformer_pretrained_simple.png'),
    }
    
    for results_file, (model_name, output_name) in models.items():
        results_path = results_dir / results_file
        if results_path.exists():
            output_path = output_dir / output_name
            create_simple_bar_plot(str(results_path), str(output_path), model_name)
        else:
            print(f"✗ Results file not found: {results_path}")
    
    print("\n✓ All plots created!")


if __name__ == '__main__':
    main()
