#!/usr/bin/env python3
"""
Step 2: Create bins based on union length distribution.
Generates 5, 10, and 20 bins using quantile-based binning.

Usage:
    python step2_create_bins.py --input union_coverage.tsv --output-dir ./
    python step2_create_bins.py  # Uses default (current directory)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

def create_bins(df, num_bins, column='total_coverage_bp'):
    """
    Create bins based on quantiles of the specified column.
    
    Args:
        df: DataFrame with sequence data
        num_bins: Number of bins to create
        column: Column name to use for binning
        
    Returns:
        df with added bin column, bin edges, and summary stats
    """
    # Create quantile-based bins
    df[f'bin_{num_bins}'] = pd.qcut(df[column], q=num_bins, labels=False, duplicates='drop')
    
    # Get bin edges
    bin_edges = pd.qcut(df[column], q=num_bins, duplicates='drop', retbins=True)[1]
    
    # Calculate bin statistics
    bin_stats = df.groupby(f'bin_{num_bins}').agg({
        column: ['min', 'max', 'mean', 'median', 'count'],
        'qseqid': 'count'
    }).round(2)
    
    return df, bin_edges, bin_stats

def plot_bins(df, num_bins, column='total_coverage_bp', output_dir='.'):
    """
    Create visualizations for the bins.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Histogram with bin boundaries
    ax = axes[0, 0]
    ax.hist(df[column], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    
    # Add bin boundaries
    bin_edges = pd.qcut(df[column], q=num_bins, duplicates='drop', retbins=True)[1]
    for edge in bin_edges[1:-1]:
        ax.axvline(edge, color='red', linestyle='--', linewidth=2, alpha=0.7)
    
    ax.set_xlabel('Union Length (bp)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(f'Union Length Distribution with {num_bins} Bin Boundaries', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # 2. Box plot by bin
    ax = axes[0, 1]
    bin_col = f'bin_{num_bins}'
    df.boxplot(column=column, by=bin_col, ax=ax)
    ax.set_xlabel(f'Bin (0 to {num_bins-1})', fontsize=12)
    ax.set_ylabel('Union Length (bp)', fontsize=12)
    ax.set_title(f'Union Length Distribution by Bin ({num_bins} bins)', fontsize=14, fontweight='bold')
    plt.sca(ax)
    plt.xticks(rotation=0)
    
    # 3. Violin plot
    ax = axes[1, 0]
    bin_data = [df[df[bin_col] == i][column].values for i in sorted(df[bin_col].unique())]
    parts = ax.violinplot(bin_data, positions=range(len(bin_data)), showmeans=True, showmedians=True)
    ax.set_xlabel(f'Bin (0 to {num_bins-1})', fontsize=12)
    ax.set_ylabel('Union Length (bp)', fontsize=12)
    ax.set_title(f'Violin Plot of Union Length by Bin ({num_bins} bins)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 4. Bar plot of sequence counts per bin
    ax = axes[1, 1]
    bin_counts = df[bin_col].value_counts().sort_index()
    ax.bar(bin_counts.index, bin_counts.values, color='steelblue', edgecolor='black')
    ax.set_xlabel(f'Bin (0 to {num_bins-1})', fontsize=12)
    ax.set_ylabel('Number of Sequences', fontsize=12)
    ax.set_title(f'Sequence Count per Bin ({num_bins} bins)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add count labels on bars
    for i, v in enumerate(bin_counts.values):
        ax.text(i, v + max(bin_counts.values)*0.01, str(v), ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/bins_{num_bins}_visualization.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved visualization: bins_{num_bins}_visualization.png")

def main():
    parser = argparse.ArgumentParser(
        description='Create bins based on union length distribution'
    )
    parser.add_argument('--input', type=str, default='union_coverage.tsv',
                        help='Input TSV file with union coverage data')
    parser.add_argument('--output-dir', type=str, default='.',
                        help='Output directory for bin files and visualizations')
    parser.add_argument('--bin-configs', type=int, nargs='+', default=[5, 10, 20],
                        help='Bin configurations to create (default: 5 10 20)')
    
    args = parser.parse_args()
    
    input_file = args.input
    output_dir = Path(args.output_dir)
    bin_configs = args.bin_configs
    
    print(f"Reading data from {input_file}...")
    df = pd.read_csv(input_file, sep='\t')
    
    print(f"Total sequences: {len(df)}")
    print(f"Union length range: {df['total_coverage_bp'].min()} - {df['total_coverage_bp'].max()} bp")
    print(f"Mean union length: {df['total_coverage_bp'].mean():.2f} bp")
    print(f"Median union length: {df['total_coverage_bp'].median():.2f} bp")
    print()
    
    # Store all results in the same dataframe
    df_with_bins = df.copy()
    
    for num_bins in bin_configs:
        print(f"Creating {num_bins} bins...")
        
        # Create bins
        df_with_bins, bin_edges, bin_stats = create_bins(df_with_bins, num_bins)
        
        # Save bin edges
        edges_file = output_dir / f'bin_edges_{num_bins}.txt'
        with open(edges_file, 'w') as f:
            f.write(f"Bin edges for {num_bins} bins:\n")
            f.write("=" * 60 + "\n")
            for i in range(len(bin_edges) - 1):
                f.write(f"Bin {i}: [{bin_edges[i]:.2f}, {bin_edges[i+1]:.2f}] bp\n")
            f.write("\n")
        
        # Save bin statistics
        stats_file = output_dir / f'bin_stats_{num_bins}.txt'
        with open(stats_file, 'w') as f:
            f.write(f"Bin statistics for {num_bins} bins:\n")
            f.write("=" * 60 + "\n")
            f.write(bin_stats.to_string())
            f.write("\n\n")
            
            # Add percentage distribution
            f.write("Percentage distribution:\n")
            f.write("-" * 60 + "\n")
            bin_counts = df_with_bins[f'bin_{num_bins}'].value_counts().sort_index()
            total = len(df_with_bins)
            for bin_id, count in bin_counts.items():
                pct = (count / total) * 100
                f.write(f"Bin {bin_id}: {count} sequences ({pct:.2f}%)\n")
        
        print(f"  Bin edges: {len(bin_edges)} edges")
        print(f"  Saved bin edges to: {edges_file}")
        print(f"  Saved bin statistics to: {stats_file}")
        
        # Create visualizations
        plot_bins(df_with_bins, num_bins, output_dir=output_dir)
        print()
    
    # Save the dataframe with all bin assignments
    output_file = output_dir / 'union_coverage_with_bins.tsv'
    df_with_bins.to_csv(output_file, sep='\t', index=False)
    print(f"Saved dataframe with all bin assignments to: {output_file}")
    
    # Create a summary comparison plot
    fig, axes = plt.subplots(1, len(bin_configs), figsize=(6*len(bin_configs), 5))
    if len(bin_configs) == 1:
        axes = [axes]
    
    for idx, num_bins in enumerate(bin_configs):
        ax = axes[idx]
        bin_col = f'bin_{num_bins}'
        bin_counts = df_with_bins[bin_col].value_counts().sort_index()
        ax.bar(bin_counts.index, bin_counts.values, color='steelblue', edgecolor='black')
        ax.set_xlabel(f'Bin ID', fontsize=12)
        ax.set_ylabel('Number of Sequences', fontsize=12)
        ax.set_title(f'{num_bins} Bins', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add count labels
        for i, v in enumerate(bin_counts.values):
            ax.text(i, v + max(bin_counts.values)*0.01, str(v), ha='center', va='bottom', fontsize=9)
    
    plt.suptitle('Sequence Distribution Comparison Across Binning Strategies', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'bins_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved comparison visualization: bins_comparison.png")
    
    print("\nBinning complete!")

if __name__ == '__main__':
    main()
