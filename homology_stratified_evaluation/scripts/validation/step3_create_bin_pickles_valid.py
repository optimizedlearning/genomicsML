#!/usr/bin/env python3
"""
Step 3: Create bin-stratified pickle files for VALIDATION SET
This script:
1. Reads union_coverage_with_bins.tsv to get bin assignments
2. Loads the valid.fa sequences (NOT test.fa)
3. Loads the original VALID pickle files (NOT test pickles)
4. Creates separate pickle files for each bin (5, 10, and 20 bins)

Usage:
    python step3_create_bin_pickles_valid.py --output-dir /path/to/output
    python step3_create_bin_pickles_valid.py  # Uses default paths
"""

import pickle
import numpy as np
import pandas as pd
import json
from pathlib import Path
import os
import sys
import argparse

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        print(f"{desc}...")
        return iterable

# Default paths
DEFAULT_WORK_DIR = Path("/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation")
DEFAULT_DATASET_DIR = Path("/projectnb/aclab/datasets/basenji/expanded/human/196608")


class SequenceConverter:
    """Convert between different sequence representations"""
    
    INT_TO_BASE = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'N'}
    BASE_TO_INT = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
    
    @staticmethod
    def dna_to_int(dna_string):
        """Convert DNA string to integer array"""
        return np.array([SequenceConverter.BASE_TO_INT.get(base.upper(), 4) 
                        for base in dna_string if base.upper() in SequenceConverter.BASE_TO_INT or base.upper() == 'N'])


def parse_fasta(fasta_path):
    """Parse FASTA file and return mapping of seq_id to sequence"""
    print(f"Parsing FASTA file: {fasta_path}")
    sequences = {}
    current_id = None
    current_seq = []
    
    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id is not None:
                    sequences[current_id] = ''.join(current_seq)
                current_id = line[1:].split()[0]
                current_seq = []
            else:
                current_seq.append(line)
        
        if current_id is not None:
            sequences[current_id] = ''.join(current_seq)
    
    print(f"  Found {len(sequences)} sequences")
    return sequences


def load_valid_index(index_path):
    """Load the validation index mapping"""
    print(f"Loading validation index: {index_path}")
    with open(index_path, 'r') as f:
        index = json.load(f)
    print(f"  Found {len(index)} entries")
    return index


def load_original_valid_data(dataset_dir):
    """
    Load all original VALIDATION pickle files.
    Each pickle file contains MULTIPLE samples stored sequentially.
    """
    print(f"Loading original VALIDATION pickle files from: {dataset_dir}")
    
    # data_map: maps (filename, sample_idx) -> sample data
    data_map = {}
    valid_files = sorted([f for f in os.listdir(dataset_dir) 
                         if f.startswith("valid-") and f.endswith(".pickle")])
    
    print(f"  Found {len(valid_files)} validation files")
    
    total_samples = 0
    for file_idx, filename in enumerate(tqdm(valid_files, desc="Loading valid pickles")):
        filepath = os.path.join(dataset_dir, filename)
        with open(filepath, 'rb') as f:
            sample_idx = 0
            try:
                while True:
                    data = pickle.load(f)
                    # Use the same key format as the index: (filename, sample_idx)
                    key = (filename, sample_idx)
                    data_map[key] = data
                    sample_idx += 1
                    total_samples += 1
            except EOFError:
                pass  # End of file
    
    print(f"  Loaded {total_samples} total samples from {len(valid_files)} files")
    return data_map


def create_bin_pickles(bin_config, df_bins, valid_sequences, valid_index, original_data, output_dir):
    """
    Create pickle files for each bin.
    
    Args:
        bin_config: Number of bins (5, 10, or 20)
        df_bins: DataFrame with bin assignments
        valid_sequences: Dictionary of validation sequences from FASTA
        valid_index: Validation index mapping (seq_id -> metadata)
        original_data: Original pickle data by (filename, sample_idx)
        output_dir: Output directory
    """
    print(f"\n{'='*80}")
    print(f"Creating pickle files for {bin_config} bins (VALIDATION SET)")
    print(f"{'='*80}")
    
    bin_col = f'bin_{bin_config}'
    output_subdir = output_dir / f'stratified_pickles_{bin_config}bins'
    output_subdir.mkdir(parents=True, exist_ok=True)
    
    bin_stats = {}
    
    # Process each bin
    for bin_id in sorted(df_bins[bin_col].unique()):
        print(f"\nProcessing bin {bin_id}...")
        
        # Get sequences for this bin
        bin_seqs = df_bins[df_bins[bin_col] == bin_id]['qseqid'].tolist()
        print(f"  Sequences in bin: {len(bin_seqs)}")
        
        # Reconstruct data for each sequence
        bin_data = []
        missing = 0
        
        for seq_id in tqdm(bin_seqs, desc=f"Bin {bin_id}"):
            if seq_id not in valid_index:
                missing += 1
                continue
            
            metadata = valid_index[seq_id]
            filename = metadata['filename']
            sample_idx = metadata.get('sample_idx', 0)
            
            # Look up by (filename, sample_idx) tuple
            key = (filename, sample_idx)
            if key not in original_data:
                missing += 1
                continue
            
            # Get the original data
            data = original_data[key].copy()
            
            # Add metadata
            data['seq_id'] = seq_id
            data['bin_id'] = int(bin_id)
            
            bin_data.append(data)
        
        if missing > 0:
            print(f"  Warning: {missing} sequences not found in original data")
        
        # Save pickle file
        if bin_data:
            output_path = output_subdir / f'bin_{bin_id}.pickle'
            with open(output_path, 'wb') as f:
                pickle.dump(bin_data, f)
            
            print(f"  ✓ Saved {len(bin_data)} samples to {output_path}")
            
            # Check sample
            sample = bin_data[0]
            print(f"  Sample 0 keys: {list(sample.keys())}")
            print(f"  Sample 0 sequence shape: {sample['sequence'].shape}")
            print(f"  Sample 0 target shape: {sample['target'].shape}")
            
            bin_stats[f'bin_{bin_id}'] = {
                'num_samples': len(bin_data),
                'pickle_file': str(output_path),
                'sequences': bin_seqs[:10]  # Store first 10 seq IDs for reference
            }
    
    # Save summary
    summary_path = output_subdir / 'bin_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(bin_stats, f, indent=2)
    
    print(f"\n✓ Summary saved to: {summary_path}")
    return bin_stats


def main():
    parser = argparse.ArgumentParser(
        description='Create bin-stratified pickle files from union coverage data (VALIDATION SET)'
    )
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory containing union_coverage_with_bins.tsv')
    parser.add_argument('--work-dir', type=str, default=str(DEFAULT_WORK_DIR),
                        help='Work directory containing valid.fa and valid_index.json')
    parser.add_argument('--dataset-dir', type=str, default=str(DEFAULT_DATASET_DIR),
                        help='Dataset directory containing original valid pickle files')
    parser.add_argument('--bin-configs', type=int, nargs='+', default=[5, 10, 20],
                        help='Bin configurations to create (default: 5 10 20)')
    
    args = parser.parse_args()
    
    # Determine output directory
    if args.output_dir is None:
        # Try to find union_coverage_with_bins.tsv in current directory
        if Path('union_coverage_with_bins.tsv').exists():
            output_base = Path('.')
        else:
            print("Error: --output-dir not specified and union_coverage_with_bins.tsv not found in current directory")
            sys.exit(1)
    else:
        output_base = Path(args.output_dir)
    
    work_dir = Path(args.work_dir)
    dataset_dir = Path(args.dataset_dir)
    
    print("="*80)
    print("STEP 3: CREATE BIN-STRATIFIED PICKLE FILES (VALIDATION SET)")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Output directory: {output_base}")
    print(f"  Work directory: {work_dir}")
    print(f"  Dataset directory: {dataset_dir}")
    print(f"  Bin configurations: {args.bin_configs}")
    
    # Read bin assignments
    bins_file = output_base / 'union_coverage_with_bins.tsv'
    print(f"\nReading bin assignments from: {bins_file}")
    df_bins = pd.read_csv(bins_file, sep='\t')
    print(f"  Loaded {len(df_bins)} sequences with bin assignments")
    print(f"  Columns: {list(df_bins.columns)}")
    
    # Load VALIDATION FASTA (not test.fa!)
    valid_fasta = work_dir / 'valid.fa'
    valid_sequences = parse_fasta(valid_fasta)
    
    # Load VALIDATION index (not test_index.json!)
    valid_index_path = work_dir / 'valid_index.json'
    valid_index = load_valid_index(valid_index_path)
    
    # Load original VALIDATION data (not test pickles!)
    original_data = load_original_valid_data(dataset_dir)
    print(f"Loaded {len(original_data)} original validation files")
    
    # Create pickle files for each bin configuration
    all_summaries = {}
    
    for bin_config in args.bin_configs:
        bin_summary = create_bin_pickles(
            bin_config,
            df_bins,
            valid_sequences,
            valid_index,
            original_data,
            output_base
        )
        all_summaries[f'{bin_config}_bins'] = bin_summary
    
    # Save overall summary
    overall_summary_path = output_base / 'all_bins_summary.json'
    with open(overall_summary_path, 'w') as f:
        json.dump(all_summaries, f, indent=2)
    
    print(f"\n{'='*80}")
    print("VALIDATION PICKLE FILE CREATION COMPLETE")
    print(f"{'='*80}")
    print(f"\nOverall summary saved to: {overall_summary_path}")
    print("\nGenerated directories:")
    for bc in args.bin_configs:
        print(f"  - stratified_pickles_{bc}bins/")
    print("\nNext step:")
    print("  Run model evaluation on validation bins")


if __name__ == "__main__":
    main()

