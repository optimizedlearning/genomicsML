#!/usr/bin/env python3
"""
Step 0: Convert Basenji pickle files to FASTA format
This script extracts sequences from pickle files and converts them to FASTA format
for homology analysis using hashFrag.
"""

import pickle
import numpy as np
import os
import json
from pathlib import Path
import argparse

# Try to import tqdm, use dummy if not available
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, desc="", **kwargs):
        """Dummy tqdm if not available"""
        print(f"{desc}...")
        return iterable

DATASET_DIR = "/projectnb/aclab/datasets/basenji/expanded/human/196608"
OUTPUT_DIR = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation"


class SequenceConverter:
    """Convert between integer encoding and DNA sequences"""
    
    # Basenji uses: 0=A, 1=C, 2=G, 3=T, 4=N (for unknown bases)
    INT_TO_BASE = {0: 'A', 1: 'C', 2: 'G', 3: 'T', 4: 'N'}
    BASE_TO_INT = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
    
    @staticmethod
    def int_to_dna(seq_array):
        """Convert integer array to DNA string"""
        # Handle any unexpected values by mapping to N
        result = []
        for i in seq_array:
            val = int(i)
            if val in SequenceConverter.INT_TO_BASE:
                result.append(SequenceConverter.INT_TO_BASE[val])
            else:
                result.append('N')  # Unknown base
        return ''.join(result)
    
    @staticmethod
    def dna_to_int(dna_string):
        """Convert DNA string to integer array"""
        return np.array([SequenceConverter.BASE_TO_INT.get(base, 4) for base in dna_string])


def load_pickle_files(split, dataset_dir=DATASET_DIR):
    """
    Load all pickle files for a given split.
    
    Args:
        split: 'train', 'test', or 'valid'
        dataset_dir: Path to dataset directory
    
    Returns:
        List of data dictionaries
    """
    all_files = sorted([f for f in os.listdir(dataset_dir) 
                       if f.startswith(f"{split}-") and f.endswith(".pickle")])
    
    data_list = []
    print(f"Loading {len(all_files)} {split} files...")
    
    for filename in tqdm(all_files, desc=f"Loading {split}"):
        filepath = os.path.join(dataset_dir, filename)
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            data['filename'] = filename  # Keep track of original file
            data_list.append(data)
    
    return data_list


def write_fasta(data_list, output_path, split_name):
    """
    Write sequences to FASTA file and create index mapping.
    
    Args:
        data_list: List of data dictionaries
        output_path: Path to output FASTA file
        split_name: Name of the split (for sequence IDs)
    
    Returns:
        Dictionary mapping sequence IDs to metadata
    """
    converter = SequenceConverter()
    index_map = {}
    
    print(f"\nWriting {len(data_list)} sequences to {output_path}")
    
    with open(output_path, 'w') as f:
        for idx, data in enumerate(tqdm(data_list, desc="Writing FASTA")):
            # Create sequence ID
            seq_id = f"{split_name}_{idx}"
            
            # Convert sequence to DNA string
            dna_sequence = converter.int_to_dna(data['sequence'])
            
            # Store metadata for later reconstruction
            index_map[seq_id] = {
                'index': idx,
                'filename': data['filename'],
                'chr': data['chr'],
                'start': int(data['start']),
                'end': int(data['end']),
                'start_offset': int(data['start_offset']),
                'sequence_length': len(dna_sequence),
                'target_shape': list(data['target'].shape)
            }
            
            # Write FASTA entry
            f.write(f">{seq_id}\n")
            
            # Write sequence in 80-character lines (standard FASTA format)
            for i in range(0, len(dna_sequence), 80):
                f.write(dna_sequence[i:i+80] + '\n')
    
    return index_map


def save_index_mapping(index_map, output_path):
    """Save index mapping to JSON file"""
    with open(output_path, 'w') as f:
        json.dump(index_map, f, indent=2)
    print(f"Saved index mapping to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert Basenji pickle files to FASTA format for homology analysis'
    )
    parser.add_argument('--dataset-dir', type=str, default=DATASET_DIR,
                        help='Path to Basenji dataset directory')
    parser.add_argument('--output-dir', type=str, default=OUTPUT_DIR,
                        help='Output directory for FASTA files')
    parser.add_argument('--splits', nargs='+', default=['train', 'test'],
                        choices=['train', 'test', 'valid'],
                        help='Which splits to convert')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("STEP 0: CONVERTING PICKLE FILES TO FASTA FORMAT")
    print("="*80)
    print(f"\nDataset directory: {args.dataset_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Splits to convert: {args.splits}")
    
    # Process each split
    all_mappings = {}
    
    for split in args.splits:
        print(f"\n{'='*80}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*80}")
        
        # Load pickle files
        data_list = load_pickle_files(split, args.dataset_dir)
        
        # Define output paths
        fasta_path = output_dir / f"{split}.fa"
        index_path = output_dir / f"{split}_index.json"
        
        # Write FASTA file
        index_map = write_fasta(data_list, fasta_path, split)
        
        # Save index mapping
        save_index_mapping(index_map, index_path)
        
        all_mappings[split] = {
            'num_sequences': len(data_list),
            'fasta_file': str(fasta_path),
            'index_file': str(index_path)
        }
        
        print(f"\n✓ {split.upper()} conversion complete:")
        print(f"  - Sequences: {len(data_list)}")
        print(f"  - FASTA: {fasta_path}")
        print(f"  - Index: {index_path}")
    
    # Save summary
    summary_path = output_dir / "conversion_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(all_mappings, f, indent=2)
    
    print(f"\n{'='*80}")
    print("CONVERSION COMPLETE")
    print(f"{'='*80}")
    print(f"\nSummary saved to: {summary_path}")
    print("\nNext steps:")
    print("1. Run hashFrag to measure sequence similarity:")
    print("   hashFrag stratify_test_split \\")
    print(f"     --train-fasta-path {output_dir}/train.fa \\")
    print(f"     --test-fasta-path {output_dir}/test.fa \\")
    print(f"     -o {output_dir}/stratify_out/")
    
    # Print statistics
    print("\nDataset statistics:")
    for split, info in all_mappings.items():
        print(f"  {split}: {info['num_sequences']} sequences")


if __name__ == "__main__":
    main()

