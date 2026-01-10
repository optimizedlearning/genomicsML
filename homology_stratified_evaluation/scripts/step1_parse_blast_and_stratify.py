#!/usr/bin/env python3
"""
Parse BLAST output and stratify test sequences based on similarity to training set.

This script:
1. Reads BLAST tabular output
2. For each test sequence, finds the best match (minimum e-value) to training set
3. Stratifies test sequences into similarity groups (configurable number of bins)
4. Writes separate FASTA files for each similarity group
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
import math


def parse_blast_output(blast_file):
    """
    Parse BLAST tabular output and extract best match for each query sequence.
    
    Args:
        blast_file: Path to BLAST output file (format 6)
    
    Returns:
        dict: {query_id: (evalue, bitscore, pident, length, qlen, slen, subject_id)}
    """
    best_matches = {}
    
    with open(blast_file, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            
            parts = line.strip().split('\t')
            if len(parts) < 8:
                continue
            
            qseqid = parts[0]
            sseqid = parts[1]
            evalue = float(parts[2])
            bitscore = float(parts[3])
            pident = float(parts[4])
            length = int(parts[5])
            qlen = int(parts[6])
            slen = int(parts[7])
            
            # Keep track of best match (minimum e-value) for each query
            if qseqid not in best_matches or evalue < best_matches[qseqid][0]:
                best_matches[qseqid] = (evalue, bitscore, pident, length, qlen, slen, sseqid)
    
    return best_matches


def read_fasta(fasta_file):
    """
    Read FASTA file and return dictionary of sequences.
    
    Args:
        fasta_file: Path to FASTA file
    
    Returns:
        dict: {sequence_id: sequence}
    """
    sequences = {}
    current_id = None
    current_seq = []
    
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # Save previous sequence
                if current_id is not None:
                    sequences[current_id] = ''.join(current_seq)
                
                # Start new sequence
                current_id = line[1:].split()[0]  # Take first part of header
                current_seq = []
            else:
                current_seq.append(line)
        
        # Save last sequence
        if current_id is not None:
            sequences[current_id] = ''.join(current_seq)
    
    return sequences


def write_fasta(sequences, output_file):
    """
    Write sequences to FASTA file.
    
    Args:
        sequences: dict of {sequence_id: sequence}
        output_file: Path to output FASTA file
    """
    with open(output_file, 'w') as f:
        for seq_id, seq in sequences.items():
            f.write(f'>{seq_id}\n')
            # Write sequence in lines of 80 characters
            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + '\n')


def stratify_sequences_fixed_thresholds(best_matches, test_sequences, thresholds):
    """
    Stratify test sequences into similarity groups based on e-value thresholds.
    
    Args:
        best_matches: dict from parse_blast_output
        test_sequences: dict from read_fasta
        thresholds: list of e-value thresholds (sorted ascending)
                   e.g., [1e-10, 1e-3] creates 3 bins:
                   - bin 0: e-value < 1e-10
                   - bin 1: 1e-10 <= e-value < 1e-3
                   - bin 2: e-value >= 1e-3
    
    Returns:
        list: List of dictionaries, one per bin, containing sequences
    """
    num_bins = len(thresholds) + 1
    bins = [{} for _ in range(num_bins)]
    
    for seq_id, sequence in test_sequences.items():
        if seq_id in best_matches:
            evalue = best_matches[seq_id][0]
            
            # Find which bin this sequence belongs to
            bin_idx = num_bins - 1  # Default to last bin (lowest similarity)
            for i, threshold in enumerate(thresholds):
                if evalue < threshold:
                    bin_idx = i
                    break
            
            bins[bin_idx][seq_id] = sequence
        else:
            # No BLAST hit found - put in last bin (lowest similarity)
            bins[-1][seq_id] = sequence
    
    return bins


def stratify_sequences_quantiles(best_matches, test_sequences, num_bins):
    """
    Stratify test sequences into similarity groups using quantile-based binning.
    
    Args:
        best_matches: dict from parse_blast_output
        test_sequences: dict from read_fasta
        num_bins: number of bins to create
    
    Returns:
        tuple: (bins, thresholds) where bins is list of sequence dicts and 
               thresholds is list of e-value cutoffs
    """
    # Get all e-values for sequences with matches
    evalues = []
    for seq_id in test_sequences.keys():
        if seq_id in best_matches:
            evalues.append((best_matches[seq_id][0], seq_id))
        else:
            # No match - use large e-value
            evalues.append((float('inf'), seq_id))
    
    # Sort by e-value (ascending = best matches first)
    evalues.sort()
    
    # Calculate bin size
    total_seqs = len(evalues)
    bin_size = total_seqs // num_bins
    remainder = total_seqs % num_bins
    
    # Create bins
    bins = [{} for _ in range(num_bins)]
    thresholds = []
    
    idx = 0
    for bin_idx in range(num_bins):
        # Add one extra sequence to first 'remainder' bins
        current_bin_size = bin_size + (1 if bin_idx < remainder else 0)
        
        for _ in range(current_bin_size):
            if idx < len(evalues):
                evalue, seq_id = evalues[idx]
                bins[bin_idx][seq_id] = test_sequences[seq_id]
                idx += 1
        
        # Record threshold (max e-value in this bin)
        if bin_idx < num_bins - 1 and idx < len(evalues):
            thresholds.append(evalues[idx][0])
    
    return bins, thresholds


def get_bin_labels(num_bins):
    """
    Generate descriptive labels for bins based on similarity.
    
    Args:
        num_bins: number of bins
    
    Returns:
        list: List of (filename, description) tuples
    """
    if num_bins == 3:
        return [
            ("high_similarity_sequences.fa", "High similarity"),
            ("medium_similarity_sequences.fa", "Medium similarity"),
            ("low_similarity_sequences.fa", "Low similarity")
        ]
    elif num_bins == 5:
        return [
            ("very_high_similarity_sequences.fa", "Very high similarity"),
            ("high_similarity_sequences.fa", "High similarity"),
            ("medium_similarity_sequences.fa", "Medium similarity"),
            ("low_similarity_sequences.fa", "Low similarity"),
            ("very_low_similarity_sequences.fa", "Very low similarity")
        ]
    else:
        # Generic labels for any number of bins
        labels = []
        for i in range(num_bins):
            labels.append((f"bin_{i}_sequences.fa", f"Bin {i} (similarity rank {i+1}/{num_bins})"))
        return labels


def write_similarity_scores(best_matches, test_sequences, output_file):
    """
    Write similarity scores for all test sequences to TSV file.
    
    Args:
        best_matches: dict from parse_blast_output
        test_sequences: dict from read_fasta
        output_file: Path to output TSV file
    """
    with open(output_file, 'w') as f:
        # Write header
        f.write('test_seq_id\tevalue\tbitscore\tpercent_identity\t'
                'alignment_length\tquery_length\tsubject_length\t'
                'best_train_match_id\n')
        
        for seq_id in test_sequences.keys():
            if seq_id in best_matches:
                evalue, bitscore, pident, length, qlen, slen, sseqid = best_matches[seq_id]
                f.write(f'{seq_id}\t{evalue}\t{bitscore}\t{pident}\t'
                       f'{length}\t{qlen}\t{slen}\t{sseqid}\n')
            else:
                # No match found
                f.write(f'{seq_id}\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n')


def write_summary(bins, bin_labels, total_count, output_file, thresholds=None):
    """
    Write stratification summary statistics.
    
    Args:
        bins: list of dictionaries containing sequences for each bin
        bin_labels: list of (filename, description) tuples
        total_count: total number of test sequences
        output_file: Path to output summary file
        thresholds: optional list of e-value thresholds
    """
    with open(output_file, 'w') as f:
        f.write("Stratification Summary\n")
        f.write("=" * 70 + "\n")
        f.write(f"Total test sequences: {total_count}\n")
        f.write(f"Number of bins: {len(bins)}\n")
        f.write("\n")
        
        if thresholds:
            f.write("E-value thresholds:\n")
            for i, threshold in enumerate(thresholds):
                f.write(f"  Bin {i} to Bin {i+1}: {threshold:.2e}\n")
            f.write("\n")
        
        f.write("Bin distributions:\n")
        for i, (bin_seqs, (filename, description)) in enumerate(zip(bins, bin_labels)):
            count = len(bin_seqs)
            pct = 100 * count / total_count if total_count > 0 else 0
            f.write(f"  Bin {i} ({description}): {count} sequences ({pct:.1f}%)\n")
        
        f.write("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Parse BLAST output and stratify test sequences by similarity to training set',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use 3 bins with fixed thresholds (default)
  %(prog)s --blast-output results.tsv --test-fasta test.fa --output-dir output/
  
  # Use 5 bins with fixed thresholds
  %(prog)s --blast-output results.tsv --test-fasta test.fa --output-dir output/ \\
           --num-bins 5 --thresholds 1e-20 1e-10 1e-5 1e-3
  
  # Use 4 bins with quantile-based binning (equal-sized bins)
  %(prog)s --blast-output results.tsv --test-fasta test.fa --output-dir output/ \\
           --num-bins 4 --use-quantiles
        """
    )
    parser.add_argument('--blast-output', required=True,
                       help='Path to BLAST output file (tabular format)')
    parser.add_argument('--test-fasta', required=True,
                       help='Path to test FASTA file')
    parser.add_argument('--output-dir', required=True,
                       help='Output directory for stratified sequences')
    parser.add_argument('--num-bins', type=int, default=3,
                       help='Number of similarity bins (default: 3)')
    parser.add_argument('--thresholds', type=float, nargs='*',
                       help='E-value thresholds for binning (num_bins-1 values). '
                            'Default for 3 bins: 1e-10 1e-3')
    parser.add_argument('--use-quantiles', action='store_true',
                       help='Use quantile-based binning (equal-sized bins) instead of threshold-based')
    
    args = parser.parse_args()
    
    # Validate num_bins
    if args.num_bins < 2:
        print("Error: --num-bins must be at least 2")
        sys.exit(1)
    
    # Set default thresholds if not provided
    if args.thresholds is None and not args.use_quantiles:
        if args.num_bins == 3:
            args.thresholds = [1e-10, 1e-3]
        elif args.num_bins == 5:
            args.thresholds = [1e-20, 1e-10, 1e-5, 1e-3]
        else:
            # Generate default thresholds using log scale
            args.thresholds = [10.0 ** (-2 * i - 5) for i in range(args.num_bins - 1)]
    
    # Validate thresholds
    if not args.use_quantiles:
        if len(args.thresholds) != args.num_bins - 1:
            print(f"Error: For {args.num_bins} bins, need {args.num_bins-1} thresholds, "
                  f"got {len(args.thresholds)}")
            sys.exit(1)
        
        # Check thresholds are sorted
        if args.thresholds != sorted(args.thresholds):
            print("Error: Thresholds must be in ascending order")
            sys.exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Parsing BLAST output...")
    best_matches = parse_blast_output(args.blast_output)
    print(f"Found BLAST results for {len(best_matches)} test sequences")
    
    print("\nReading test FASTA file...")
    test_sequences = read_fasta(args.test_fasta)
    print(f"Loaded {len(test_sequences)} test sequences")
    
    print(f"\nStratifying sequences into {args.num_bins} bins...")
    
    if args.use_quantiles:
        print("Using quantile-based binning (equal-sized bins)")
        bins, thresholds = stratify_sequences_quantiles(
            best_matches, test_sequences, args.num_bins
        )
        print(f"Quantile thresholds: {[f'{t:.2e}' for t in thresholds]}")
    else:
        print("Using threshold-based binning")
        print(f"E-value thresholds: {[f'{t:.2e}' for t in args.thresholds]}")
        bins = stratify_sequences_fixed_thresholds(
            best_matches, test_sequences, args.thresholds
        )
        thresholds = args.thresholds
    
    # Get bin labels
    bin_labels = get_bin_labels(args.num_bins)
    
    print(f"\nStratification results:")
    for i, (bin_seqs, (filename, description)) in enumerate(zip(bins, bin_labels)):
        print(f"  Bin {i} ({description}): {len(bin_seqs)} sequences")
    
    # Write output files
    print("\nWriting output files...")
    
    for bin_seqs, (filename, description) in zip(bins, bin_labels):
        output_file = output_dir / filename
        write_fasta(bin_seqs, output_file)
        print(f"  Wrote {output_file}")
    
    scores_file = output_dir / "similarity_scores.tsv"
    write_similarity_scores(best_matches, test_sequences, scores_file)
    print(f"  Wrote {scores_file}")
    
    summary_file = output_dir / "stratification_summary.txt"
    write_summary(bins, bin_labels, len(test_sequences), summary_file, thresholds)
    print(f"  Wrote {summary_file}")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
