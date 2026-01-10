#!/usr/bin/env python3
"""
Find the largest overlapping region for each test sequence with e-value < 1e-5.

This script processes BLAST output and for each test sequence:
1. Filters alignments by e-value threshold (default: 1e-5)
2. Merges overlapping alignment regions on the query sequence
3. Finds the largest merged region
4. Outputs results to a TSV file

The script handles two different BLAST output formats:
- Full format (22 columns): qseqid sseqid qlen slen qstart qend sstart send length pident nident mismatch positive gapopen gaps ppos evalue bitscore score qcovs qcovhsp sstrand
- Simple format (8 columns): qseqid sseqid evalue bitscore pident length qlen slen

Note: This script does NOT have access to qstart/qend in the simple format,
so it can only report alignment length, not actual merged regions.
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple, Dict
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    Merge overlapping intervals.
    
    Args:
        intervals: List of (start, end) tuples
        
    Returns:
        List of merged (start, end) tuples, sorted by start position
    """
    if not intervals:
        return []
    
    # Sort intervals by start position
    sorted_intervals = sorted(intervals)
    merged = [sorted_intervals[0]]
    
    for current_start, current_end in sorted_intervals[1:]:
        last_start, last_end = merged[-1]
        
        # If current interval overlaps with the last merged interval
        if current_start <= last_end:
            # Merge them by extending the end position
            merged[-1] = (last_start, max(last_end, current_end))
        else:
            # No overlap, add as new interval
            merged.append((current_start, current_end))
    
    return merged


def detect_format(first_line: str) -> str:
    """
    Detect the BLAST output format based on the number of columns.
    
    Args:
        first_line: First data line from the BLAST output
        
    Returns:
        'full' or 'simple'
    """
    columns = first_line.strip().split('\t')
    num_cols = len(columns)
    
    if num_cols == 22:
        return 'full'
    elif num_cols == 8:
        return 'simple'
    else:
        logger.warning(f"Unknown format with {num_cols} columns. Attempting to parse...")
        # Try to guess based on column indices
        # If we have at least 17 columns (to access evalue at index 16), assume full format
        if num_cols >= 17:
            return 'full'
        else:
            return 'simple'


def parse_blast_full_format(line: str, evalue_threshold: float) -> Dict:
    """
    Parse a line from the full BLAST format (22 columns).
    
    Returns:
        Dictionary with parsed data, or None if e-value doesn't meet threshold
    """
    columns = line.strip().split('\t')
    if len(columns) < 22:
        logger.warning(f"Skipping malformed line (expected 22 columns, got {len(columns)})")
        return None
    
    qseqid = columns[0]
    sseqid = columns[1]
    qlen = int(columns[2])
    slen = int(columns[3])
    qstart = int(columns[4])
    qend = int(columns[5])
    sstart = int(columns[6])
    send = int(columns[7])
    length = int(columns[8])
    pident = float(columns[9])
    evalue = float(columns[16])
    bitscore = float(columns[17])
    
    if evalue > evalue_threshold:
        return None
    
    # Ensure qstart < qend for interval merging
    if qstart > qend:
        qstart, qend = qend, qstart
    
    return {
        'qseqid': qseqid,
        'sseqid': sseqid,
        'qlen': qlen,
        'slen': slen,
        'qstart': qstart,
        'qend': qend,
        'sstart': sstart,
        'send': send,
        'length': length,
        'pident': pident,
        'evalue': evalue,
        'bitscore': bitscore,
    }


def parse_blast_simple_format(line: str, evalue_threshold: float) -> Dict:
    """
    Parse a line from the simple BLAST format (8 columns).
    
    Note: This format doesn't have qstart/qend, so we can't merge intervals.
    We'll just track the largest individual alignment.
    
    Returns:
        Dictionary with parsed data, or None if e-value doesn't meet threshold
    """
    columns = line.strip().split('\t')
    if len(columns) < 8:
        logger.warning(f"Skipping malformed line (expected 8 columns, got {len(columns)})")
        return None
    
    qseqid = columns[0]
    sseqid = columns[1]
    evalue = float(columns[2])
    bitscore = float(columns[3])
    pident = float(columns[4])
    length = int(columns[5])
    qlen = int(columns[6])
    slen = int(columns[7])
    
    if evalue > evalue_threshold:
        return None
    
    return {
        'qseqid': qseqid,
        'sseqid': sseqid,
        'qlen': qlen,
        'slen': slen,
        'length': length,
        'pident': pident,
        'evalue': evalue,
        'bitscore': bitscore,
    }


def process_blast_full_format(blast_file: Path, evalue_threshold: float) -> Dict:
    """
    Process BLAST output in full format and find largest overlapping regions.
    
    Returns:
        Dictionary mapping query sequence ID to largest region info
    """
    # Store all alignments for each query sequence
    query_alignments = defaultdict(list)
    
    with open(blast_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            parsed = parse_blast_full_format(line, evalue_threshold)
            if parsed is None:
                continue
            
            qseqid = parsed['qseqid']
            query_alignments[qseqid].append(parsed)
    
    logger.info(f"Found {len(query_alignments)} unique test sequences with e-value < {evalue_threshold}")
    
    # For each query sequence, merge overlapping regions and find the largest
    results = {}
    
    for qseqid, alignments in query_alignments.items():
        # Extract query intervals
        intervals = [(aln['qstart'], aln['qend']) for aln in alignments]
        
        # Merge overlapping intervals
        merged = merge_intervals(intervals)
        
        # Find the largest merged interval
        largest_interval = max(merged, key=lambda x: x[1] - x[0])
        largest_length = largest_interval[1] - largest_interval[0]
        
        # Calculate total union coverage (sum of all merged regions)
        union_total_length = sum(end - start for start, end in merged)
        
        # Get some representative statistics from alignments in this region
        # (use the alignment with best e-value)
        best_alignment = min(alignments, key=lambda x: x['evalue'])
        
        # Find the largest UNMERGED (individual) alignment
        largest_unmerged = max(alignments, key=lambda x: x['qend'] - x['qstart'])
        largest_unmerged_length = largest_unmerged['qend'] - largest_unmerged['qstart']
        
        results[qseqid] = {
            'qseqid': qseqid,
            'sseqid': best_alignment['sseqid'],
            'qlen': best_alignment['qlen'],
            'num_alignments': len(alignments),
            'num_merged_regions': len(merged),
            'union_total_length': union_total_length,
            'union_coverage_pct': (union_total_length / best_alignment['qlen']) * 100,
            'largest_merged_region_start': largest_interval[0],
            'largest_merged_region_end': largest_interval[1],
            'largest_merged_region_length': largest_length,
            'largest_merged_coverage_pct': (largest_length / best_alignment['qlen']) * 100,
            'best_evalue': best_alignment['evalue'],
            'best_bitscore': best_alignment['bitscore'],
            'best_pident': best_alignment['pident'],
            'largest_unmerged_sseqid': largest_unmerged['sseqid'],
            'largest_unmerged_start': largest_unmerged['qstart'],
            'largest_unmerged_end': largest_unmerged['qend'],
            'largest_unmerged_length': largest_unmerged_length,
            'largest_unmerged_coverage_pct': (largest_unmerged_length / best_alignment['qlen']) * 100,
            'largest_unmerged_evalue': largest_unmerged['evalue'],
            'largest_unmerged_bitscore': largest_unmerged['bitscore'],
            'largest_unmerged_pident': largest_unmerged['pident'],
        }
    
    return results


def process_blast_simple_format(blast_file: Path, evalue_threshold: float) -> Dict:
    """
    Process BLAST output in simple format and find largest alignment.
    
    Note: Simple format doesn't have qstart/qend, so we just track
    the largest alignment length for each query.
    
    Returns:
        Dictionary mapping query sequence ID to largest alignment info
    """
    # Store all alignments for each query sequence
    query_alignments = defaultdict(list)
    
    with open(blast_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            parsed = parse_blast_simple_format(line, evalue_threshold)
            if parsed is None:
                continue
            
            qseqid = parsed['qseqid']
            query_alignments[qseqid].append(parsed)
    
    logger.info(f"Found {len(query_alignments)} unique test sequences with e-value < {evalue_threshold}")
    
    # For each query sequence, find the largest alignment
    results = {}
    
    for qseqid, alignments in query_alignments.items():
        # Find the alignment with the largest length
        largest_alignment = max(alignments, key=lambda x: x['length'])
        
        # Get best e-value
        best_alignment = min(alignments, key=lambda x: x['evalue'])
        
        results[qseqid] = {
            'qseqid': qseqid,
            'sseqid': best_alignment['sseqid'],
            'qlen': largest_alignment['qlen'],
            'num_alignments': len(alignments),
            'largest_alignment_length': largest_alignment['length'],
            'coverage_pct': (largest_alignment['length'] / largest_alignment['qlen']) * 100,
            'best_evalue': best_alignment['evalue'],
            'best_bitscore': best_alignment['bitscore'],
            'best_pident': best_alignment['pident'],
        }
    
    return results


def write_results(results: Dict, output_file: Path, format_type: str):
    """
    Write results to a TSV file.
    
    Args:
        results: Dictionary of results from process_blast_*_format
        output_file: Output file path
        format_type: 'full' or 'simple'
    """
    with open(output_file, 'w') as f:
        # Write header
        if format_type == 'full':
            header = [
                'qseqid',
                'sseqid',
                'qlen',
                'num_alignments',
                'num_merged_regions',
                'union_total_length',
                'union_coverage_pct',
                'largest_merged_region_start',
                'largest_merged_region_end',
                'largest_merged_region_length',
                'largest_merged_coverage_pct',
                'best_evalue',
                'best_bitscore',
                'best_pident',
                'largest_unmerged_sseqid',
                'largest_unmerged_start',
                'largest_unmerged_end',
                'largest_unmerged_length',
                'largest_unmerged_coverage_pct',
                'largest_unmerged_evalue',
                'largest_unmerged_bitscore',
                'largest_unmerged_pident'
            ]
        else:
            header = [
                'qseqid',
                'sseqid',
                'qlen',
                'num_alignments',
                'largest_alignment_length',
                'coverage_pct',
                'best_evalue',
                'best_bitscore',
                'best_pident'
            ]
        
        f.write('\t'.join(header) + '\n')
        
        # Write data rows, sorted by query ID
        for qseqid in sorted(results.keys()):
            row_data = results[qseqid]
            
            if format_type == 'full':
                row = [
                    row_data['qseqid'],
                    row_data['sseqid'],
                    str(row_data['qlen']),
                    str(row_data['num_alignments']),
                    str(row_data['num_merged_regions']),
                    str(row_data['union_total_length']),
                    f"{row_data['union_coverage_pct']:.2f}",
                    str(row_data['largest_merged_region_start']),
                    str(row_data['largest_merged_region_end']),
                    str(row_data['largest_merged_region_length']),
                    f"{row_data['largest_merged_coverage_pct']:.2f}",
                    f"{row_data['best_evalue']:.2e}",
                    f"{row_data['best_bitscore']:.1f}",
                    f"{row_data['best_pident']:.2f}",
                    row_data['largest_unmerged_sseqid'],
                    str(row_data['largest_unmerged_start']),
                    str(row_data['largest_unmerged_end']),
                    str(row_data['largest_unmerged_length']),
                    f"{row_data['largest_unmerged_coverage_pct']:.2f}",
                    f"{row_data['largest_unmerged_evalue']:.2e}",
                    f"{row_data['largest_unmerged_bitscore']:.1f}",
                    f"{row_data['largest_unmerged_pident']:.2f}"
                ]
            else:
                row = [
                    row_data['qseqid'],
                    str(row_data['qlen']),
                    str(row_data['num_alignments']),
                    str(row_data['largest_alignment_length']),
                    f"{row_data['coverage_pct']:.2f}",
                    f"{row_data['best_evalue']:.2e}",
                    f"{row_data['best_bitscore']:.1f}",
                    f"{row_data['best_pident']:.2f}"
                ]
            
            f.write('\t'.join(row) + '\n')
    
    logger.info(f"Results written to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Find largest overlapping regions with e-value < threshold for each test sequence',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--blast-output',
        type=Path,
        required=True,
        help='Path to BLAST output TSV file'
    )
    
    parser.add_argument(
        '--output-file',
        type=Path,
        help='Output TSV file (default: <blast_output_dir>/largest_overlaps.tsv)'
    )
    
    parser.add_argument(
        '--evalue-threshold',
        type=float,
        default=1e-5,
        help='E-value threshold for filtering alignments (default: 1e-5)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not args.blast_output.exists():
        logger.error(f"BLAST output file not found: {args.blast_output}")
        sys.exit(1)
    
    # Set default output file
    if args.output_file is None:
        args.output_file = args.blast_output.parent / 'largest_overlaps.tsv'
    
    logger.info("=" * 80)
    logger.info("FINDING LARGEST OVERLAPPING REGIONS")
    logger.info("=" * 80)
    logger.info(f"BLAST output: {args.blast_output}")
    logger.info(f"Output file: {args.output_file}")
    logger.info(f"E-value threshold: {args.evalue_threshold}")
    logger.info("")
    
    # Detect format
    with open(args.blast_output, 'r') as f:
        first_line = f.readline()
        if not first_line.strip():
            logger.error("BLAST output file is empty")
            sys.exit(1)
        
        format_type = detect_format(first_line)
    
    logger.info(f"Detected format: {format_type}")
    logger.info("")
    
    # Process based on format
    if format_type == 'full':
        results = process_blast_full_format(args.blast_output, args.evalue_threshold)
    else:
        results = process_blast_simple_format(args.blast_output, args.evalue_threshold)
    
    # Write results
    write_results(results, args.output_file, format_type)
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total test sequences with e-value < {args.evalue_threshold}: {len(results)}")
    
    if results:
        if format_type == 'full':
            avg_union_coverage = sum(r['union_coverage_pct'] for r in results.values()) / len(results)
            avg_merged_coverage = sum(r['largest_merged_coverage_pct'] for r in results.values()) / len(results)
            avg_unmerged_coverage = sum(r['largest_unmerged_coverage_pct'] for r in results.values()) / len(results)
            avg_regions = sum(r['num_merged_regions'] for r in results.values()) / len(results)
            logger.info(f"Average union coverage (all merged regions): {avg_union_coverage:.2f}%")
            logger.info(f"Average coverage by largest merged region: {avg_merged_coverage:.2f}%")
            logger.info(f"Average coverage by largest unmerged alignment: {avg_unmerged_coverage:.2f}%")
            logger.info(f"Average number of merged regions per sequence: {avg_regions:.2f}")
        else:
            avg_coverage = sum(r['coverage_pct'] for r in results.values()) / len(results)
            logger.info(f"Average coverage by largest alignment: {avg_coverage:.2f}%")
    
    logger.info("")
    logger.info("COMPLETE")
    logger.info("")


if __name__ == '__main__':
    main()


