#!/usr/bin/env python3
"""
Find the union of all regions with e-value < threshold for each test sequence.

This script processes BLAST output and for each test sequence:
1. Filters alignments by e-value threshold (default: 1e-5)
2. Merges ALL overlapping alignment regions on the query sequence
3. Calculates total coverage (sum of all merged regions)
4. Outputs results to a TSV file

This differs from step1b_find_largest_overlap.py which only reports the LARGEST region.
This script reports the TOTAL coverage across ALL high-similarity regions.

The script handles two different BLAST output formats:
- Full format (22 columns): Has qstart/qend, can compute exact union
- Simple format (8 columns): No qstart/qend, can only sum alignment lengths (may overestimate due to overlaps)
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
    Merge overlapping intervals to find union.
    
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
    
    Note: This format doesn't have qstart/qend, so we can't compute exact union.
    We'll sum all alignment lengths (may overestimate due to overlaps).
    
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
    Process BLAST output in full format and find union of all regions.
    
    Returns:
        Dictionary mapping query sequence ID to union coverage info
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
    
    # For each query sequence, merge all regions and compute total coverage
    results = {}
    
    for qseqid, alignments in query_alignments.items():
        # Extract query intervals
        intervals = [(aln['qstart'], aln['qend']) for aln in alignments]
        
        # Merge ALL overlapping intervals to get union
        merged = merge_intervals(intervals)
        
        # Calculate total coverage (sum of all merged regions)
        total_coverage = sum(end - start for start, end in merged)
        
        # Get some representative statistics from alignments
        best_alignment = min(alignments, key=lambda x: x['evalue'])
        
        results[qseqid] = {
            'qseqid': qseqid,
            'qlen': best_alignment['qlen'],
            'num_alignments': len(alignments),
            'num_merged_regions': len(merged),
            'total_coverage_bp': total_coverage,
            'coverage_pct': (total_coverage / best_alignment['qlen']) * 100,
            'best_evalue': best_alignment['evalue'],
            'best_bitscore': best_alignment['bitscore'],
            'best_pident': best_alignment['pident'],
            'avg_pident': sum(a['pident'] for a in alignments) / len(alignments),
        }
    
    return results


def process_blast_simple_format(blast_file: Path, evalue_threshold: float) -> Dict:
    """
    Process BLAST output in simple format and estimate union coverage.
    
    Note: Simple format doesn't have qstart/qend, so we can only sum alignment lengths.
    This may overestimate coverage if alignments overlap.
    
    Returns:
        Dictionary mapping query sequence ID to estimated coverage info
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
    
    # For each query sequence, sum all alignment lengths (may overestimate)
    results = {}
    
    for qseqid, alignments in query_alignments.items():
        # Sum all alignment lengths (this is an upper bound on coverage)
        total_length = sum(a['length'] for a in alignments)
        
        # Get best e-value
        best_alignment = min(alignments, key=lambda x: x['evalue'])
        
        results[qseqid] = {
            'qseqid': qseqid,
            'qlen': best_alignment['qlen'],
            'num_alignments': len(alignments),
            'estimated_coverage_bp': total_length,
            'estimated_coverage_pct': (total_length / best_alignment['qlen']) * 100,
            'best_evalue': best_alignment['evalue'],
            'best_bitscore': best_alignment['bitscore'],
            'best_pident': best_alignment['pident'],
            'avg_pident': sum(a['pident'] for a in alignments) / len(alignments),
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
                'qlen',
                'num_alignments',
                'num_merged_regions',
                'total_coverage_bp',
                'coverage_pct',
                'best_evalue',
                'best_bitscore',
                'best_pident',
                'avg_pident'
            ]
        else:
            header = [
                'qseqid',
                'qlen',
                'num_alignments',
                'estimated_coverage_bp',
                'estimated_coverage_pct',
                'best_evalue',
                'best_bitscore',
                'best_pident',
                'avg_pident'
            ]
        
        f.write('\t'.join(header) + '\n')
        
        # Write data rows, sorted by query ID
        for qseqid in sorted(results.keys()):
            row_data = results[qseqid]
            
            if format_type == 'full':
                row = [
                    row_data['qseqid'],
                    str(row_data['qlen']),
                    str(row_data['num_alignments']),
                    str(row_data['num_merged_regions']),
                    str(row_data['total_coverage_bp']),
                    f"{row_data['coverage_pct']:.2f}",
                    f"{row_data['best_evalue']:.2e}",
                    f"{row_data['best_bitscore']:.1f}",
                    f"{row_data['best_pident']:.2f}",
                    f"{row_data['avg_pident']:.2f}"
                ]
            else:
                row = [
                    row_data['qseqid'],
                    str(row_data['qlen']),
                    str(row_data['num_alignments']),
                    str(row_data['estimated_coverage_bp']),
                    f"{row_data['estimated_coverage_pct']:.2f}",
                    f"{row_data['best_evalue']:.2e}",
                    f"{row_data['best_bitscore']:.1f}",
                    f"{row_data['best_pident']:.2f}",
                    f"{row_data['avg_pident']:.2f}"
                ]
            
            f.write('\t'.join(row) + '\n')
    
    logger.info(f"Results written to: {output_file}")


def write_bed_format(results: Dict, blast_file: Path, output_file: Path, evalue_threshold: float):
    """
    Write results in BED format for use with bedtools.
    Only works with full BLAST format that has qstart/qend.
    
    BED format: chrom start end name score strand
    """
    logger.info(f"Writing BED format to: {output_file}")
    
    # Re-parse to get individual intervals
    query_intervals = defaultdict(list)
    
    with open(blast_file, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            
            parsed = parse_blast_full_format(line, evalue_threshold)
            if parsed is None:
                continue
            
            qseqid = parsed['qseqid']
            qstart = parsed['qstart']
            qend = parsed['qend']
            evalue = parsed['evalue']
            
            # BED format uses 0-based coordinates, BLAST uses 1-based
            # Convert to 0-based
            bed_start = qstart - 1
            bed_end = qend
            
            query_intervals[qseqid].append((bed_start, bed_end, evalue))
    
    # Write BED file
    with open(output_file, 'w') as f:
        for qseqid in sorted(query_intervals.keys()):
            intervals = query_intervals[qseqid]
            
            # Merge intervals
            merged = merge_intervals([(start, end) for start, end, _ in intervals])
            
            # Write merged intervals
            for start, end in merged:
                # BED format: chrom start end name score strand
                f.write(f"{qseqid}\t{start}\t{end}\t{qseqid}_region\t1000\t+\n")
    
    logger.info(f"BED file written with {sum(len(merge_intervals([(s, e) for s, e, _ in v])) for v in query_intervals.values())} merged regions")


def main():
    parser = argparse.ArgumentParser(
        description='Find union of all regions with e-value < threshold for each test sequence',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script computes the TOTAL coverage (union) of all high-similarity regions,
as opposed to just the largest single region.

Examples:
  # Process BLAST output and get union coverage
  python3 step1c_find_union_coverage.py --blast-output test_vs_train.blast.tsv
  
  # Also generate BED format for bedtools
  python3 step1c_find_union_coverage.py --blast-output test_vs_train.blast.tsv --bed-output regions.bed
"""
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
        help='Output TSV file (default: <blast_output_dir>/union_coverage.tsv)'
    )
    
    parser.add_argument(
        '--bed-output',
        type=Path,
        help='Optional: Output BED file for bedtools (only works with full format)'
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
        args.output_file = args.blast_output.parent / 'union_coverage.tsv'
    
    logger.info("=" * 80)
    logger.info("FINDING UNION OF ALL HIGH-SIMILARITY REGIONS")
    logger.info("=" * 80)
    logger.info(f"BLAST output: {args.blast_output}")
    logger.info(f"Output file: {args.output_file}")
    logger.info(f"E-value threshold: {args.evalue_threshold}")
    if args.bed_output:
        logger.info(f"BED output: {args.bed_output}")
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
        
        # Optionally write BED format
        if args.bed_output:
            write_bed_format(results, args.blast_output, args.bed_output, args.evalue_threshold)
    else:
        results = process_blast_simple_format(args.blast_output, args.evalue_threshold)
        
        if args.bed_output:
            logger.warning("BED output not available for simple format (no qstart/qend coordinates)")
    
    # Write results
    write_results(results, args.output_file, format_type)
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total test sequences with e-value < {args.evalue_threshold}: {len(results)}")
    
    if results:
        if format_type == 'full':
            avg_coverage = sum(r['coverage_pct'] for r in results.values()) / len(results)
            avg_regions = sum(r['num_merged_regions'] for r in results.values()) / len(results)
            logger.info(f"Average total coverage: {avg_coverage:.2f}%")
            logger.info(f"Average number of merged regions per sequence: {avg_regions:.2f}")
        else:
            avg_coverage = sum(r['estimated_coverage_pct'] for r in results.values()) / len(results)
            logger.info(f"Average estimated coverage: {avg_coverage:.2f}% (may overestimate due to overlaps)")
    
    logger.info("")
    logger.info("COMPLETE")
    logger.info("")


if __name__ == '__main__':
    main()


