#!/bin/bash
# Quick progress checker for validation pipeline

OUTPUT_DIR="/projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/validation_blast_out_20260102_205608_scc-a05"

echo "=========================================="
echo "VALIDATION PIPELINE PROGRESS CHECK"
echo "=========================================="
echo ""

# Check job status
echo "Current Jobs:"
qstat -u fangruih | grep -E "valid|JOB" || echo "  No validation jobs running"
echo ""

# Check completed steps
echo "Completed Steps:"
[ -f "$OUTPUT_DIR/valid_vs_train.blast.tsv" ] && echo "  ✓ Step 1: BLAST (19GB)" || echo "  ✗ Step 1: BLAST"
[ -f "$OUTPUT_DIR/union_coverage.tsv" ] && echo "  ✓ Step 1c: Union coverage" || echo "  ✗ Step 1c: Union coverage"
[ -f "$OUTPUT_DIR/union_coverage_with_bins.tsv" ] && echo "  ✓ Step 2: Create bins" || echo "  ✗ Step 2: Create bins"
[ -d "$OUTPUT_DIR/stratified_pickles_20bins" ] && echo "  ✓ Step 3: Bin pickles" || echo "  ✗ Step 3: Bin pickles"
[ -f "$OUTPUT_DIR/results_20bins_bert_rewrite_tfmetric_validation.json" ] && echo "  ✓ Step 4a: BERT_rewrite eval" || echo "  ✗ Step 4a: BERT_rewrite eval"
[ -f "$OUTPUT_DIR/results_20bins_enformer_pretrained_tfmetric_validation.json" ] && echo "  ✓ Step 4b: Enformer eval" || echo "  ✗ Step 4b: Enformer eval"
echo ""

# Check for errors
echo "Recent Errors:"
tail -50 /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation/logs/valid_continue_2567667.log 2>/dev/null | grep -i "error\|fail\|exception" | tail -3 || echo "  No errors found"
echo ""

# Check log tail
echo "Latest Log Activity:"
tail -3 /projectnb2/aclab/fangruih/genomicsML_v2/genomicsML/homology_stratified_evaluation/scripts/validation/logs/valid_continue_2567667.log 2>/dev/null || echo "  Log not found"
echo "=========================================="
