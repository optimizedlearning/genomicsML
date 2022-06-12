#!/bin/bash


job_script=$1

# copy job script to a new location with a unique name
# this allows us to modify the job script and resubmit
# before the first submission has actually launched while
# making it easy to identify which running job corresponds to
# which script.
submit_dir="submitted_jobs"
mkdir -p ${submit_dir}

timestamp=$(date +%s)
submitted_job_script=${submit_dir}/${job_script}.${timestamp}
cp $job_script $submitted_job_script

# submit the job, passing on other arguments.
submit_command="qsub $submitted_job_script ${@:2}"

echo "copied job script ${job_script} to ${submitted_job_script}$."
echo "submitting with command: ${submit_command}"

$submit_command


