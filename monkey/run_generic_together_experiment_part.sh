#!/bin/bash -l

#specify a project
#$ -P aclab

#merge the error and output
# -j y


submitted_job_script="run_produce_targets_together.sh"


# experiment_name="GSM1660004"
# part="1_1"
#submit_command="qsub -F \"$experiment_name $part\" $submitted_job_script"
# qsub -v experiment_name="$experiment_name",part="$part" $submitted_job_script
# echo "qsub -v experiment_name=\"$experiment_name\",part=\"$part\" $submitted_job_script"
# echo "submitting with command: ${submit_command}"

# $submit_command 


for experiment_name in GSM1660004 GSM1660007 GSM1660010 GSM1660013 GSM1660016 GSM1660019 GSM1660022 GSM1660025 GSM1660052 GSM1660053 GSM1660054 GSM1660055
do
    for part in 1_1 1_2 1_3 2 3
    do
        qsub -v experiment_name="$experiment_name",part="$part" $submitted_job_script
        echo "qsub -v experiment_name=\"$experiment_name\",part=\"$part\" $submitted_job_script"
    done
done


