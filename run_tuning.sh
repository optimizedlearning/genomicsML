#!/bin/bash -l

# throw error when expanding an undefined variable.
# apparently this breaks some bash idioms, but that is a price I'm willing to pay.
set -u

# usage: bash run_tuning.sh job_name

# this will iterate over a bunch of argument values for the training script
# In the arrays below, each possible combination of arguments will be tried.
# So, the total number of posibilities that will be tried is the product
# of the sizes of the arrays. Be careful - you can easily launch a combinatorial
# explosion of jobs this way!



# specify which architectures to tune
do_bert=true
do_statespace=false

# insert values below to do grid search
learning_rate=(1e-4 1e-3)
epochs=(10)
organism_tag=("human")
model_type_tag=("classic") # IDK what this does...
numlines=(100) # I think this is can be deprecated
validation_numlines=(100) # I this can also be deprecated
lr_decay=(1)
batch_size=(4)
notes=("full_tuning_script")
loss_type=('MSE' 'manual_poisson' 'torch_poisson')
wandb_project=("array_tuning")


# bert model config
br_pretrain_tag=("no_pretrain" "6000")
br_n_attention_layer=(1)
br_n_head=(20)
br_n_embd=(6000)
br_embd_pdrop=(0.0)
br_resid_pdrop=(0.0)
br_attn_pdrop=(0.0)
br_seq_len=(100000)

# statespace model config
ss_n_encode=(6)
ss_n_layer=(4 8)
ss_k_size=(5)
ss_stride=(3)
ss_n_embed=(1024 2048)
ss_n_state=(1)
ss_n_model=(256 512)
ss_pos_embed_length=(0)
ss_real_init=(0.001)
ss_activation=(gelu)
ss_n_conv=(2)
ss_head_init=(kaimeng)


# this script will launch an array job (see https://www.bu.edu/tech/support/research/system-usage/running-jobs/advanced-batch/#array)
# in order to tune model parameters.
# First, it generates a mapping of of task_id -> parameters and stores this
# mapping in files with names of the form job_name.job_id.task_id
# these files contain the command that the task with task_id should run.
# Then, it launches an array job with enough tasks to use the whole mapping.


# extract the first argument
JOBNAME=$1

# get and store the process id. This is NOT the same as the
# job id that will eventually be assigned when we run qsub, but
# it is a unique identifier, which is the important thing.
PID=$$

TUNING_MAP_DIR="tuning_maps"

mkdir -p ${TUNING_MAP_DIR}


NAMEPREFIX="${TUNING_MAP_DIR}/${JOBNAME}.${PID}"




## write out the script we will use for the job:
SCRIPTNAME="${JOBNAME}.${PID}.sh"
echo "writing launch script to ${SCRIPTNAME}"
echo "\
#!/bin/bash -l

# Request CPU count
#$ -pe omp 4

# Request GPU count
#$ -l gpus=2

# Request at least capability 3.5/6.0/7.0
#$ -l gpu_c=7.0

#specify a project
#$ -P aclab

#merge the error and output
# -j y

#send email at the end
##$ -m e

# Set maximum time to 20 days 
##$ (currently off to allow faster scheduling!!)  -l h_rt=600:00:00


module load python3
module load pytorch
module load tensorflow

source env/bin/activate

# now that there is no more need for tensorboard, we don't need to carefully
# create a logging directory.
# this means we can just pass on the arguments easy-peasy.

# extract command for this task:
command=\`cat ${NAMEPREFIX}.\${SGE_TASK_ID}\`

\$command --sge_stderr \${SGE_STDERR_PATH} --sge_stdout \${SGE_STDOUT_PATH} --sge_task_id \${SGE_TASK_ID} --sge_job_id \${JOB_ID}

" > $SCRIPTNAME



PYTHON_SCRIPT="python submit_basenji_combined.py"

task_count=0

echo "launching jobs..."
for learning_rate_trial in ${learning_rate[@]}; do
for epochs_trial in ${epochs[@]}; do
for organism_tag_trial in ${organism_tag[@]}; do
for notes_trial in ${notes[@]}; do
for loss_type_trial in ${loss_type[@]}; do
for numlines_trial in ${numlines}; do
for validation_numlines_trial in ${validation_numlines[@]}; do
for lr_decay_trial in ${lr_decay[@]}; do
for batch_size_trial in ${batch_size[@]}; do
for wandb_project_trial in ${wandb_project[@]}; do

common_args=" \
--learning_rate ${learning_rate_trial} \
--epochs ${epochs_trial} \
--organism_tag ${organism_tag_trial} \
--notes ${notes_trial} \
--loss_type ${loss_type_trial} \
--numlines ${numlines_trial} \
--validation_numlines ${validation_numlines_trial} \
--lr_decay ${lr_decay_trial} \
--batch_size ${batch_size_trial} \
--wandb_project ${wandb_project_trial} \
"

## bert loop
if [ "${do_bert}" = true ]; then
for br_n_attention_layer_trial in ${br_n_attention_layer[@]}; do
for br_n_head_trial in ${br_n_head[@]}; do
for br_n_embd_trial in ${br_n_embd[@]}; do
for br_embd_pdrop_trial in ${br_embd_pdrop[@]}; do
for br_resid_pdrop_trial in ${br_resid_pdrop[@]}; do
for br_attn_pdrop_trial in ${br_attn_pdrop[@]}; do
for br_seq_len_trial in ${br_seq_len[@]}; do
for br_pretrain_tag_trial in ${br_pretrain_tag[@]}; do

bert_args=" \
--model_architecture bert \
--br_n_attention_layer ${br_n_attention_layer_trial} \
--br_n_head ${br_n_head_trial} \
--br_n_embd ${br_n_embd_trial} \
--br_embd_pdrop ${br_embd_pdrop_trial} \
--br_resid_pdrop ${br_resid_pdrop_trial} \
--br_attn_pdrop ${br_attn_pdrop_trial} \
--br_seq_len ${br_seq_len_trial} \
--br_pretrain_tag ${br_pretrain_tag_trial} 
"



command="${PYTHON_SCRIPT} ${common_args} ${bert_args}"
echo "printing command to ${NAMEPREFIX}.${task_count}:
${command}"

task_count=$(($task_count + 1))

echo "${command}" > ${NAMEPREFIX}.${task_count}



# done for bert
done
done
done
done
done
done
done
done
fi

## statespace loop
if [ "${do_statespace}" = true ]; then
for ss_n_encode_trial in ${ss_n_encode[@]}; do
for ss_n_layer_trial in ${ss_n_layer[@]}; do
for ss_k_size_trial in ${ss_k_size[@]}; do
for ss_stride_trial in ${ss_stride[@]}; do
for ss_n_embed_trial in ${ss_n_embed[@]}; do
for ss_n_state_trial in ${ss_n_state[@]}; do
for ss_n_model_trial in ${ss_n_model[@]}; do
for ss_pos_embed_length_trial in ${ss_pos_embed_length[@]}; do
for ss_real_init_trial in ${ss_real_init[@]}; do
for ss_activation_trial in ${ss_activation[@]}; do
for ss_n_conv_trial in ${ss_n_conv[@]}; do
for ss_head_init_trial in ${ss_head_init[@]}; do


statespace_args=" \
--model_architecture statespace \
--ss_n_encode ${ss_n_encode_trial} \
--ss_n_layer ${ss_n_layer_trial} \
--ss_k_size ${ss_k_size_trial} \
--ss_stride ${ss_stride_trial} \
--ss_n_embed ${ss_n_embed_trial} \
--ss_n_state ${ss_n_state_trial} \
--ss_n_model ${ss_n_model_trial} \
--ss_pos_embed_length ${ss_pos_embed_length_trial} \
--ss_real_init ${ss_real_init_trial} \
--ss_activation ${ss_activation_trial} \
--ss_n_conv ${ss_n_conv_trial} \
--ss_head_init ${ss_head_init_trial}
"


command="${PYTHON_SCRIPT} ${common_args} ${statespace_args}"
echo "printing command to ${NAMEPREFIX}.${task_count}:
${command}"

task_count=$(($task_count + 1))

echo "${command}" > ${NAMEPREFIX}.${task_count}

# done for state space
done
done
done
done
done
done
done
done
done
done
done
done


fi


# done for architecture agnostic options
done
done
done
done
done
done
done
done
done
done








qsubcommand="qsub -t 1-${task_count} -N ${JOBNAME} ${SCRIPTNAME}"
echo "launching array job with command:
${qsubcommand}
"
${qsubcommand}





