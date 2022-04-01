#!/bin/bash -l

# Request 4 CPUs
#$ -pe omp 1

# Request 4 GPU
#$ -l gpus=2

# Request at least capability 3.5/6.0/7.0
#$ -l gpu_c=3.5

#specify a project
#$ -P aclab

#merge the error and output
# -j y

#send email at the end
#$ -m e

# Set maximum time to 20 days
#$ -l h_rt=600:00:00


module load python3/3.7.9
module load tensorflow/2.3.1
module load pytorch/1.7.0

#FIX THIS
#timestamp=$(date +%m-%d-%Y_%H-%M-%S)
#logging_path_root=./runs/pretraining/
#logging_path="${logging_path_root}/run_$timestamp"
#mkdir -p $logging_path

#[ ! -d "env" ] && virtualenv --system-site-packages env
#source env/bin/activate
#pip install -r requirements.txt

#python submit_training.py


###################################################################################


genome_file=../human_pretraining/hg38.5kb.seq.bed
genome_file_name=$(echo $genome_file | rev | cut -f1 -d'/' | rev)
logging_path_root=./runs/pretraining/
checkpoint_interval=20000
lr=6e-4
batch_size=16
weight_decay=0.1
n_layer=8
n_head=8
n_embd=200

prob_blank=0.15
prob_random=0.0

warmup_tokens=40960000
final_tokens=-1

num_workers=1

numlines=1000

if [[ ${numlines} == "-1" ]];
then
    numlines=$(wc -l $genome_file | cut -f1 -d' ')
fi


seq_size=5000
shift_size=3
token_size=5

lr_decay=True
if [[ ${lr_decay} == "True" ]];
then
    lr_decay_argument=--lr_decay
else
    lr_decay_argument=--no-lr_decay
fi

use_z_residuals=False
if [[ ${use_z_residuals} == "True" ]];
then
    use_z_residuals_argument=--use_z_residuals
else
    use_z_residuals_argument=--no-use_z_residuals
fi

random_control=False
if [[ ${random_control} == "True" ]];
then
    random_control_argument=--random_control
else
    random_control_argument=--no-random_control
fi

#construct the checkpoint path
timestamp=$(date +%m-%d-%Y_%H-%M-%S)
logging_path="${logging_path_root}/$genome_file_name/blank_$prob_blank/random_$prob_random/seq_$seq_size/shift_$shift_size/token_$token_size/layer_$n_layer/head_$n_head/embd_$n_embd/lr_$lr/wd_$weight_decay/batchsize_$batch_size/z_resid_${use_z_residuals}/control_$random_control/run_$timestamp"

mkdir -p $logging_path/checkpoints


python submit_training.py \
--genome_file $genome_file \
--checkpoint_path $logging_path/checkpoints/ \
--checkpoint_interval $checkpoint_interval \
--logdir $logging_path \
--learning_rate $lr \
--batch_size $batch_size \
--warmup_tokens $warmup_tokens \
--final_tokens $final_tokens \
--weight_decay $weight_decay \
--num_workers $num_workers \
$lr_decay_argument \
--n_layer $n_layer \
--n_head $n_head \
--n_embd $n_embd \
$use_z_residuals_arguments \
--prob_blank $prob_blank \
--prob_random $prob_random \
--numlines $numlines \
--seq_size $seq_size \
--shift_size $shift_size \
--token_size $token_size \
$random_control_argument

