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
#$ -m e

# Set maximum time to 20 days 
##$ (currently off to allow faster scheduling!!)  -l h_rt=600:00:00


module load python3
module load pytorch
module load tensorflow

source env/bin/activate

# now that there is no more need for tensorboard, we don't need to carefully
# create a logging directory.
# this means we can just pass on the arguments easy-peasy.

python submit_basenji_combined.py ${@:1}


