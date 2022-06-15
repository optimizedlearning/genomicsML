#!/bin/bash -l

# Set SCC project
#$ -P aclab

# Request 4 CPUs
#$ -pe omp 8


## Ask for aclab GPU
## (don't forget the $!) -q aclabgroup

##$ -l h_rt=720:00:00

#$ -j y



module load python3
module load gcc
module load pytorch
module load tensorflow


source env/bin/activate

python loader/expanded_basenji.py --organism 'human' --split 'test'
python loader/expanded_basenji.py --organism 'human' --split 'valid'
python loader/expanded_basenji.py --organism 'human' --split 'train'


python loader/expanded_basenji.py --organism 'mouse' --split 'test'
python loader/expanded_basenji.py --organism 'mouse' --split 'valid'
python loader/expanded_basenji.py --organism 'mouse' --split 'train'

