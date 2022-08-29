#!/bin/bash -l

#specify a project
#$ -P aclab

#merge the error and output
# -j y


# experiment_name_arg=$experiment_name
# part_arg=$part #but i don't know how to make it optional

# echo "$experiment_name "
# echo "$part"

module load python3

experiment_name_arg=$experiment_name
part_arg=$part 

echo "arg $experiment_name_arg "
echo "arg $part_arg"

python produce_targets_together.py --experiment_name $experiment_name_arg --part $part_arg 


