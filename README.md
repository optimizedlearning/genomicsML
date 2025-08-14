# GenomicsML


Commands to get started:
```
module load python3
module load pytorch
module load tensorflow
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate
pip install -r requirements.txt
```

to use scc interactive sessions:
```
qrsh -P aclab -l gpus=1 -l gpu_c=3.5 -pe omp 1
```

## job submission
You can submit bash files on the scc using `generic_submit.sh` with the following syntax: `bash genetic_submit.sh job_script.sh arg1 arg2 arg3`. This is roughly equivalent to `qsub job_script.sh arg1 arg2 arg3`, but will first copy `job_script` into the `submitted_jobs` directory with a unique name `job_script.sh.TIMESTAMP` and then submit that script instead. This means you can repeatedly modify and resubmit `job_script` even while jobs are queued without having to worry that you will not know which job id corresponds to which submission.


todo document: [https://docs.google.com/document/d/13_bqoY-QVdy0iWQ_1Lw2UZjNDIb-9Z1oajCBCx8evQ8/edit](https://docs.google.com/document/d/13_bqoY-QVdy0iWQ_1Lw2UZjNDIb-9Z1oajCBCx8evQ8/edit)

Google drive: https://drive.google.com/drive/folders/10kwWuQHEYhnYeMMBia5B8IEM5EkgIWqm?ths=true

## WandB setup
[https://docs.wandb.ai/](WandB) is essentially a extra-fancy version of tensorboard. It stores the data online so it's easy to access from anywhere, and provides lots of nice ways to slice the runs up by their parameters so that we don't need to resort to annoyingly complicated directory structures.

You need to make an account on their website, and then ask to be added to the optimizedlearning team.

Next, make sure it is installed: `pip install wandb` (or just `pip install -r requirements.txt` to get everything).

Then, while sitting in the directory you want to run experiments from, run `wandb init` from the command line, and choose the optimized learning team. This will also prompt you for an API key, follow the instructions to retrieve your key. It will save the key locally so you should hopefully not have to run this command again.
You should then run `wandb login` (maybe, not completely sure if this is necessary...)
One of these commands will make you choose a project name (although we can and probably should set this programatically with a `wandb.init` call). This default project can be reset with another `wandb init` call.

That's it! now in the code we will replace `writer.add_scalar` calls with `wandb.log` calls.
WandB will provide some default name for each run that is some nonsense combination of words like `graceful-mango-3` or whatever. You can change these programmatically, or in the web ui if you want. However, this  may not be necessary, because in the start of the code we can provide all the hyperparameters to wandb with `wandb.config`, and then sort and group runs by hyperparameter values when plotting so that the name is just a convenience to make sure runs have different names.


## Basenji_combined.sh usage

The parameter "model_architecture" will switch the model file it uses. There are 2 main options: "enformer_pytorch", and "enformer_rewrite". "enformer_pytorch" is pure enformer and its related parameters start with "efa" prefix. "enformer_rewrite" is the one that I am constantly using and I am trying to merge every options into it. This option will use the model file "enformer_rewrite.py". The parameters related to this starts with "ro_" prefix. The parameters start with "ro_enformer_" are only for the enformer blocks in the enformer_rewrite.py. The parameters start with "ro_performer_" are only for the performer block in the enformer_rewrite.py. The parameters that start with only "ro_" are either for plain bert or custom model class.

The main options I editing are type of attention layer with the parameter "ro_attention_type"line90, type of conv layer with the parameter "ro_conv_type" line91. I put the options for each in comment in the same line. Each of those options correspond to one layer class in the enformer_rewrite.py. 

## Files orgainization 

There are 5 groups of file that are used in each training jobs. 1. model files(e.g. `model/model_basenji_rewrite.py`) 2. training loop file.(e.g. `model/training_loop_reg.py`) 3. dataset loop file.(`loader/expanded_basenji.py`) 4. a python file that combines all factors together(`submit_basenji_combined.py`) 5. bash command file that runs the python combine file.(`basenji_combined.sh`) 

## To train a model what you need to do
1. to train a model in the interactive session
The command `bash basenji_combined.sh` can help you launch a training job after you enter the parameters you want inside `basenji_combined.sh`. When you do `bash basenji_combined.sh`what will happen is that it will collect the parameters you enter and then run the `submit_basenji_combined.py` with the parameter you give e.g. learning_rate=1e-4.  
When the file `submit_basenji_combined.py` is runnning, it will first create according to the parameters a dataset for training(e.g. `train_dataset = BasenjiDataset('human', 'train')`), a model(e.g. `mconf = our_model_rewrite.BERTConfig(task_type=args.task_type,...); model = our_model_rewrite.BERT_rewrite(mconf)`), and a trainer which is a python file that manage how model weights are updated every iteration(e.g. `Trainer = trainer_regression.Trainer; TrainerConfig = trainer_regression.TrainerConfig`). Then it will use the dataset, model, and training to train with the code at the very end `trainer.train()`. 

2. to submit a job to the SCC gpu queue
Method1: You can use `qsub basenji_combined.sh`. This will send this job to the SCC job queue. 
Method2: You can also use `bash genetic_submit.sh basenji_combined.sh`which is the same as the previous one but the only difference is that it can create a copy of the `basenji_combined.sh` that you send so that you can keep it for future reference. 

## Running experiments with different numbers of tracks

To train or fine-tune a model using a specific number of tracks, you can edit a few parameters inside the `basenji_combined.sh` script.


Set the `num_tracks` value to control how many tracks are used in the experiment (e.g., 1, 50, 75, etc.).

### Training vs. Fine-Tuning

- **Training from scratch**
  - Use a learning rate of `3e-5` by setting `lr=3e-5`.
  - Leave `ro_pretrained_path` empty.
  - Set `ro_pretrained_pretraining` to `False`.

- **Fine-tuning**
  - Use a smaller learning rate of `3e-7` by setting `lr=3e-7`.
  - Set `ro_pretrained_path` to the path of the pretrained checkpoint.
  - Set `ro_pretrained_pretraining` to `True`.

## Playbook

(example, to be deleted probably)
# Figure 1:
to generate data a species/track pair, edit the variable $species nd $track `launch.sh` to be e.g. mouse/adipose_1 and then run:
```
qsub launch.sh
```
Do this for all pairs to make all the data.
Make sure to check  wandb configs to identify which plot is for which data. The relevant config keys are  "speciesv3" and "tackv434".



## data Generation 


Run this file as an example for generating the dataset. 
(`/genomicsML/genomics_debug/script/debug_again_cattle.sh`)

The variables to be changed to suit new datasets are:
- OUTPUT_BASE
- ORGANISM_ORIGINAL=cattle_nooverlap
- ORGANISM=${ORGANISM_ORIGINAL}_reassigned
- GAP_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.gap.bed
- FASTA_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.fa
- TXT_FILE=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/data/species_cattle_test_new/targets.txt
- CHROM_SIZES=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9.chrom.sizes
- ALIGNMENT=/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/genome_fasta_cattle/bosTau9ToHg38.over.chain

## To submit a training job 

To test a training, use the `bash basenji_combined.sh`. This bash file takes some argument to pass it to `submit_basenji_combined.py`. 


## To add a new species 
There are 3 steps:
1. Adjust the bash script`bash basenji_combined.sh`: Add a new variable in the 'SPECIE TYPE' section. The current ones has some species including species like "ro_only_mouse_12"(line 126). When `ro_only_mouse_12=True` this means using mouse_12 dataset. 
If we want a a new species `cat`, we can add `ro_only_cat=True` in the same section. And also add `--ro_only_cat $ro_only_cat`(around line 372)

2. Adjust the training script: Add in the `submit_basenji_combined.py` the file location of the new dataset. For example for the mouse_12 it is indicated in (line 359)`train_dataset = BasenjiDataset('mouse_12_nooverlap_reassigned', 'train', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")` and `validation_dataset = BasenjiDataset('mouse_12_nooverlap_reassigned', 'valid', data_dir="/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/genomics_debug/data/")`. 

There are some trivial steps like line 72, 230, 526. 

I think it would be good to search all places where `mouse_12` appears in the file and do the same for cat. (for line 526 probably not the same cuz the new species might have a different number of output features)



