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



