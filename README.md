# GenomicsML


Commands to get started:
```
module load python3
module load pytorch
[ ! -d "env" ] && virtualenv --system-site-packages env
source env/bin/activate
pip install -r requirements.txt
```

to use scc interactive sessions:
```
qrsh -P aclab -l gpus=1 -l gpu_c=7.0 -pe omp 4
```


