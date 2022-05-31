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


todo document: [https://docs.google.com/document/d/13_bqoY-QVdy0iWQ_1Lw2UZjNDIb-9Z1oajCBCx8evQ8/edit](https://docs.google.com/document/d/13_bqoY-QVdy0iWQ_1Lw2UZjNDIb-9Z1oajCBCx8evQ8/edit)

Google drive: https://drive.google.com/drive/folders/10kwWuQHEYhnYeMMBia5B8IEM5EkgIWqm?ths=true
