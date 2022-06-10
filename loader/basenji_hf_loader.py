#loads basenji data using cached huggingface dataset

import datasets
import torch

def get_basenji(organism, split=None):
    # TODO: make it so this path thing is less hacky and hard-coded...

    # WARNING: this function takes a very long time to load (could be like 30 min even
    # on the fast q36 machine). I'm not totally sure why, I think there is some weird
    # indexing overhead going on with the Arrow module datasets uses internally.
    # Since we're just going to iterate through the dataset this seems unnecessarily long
    # startup time, but we get fast loading afterwards.
    ds = datasets.load_dataset('loader/basenji_tfrecord_loader.py',
                               'basenji_'+organism,
                               split=split,
                               cache_dir='basenji/cached_dataset/',
                               ignore_verifications=True)
    return ds


def get_dataloader(ds, split, batch_size, num_workers=4, **data_loader_kwargs):
    # I messed up and forgot to store the shapes, so we hard-code for now
    # but allow for dynamic shape specification later.
    get_sequence_shape = lambda batch: (len(batch), -1, 4)
    get_target_shape = lambda batch: (len(batch), 896, -1)
    if 'sequence_shape' in ds[split].features:
        seq_shape = ds[split][0]['sequence_shape']
        get_sequence_shape = lambda batch: (len(batch), *seq_shape)
    if 'target_shape' in ds[split].features:
        tar_shape = ds[split][0]['target_shape']
        get_target_shape = lambda batch: (len(batch), *tar_shape)
    def collate_fn(batch):
        sequence_shape = get_sequence_shape(batch)
        target_shape = get_target_shape(batch)
        sequences = torch.tensor([example['sequence'] for example in batch]).reshape(sequence_shape)
        targets = torch.tensor([example['target'] for example in batch]).reshape(target_shape)
        return sequences, targets

    return torch.utils.data.DataLoader(ds[split], collate_fn=collate_fn, **data_loader_kwargs)

