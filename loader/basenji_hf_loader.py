#loads basenji data using cached huggingface dataset
import datasets
import torch


def get_basenji(organism, expanded=True, split=None):
    # TODO: make it so this path thing is less hacky and hard-coded...

    # WARNING: this function takes a very long time to load (could be like 30 min even
    # on the fast q36 machine). It is for some reason iterating over the dataset as a
    # mmapped file to store it as a pyarrow table. This allows for fast random acess later, but
    # we never need random access so I wish we could skip this...
    # Since we're just going to iterate through the dataset this seems unnecessarily long
    # startup time, but we get fast loading afterwards.
    if expanded:
        name = 'basenji_expanded_' + organism
        load_script = 'loader/gen_expanded_basenji.py'
    else:
        name = 'basenji_' + organism
        load_script = 'loader/basenji_tfrecord_loader.py'
    ds = datasets.load_dataset(load_script,
                               name,
                               split=split,
                               cache_dir='basenji/cached_dataset/',
                               ignore_verifications=True)
    return ds


def get_dataloader(ds, split, batch_size, num_workers=4, **data_loader_kwargs):
    # I messed up and forgot to store the shapes in the first cache, so we hard-code for now
    # but allow for dynamic shape specification later.

    target_shape = lambda batch: (len(batch), 896, -1)
    if split in ds:
        ds = ds[split]
    ds.set_format(type='torch', columns=['sequence', 'target'])

    if 'target_shape' in ds[split].features:
        tar_shape = ds[split][0]['target_shape']
        get_target_shape = lambda batch: (len(batch), *tar_shape)
    def collate_fn(batch):
        target_shape = get_target_shape(batch)
        sequences = torch.tensor([example['sequence'] for example in batch])
        targets = torch.tensor([example['target'] for example in batch]).view(target_shape)
        return sequences, targets


    return torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            num_workers=num_workers,
            collate_fn=collate_fn,
            **data_loader_kwargs)

