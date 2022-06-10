# this filw mostly copied from https://github.com/huggingface/datasets/blob/master/datasets/wiki40b/wiki40b.py

import tensorflow as tf
import datasets
import os
import json
import functools
import pyarrow as pa
import numpy as np

logger = datasets.logging.get_logger(__name__)

_VERSION = datasets.Version("0.0.1")
_DESCRIPTION = "basenji dataset"
_CITATION = "idk"
_HOMEPAGE = "gs://basenji_barnyard/data"
_LICENSE = "why is all this not optional seriously"


# ok now for an actually useful constant:
_DATA_DIRECTORY = "basenji/data"

class BasenjiConfig(datasets.BuilderConfig):
    """BuilderConfig for Basenji."""

    def __init__(self, organism, **kwargs):
        """BuilderConfig for Basenji.
        Args:
          organism: string, either 'human' or 'mouse'
          **kwargs: keyword arguments forwarded to super.
        """
        super().__init__(
            name='basenji_'+str(organism), description=f" Basenji dataset for {organism}.", **kwargs
        )
        self.organism = organism


def get_dataset(directory, organism, subset, num_threads=8):
    metadata = get_metadata(directory, organism)
    dataset = tf.data.TFRecordDataset(tfrecord_files(directory, organism, subset),
                                      compression_type='ZLIB',
                                      num_parallel_reads=num_threads)
    dataset = dataset.map(functools.partial(deserialize, metadata=metadata),
                          num_parallel_calls=num_threads)
    return dataset

def organism_path(directory, organism):
    return os.path.join(directory, organism)

def get_metadata(directory, organism):
    # Keys:
    # num_targets, train_seqs, valid_seqs, test_seqs, seq_length,
    # pool_width, crop_bp, target_length
    path = os.path.join(organism_path(directory, organism), 'statistics.json')
    with tf.io.gfile.GFile(path, 'r') as f:
        return json.load(f)

def tfrecord_files(directory, organism, subset):
    # Sort the values by int(*).
    return sorted(tf.io.gfile.glob(os.path.join(
          organism_path(directory, organism), 'tfrecords', f'{subset}-*.tfr'
    )), key=lambda x: int(x.split('-')[-1].split('.')[0]))

def deserialize(serialized_example, metadata):
    """Deserialize bytes stored in TFRecordFile."""
    feature_map = {
        'sequence': tf.io.FixedLenFeature([], tf.string),
        'target': tf.io.FixedLenFeature([], tf.string),
    }
    example = tf.io.parse_example(serialized_example, feature_map)
    sequence = tf.io.decode_raw(example['sequence'], tf.bool)
    sequence = tf.reshape(sequence, (metadata['seq_length'], 4))
    sequence = tf.cast(sequence, tf.float32)

    target = tf.io.decode_raw(example['target'], tf.float16)
    target = tf.reshape(target,
                       (metadata['target_length'], metadata['num_targets']))
    target = tf.cast(target, tf.float32)

    return {'sequence': sequence,
            'target': target}


class Basenji(datasets.ArrowBasedBuilder):
    """Basenji dataset."""

    BUILDER_CONFIGS = [
        BasenjiConfig(
            version=_VERSION,
            organism=org,
        )
        for org in ['mouse', 'human']
    ]

    def _info(self):
        return datasets.DatasetInfo(
            description= _DESCRIPTION,
            version = _VERSION,
            citation = _CITATION,
            license = _LICENSE,
            homepage = _HOMEPAGE,
            #features=datasets.Features(
            #    {
                    #"sequence": [[datasets.Value("float")]],
                    #"target": [[datasets.Value("float")]],
            #        "sequence": datasets.features.Sequence(datasets.features.Sequence(datasets.Value("float"))),#[[datasets.Value("float")]],
            #        "target": datasets.features.Sequence(datasets.features.Sequence(datasets.Value("float"))),
            #    }),
            supervised_keys=None,
        )

    def _split_generators(self, dl_manager):
        """Returns SplitGenerators."""

        organism = self.config.organism

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "directory": f"{_DATA_DIRECTORY}/",
                    "split_name": "train",
                    "organism": organism,
                    },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "directory": f"{_DATA_DIRECTORY}/",
                    "split_name": "valid",
                    "organism": organism,
                    },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "directory": f"{_DATA_DIRECTORY}/",
                    "split_name": "test",
                    "organism": organism,
                    },
            ),
        ]

    def _generate_tables(self, directory, organism, split_name):
        """Yields examples."""
        tf_dataset = get_dataset(directory, organism, split_name)
        for id_, record in enumerate(tf_dataset):
            sequence_numpy = record["sequence"].numpy()
            target_numpy = record["target"].numpy()
            pa_table = pa.Table.from_pydict({
                "sequence": [np.argmax(sequence_numpy, axis=1)],
                "target": [target_numpy.ravel()],
                "target_shape": [target_numpy.shape]
                })
            yield id_, pa_table


