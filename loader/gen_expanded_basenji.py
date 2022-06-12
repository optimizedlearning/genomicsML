# generates basenji data with expanded sequence as a hugggingface dataset
# sequence expansion code based off https://github.com/lucidrains/enformer-tensorflow-sonnet-training-script/blob/main/sequence.py

import datasets
from pyfaidx import Fasta
import numpy as np
import pandas as pd
import tensorflow as tf


logger = datasets.logging.get_logger(__name__)


_VERSION = datasets.Version("0.0.1")
_DESCRIPTION = "basenji dataset"
_CITATION = "idk"
_HOMEPAGE = "gs://basenji_barnyard/data"
_LICENSE = "why is all this not optional seriously"


# ok now for an actually useful constant:
_DATA_DIRECTORY = "basenji/data"
_GENOME_DIRECTORY = "/projectnb2/aclab/genome_ref"

class BasenjiConfig(datasets.BuilderConfig):
    """BuilderConfig for Basenji."""

    def __init__(self, organism, sequence_length, **kwargs):
        """BuilderConfig for Basenji.
        Args:
          organism: string, either 'human' or 'mouse'
          **kwargs: keyword arguments forwarded to super.
        """
        super().__init__(
            name='basenji_'+str(organism), description=f" Basenji dataset for {organism}.", **kwargs
        )
        self.organism = organism
        self.sequence_length = sequence_length

# vocab
embed = np.zeros(89)
embed[ord('A')] = 0
embed[ord('C')] = 1
embed[ord('G')] = 2
embed[ord('T')] = 3
embed[ord('a')] = 0
embed[ord('c')] = 1
embed[ord('g')] = 2
embed[ord('t')] = 3
embed[ord('N')] = 4
embed[ord('n')] = 4
embed[ord('.')] = 5



def encode_sequence_as_array(sequence):
    raw_string = np.array(bytearray(sequence), encoding='ascii') # converts string to array of bytes. raw_string[i]=ord(sequence[i])
    return embed[raw_string] # convert to numpy array using vocab indices.



def expand_sequence(bed_row, genome, expanded_length):
    '''
    args:
        bed_row: row of pandas dataframe corresponding to a row in the bed file
        genome: fasta file containing the genome (looks like a dict {chrom_name: sequence}
        expanded_length: how long the expanded sequence should be.

    returns:
        expanded_sequence: string containing expanded sequence
        offset: where the original bed row starts in the expanded sequence (used for error checking).
    '''
    chrname, start, end, split = bed_row

    chromosome = genome[chrname]
    chrom_length = len(chromosome)

    excess_length = expanded_length - (end - start)

    start_offset = excess_length // 2


    start = start + start_offset
    end = new_star + target_length

    restricted_start = max(start, 0)
    left_padding = restricted_start - start

    restricted_end = min(end, chrom_length)
    right_padding = end - restricted_end

    expanded_sequence = '.'*left_padding + chromosome[start:end] + '.'*right_padding

    assert len(expanded_sequence) == expanded_length, f"expanded sequence has length {len(expanded_sequence)} instead of desired {expanded_length}"

    return expanded_sequence, left_padding + start_offset



def verify_sequence(expanded_array, original_array, offset):
    original_len = len(original_array)
    # check first 100

    assert np.allclose(expanded_array[offset:offset+100], original_array[:100]), f"oh no we are out of order:\n{expanded_array[offset:offset+100]} vs\n{original_array[:100]}"


def get_genome(directory, organism):
    genome_dir = organism_path(directory, organism)
    if organism == 'human':
        genome_path = os.path.join(_GENOME_DIR, 'human', 'hg19.fa')
    elif organism == 'mouse':
        genome_path = os.path.join(_GENOME_DIR, 'mouse', 'mm10.fa')
    else:
        raise TypeError('unknown organism: f{organism}')

    genome = Fasta(genome_path)
    return genome


def get_bedfile(directory, organism, split):
    bed_dir = organism_path(directory, organism)
    bed_path = os.path.join(bed_dir, 'sequences.bed')

    df = pd.load_csv(bed_path, sep='\t', header=None)
    df = df[df[3] == split]
    return df

# much of the following copied from basenji_tfrecord_loader.py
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
    sequence = tf.cast(sequence, tf.float32).numpy()
    sequence = np.argmax(sequence, axis=1)

    target = tf.io.decode_raw(example['target'], tf.float16)
    target = tf.reshape(target,
                       (metadata['target_length'], metadata['num_targets']))
    target = tf.cast(target, tf.float32).numpy()

    return {'sequence': sequence.,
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
                    "split": "train",
                    "organism": organism,
                    },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.VALIDATION,
                gen_kwargs={
                    "directory": f"{_DATA_DIRECTORY}/",
                    "split": "valid",
                    "organism": organism,
                    },
            ),
            datasets.SplitGenerator(
                name=datasets.Split.TEST,
                gen_kwargs={
                    "directory": f"{_DATA_DIRECTORY}/",
                    "split": "test",
                    "organism": organism,
                    },
            ),
        ]

    def _generate_tables(self, directory, organism, split):
        """Yields examples."""
        tf_dataset = get_dataset(directory, organism, split)
        genome = get_genome(organism)
        bed_file = get_bedfile(directory, organism, split_name)
        for (id_, row), record in zip(bed_file.iterrows(), tf_dataset):
            original_sequence = record["sequence"]
            target = record["target"]
            sequence_length = self.config.sequence_length
            expanded_sequence, offset = expand_sequence(row, genome, sequence_length)
            expanded_sequence = encode_sequence_as_array(expanded_sequence)
            verify_sequence(expanded_sequence, original_sequence, offset)
            pa_table = pa.Table.from_pydict({
                "sequence": [expanded_sequence],
                "target": [target.ravel()],
                "target_shape": [target.shape]
                })
            yield id_, pa_table


