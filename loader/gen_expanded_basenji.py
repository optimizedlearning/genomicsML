# generates basenji data with expanded sequence as a hugggingface dataset
# sequence expansion code based off https://github.com/lucidrains/enformer-tensorflow-sonnet-training-script/blob/main/sequence.py

import datasets
from pyfaidx import Fasta
import numpy as np
import pandas as pd
import os
import json
import functools
import tensorflow as tf
import pyarrow as pa

import pysam

logger = datasets.logging.get_logger(__name__)


_VERSION = datasets.Version("0.0.1")
_DESCRIPTION = "basenji dataset"
_CITATION = "idk"
_HOMEPAGE = "gs://basenji_barnyard/data"
_LICENSE = "why is all this not optional seriously"


# ok now for an actually useful constant:
_DATA_DIRECTORY = "basenji/data"
_GENOME_DIRECTORY = "/projectnb2/aclab/genome_ref"

class BasenjiExpandedConfig(datasets.BuilderConfig):
    """BuilderConfig for Basenji."""

    def __init__(self, organism, sequence_length, **kwargs):
        """BuilderConfig for Basenji.
        Args:
          organism: string, either 'human' or 'mouse'
          **kwargs: keyword arguments forwarded to super.
        """
        super().__init__(
            name='basenji_expanded_'+str(organism), description=f" Basenji dataset for {organism}.", **kwargs
        )
        self.organism = organism
        self.sequence_length = sequence_length

# vocab
embed = np.zeros(256,dtype=int)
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



def extract_sequence(chrname, start, end, genome):

    chromosome = genome[chrname]
    return str(chromosome[start:end])

def extract_shard(seq, shard_length):
    # we replace N with A since the N encoding of [0.25, 0.25, 0.25, 0.25] gets mapped to 0 by argmax, just like [1, 0, 0, 0]
    # this is very unlikely to make a duplicate.
    if shard_length is None:
        return seq.replace('N', 'A')
    return seq[:shard_length].replace('N', 'A')


def build_index(df, genome, shard_length=20):
    index = {}

    # is the 'pythonic' way? Idk and idc.
    index['shard_length'] = shard_length
    index['genome'] = genome
    index['df'] = df

    for idx, row in df.iterrows():
        chrname, start, end, split = row
        #  for some ungodly reason sometimes the sequence is a little bit off....
        for offset in range(max(0, start - 2) - start, 3):
            sequence = extract_sequence(chrname, start+offset, end+offset, genome)
            shard = extract_shard(sequence, shard_length)
            # we include these in the value at this key for debugging purposes, not really needed
            head_seq = sequence[:shard_length]
            tail_seq = sequence[-shard_length:]
            if shard not in index:
                index[shard] = []
            index[shard].append((chrname, start+offset, end+offset, split, head_seq, tail_seq))


    return index

def decode_sequence(sequence):
    embed = np.array(['A', 'C', 'G', 'T', 'N', '.'])
    return ''.join(embed[sequence])


def lookup_array(index, sequence_array, **debug_kwargs):
    sequence_string = decode_sequence(sequence_array)
    shard_length = index['shard_length']
    genome = index['genome']
    shard = sequence_string[:shard_length]
    assert shard in index, f"couldn't find a entry for {sequence_string[0:1000]}!\ndebugging infor: {debyg_kwargs}"
    candidates = index[shard]
    if len(candidates) == 1:
        return candidates[0]

    # unfortunately many bed lines matched this one... seems unlikely but I guess there could be some repetitive sequence.

    for candidate in candidates:
        # check the entire candidate sequence:
        chrname, start, end, *_ = candidate
        candidate_sequence = extract_sequence(chrname, start, end, genome)
        candidate_sequence_no_N = extract_shard(candidate_sequence, None)
        if candidate_sequence_no_N == sequence_string:
            return candidate

    raise ValueError(f"multiple candidates but none matched the target sequence!\nshard: {shard}\nCandidates:\n{candidates}\ntarget sequence: {sequence_string[:1000]}\ntarget tail:{sequence_string[-1000:]}\nlength: {len(sequence_string)}\ndebugging info: {debug_kwargs}")


def encode_sequence_as_array(sequence):
    raw_string = np.array(bytearray(sequence, encoding='ascii')) # converts string to array of bytes. raw_string[i]=ord(sequence[i])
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
    chrname, small_start, small_end, *_ = bed_row

    # the basenji bed files seem to be 1-based indexing rather than 0-based for some reason...
    #start += 1
    #end += 1

    chromosome = genome[chrname]
    chrom_length = len(chromosome)
    #chrom_length = genome.get_reference_length(chrname)

    #expanded_length = end-start

    excess_length = expanded_length - (small_end - small_start)

    start_offset = excess_length // 2


    start = small_start - start_offset
    end = start + expanded_length

    restricted_start = max(start, 0)
    left_padding = restricted_start - start

    restricted_end = min(end, chrom_length)
    right_padding = end - restricted_end

    ref_seq = chromosome[restricted_start:restricted_end]
    expanded_sequence = '.'*left_padding + str(ref_seq) + '.'*right_padding
    assert len(expanded_sequence) == expanded_length, f"expanded sequence has length {len(expanded_sequence)} instead of desired {expanded_length}.\nsmall start: {small_start}, small end: {small_end}\nrestricted_start: {restricted_start}, restricted end: {restricted_end}\nchromosome: {chrname}"

    return expanded_sequence, start_offset



def verify_sequence(expanded_array, original_array, offset, **kwargs):
    original_len = len(original_array)
    # check first 100
    expanded_string = extract_shard(decode_sequence(expanded_array[offset:offset+original_len]), None)
    original_string = extract_shard(decode_sequence(original_array), None)
    assert expanded_string == original_string, f"expanded sequence does not contain original sequence in the center!\nexpanded: {decode_sequence(expanded_array[offset:offset+500])} vs\noriginal: {decode_sequence(original_array[:500])}\noffset: {offset}\nexpandedstart: {decode_sequence(expanded_array[:100])}\n extra info: {kwargs}"


def get_genome(organism):
    if organism == 'human':
        genome_path = os.path.join(_GENOME_DIRECTORY, 'human', 'hg38.fa')
    elif organism == 'mouse':
        genome_path = os.path.join(_GENOME_DIRECTORY, 'mouse', 'mm10.fa')
    else:
        raise TypeError('unknown organism: f{organism}')

    genome = Fasta(genome_path, sequence_always_upper=True)

    #genome = pysam.Fastafile(genome_path)#Fasta(genome_path)
    return genome


def get_bedfile(directory, organism, split):
    bed_dir = organism_path(directory, organism)
    bed_path = os.path.join(bed_dir, 'sequences.bed')

    df = pd.read_csv(bed_path, sep='\t', header=None)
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
    sequence = tf.cast(sequence, tf.float32)
    sequence = tf.argmax(sequence, axis=1)

    target = tf.io.decode_raw(example['target'], tf.float16)
    target = tf.reshape(target,
                       (metadata['target_length'], metadata['num_targets']))
    target = tf.cast(target, tf.float32)

    return {'sequence': sequence,
            'target': target}


class BasenjiExpanded(datasets.ArrowBasedBuilder):
    """Basenji dataset."""

    BUILDER_CONFIGS = [
        BasenjiExpandedConfig(
            version=_VERSION,
            organism=org,
            sequence_length=196_608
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
        print("split: ",split)
        tf_dataset = get_dataset(directory, organism, split)
        genome = get_genome(organism)
        bed_file = get_bedfile(directory, organism, split)
        print("building index...")
        index = build_index(bed_file, genome)
        print("done!")
        for id_, record in enumerate(tf_dataset):
            original_sequence = record["sequence"].numpy()
            target = record["target"].numpy()
            bed_row = lookup_array(index, original_sequence, idx=id_)

            sequence_length = self.config.sequence_length
            expanded_sequence, offset = expand_sequence(bed_row, genome, sequence_length)
            expanded_sequence = encode_sequence_as_array(expanded_sequence)
            verify_sequence(expanded_sequence, original_sequence, offset, bed_row=bed_row, idx=id_)
            pa_table = pa.Table.from_pydict({
                "sequence": [expanded_sequence],
                "target": [target.ravel()],
                "target_shape": [target.shape]
                })
            yield id_, pa_table


