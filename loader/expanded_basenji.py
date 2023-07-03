# generates basenji data with expanded sequence 
# sequence expansion code based off https://github.com/lucidrains/enformer-tensorflow-sonnet-training-script/blob/main/sequence.py

# run from command line to genrate dataset (see arguments at end of script).
# see run_encode_datasets.sh for a script that generates all the splits

# to use dataset, import in a script and use the dataset class BasenjiDataset:
# dataset = BasenjiDataset('human', 'test')  # -> returns a IterableDataset object
# loader = DataLoader(dataset, batch_size=2, num_workers=4)

from pyfaidx import Fasta
import numpy as np
import pandas as pd
import os
import json
import functools
import tensorflow as tf
from tqdm import tqdm
import pickle
from torch.utils.data import Dataset, IterableDataset
import torch
import glob
import math


_BASENJI_INPUT = "basenji/data"
# _BASNEJI_OUTPUT = "/projectnb/aclab/datasets/basenji/expanded"
_BASNEJI_OUTPUT = "/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji/"
_GENOME_DIRECTORY = "/projectnb2/aclab/genome_ref"
_DEFAULT_SEQ_LENGTH = 196_608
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
        # for offset in range(max(0, start - 2) - start, 3):
        for offset in range(max(0, start - 5) - start, 5):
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
    try:
        return ''.join(embed[sequence])
    except:
        print(sequence)
        raise IndexError


def lookup_array(index, sequence_array, **debug_kwargs):
    sequence_string = decode_sequence(sequence_array)
    shard_length = index['shard_length']
    genome = index['genome']
    
    shard = sequence_string[:shard_length]
    print("shard",shard)
    # print("index",index)
    # print()
    assert shard in index, f"couldn't find a entry for {sequence_string[0:1000]}!\ndebugging info: {debug_kwargs}"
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

    chromosome = genome[chrname]
    chrom_length = len(chromosome)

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

    return {
        'sequence': expanded_sequence,
        'start_offset': start_offset,
        'start': start,
        'end': end,
        'chr': chrname
    }



def verify_sequence(expanded_array, original_array, offset, **kwargs):
    original_len = len(original_array)
    # check first 100
    expanded_string = extract_shard(decode_sequence(expanded_array[offset:offset+original_len]), None)
    original_string = extract_shard(decode_sequence(original_array), None)
    assert expanded_string == original_string, f"expanded sequence does not contain original sequence in the center!\nexpanded: {decode_sequence(expanded_array[offset:offset+500])} vs\noriginal: {decode_sequence(original_array[:500])}\noffset: {offset}\nexpandedstart: {decode_sequence(expanded_array[:100])}\n extra info: {kwargs}"


def get_genome(organism):
    print("organism is ",organism)
    if organism == 'human':
        genome_path = os.path.join(_GENOME_DIRECTORY, 'human', 'hg38.fa')
    elif organism == 'mouse':
        genome_path = os.path.join(_GENOME_DIRECTORY, 'mouse', 'mm10.fa')
    elif organism == 'rhesus':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/data/rheMac3.fa'
    elif organism == 'rhesus_new':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/basenji_data_generation/basenji/tutorials/rhesus_genome_fasta_10/rheMac10.fa'
    elif organism == 'chicken' or organism == 'chicken_2'or organism == 'chicken_4'or organism == 'chicken_3'or organism == 'chicken_5_June8':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species/cattle_pig_chicken/chicken/genome_fasta/galGal6.fa'
    elif organism == 'cattle' or organism == 'cattle_new'or organism == 'cattle_nooverlap':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species/cattle_pig_chicken/cattle/genome_fasta/bosTau9.fa'
    elif organism == 'dog':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species/dog/genome_fasta/canFam3.fa'
    elif organism == 'pig' or organism == 'pig_new' or organism == 'pig_nooverlap':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species/cattle_pig_chicken/pig/genome_fasta/susScr11.fa'
    elif organism == 'mole_rat':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species/mole_rat/genome_fasta/hetGla2.fa'
    elif organism == 'mouse'  or organism =='mouse_12' or organism =='mouse_12_nooverlap':
        genome_path = '/projectnb/aclab/fangruih/genomicsML_v2/genomicsML/species_2/mouse/genome_fasta/mm39.fa'
    else:
        raise TypeError('unknown organism: f{organism}')

    genome = Fasta(genome_path, sequence_always_upper=True)

    return genome


def get_bedfile(directory, organism, split):
    bed_dir = organism_path(directory, organism)
    # if using the reassign ones change this file name setting to sequences_reassigned.bed
    bed_path = os.path.join(bed_dir, 'sequences.bed')
    # bed_path = os.path.join(bed_dir, 'sequences_reassigned.bed')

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


KB = 2**10
MB = 2**10 * KB
GB = 2**10 * MB


def get_shard_dir(output_dir, sequence_length, organism, split):
    # we don't need split, but maybe things will change later
    return os.path.join(output_dir, organism,  str(sequence_length))

def get_shard_filename_pattern(sequence_length, organism, split):
    # we only need split, but maybe things will change later
    return split+'-*.pickle'


def get_shard_path(output_dir, sequence_length, organism, split, shard_index, mkdir=False):
    shard_dir = get_shard_dir(output_dir, sequence_length, organism, split)
    if mkdir:
        os.makedirs(shard_dir, exist_ok=True)
    pattern = get_shard_filename_pattern(sequence_length, organism, split)

    # insert {split} in place of * in the filename pattern
    prefix, postfix = pattern.split('*')
    filename = prefix + str(shard_index) + postfix

    return os.path.join(shard_dir, filename)

def get_shard_fp(output_dir, sequence_length, organism, split, shard_index):
    path = get_shard_path(output_dir, sequence_length, organism, split, shard_index, mkdir=True)
    return open(path, 'wb'), path



def get_standardized_chr_name(chrname, maxlen=10):
    # we want all names to have the same length to make each entry the same size
    chrname = chrname[:maxlen]
    return chrname + '_'*(maxlen - len(chrname))


def generate_split(input_dir,
                   sequence_length,
                   organism,
                   split,
                   output_dir,
                   shard_size):
    """
    generates basenji dataset.
    will generate the dataset as a bunch of pickle files (called "shards") with filenames of the form
    path/organism/sequence_length/split-shardid.pickle
    where shardid is an integer counting up from 0.
    each such shard will be roughly shard_size in size (except possibly the last one)
    """
    tf_dataset = get_dataset(input_dir, organism, split)
    genome = get_genome(organism)
    bed_file = get_bedfile(input_dir, organism, split)
    print("building index...")
    print("bed_file",bed_file)
    index = build_index(bed_file, genome)
    print("done!")
    current_shard_index = 0

    current_fp, current_shard_path = get_shard_fp(output_dir, sequence_length, organism, split, current_shard_index)

    pbar = tqdm(enumerate(tf_dataset))
    
    for id_, record in pbar:
        original_sequence = record["sequence"].numpy()
        target = record["target"].numpy()
        bed_row = lookup_array(index, original_sequence, idx=id_)

        expand_info = expand_sequence(bed_row, genome, sequence_length)
        expand_info['target'] = target

        expanded_sequence = encode_sequence_as_array(expand_info['sequence'])
        expand_info['sequence'] = expanded_sequence

        expand_info['chr'] = get_standardized_chr_name(expand_info['chr'])


        verify_sequence(expand_info['sequence'], original_sequence, expand_info['start_offset'], bed_row=bed_row, idx=id_)

        pickle.dump(expand_info, current_fp)

        file_size = current_fp.tell()

        if file_size > shard_size:
            current_fp.close()
            current_shard_index += 1
            current_fp, current_shard_path = get_shard_fp(output_dir, sequence_length, organism, split, current_shard_index)

        file_size_KB = file_size // KB
        file_size_MB = file_size_KB // 2**10
        file_size_KB = file_size_KB - 2**10 * file_size_MB

        file_size_GB = file_size_MB // 2**10
        file_size_MB = file_size_MB - 2**10 * file_size_GB

        pbar.set_description(f"current path: {current_shard_path}, file size: {file_size} ({file_size_GB} GB, {file_size_MB} MB)")
    current_fp.close()



def examples_in_shards(shards):
    #ok this maye be only an estimate...

    if len(shards) == 0:
        return 0 # this really shouldn't happen

    def get_num_entries(path):
        fp = open(path, 'rb')
        _ = pickle.load(fp)
        entry_size = fp.tell()
        fp.seek(0, 2)
        file_size = fp.tell()
        fp.close()
        # print("file_size", file_size)
        # print("entry_size", entry_size)
        # print("int(math.ceil(file_size / (1+entry_size)))", int(math.ceil(file_size / (1+entry_size))))

        return int(math.ceil(file_size / (1+entry_size)))

    length = get_num_entries(shards[0])
    
    # print("len(shards)", len(shards))
    # print("length",length)
    # print("shards",shards)
    length=0
    for shard in shards:
        length = length+get_num_entries(shard)
    
    # print("length", length)
    return length
    if len(shards) == 1:
        return length
    else:
        # deal with possibly smaller final file:
        length = length * (len(shards)-1)
        length = length + get_num_entries(shards[-1])
        print("shard not 1 length",length)
        return length


class BasenjiDataset(IterableDataset):
    def __init__(self, organism, split, sequence_length=_DEFAULT_SEQ_LENGTH ,data_dir=_BASNEJI_OUTPUT):
        super().__init__()

        self.current_shard = None
        self.data_dir = data_dir
        self.organism = organism
        self.sequence_length = sequence_length
        self.split = split

        self.shard_dir = get_shard_dir(data_dir, sequence_length, organism, split)
        self.shard_filename_pattern = get_shard_filename_pattern(sequence_length, organism, split)
        self.shard_pattern = os.path.join(self.shard_dir, self.shard_filename_pattern)
        # I doubt we'll ever have so many shards that this list takes up a lot of memory.
        self.shard_names = glob.glob(self.shard_pattern)

        self.full_shard_paths = [os.path.join(self.shard_dir, filename) for filename in self.shard_names]
        self.size=10
        # if organism=='mouse' or organism=='human':
        print("change data dir", self.data_dir)
        #     self.data_dir= "/projectnb/aclab/datasets/basenji/expanded"

    def __len__(self):
        return examples_in_shards(self.full_shard_paths)
    def __iter__(self):

        # deal with potential num_workers
        worker_info = torch.utils.data.get_worker_info()
        print("worker_info", worker_info)
        if worker_info is None:
            # there is no multiprocessing
            useable_shards = self.full_shard_paths
        else:
            # we assign roughly 1/num_workers shards to each worker.
            shards_per_worker = int(math.ceil(len(self.full_shard_paths) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = worker_id * shards_per_worker
            end = min(start + shards_per_worker, len(self.full_shard_paths))

            useable_shards = self.full_shard_paths[start:end]

        self.useable_shards = useable_shards

        return BasenjiIterator(self.useable_shards)

class BasenjiIterator:
    def __init__(self, shards):
        self.shards = shards
        if len(shards) == 0:
            return

        self.current_shard_id = 0
        self.shard_fp = open(self.shards[self.current_shard_id], 'rb')

    def __len__(self):
        #ok this maye be only an estimate...

        if len(self.shards) == 0:
            return 0 # this really shouldn't happen

        def get_num_entries(path):
            fp = open(path, 'rb')
            entry = pickle.load(fp)
            entry_size = len(pickle.dumps(entry))
            fp.seek(0, 2)
            file_size = fp.tell()

            return int(math.ceil(file_size / entry_size))

        length = get_num_entries(self.shards[0])
        if len(self.shards) == 1:
            return length
        else:
            # deal with possibly smaller final file:
            length = length * (len(self.shards)-1)
            length = length + get_num_entries(self.shards[-1])
            return length

        raise NotImplementedError("we should never reach this point...")

    def __next__(self):
        if len(self.shards) == 0:
            raise StopIteration
        try:
            next_item = pickle.load(self.shard_fp)
        except EOFError:
            self.current_shard_id += 1
            if self.current_shard_id >= len(self.shards):
                raise StopIteration
            self.shard_fp = open(self.shards[self.current_shard_id], 'rb')
            next_item = pickle.load(self.shard_fp)
        
        sequence = next_item['sequence']
        target = next_item['target']

        return sequence, target





if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='expand the basenji dataset')

    parser.add_argument('--input_dir', type=str, default= _BASENJI_INPUT)
    parser.add_argument('--organism', type=str, default='human')
    parser.add_argument('--sequence_length', type=int, default=_DEFAULT_SEQ_LENGTH)
    parser.add_argument('--shard_size', type=int, default=8, help='shard size in GB')
    parser.add_argument('--output_dir', type=str, default=_BASNEJI_OUTPUT, help='where to store the output')
    parser.add_argument('--split', type=str, default='test')
    args = parser.parse_args()

    print(f"about to generate split with args:")
    for arg in vars(args):
        print(arg, getattr(args, arg))

    generate_split(args.input_dir,
                   args.sequence_length,
                   args.organism,
                   args.split,
                   args.output_dir,
                   args.shard_size * GB)


    






        


