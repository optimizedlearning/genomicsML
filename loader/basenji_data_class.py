
from torch.utils.data import Dataset

import torch

import numpy as np
import pandas as pd
import time
import os

import tensorflow as tf

import json
import functools



class SeqDataset(Dataset):

    def __init__(self, type,numlines):
        self.numlines= numlines
        #print("1", torch.cuda.current_device())
        if type =='human':
            self.dataset = SeqDataset.get_dataset('human', 'train').batch(1).repeat()
        else:
            self.dataset = SeqDataset.get_dataset('mouse', 'train').batch(1).repeat()
        #print("2", torch.cuda.current_device())
        self.it = iter(self.dataset)
        self.seq_len = 131072


    def __len__(self):

        return self.numlines

    def __getitem__(self,idx):
        #print("3", torch.cuda.current_device())
        example = next(self.it)
        #print("4", torch.cuda.current_device())
        return SeqDataset.encode_seq_add_target(example)


########################################################

    def get_targets(organism):
        targets_txt = f'https://raw.githubusercontent.com/calico/basenji/master/manuscripts/cross2020/targets_{organism}.txt'
        return pd.read_csv(targets_txt, sep='\t')

    def organism_path(organism):
        #return os.path.join('gs://basenji_barnyard/data', organism)
        return os.path.join('./basenji/data', organism)




    def get_dataset(organism, subset, num_threads=8):
        #print("in get dataset 1: ", torch.cuda.current_device())
        metadata = SeqDataset.get_metadata(organism)
        #print("in get dataset 2: ", torch.cuda.current_device())
        dataset = tf.data.TFRecordDataset(SeqDataset.tfrecord_files(organism, subset),
                                        compression_type='ZLIB',num_parallel_reads=1)
                                        #num_parallel_reads=num_threads)

        print("HERE!!!!!!!!!! The current_device changed from 0 to 1.")                    
        #print("in get dataset 3: ", torch.cuda.current_device())
        dataset = dataset.map(functools.partial(SeqDataset.deserialize, metadata=metadata),num_parallel_calls=1)
                            #num_parallel_calls=num_threads)
        #print("in get dataset 4: ", torch.cuda.current_device())
        return dataset


    def get_metadata(organism):
        # Keys:
        # num_targets, train_seqs, valid_seqs, test_seqs, seq_length,
        # pool_width, crop_bp, target_length
        path = os.path.join(SeqDataset.organism_path(organism), 'statistics.json')
        with tf.io.gfile.GFile(path, 'r') as f:
            return json.load(f)


    def tfrecord_files(organism, subset):
        # Sort the values by int(*).
        #print("in get dataset 2.1: ", torch.cuda.current_device())

        k = sorted(tf.io.gfile.glob(os.path.join(
        SeqDataset.organism_path(organism), 'tfrecords', f'{subset}-*.tfr'
        )), key=lambda x: int(x.split('-')[-1].split('.')[0]))
        #print("in get dataset 2.2: ", torch.cuda.current_device())
        return k
        # return sorted(tf.io.gfile.glob(os.path.join(
        # SeqDataset.organism_path(organism), 'tfrecords', f'{subset}-*.tfr'
        # )), key=lambda x: int(x.split('-')[-1].split('.')[0]))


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
########################################################


    def encode_seq_add_target(example):
        #seq_len = self.seq_len
        sequence = example['sequence'][0]#.numpy()
        target = example['target'].numpy()
        #print(sequence)
        sequence  = np.argmax(sequence, axis=1)

        sequence = sequence [15536:115536]


        #print("x.size", sequence .size)
        #print("target.size", target.shape)
        return sequence , target