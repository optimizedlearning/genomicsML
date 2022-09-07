import random
from torch.utils.data import Dataset
import io
import pickle
import numpy as np
from typing import Any, Callable, Dict, Optional, Text, Union, Iterable
import torch 



import sonnet
import kipoiseq

def one_hot_encode(sequence: str,
                   alphabet: str = '0123',#'ACGT',
                   neutral_alphabet: str = '4',#'N',
                   neutral_value: Any = 0,
                   dtype=np.float32) -> np.ndarray:
        """One-hot encode sequence."""
        def to_uint8(string):
            #print("string", type(string))
            return np.frombuffer(string.encode('ascii'), dtype=np.uint8)
        hash_table = np.zeros((np.iinfo(np.uint8).max, len(alphabet)), dtype=dtype)
        hash_table[to_uint8(alphabet)] = np.eye(len(alphabet), dtype=dtype)
        hash_table[to_uint8(neutral_alphabet)] = neutral_value
        hash_table = hash_table.astype(dtype)
        #print("sequence", type(sequence))
        return hash_table[to_uint8(sequence)]



class SeqDataset(Dataset):

    def __init__(self, input_file_name,numlines,skip_numlines):
        self.numlines= numlines
        self.input_file_name = input_file_name
        self.pickle_file = open(input_file_name, "rb")
        self.skip_numlines = skip_numlines
        self.count=0
        
        self.restart()
        #SeqDataset.skip_line(self,skip_numlines=skip_numlines)

    def __len__(self):
        
        #self.numlines
        return self.numlines#1000

    def __getitem__(self,idx):
        
        try:
            one_seq = pickle.load(self.pickle_file)
            #print(one_seq)
            self.count+=1
            
        except EOFError:
            
            raise StopIteration
        #print("one_seq", one_seq)
        #expected_string =''.join(one_seq)
        #print("expected_string",expected_string)
        
        one_seq1= one_seq[1]
        one_seq0=one_seq[0].numpy()
        #print("one_seq0 length", len(one_seq0))
        # print("one_seq1 length", one_seq1.size())
        # print("one_seq1", one_seq1)
        
        one_seq0= ''.join(str(e) for e in one_seq0)
        #one_seq0=str(one_seq0)
        #one_seq0 = np.array_str(one_seq0)
        # print("one_seq0 length", len(one_seq0))
        
        # print("one_seq0", type(one_seq0))
        one_seq0= one_hot_encode(sequence=one_seq0)
        zeros = np.zeros((146608,4))
        one_seq0 = np.concatenate((zeros,one_seq0,zeros))
        # print("one_seq0 length", one_seq0)
        tuple = [one_seq0, one_seq1]
        return tuple
    def restart(self):
        self.count=0
        self.pickle_file = open(self.input_file_name, "rb")
        self.skip_line()
    
    def skip_line(self):
        
        for i in range(0, self.skip_numlines):
            pickle.load(self.pickle_file)
            # if i== (self.skip_numlines-1):
            #     print("i", i)
    
    
    # def one_hot_encode(sequence: str,
    #                alphabet: str = '0123',#'ACGT',
    #                neutral_alphabet: str = '4',#'N',
    #                neutral_value: Any = 0,
    #                dtype=np.float32) -> np.ndarray:
    #     """One-hot encode sequence."""
    #     def to_uint8(string):
    #         print("string", type(string))
    #         print("why")
    #         encode = string.encode('ascii')
    #         return np.frombuffer(encode, dtype=np.uint8)
    #     hash_table = np.zeros((np.iinfo(np.uint8).max, len(alphabet)), dtype=dtype)
    #     hash_table[to_uint8(alphabet)] = np.eye(len(alphabet), dtype=dtype)
    #     hash_table[to_uint8(neutral_alphabet)] = neutral_value
    #     hash_table = hash_table.astype(dtype)
    #     return hash_table[to_uint8(sequence)]

    

        

