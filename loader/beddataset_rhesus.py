import random
from torch.utils.data import Dataset
import io
import pickle
import numpy as np
from typing import Any, Callable, Dict, Optional, Text, Union, Iterable
from enformer_pytorch.data import str_to_one_hot, seq_indices_to_one_hot




class SeqDataset(Dataset):

    def __init__(self, input_file_name,numlines):
        self.numlines= numlines
        self.input_file_name = input_file_name
        # self.pickle_file = open(input_file_name, "rb")
        self.bed_file  = open(input_file_name, "r")
        # self.skip_numlines = skip_numlines
        self.count=0
        
        self.restart()
        #SeqDataset.skip_line(self,skip_numlines=skip_numlines)

    def __len__(self):
        
        #self.numlines
        return self.numlines#1000

    def __getitem__(self,idx):
        
        
            # one_seq = pickle.load(self.pickle_file)
            # print(one_seq)
        current_line = self.bed_file.readline()
        objects=current_line.split()
        # print("current_line",objects)
        
        # print()

        if not (len(current_line)==0):
            
            self.count+=1
            targets = objects[5]
            targets = targets.split("#")
            targets = [[int(i)] for i in targets]

            sequence = objects[6]
            
            if isinstance(sequence, str):
                
                sequence = str_to_one_hot(sequence)
                # print("sequence",sequence)

            return [sequence,targets]
            
        else:
            print("out of data")
            return None 
            
         #self.one_hot_encode(''.join(one_seq))
    def restart(self):
        self.count=0
        self.bed_file  = open(self.input_file_name, "r")
        # self.skip_line()
    
    # def skip_line(self):
        
    #     for i in range(0, self.skip_numlines):
    #         pickle.load(self.pickle_file)
    #         # if i== (self.skip_numlines-1):
    #         #     print("i", i)
    
    
    


        

