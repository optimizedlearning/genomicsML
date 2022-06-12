import random
from torch.utils.data import Dataset
import io
import pickle
import numpy as np
from typing import Any, Callable, Dict, Optional, Text, Union, Iterable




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
            
        return one_seq#self.one_hot_encode(''.join(one_seq))
    def restart(self):
        self.count=0
        self.pickle_file = open(self.input_file_name, "rb")
        self.skip_line()
    
    def skip_line(self):
        
        for i in range(0, self.skip_numlines):
            pickle.load(self.pickle_file)
            # if i== (self.skip_numlines-1):
            #     print("i", i)
    
    
    


        

