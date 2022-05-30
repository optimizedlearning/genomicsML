import random
from torch.utils.data import Dataset
import io
import pickle


class SeqDataset(Dataset):

    def __init__(self, input_file_name,numlines,skip_numlines):
        self.numlines= numlines
        self.input_file_name = input_file_name
        self.pickle_file = open(input_file_name, "rb")
        
        SeqDataset.skip_line(self,skip_numlines=skip_numlines)

    def __len__(self):
        
        #self.numlines
        return self.numlines#1000

    def __getitem__(self,idx):
        
        try:
            one_seq = pickle.load(self.pickle_file)
            #print(one_seq)
            
        except EOFError:
            
            raise StopIteration
            
        return one_seq
    def restart(self):
        
        self.pickle_file = open(self.input_file_name, "rb")
    
    def skip_line(self, skip_numlines):
        
        for i in range(0, skip_numlines):
            pickle.load(self.pickle_file)
            if i== skip_numlines:
                print("i", i)
            
        

