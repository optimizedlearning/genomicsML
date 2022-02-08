import random
from torch.utils.data import Dataset
import io
import pickle


class SeqDataset(Dataset):

    def __init__(self, input_file_name):
        
        self.input_file_name = input_file_name
        
        self.pickle_file = open(input_file_name, "rb")

    def __len__(self):
        
        input_file = open(self.input_file_name, 'r')
        input_file.seek(0, io.SEEK_END)
        self.file_size = input_file.tell()
        input_file.close()
        return self.file_size

    def __getitem__(self,idx ):
        
        try:
            one_seq = pickle.load(self.pickle_file)
            print("in datasetfile, one_seq",one_seq)
            print("idx ",idx)
        except EOFError:
            raise StopIteration
            #print("end of file")
        return one_seq
