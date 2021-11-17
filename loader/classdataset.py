import random
from torch.utils.data import Dataset


class encodedDataset(Dataset):

    def __init__(self, list):
        """Takes list of tuple (sequence, score) and shuffles it """
        self.original_list = list
        self.shuffled_list = random.sample(list, k=len(list))
    
    def __len__(self):
        """Compute length of suffled list"""
        return len(self.shuffled_list)

    def __getitem__(self, i):
        """Return the i'th element of shuffled list """
        return self.shuffled_list[i]
