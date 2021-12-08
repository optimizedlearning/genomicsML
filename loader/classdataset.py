import random
from torch.utils.data import Dataset


class encodedDataset(Dataset):

    def __init__(self, _list):
        """Takes list of tuple (sequence, score) and shuffles it """
        self.original_list = _list
        self.shuffled_list = random.sample(_list, k=len(_list))

    def __len__(self):
        """Compute length of suffled list"""
        return len(self.shuffled_list)

    def __getitem__(self, i):
        """Return the i'th element of shuffled list """
        return self.shuffled_list[i]
