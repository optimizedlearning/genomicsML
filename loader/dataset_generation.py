import re
import math
import random
import io
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset
#import data.test_data_shortSeq.bed as test_data_shortSeq

class SeqDataset(IterableDataset):
    def __init__(self, input_file_name, numlines=100000, seq_size=100000, token_size=1, shift_size=1, prob_blank=0.02, prob_random=0.02, random_control=False):
        self.input_file_name = input_file_name
        self.numlines = numlines
        self.seq_size = seq_size
        self.token_size = token_size
        self.shift_size = shift_size
        self.prob_blank = prob_blank
        self.prob_random = prob_random
        self.random_control = random_control
        self.vocab_size = 4**token_size + 1
        # number of tokens per sequence
        self.block_size = math.ceil(0.0000001+float(self.seq_size - self.token_size) / float(self.shift_size))

        #get file length:
        input_file = open(input_file_name, 'r')
        input_file.seek(0, io.SEEK_END)
        self.file_size = input_file.tell()
        input_file.close()


    def __len__(self):
        return self.numlines

    def __iter__(self):
        input_file = open(self.input_file_name, 'r')
        input_file.seek(random.randint(0, self.file_size), 0)
        input_file.readline()
        print("enter iter\n")
        return SeqDatasetIterator(input_file, self.numlines, self.seq_size, self.token_size, self.shift_size, self.prob_blank, self.prob_random, self.random_control)

class SeqDatasetIterator:
    def __init__(self, input_file, numlines=100000, seq_size=100000, token_size=1, shift_size=1, prob_blank=0.02, prob_random=0.02, random_control=False):
        self.input_file = input_file#open(input_file,'r')
        self.curr_line = 0
        self.numlines = numlines
        self.seq_size = seq_size
        self.token_size = token_size
        self.shift_size = shift_size
        self.prob_blank = prob_blank
        self.prob_random = prob_random
        self.random_control = random_control
        # number of possible token_ids
        # -1: blank (that's why add +1)
        self.vocab_size = 4**token_size + 1
        # number of tokens per sequence
        self.block_size = math.ceil(0.0000001+float(self.seq_size - self.token_size) / float(self.shift_size))

    def convert_token_seq_to_token_id(self, seq):
        d = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        b4 = [d[x] for x in reversed(seq)]
        s = 0
        for i in range(0,len(b4)):
            s = s + b4[i]*4**i
        #print(s)
        return s

    def __len__(self):
        return self.numlines

    def __next__(self):
        print("enter next\n")
        if self.curr_line >= self.numlines:
            raise StopIteration

        
        self.curr_line += 1

        if self.curr_line > self.numlines:
            raise Exception("already accessed max number of sequences")

        # don't use lines that have "N" as base
        # capitalize all bases (lowercase bases are soft-masked repeat sequences)
        got_seq = 0
        while got_seq == 0:
            line = self.input_file.readline()
            if line == '':
                self.input_file.seek(0, 0)
                line = self.input_file.readline()
            try:
                seq = line.strip().split("\t")[6][0:self.seq_size].upper()
            except IndexError:
                print("index error on line {} with value {} looking for ".format(self.curr_line, line))
                raise IndexError
            if re.search("N",seq) == None:
                got_seq = 1

        # convert seq into token_ids with some blank or random
        target_ids = []
        test_ids = []
        bases = ["A","C","G","T"]
        mod_seq = np.array(list(seq))
        for i in range(0, self.seq_size - self.token_size + 1, self.shift_size):
            token_seq = seq[i:i+self.token_size]
            token_id = self.convert_token_seq_to_token_id(token_seq)
            assert token_id<self.vocab_size-1, "token id too big!"
            target_ids.append(token_id)
            if random.random() < self.prob_random:
                mod_seq[i:i+self.token_size] = [bases[random.randint(0,3)] for k in range(0,self.token_size)]
                test_ids.append(1)
            elif random.random() < self.prob_blank:
                mod_seq[i:i+self.token_size] = ["N" for k in range(0,self.token_size)]
                test_ids.append(2)
            else:
                test_ids.append(0)
                # want to ignore unselected targets. pytorch's crossentropy loss will ignore
                # targets with value -100 by default.
                target_ids[-1] = -100

        input_ids = []
        for i in range(0, self.seq_size - self.token_size + 1, self.shift_size):
            token_seq = mod_seq[i:i + self.token_size]
            if "N" not in token_seq:
                token_id = self.convert_token_seq_to_token_id(token_seq)
                
                if self.random_control:
                    input_ids.append(self.vocab_size - 1)
                else:
                    input_ids.append(token_id)
            else:
                input_ids.append(self.vocab_size-1)

        #for i in range(0,len(input_ids)):
        #    if target_ids[i] != input_ids[i]:
        #        print target_ids[i], input_ids[i], test_ids[i]
        #return input_ids, target_ids, test_ids

        x = torch.tensor(input_ids, dtype=torch.long)
        y = torch.tensor(target_ids, dtype=torch.long)
        t = torch.tensor(test_ids, dtype=torch.long)
        '''
        print("x", x,"\n")
        print("(y.size)",x.size())
        print("y", y,"/n")
        print("(y.size)",y.size())
        print("t", t,"/n")
        print("(t.size)",t.size())'''
        return x, y, t

