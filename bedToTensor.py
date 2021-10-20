import numpy as np
import os
import pathlib
import tensorflow as tf 
from Bio import SeqIO

#Index position for the sequence 
index = 6
# Helper Function  get hotcoded sequence
def get_hot_coded_seq(sequence):
        """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
        # initialise empty
        hotsequence = np.zeros((len(sequence),4))
        # set hot code 1 according to gathered sequence
        for i in range(len(sequence)):
            if sequence[i] == 'A':
                hotsequence[i,0] = 1
            elif sequence[i] == 'C':
                hotsequence[i,1] = 1
            elif sequence[i] == 'G':
                hotsequence[i,2] = 1
            elif sequence[i] == 'T':
                hotsequence[i,3] = 1
            # return the numpy array
        return hotsequence

#Request the sequence and converts it into a one_hot_encode Matrix
def read_bed_coords(bed_file):
    seqs_coords = []
    for line in open(bed_file):
        a = line.split()
        chrm = get_hot_coded_seq(a[index]) #index argument 
        seqs_coords.append(chrm)
    return seqs_coords 

#Location of the file we want to read 
data_dir = '/Users/michellezyman/Desktop/task1/20_lines.bed'
#Name of the file 
filename = "20_lines.bed"

def bed_to_tensor(filename): 
    sequence = read_bed_coords(filename)
    tensor = tf.shape(sequence)
    return tensor 

def read_fasta_coords(fasta_file):
    seqs_coords = SeqIO.read("ls_orchid.fasta","fasta")
    sequence = seq_object.seq
    chrm = get_hot_coded_seq(sequence)
    tensor = tf.shape(tensor)
    return tensor


