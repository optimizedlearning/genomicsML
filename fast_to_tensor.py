from Bio import SeqIO

for seq_record in SeqIO.parse("ls_orchid.fasta", "fasta"):
    print(repr(seq_record.seq))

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

def read_fasta_coords(fasta_file):
    seqs_coords = SeqIO.read("ls_orchid.fasta","fasta")
    sequence = seq_object.seq
    chrm = get_hot_coded_seq(sequence)
    tensor = tf.shape(tensor)
    return tensor

