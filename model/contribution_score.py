from tracemalloc import start
import torch
import tensorflow as tf
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.nn import functional as F
import time #Speed
import math
from model.helpers import cparam
#from model.evaluate_enformer import evaluate_model
import model.evaluate_enformer as eval_enformer
import wandb
import math
import gc
import model.utils as utils
import model.adafactor as adafactor
import model.adamw_norm as adamw_norm
from enformer_pytorch.data import str_to_one_hot, seq_indices_to_one_hot
import kipoiseq
from kipoiseq import Interval



class ScoreConfig:
    # optimization parameters
    epochs = 1
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.999) #default (0.9, 0.999)
    grad_norm_clip = 0.2 #1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs/'
    organism = 'human'
    pretrain_tag='None'
    loss_type='MSE'
    max_train_examples = 1
    validate = True
    unfreeze_pretrained_layers=0
    freeze_pretrained_layers=False
    batch_size=1
    num_workers=1

    


    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k,v)


class InputGradient:
    def __init__(self, model, train_dataset,validation_dataset, config,**kwargs):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.mouse_train_dataset = None
        self.mouse_validation_dataset = None
        self.tokens = 0
        self.organism = config.organism
        self.pretrain_tag = config.pretrain_tag
        self.device = 'cpu'# if no GPU then it is cpu
        
        
        for k,v in kwargs.items():
            setattr(self, k ,v)
            


    def calculate_score(self,num_example=1):
        
        tf.config.set_visible_devices([], 'GPU')
        gc.collect()
        model, config = self.model, self.config
        self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#

        # prediction = model(input,'human')
        
        # prediction.backward()
        
        data = self.train_dataset
        loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)
        
        pbar = tqdm(enumerate(loader), total=num_example)
        
        # for it , one_seq in pbar:
        for it, one_seq in pbar:
            if it == 0:
                def convert45(sequence):
                    """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
                    sequence[sequence == 5] = 4
                    return sequence
                
                x = one_seq[0]
                x = convert45(x)#.long().clone().detach()
                # print("x",x)
                x= seq_indices_to_one_hot(x)

                x = x.to(self.device)
                model.to(self.device)
                x.requires_grad = True
                # targets = one_seq[1]#.clone().detach()
                # print(model)
                prediction = model(x,'human')
                # print("prediction",prediction)
                prediction= prediction[0]
                prediction[0][0].backward()
                # print("x.weight.grad",x.grad)
                # print("x.grad[0] ", x.grad[0].size())
                # print("x.grad[0]",x.grad[0])
                
                input_grad=torch.mul(x.grad[0], x[0])
                # print("input_grad",input_grad.size())
                input_grad=torch.sum(input_grad, 1)
                print("input_grad",input_grad.size())
                print(input_grad)
        
        
        
        
class AttentionAvg:
    def __init__(self, model, train_dataset,validation_dataset, config,**kwargs):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.mouse_train_dataset = None
        self.mouse_validation_dataset = None
        self.tokens = 0
        self.organism = config.organism
        self.pretrain_tag = config.pretrain_tag
        self.device = 'cpu'# if no GPU then it is cpu
        
        
        for k,v in kwargs.items():
            setattr(self, k ,v)
            


    def calculate_score(self,num_example=1):
        
        tf.config.set_visible_devices([], 'GPU')
        gc.collect()
        model, config = self.model, self.config
        self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#

        # prediction = model(input,'human')
        
        # prediction.backward()
        
        data = self.train_dataset
        loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)
        
        pbar = tqdm(enumerate(loader), total=num_example)
        
        target_interval = kipoiseq.Interval('chr12', 54_223_589, 54_338_277)  # @param
        # print("target_interval",x)
        fasta_file= '/projectnb/aclab/genome_ref/human/hg38.fa'
        fasta_extractor = kipoiseq.extractors.fasta.FastaStringExtractor(fasta_file)
        SEQUENCE_LENGTH=196608
        x = fasta_extractor.extract(target_interval.resize(SEQUENCE_LENGTH))
        
        x= str_to_one_hot(x)
        x = x[None, :]
        print("x",x.size())
        x = x.to(self.device)
        model.to(self.device)
        prediction = model(x,'human')
        
        # for it , one_seq in pbar:
        # for it, one_seq in pbar:
        #     if it == 0:
        #         def convert45(sequence):
        #             """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
        #             sequence[sequence == 5] = 4
        #             return sequence
                
        #         x = one_seq[0]
        #         x = convert45(x)#.long().clone().detach()
        #         # print("x",x)
        #         x= seq_indices_to_one_hot(x)

        #         x = x.to(self.device)
        #         model.to(self.device)
                
        #         # print(model)
        #         prediction = model(x,'human')
        #         # print("prediction",prediction)
        #         prediction= prediction[0]
        #         prediction[0][0].backward()
        #         # print("x.weight.grad",x.grad)
        #         # print("x.grad[0] ", x.grad[0].size())
        #         # print("x.grad[0]",x.grad[0])
                
        #         input_grad=torch.mul(x.grad[0], x[0])
        #         # print("input_grad",input_grad.size())
        #         input_grad=torch.sum(input_grad, 1)
        #         print("input_grad",input_grad.size())
        #         print(input_grad)
        
        
        
        
        