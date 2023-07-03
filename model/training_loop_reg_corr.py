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



class TrainerConfig:
    # optimization parameters
    epochs = 1000
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.999) #default (0.9, 0.999)
    grad_norm_clip = 0.2 #1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs/'
    organism = 'human'
    pretrain_tag='None'
    loss_type='MSE'
    max_train_examples = 0
    validate = True
    unfreeze_pretrained_layers=0
    freeze_pretrained_layers=False
    model_architecture='bert'

    model_name = 'trained_model/test_model_1000line.model'

#For DATALOADER
    batch_size = 16
    num_workers = 3 # for DataLoader
    lr_decay = False
    warmup_tokens = 375e6 # these two numbers come from the GPT-3 paper, but may not be good defaults elsewhere
    final_tokens = 260e9 # (at what point we reach 10% of original LR)
    to_train = True
    weight_decay = 0.02


    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k,v)


class Trainer:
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
        if torch.cuda.is_available():
            
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            
            self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#

            print("in training loop self.device", self.device)
            if not (self.pretrain_tag=="6000" or self.pretrain_tag=="7000" or self.pretrain_tag=="3500"):
                self.model = torch.nn.DataParallel(self.model)#.to(self.device)
            self.model.to(self.device)
        
        for k,v in kwargs.items():
            setattr(self, k ,v)
            


    def train(self):
        
        tf.config.set_visible_devices([], 'GPU')
        gc.collect()
        model, config = self.model, self.config

        total_params = cparam(model)
        print("Total_Params:", total_params)
        print("")
        print("weight decay ", config.weight_decay)
        if self.config.optim_type == 'adamw':
            print("aaaadam")
            optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas, weight_decay=config.weight_decay)
        elif self.config.optim_type == 'adafactor':
            print("aaaadafactor")
            optimizer = adafactor.Adafactor(model.parameters(), lr=config.learning_rate)
        elif self.config.optim_type == 'adamw_norm':
            print("aaaadamw_norm")
            optimizer = adamw_norm.AdamW_bias(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, use_norm_scaling=True)



        if config.loss_type == 'MSE':
            loss_function = torch.nn.MSELoss()
            

        elif config.loss_type == 'manual_poisson': 
            def log(t, eps = 1e-20):
                return torch.log(t.clamp(min = eps))
            def poisson_loss(pred, target):
                
                return (pred - target * log(pred)).mean()


            loss_function = poisson_loss
            

        elif config.loss_type == 'torch_poisson': 
            loss_function=torch.nn.PoissonNLLLoss()

        elif config.loss_type == 'cross_entropy' :
            loss_function = torch.nn.CrossEntropyLoss()


        writer = SummaryWriter(config.logdir)
        wandb.init()
        
        def run_epoch(it_total=0, ex_total=0, max_examples=0):
            
            ##########################################################################
            ex_initial = ex_total
            model.train
            data = self.train_dataset
            print("num_workers", config.num_workers)
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            if not self.mouse_train_dataset==None:
                mouse_data = self.mouse_train_dataset
                mouse_loader = DataLoader(mouse_data, batch_size=config.batch_size, num_workers=config.num_workers)
                mouse_iter = iter(mouse_loader)

            #Assuming progress bar is always TRUE
            print("len(loader)", len(loader))
            if max_examples > 0:
                
                length = min(len(loader), max_examples//config.batch_size)
                
            else:
                length = len(loader)
            
            #hard code lol
            length=max_examples
            
            pbar = tqdm(enumerate(loader), total=length)
            running_loss = 0.0
            last_time = time.monotonic()

            printed = False
            train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})


            def log_metrics(metrics, prefix=''):
                if len(prefix) > 0 and prefix[-1] != '/':
                    prefix = prefix + '/'

                for metric in metrics:
                    for k, v in metric.result().items():
                        # print(k,v)
                        result = v.numpy().mean()
                        wandb.log({
                            prefix + k: result,
                            },
                            step = it_total)
                        writer.add_scalar(k, result, it_total)

            def convert45(sequence):
                """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
                sequence[sequence == 5] = 4
                return sequence
                    


            ##########################################################################
            #
            # Validation code starts
            #
            ##########################################################################

            
            validation_data = self.validation_dataset

            validation_loader = DataLoader(validation_data, batch_size=config.batch_size, num_workers=config.num_workers)

                #Assuming progress bar is always TRUE
            validation_pbar = tqdm(enumerate(validation_loader), total=len(validation_loader))
            validation_running_loss = 0.0
            last_time = time.monotonic()


            def validate():

                validation_metric_1 = eval_enformer.MetricDict({'validation_PearsonR_1': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                validation_metric_2 = eval_enformer.MetricDict({'validation_PearsonR_2': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})



                validation_loss_sum_1=0
                validation_loss_sum_2=0
                validation_it_total=0
                for it , one_seq in validation_pbar:

                    
                    x = one_seq[0]
                    x = convert45(x).long().clone().detach()
                    x = x.to(self.device)

                    targets = one_seq[1].clone().detach()
                    if config.only_rhesus or config.only_mouse_new or config.only_mouse_12 or config.only_cattle or config.only_dog or config.only_pig or config.only_chicken or config.only_mole_rat or config.only_chicken or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3: 
                        targets = utils.extract_center(targets, 896)
                    
                    
                    if not config.track_distribution==0:
                        targets = targets[:, :, config.track_distribution-1]
                    
                    
                    
                    
                    targets = targets.to(self.device)

                    if config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3 or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3:
                        b,m = targets.size()
                        targets = targets.view(b,m,1)
                        b, m, n = targets.size()
                    else:
                        
                        _,b,m = targets.size()
                        

                    logits_1=0
                    logits_2=0
                    targets_1=0
                    targets_2=0
                    # forward the model
                    with torch.set_grad_enabled(False):


                        if config.model_architecture=='enformer_pytorch' or config.model_architecture=='enformer_pytorch_adjust' or config.model_architecture=='pretrained_enformer':
                            logits = model(x)[self.organism]
                            if not config.track_distribution==0:
                                logits = logits[:, :, config.track_distribution-1]
                    
                        else:
                            logits = model(x,'human')
                            if not config.track_distribution==0:
                                logits = logits[:, :, config.track_distribution-1]
                    
                        
                        if config.only_mouse_12: 
                            
                            if config.corr_tissue=="adipose":
                                
                                logits_1 = logits[:, :, 0]
                                logits_2 = logits[:, :, 1]
                                targets_1 = targets[:, :, 1]
                                targets_2 = targets[:, :, 0]
                                
                            elif config.corr_tissue=="lung":
                                logits_1 = logits[:, :, 2]
                                logits_2 = logits[:, :, 8]
                                targets_1 = targets[:, :, 2]
                                targets_2 = targets[:, :, 8]
                            
                            elif config.corr_tissue=="skeletal":
                                logits_1 = logits[:, :, 3]
                                logits_2 = logits[:, :, 9]
                                targets_1 = targets[:, :, 3]
                                targets_2 = targets[:, :, 9]
                                
                            elif config.corr_tissue=="spleen":
                                logits_1 = logits[:, :, 4]
                                logits_2 = logits[:, :, 10]
                                targets_1 = targets[:, :, 4]
                                targets_2 = targets[:, :, 10]
                            
                            elif config.corr_tissue=="liver":
                                logits_1 = logits[:, :, 6]
                                logits_2 = logits[:, :, 7]
                                targets_1 = targets[:, :, 6]
                                targets_2 = targets[:, :, 7]
                        
                        elif config.only_pig:
                            if config.corr_tissue=="adipose":
                                logits_1 = logits[:, :, 0]
                                logits_2 = logits[:, :, 1]
                                targets_1 = targets[:, :, 0]
                                targets_2 = targets[:, :, 1]  
                                
                            elif config.corr_tissue=="spleen":
                                logits_1 = logits[:, :, 11]
                                logits_2 = logits[:, :, 12]
                                targets_1 = targets[:, :, 11]
                                targets_2 = targets[:, :, 12]
                                
                            elif config.corr_tissue=="liver":
                                logits_1 = logits[:, :, 5]
                                logits_2 = logits[:, :, 6]
                                targets_1 = targets[:, :, 5]
                                targets_2 = targets[:, :, 6]
                                
                            elif config.corr_tissue=="lung":
                                logits_1 = logits[:, :, 7]
                                logits_2 = logits[:, :, 8]
                                targets_1 = targets[:, :, 7]
                                targets_2 = targets[:, :, 8]
                            
                            elif config.corr_tissue=="skeletal":
                                logits_1 = logits[:, :, 9]
                                logits_2 = logits[:, :, 10]
                                targets_1 = targets[:, :, 9]
                                targets_2 = targets[:, :, 10]
                                
                            elif config.corr_tissue=="hypothalamus":
                                logits_1 = logits[:, :, 3]
                                logits_2 = logits[:, :, 4]
                                targets_1 = targets[:, :, 3]
                                targets_2 = targets[:, :, 4]
                        elif config.only_cattle:
                            if config.corr_tissue=="adipose":
                                logits_1 = logits[:, :, 0]
                                logits_2 = logits[:, :, 1]
                                targets_1 = targets[:, :, 0]
                                targets_2 = targets[:, :, 1]  
                                
                            elif config.corr_tissue=="spleen":
                                logits_1 = logits[:, :, 11]
                                logits_2 = logits[:, :, 12]
                                targets_1 = targets[:, :, 11]
                                targets_2 = targets[:, :, 12]
                                
                            elif config.corr_tissue=="liver":
                                logits_1 = logits[:, :, 5]
                                logits_2 = logits[:, :, 6]
                                targets_1 = targets[:, :, 5]
                                targets_2 = targets[:, :, 6]
                                
                            elif config.corr_tissue=="lung":
                                logits_1 = logits[:, :, 7]
                                logits_2 = logits[:, :, 8]
                                targets_1 = targets[:, :, 7]
                                targets_2 = targets[:, :, 8]
                            
                            elif config.corr_tissue=="skeletal":
                                logits_1 = logits[:, :, 9]
                                logits_2 = logits[:, :, 10]
                                targets_1 = targets[:, :, 9]
                                targets_2 = targets[:, :, 10]
                                
                            elif config.corr_tissue=="hypothalamus":
                                logits_1 = logits[:, :, 3]
                                logits_2 = logits[:, :, 4]
                                targets_1 = targets[:, :, 3]
                                targets_2 = targets[:, :, 4]       
                                
                        validation_loss_sum_1 += loss_function(logits_1,targets_2)
                        validation_loss_sum_2 += loss_function(logits_2,targets_1)
                        validation_it_total = validation_it_total+1
                        
                        validation_metric_1.update_state(targets_1.cpu(), logits_2.cpu())
                        validation_metric_2.update_state(targets_2.cpu(), logits_1.cpu())
                        
                        
                validation_loss_1 = validation_loss_sum_1/validation_it_total
                validation_loss_2 = validation_loss_sum_2/validation_it_total
                writer.add_scalar('Validation_Loss', validation_loss_1, it_total)
                writer.add_scalar('Validation_Loss', validation_loss_2, it_total)
                wandb.log({
                    'validation/loss_1': validation_loss_1,
                    'validation/loss_2': validation_loss_2
                    },
                    step=it_total)

                # metric = eval_enformer.MetricDict({'PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                # metric.update_state(targets.cpu(), logits.cpu())

                validation_metrics = [
                        validation_metric_1,
                        validation_metric_2
                        
                        ]
                log_metrics(validation_metrics, prefix='validation')

                ##########################################################################
            if config.validate:
                validate()
            

            return it_total, ex_total

        it_total = 0
        ex_total = 0
        for epoch in range(1):
            # print("extotal in epoch loop ", ex_total)
            it_total, ex_total = run_epoch(it_total, ex_total, config.max_train_examples)


        # Eventually, final model
        torch.save(model, config.model_name)
