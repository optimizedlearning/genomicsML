from tracemalloc import start
import torch
import tensorflow as tf
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
# from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from torch.nn import functional as F
import time #Speed
import math
from model.helpers import cparam
# from model.evaluate_enformer import evaluate_model
import model.evaluate_enformer as eval_enformer
import wandb
import math
import gc
import model.utils as utils
import model.adafactor as adafactor
import model.adamw_norm as adamw_norm
import os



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
    num_workers = 1 # for DataLoader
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
            
            # print("Let's use", torch.cuda.device_count(), "GPUs!")
            
            self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#

            # print("in training loop self.device", self.device)
            if not (self.pretrain_tag=="6000" or self.pretrain_tag=="7000" or self.pretrain_tag=="3500"):
                self.model = torch.nn.DataParallel(self.model)#.to(self.device)
            print(" self.device", self.device)
            self.model.to(self.device)
            
            torch.compile(self.model)
            
            
            self.scaler = GradScaler()
            self.forward_context = autocast
        
            
            # Make tensorflow use no gpu 
            tf.config.set_visible_devices([], 'GPU')
            
        
        for k,v in kwargs.items():
            setattr(self, k ,v)
            

    
    def train(self):
        
        tf.config.set_visible_devices([], 'GPU')
        gc.collect()
        model, config = self.model, self.config

        total_params = cparam(model)
        print("Total_Params:", total_params)
        print("")
        # print("weight decay ", config.weight_decay)
        optimizer= config.optimizer
        
        # if self.config.optim_type == 'adamw':
        #     optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas, weight_decay=config.weight_decay)
        # elif self.config.optim_type == 'adafactor':
        #     optimizer = adafactor.Adafactor(model.parameters(), lr=config.learning_rate)
        # elif self.config.optim_type == 'adamw_norm':
        #     optimizer = adamw_norm.AdamW_bias(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay, use_norm_scaling=True)



        if config.loss_type == 'MSE':
            loss_function = torch.nn.MSELoss()
            

        elif config.loss_type == 'manual_poisson': 
            def log(t, eps = 1e-20):
                return torch.log(t.clamp(min = eps))
            def poisson_loss(pred, target):
                # print("pred.size()",pred.size())
                # print("target.size()",target.size())
                return (pred - target * log(pred)).mean()
            loss_function = poisson_loss
            

        elif config.loss_type == 'torch_poisson': 
            loss_function=torch.nn.PoissonNLLLoss()

        elif config.loss_type == 'cross_entropy' :
            loss_function = torch.nn.CrossEntropyLoss()
        

        # writer = SummaryWriter(config.logdir)
        wandb.init()
        
        
        def run_epoch(it_total=0, ex_total=0, max_examples=0):
            
            ##########################################################################
            ex_initial = ex_total
            model.train
            data = self.train_dataset
            # loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)
            loader = DataLoader(data, batch_size=config.batch_size)

            if not self.mouse_train_dataset==None:
                mouse_data = self.mouse_train_dataset
                mouse_loader = DataLoader(mouse_data, batch_size=config.batch_size, num_workers=config.num_workers)
                mouse_iter = iter(mouse_loader)

            #Assuming progress bar is always TRUE
            if max_examples > 0:
                
                length = min(len(loader), max_examples//config.batch_size)
                
            else:
                length = len(loader)
            
            # here i change the lenght to
            # length=max_examples
            pbar = tqdm(enumerate(loader), total=length)
            running_loss = 0.0
            last_time = time.monotonic()

            
            
            if self.organism =='human':
                self.train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                DNASE_index_1 = 0
                DNASE_index_2 = 674
                ATAC_index_1 = 674
                ATAC_index_2 = 684
                CHIP_index_1 = 684
                CHIP_index_2 = 4675
                CAGE_index_1 = 4675
                CAGE_index_2 = 5313

            elif self.organism == 'mouse':
                self.train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

                self.train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                self.train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                DNASE_index_1 = 0
                DNASE_index_2 = 101
                ATAC_index_1 = 101
                ATAC_index_2 = 228
                CHIP_index_1 = 228
                CHIP_index_2 = 1286
                CAGE_index_1 = 1286
                CAGE_index_2 = 1643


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
                        # writer.add_scalar(k, result, it_total)

            def convert45(sequence):
                """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
                sequence[sequence == 5] = 4
                return sequence
            
            def log_tf_metrics(targets, logits,train_or_valid="train"):
                
                if train_or_valid=="train":
                    self.train_metric.update_state(targets, logits)
                    # self.train_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2], logits[:,:,DNASE_index_1:DNASE_index_2])
                    # self.train_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2], logits[:,:,ATAC_index_1:ATAC_index_2])
                    # self.train_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2], logits[:,:,CHIP_index_1:CHIP_index_2])
                    # self.train_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2], logits[:,:,CAGE_index_1:CAGE_index_2])

                    train_metrics = [
                            self.train_metric,
                            # self.train_metric_CAGE,
                            # self.train_metric_DNASE,
                            # self.train_metric_ATAC,
                            # self.train_metric_CHIP
                            ]
                    
                    log_metrics(train_metrics, prefix='train')
                    
                elif train_or_valid=="validation":
                    
                    self.validation_metric.update_state(targets.cpu(), logits.cpu())
                    # self.validation_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].cpu())
                    # self.validation_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].cpu())
                    # self.validation_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].cpu())
                    # self.validation_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].cpu())

                    validation_metrics = [
                            self.validation_metric,
                            # self.validation_metric_CAGE,
                            # self.validation_metric_DNASE,
                            # self.validation_metric_ATAC,
                            # self.validation_metric_CHIP,
                            ]
                    log_metrics(validation_metrics, prefix='validation')
                    
                gc.collect()
                torch.cuda.empty_cache()


            for it , one_seq in pbar:
                memory_allocated=0
                
                
                x = one_seq[0]
                # x= one_seq['features']
                
            
                
                x = convert45(x)#.long().clone().detach()
                x = x.to(self.device)
                # print(" x = x.to(self.device)",self.device)
               
                
                
                # targets = one_seq['targets']
                targets = one_seq[1]
                # print("targets.size()",targets.size())
              
                if config.only_rhesus or config.only_mouse_new or config.only_mouse_12 or config.only_cattle or config.only_dog or config.only_pig or config.only_chicken or config.only_mole_rat or config.only_chicken or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3: 
                    targets = utils.extract_center(targets, 896)
                    
                
                if config.only_rhesus_h3k27ac:
                    targets = targets[:, :, 6]
                
                
                if config.only_rhesus_h3k27me3:
                    # print("targets.shape",targets.shape)
                    targets = targets[:, :, 11]
                
                if config.only_mouse_h3k27ac:
                    targets = targets[:, :, 320]
                if config.only_mouse_h3k27me3:
                    # targets = targets[:, :, 368]
                    targets = targets[:, :, 280]
                
                if not config.track_distribution ==0:
                    targets = targets[:, :, config.track_distribution-1]
                
                if config.finetune_mouse:
                    targets = targets[:, :, 0]
                    
                targets = targets.to(self.device)
                
                
                
                    
                
                
                # forward the model
                with torch.set_grad_enabled(True):
                   
                    b=1
                    
                    
                    if max_examples==0 or max_examples>len(loader):
                        max_examples=len(loader)* config.batch_size
                        
                        
                    if ex_total < max_examples:
                        lr = config.learning_rate*((ex_total+b)/max_examples)
                        
                    else :
                        lr = config.learning_rate*(1- ((ex_total+b-max_examples)/(max_examples*(config.epochs-1))))
                        
                    
                    gc.collect()
                    torch.cuda.empty_cache()
                    if config.to_train:
                        with self.forward_context():
                            if config.model_architecture=='enformer_pytorch' or config.model_architecture=='enformer_pytorch_adjust' or config.model_architecture=='pretrained_enformer': #or config.model_architecture=='enformer_rewrite':
                                
                                logits = model(x)['human']
                                
                                # logits = model(x,head='human')
                                # logits = model(x,target=targets)
                                
                            else:
                                logits = model(x,'human')
                                # logits = model(x,'human',target=targets)
                            
                        
                    if config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.track_distribution>0 or config.finetune_mouse:
                        # b,m = targets.size()
                        # targets = targets.view(b,m,1)
                        m = targets.size()
                        # print("targets before", targets.shape)
                        # print("logits before", logits.shape)
                        # targets = targets.view(m,1)
                        
                        # logits = logits.view(m,1)
                        targets=torch.unsqueeze(targets, 2)
                        # logits=torch.unsqueeze(logits, 2)
                        # print("targets after ", targets.shape)
                        # print("logits after ", logits.shape)
                        
                    else:
                        b,m,n = targets.size()
                    #If we are given some desired targets also calculate the loss
                    loss = None
                    # loss = logits['poisson_loss']
                    
                    gc.collect()
                    torch.cuda.empty_cache()
                    if targets is not None:
                        loss = loss_function(logits,targets)
                        # print("loss",loss)
                        
                    if it ==1 or it ==8 or it ==4 or it ==9 :
                    
                        # print("after getting loss")
                        print(torch.cuda.memory_allocated()-memory_allocated)
                        memory_allocated=torch.cuda.memory_allocated()
                    #Backprop and update the parameters
                    #Zero all of the gradients for the variables it will update
                    if config.to_train:
                        optimizer.zero_grad() #Should this be like this or model.zero_grad()

                        # ########## Not using scale ##########
                        
                        # gc.collect()
                        # torch.cuda.empty_cache()
                        # #BackwardPass: compute gradient of the loss with respect to model
                        # loss.backward()
                        # #gradient clipping
                        
                        # torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
                        
                        # # present norm 
                        # # norm=utils.calculate_norm(model.parameters())
                        
                        
                        # optimizer.step()  
                        # ######### Not using scale ##########
                        ########## Using scale ##########
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(optimizer)
                        
                        torch.nn.utils.clip_grad_norm_(model.parameters(),config.grad_norm_clip)
                        logits = logits.to(self.device)
                        
                        self.scaler.step(optimizer)
                        self.scaler.update()
                        ########## Using scale ##########
                    
                    #Speed
                    current_time = time.monotonic()
                    delta_time = current_time - last_time
                    last_time = current_time


                    # Log metrics
                    
                    wandb.log({
                        'train/loss': loss,
                        'iterations': it_total,
                        'learning rate': lr,
                        'it per sec': 1.0/delta_time,
                        'examples': ex_total,
                        
                        # "train/correlation_coefficient": logits['correlation_coefficient'].item(),
                        # "train/poisson" : logits['poisson_loss'].item(),
                        },
                        step=it_total)
                    # writer.add_scalar('Loss', loss, it_total)
                    # writer.add_scalar('Iteration/second', 1.0/delta_time, it_total)
                    it_total = it_total+1
                    ex_total += b
                   
                    

                    if config.freeze_pretrained_layers and it_total>config.unfreeze_pretrained_layers:
                        for name, param in model.named_parameters():
                            param.requires_grad = True
 
                    #Returns the loses
                    running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                    #pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. , running loss {running_loss:0.5f}, Iteration/second {1.0/delta_time}")
                    
                    # pbar.set_description(f"epoch {epoch+1} iter {it}")
                    pbar.set_description(f"epoch {config.current_epoch} iter {it}")
                    
                    # print(" ex_total ", ex_total)
                    # print("  ex_initial",  ex_initial)
                    # print("max_examples",max_examples)
                    if max_examples > 0 and ex_total - ex_initial == max_examples:
                        print("should break?")
                        
                        break
                
                gc.collect()
                torch.cuda.empty_cache()
                if it ==1 or it ==8 or it ==4 or it ==9 :
                    
                        print("before detach")
                        print(torch.cuda.memory_allocated()-memory_allocated)
                        memory_allocated=torch.cuda.memory_allocated()
                targets= targets.detach().cpu()
                logits= logits.detach().cpu()
                if it ==1 or it ==8 or it ==4 or it ==9 :
                    
                        print("after detach")
                        print(torch.cuda.memory_allocated()-memory_allocated)
                        memory_allocated=torch.cuda.memory_allocated()
                gc.collect()
                torch.cuda.empty_cache()
                
                if it ==1 or it ==8 or it ==4 or it ==9 :
                        print("before logging")
                        print(torch.cuda.memory_allocated()-memory_allocated)
                        memory_allocated=torch.cuda.memory_allocated()
                
                
                if it_total >2 and not logits == None:
                    log_tf_metrics(targets, logits,train_or_valid="train")
                    
                if it ==1 or it ==8 or it ==4 or it ==9 :
                        print("after logging")
                        print(torch.cuda.memory_allocated()-memory_allocated)
                        memory_allocated=torch.cuda.memory_allocated()
            ##########################################################################
            #
            # Validation code starts
            #
            ##########################################################################

            
            validation_data = self.validation_dataset

            # validation_loader = DataLoader(validation_data, batch_size=config.batch_size, num_workers=config.num_workers)
            validation_loader = DataLoader(validation_data, batch_size=config.batch_size)

                #Assuming progress bar is always TRUE
            validation_pbar = tqdm(enumerate(validation_loader), total=len(validation_loader))
            validation_running_loss = 0.0
            last_time = time.monotonic()


            def validate():
                
            
                self.validation_metric = eval_enformer.MetricDict({'validation_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

                if self.organism =='human':
                    self.validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_CAGE = eval_enformer.MetricDict({'validation_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    
                    
                elif self.organism == 'mouse':

                    self.validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    self.validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    
                    
                validation_loss_sum=0
                validation_it_total=0
                
                for it , one_seq in validation_pbar:

                    gc.collect()
                    torch.cuda.empty_cache()
                    x = one_seq[0]
                    # x= one_seq['features']
                    # x = convert45(x).long().clone().detach()
                    x = x.to(self.device)
                    # targets = one_seq['targets']#.clone().detach()
                    targets = one_seq[1].clone().detach()
                    if config.only_rhesus or config.only_mouse_new or config.only_mouse_12 or config.only_cattle or config.only_dog or config.only_pig or config.only_chicken or config.only_mole_rat or config.only_chicken or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3: 
                        targets = utils.extract_center(targets, 896)
                    
                    if config.only_rhesus_h3k27ac:
                        targets = targets[:, :, 6]
                    if config.only_rhesus_h3k27me3:
                        targets = targets[:, :, 11]
                    if config.only_mouse_h3k27ac:
                        targets = targets[:, :, 320]
                    if config.only_mouse_h3k27me3:
                        targets = targets[:, :, 280]
                        # targets = targets[:, :, 368]
                    if config.only_chicken_h3k27ac:
                        targets = targets[:, :, 0]
                    # if config.only_chicken_h3k27me3:
                    #     targets = targets[:, :, 1]
                    
                    if not config.track_distribution ==0:
                        targets = targets[:, :, config.track_distribution-1]
                    
                    print("enter finetune mouse")
                    print(targets.shape)
                    if config.finetune_mouse:
                        targets = targets[:, :, 0]
                    print(targets.shape)
                    
                    targets = targets.to(self.device)

                    if config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.track_distribution>0 or config.finetune_mouse:
                        # b,m = targets.size()
                        # targets = targets.view(b,m,1)
                        m = targets.size()
                        # targets = targets.view(m,1)
                        targets=torch.unsqueeze(targets, 2)
                        b=1
                    else:
                        b,m,n = targets.size()


                    # b, m, n = targets.size()
                    
                    # forward the model
                    gc.collect()
                    torch.cuda.empty_cache()
                    with torch.set_grad_enabled(False):


                        if config.model_architecture=='enformer_pytorch' or config.model_architecture=='enformer_pytorch_adjust' or config.model_architecture=='pretrained_enformer':
                            # logits = model(x)[self.organism]
                            # logits = model(x,target=targets)
                            logits = model(x,head='human')
                            # print("hello")
                        else:
                            # logits = model(x,'human')
                            logits = model(x,'human')
                        
                        # validation_loss_sum += logits['poisson_loss']#loss_function(logits,targets)
                        validation_loss_sum += loss_function(logits,targets)
                        validation_it_total = validation_it_total+1
                        validation_loss = validation_loss_sum/validation_it_total
                        
                        gc.collect()
                        torch.cuda.empty_cache()       
                        
                        # writer.add_scalar('Validation_Loss', validation_loss, it_total)
                        wandb.log({
                            'validation/loss': validation_loss,
                            
                            },
                            step=it_total)

                        
                        # self.validation_metric.update_state(targets.cpu(), logits.cpu())
                        # self.validation_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].cpu())
                        # self.validation_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].cpu())
                        # self.validation_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].cpu())
                        # self.validation_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].cpu())

                        # validation_metrics = [
                        #         self.validation_metric,
                        #         self.validation_metric_CAGE,
                        #         self.validation_metric_DNASE,
                        #         self.validation_metric_ATAC,
                        #         self.validation_metric_CHIP,
                        #         ]
                        # log_metrics(validation_metrics, prefix='validation')
                        log_tf_metrics(targets, logits,train_or_valid="validation")
                    

                ##########################################################################
            
            
            if config.validate:
                model.eval()
                validate()
            # Turn dropout layers back to trainable 
            model.train()

            return it_total, ex_total

        
        it_total = config.it_total
        ex_total = config.ex_total
        
        while config.current_epoch < config.epochs:
            # print("extotal in epoch loop ", ex_total)
            model.train()
            print("config.max_train_examples",config.max_train_examples)
            it_total, ex_total = run_epoch(it_total, ex_total, config.max_train_examples)
            print("config.current_epoch", config.current_epoch)
            checkpoint_file_path = os.path.join(config.checkpoint_path, 'epoch'+str(config.current_epoch))
            torch.save({
            'current_epoch': config.current_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'it_total':it_total,
            'ex_total':ex_total,
            }, config.checkpoint_path)
            # wandb.save(config.checkpoint_path)
            config.current_epoch= config.current_epoch+1
                
        # Eventually, final model
        torch.save(model, config.model_name)

