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
            loader = DataLoader(data, batch_size=config.batch_size)#, num_workers=config.num_workers)

            if not self.mouse_train_dataset==None:
                mouse_data = self.mouse_train_dataset
                mouse_loader = DataLoader(mouse_data, batch_size=config.batch_size)#, num_workers=config.num_workers)
                mouse_iter = iter(mouse_loader)

            #Assuming progress bar is always TRUE
            print("len(loader)", len(loader))
            if max_examples > 0:
                
                length = min(len(loader), max_examples//config.batch_size)
                
            else:
                length = len(loader)
            
            pbar = tqdm(enumerate(loader), total=length)
            running_loss = 0.0
            last_time = time.monotonic()

            printed = False
            train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

            # if self.organism =='human':
            #     train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
            #     train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
            #     train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
            #     train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
            #     DNASE_index_1 = 0
            #     DNASE_index_2 = 674
            #     ATAC_index_1 = 674
            #     ATAC_index_2 = 684
            #     CHIP_index_1 = 684
            #     CHIP_index_2 = 4675
            #     CAGE_index_1 = 4675
            #     CAGE_index_2 = 5313

            # elif self.organism == 'mouse':

                # train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                # train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                # train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                # train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                # DNASE_index_1 = 0
                # DNASE_index_2 = 101
                # ATAC_index_1 = 101
                # ATAC_index_2 = 228
                # CHIP_index_1 = 228
                # CHIP_index_2 = 1286
                # CAGE_index_1 = 1286
                # CAGE_index_2 = 1643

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
                    

            for it , one_seq in pbar:
                
                
                x = one_seq[0]
                x = convert45(x)#.long().clone().detach()
                x = x.to(self.device)

                targets = one_seq[1]#.clone().detach()
                if config.only_rhesus or config.only_mouse_new or config.only_mouse_12 or config.only_cattle or config.only_dog or config.only_pig or config.only_chicken or config.only_mole_rat or config.only_chicken or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3 or config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3: 
                    targets = utils.extract_center(targets, 896)
                    # print("target", targets.size())
                
                # if config.only_mouse_h3k27ac:
                #     targets = targets[:, 322, :]
                #     print("target", targets.size())
                
                if config.only_rhesus_h3k27ac:
                    targets = targets[:, :, 6]
                if config.only_rhesus_h3k27me3:
                    targets = targets[:, :, 11]
                
                if config.only_mouse_h3k27ac:
                    targets = targets[:, :, 320]
                if config.only_mouse_h3k27me3:
                    # targets = targets[:, :, 368]
                    targets = targets[:, :, 280]
                # print("targets.size()",targets.size())


                if config.only_chicken_h3k27ac:
                    targets = targets[:, :, 0]
                if config.only_chicken_h3k27me3:
                    targets = targets[:, :, 1]
                targets = targets.to(self.device)
                # print("targets", targets.size())
                
                if config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3 or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3:
                    b,m = targets.size()
                    targets = targets.view(b,m,1)
                else:
                    b,m,n = targets.size()
                
                if not config.track_distribution==0:
                    targets = targets[:, :, config.track_distribution-1]
                    # print("config.track_distribution-1",config.track_distribution-1)
                
                with torch.set_grad_enabled(True):
                    '''
                    if config.lr_type=='cosine':
                        # print("enter cosine")
                        if config.lr_decay:
                            self.tokens += 400000#(targets >= 0).sum() # number of tokens processed this step (i.e. label is not -100)
                            if self.tokens < config.warmup_tokens:
                                # linear warmup
                                lr_mult = float(self.tokens) / float(max(1, config.warmup_tokens))
                            else:
                                if not printed:
                                    #print("finished warmup!")
                                    printed = True
                                # cosine learning rate decay
                                progress = float(self.tokens - config.warmup_tokens) / float(max(1, config.final_tokens - config.warmup_tokens))
                                lr_mult = max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
                            lr = config.learning_rate * lr_mult
                            for param_group in optimizer.param_groups:
                                param_group['lr'] = lr
                        else:
                            lr = config.learning_rate
                    elif config.lr_type=='enformer':
                        # print("enter enformer")
                        num_warmup_steps=320000 #(5000*64)
                        target_learning_rate = config.learning_rate
                        if it_total<= 1:
                            lr=0
                        elif it_total > 1:
                            # learning_rate_frac = tf.math.minimum(
                            #     1.0, it_total / tf.math.maximum(1.0, num_warmup_steps))     
                            learning_rate_frac = min(
                                1.0, it_total / max(1.0, num_warmup_steps))
                            # learning_rate.assign(target_learning_rate * learning_rate_frac)
                            lr=(target_learning_rate * learning_rate_frac)
                    '''
                    print("len(loader)",len(loader))
                    print("max_examples", max_examples)
                    if max_examples==0 or max_examples>len(loader):
                        
                        max_examples=len(loader)* config.batch_size
                    
                    if ex_total < max_examples: #epoch < 1:
                        lr = config.learning_rate*((ex_total+b)/max_examples)
                        
                    else:
                        lr = config.learning_rate*(1- ((ex_total+b-max_examples)/(max_examples*(config.epochs-1))))
                        
                    
                    
                    if config.to_train:
                        
                        if config.model_architecture=='enformer_pytorch' or config.model_architecture=='enformer_pytorch_adjust' or config.model_architecture=='pretrained_enformer': #or config.model_architecture=='enformer_rewrite':
                            
                            logits = model(x)['human']
                            
                            if not config.track_distribution==0:
                                logits = logits[:, :, config.track_distribution-1]
                        else:
                            logits = model(x,'human')
                            if not config.track_distribution==0:
                                logits = logits[:, :, config.track_distribution-1]
                    
                    #If we are given some desired targets also calculate the loss
                    loss = None
                    

                    if targets is not None:
                        
                        loss = loss_function(logits,targets)
                        
                    
                    #Backprop and update the parameters
                    #Zero all of the gradients for the variables it will update
                    if config.to_train:
                        
                        optimizer.zero_grad() #Should this be like this or model.zero_grad()

                        
                        gc.collect()
                        #BackwardPass: compute gradient of the loss with respect to model
                        loss.backward()
                        #gradient clipping
                        norm=utils.calculate_norm(model.parameters())
                        
                        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)

                        norm=utils.calculate_norm(model.parameters())
                        
                        optimizer.step()  
                    
                    #Speed
                    current_time = time.monotonic()
                    delta_time = current_time - last_time
                    last_time = current_time


                    #TensorBoard
                    #writer.add_scalar('Accuracy', accuracy, it_total)
                    wandb.log({
                        'train/loss': loss,
                        'iterations': it_total,
                        'learning rate': lr,
                        'it per sec': 1.0/delta_time,
                        'examples': ex_total,
                        },
                        step=it_total)
                    writer.add_scalar('Loss', loss, it_total)
                    
                    writer.add_scalar('Iteration/second', 1.0/delta_time, it_total)
                    it_total = it_total+1
                    ex_total += b

                    

                    if config.freeze_pretrained_layers and it_total>config.unfreeze_pretrained_layers:
                        for name, param in model.named_parameters():
                            param.requires_grad = True
                    # for name, param in model.named_parameters():
                    #     if param.requires_grad:print(name)

                    #Returns the loses
                    running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                    #pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. , running loss {running_loss:0.5f}, Iteration/second {1.0/delta_time}")
                    
                    pbar.set_description(f"epoch {epoch+1} iter {it}")
                    
                    if max_examples > 0 and ex_total - ex_initial == max_examples:
                        # print(" ex_total - ex_initial", ex_total - ex_initial )
                        break
                    
                targets= targets.detach().cpu()
                logits= logits.detach().cpu()
                
                
                
                if it_total >2 and not logits ==None:
                    train_metric.update_state(targets, logits)
                    
                    # train_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2], logits[:,:,DNASE_index_1:DNASE_index_2])
                    # train_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2], logits[:,:,ATAC_index_1:ATAC_index_2])
                    # train_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2], logits[:,:,CHIP_index_1:CHIP_index_2])
                    # train_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2], logits[:,:,CAGE_index_1:CAGE_index_2])


                    train_metrics = [
                            train_metric,
                            # train_metric_CAGE,
                            # train_metric_DNASE,
                            # train_metric_ATAC,
                            # train_metric_CHIP
                            ]
                    log_metrics(train_metrics, prefix='train')

            


            ##########################################################################
            #
            # Validation code starts
            #
            ##########################################################################

            
            validation_data = self.validation_dataset

            validation_loader = DataLoader(validation_data, batch_size=config.batch_size)#, num_workers=config.num_workers)

                #Assuming progress bar is always TRUE
            validation_pbar = tqdm(enumerate(validation_loader), total=len(validation_loader))
            validation_running_loss = 0.0
            last_time = time.monotonic()


            def validate():

                validation_metric = eval_enformer.MetricDict({'validation_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

                # if self.organism =='human':
                #     validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_CAGE = eval_enformer.MetricDict({'validation_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     DNASE_index_1 = 0
                #     DNASE_index_2 = 674
                #     ATAC_index_1 = 674
                #     ATAC_index_2 = 684
                #     CHIP_index_1 = 684
                #     CHIP_index_2 = 4675
                #     CAGE_index_1 = 4675
                #     CAGE_index_2 = 5313

                # elif self.organism == 'mouse':

                #     validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                #     DNASE_index_1 = 0
                #     DNASE_index_2 = 101
                #     ATAC_index_1 = 101
                #     ATAC_index_2 = 228
                #     CHIP_index_1 = 228
                #     CHIP_index_2 = 1286
                #     CAGE_index_1 = 1286
                #     CAGE_index_2 = 1643


                validation_loss_sum=0
                validation_it_total=0
                for it , one_seq in validation_pbar:

                    
                    x = one_seq[0]
                    x = convert45(x).long().clone().detach()
                    x = x.to(self.device)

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
                    if config.only_chicken_h3k27me3:
                        targets = targets[:, :, 1]
                    # print("targets.size()",targets.size())
                    if not config.track_distribution==0:
                        targets = targets[:, :, config.track_distribution-1]
                    
                    targets = targets.to(self.device)

                    if config.only_rhesus_h3k27ac or config.only_rhesus_h3k27me3 or config.only_chicken_h3k27ac or config.only_chicken_h3k27me3 or config.only_mouse_h3k27ac or config.only_mouse_h3k27me3:
                        b,m = targets.size()
                        targets = targets.view(b,m,1)
                        b, m, n = targets.size()
                    else:
                        b,m = targets.size()
                        # b,m = targets.size()
                        # targets = targets.view(b,m,1)
                        


                    
                    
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
                    
                        

                        validation_loss_sum += loss_function(logits,targets)
                        validation_it_total = validation_it_total+1
                        # print("targets", targets.size())
                        # print("logits", logits.size())
                        validation_metric.update_state(targets.cpu(), logits.cpu())
                        
                        # validation_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].cpu())
                        # validation_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].cpu())
                        # validation_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].cpu())
                        # validation_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].cpu())

                validation_loss = validation_loss_sum/validation_it_total
                writer.add_scalar('Validation_Loss', validation_loss, it_total)
                wandb.log({
                    'validation/loss': validation_loss
                    },
                    step=it_total)

                # metric = eval_enformer.MetricDict({'PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                # metric.update_state(targets.cpu(), logits.cpu())

                validation_metrics = [
                        validation_metric,
                        # validation_metric_CAGE,
                        # validation_metric_DNASE,
                        # validation_metric_ATAC,
                        # validation_metric_CHIP,
                        ]
                log_metrics(validation_metrics, prefix='validation')

                ##########################################################################
            if config.validate:
                validate()
            

            return it_total, ex_total

        it_total = 0
        ex_total = 0
        for epoch in range(config.epochs):
            # print("extotal in epoch loop ", ex_total)
            it_total, ex_total = run_epoch(it_total, ex_total, config.max_train_examples)


        # Eventually, final model
        torch.save(model, config.model_name)
