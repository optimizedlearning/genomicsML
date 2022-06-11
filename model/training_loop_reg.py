from tracemalloc import start
import torch
#import tensorflow 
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



class TrainerConfig:
    # optimization parameters
    epochs = 1000
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.95) #default (0.9, 0.999)
    grad_norm_clip = 1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs/'


    model_name = 'trained_model/test_model_1000line.model'

#For DATALOADER
    batch_size = 16
    num_workers = 0 # for DataLoader
    lr_decay = False
    warmup_tokens = 375e6 # these two numbers come from the GPT-3 paper, but may not be good defaults elsewhere
    final_tokens = 260e9 # (at what point we reach 10% of original LR)



    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k,v)


class Trainer:
    def __init__(self, model, train_dataset,validation_dataset, config,type):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.reg_or_classify = 'reg'
        self.tokens = 0
        self.type = type

        
        self.device = 'cpu'# if no GPU then it is cpu 
        if torch.cuda.is_available():
            #torch.cuda.empty_cache()
            # print("torch._C._cuda_getDevice()",torch._C._cuda_getDevice())
            # print("torch.cuda.current_device()", torch.cuda.current_device() )
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            #with torch.cuda.device(0): 
            self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#
            
            print("in training loop self.device", self.device)
            # self.model = torch.nn.DataParallel(self.model)#.to(self.device) 
            self.model.to(self.device)
            #self.model.to(1)
            
            



    def train(self):
        model, config = self.model, self.config

        total_params = cparam(model)
        print("Total_Params:", total_params)    
        print("")    
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas)

        if self.reg_or_classify=='classify':
            loss_function= torch.nn.CrossEntropyLoss()
        else :
            loss_function= torch.nn.PoissonNLLLoss()#torch.nn.MSELoss()
        
        writer = SummaryWriter(config.logdir)

        r = torch.cuda.memory_reserved(0)
        print("89 reserved", r)
        def run_epoch(it_total=0):
            
            r = torch.cuda.memory_reserved(0)
            print("92 reserved", r)
            ##########################################################################
            model.train
            data = self.train_dataset
            
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            #Assuming progress bar is always TRUE
            pbar = tqdm(enumerate(loader), total=len(loader))
            running_loss = 0.0
            last_time = time.monotonic()

            printed = False


            train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                
            if self.type=='human':
                train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                DNASE_index_1 = 0
                DNASE_index_2 = 674
                ATAC_index_1 = 674
                ATAC_index_2 = 684
                CHIP_index_1 = 684
                CHIP_index_2 = 4675
                CAGE_index_1 = 4675
                CAGE_index_2 = 5313

            elif self.type == 'mouse':
                
                train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1))})
                train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                DNASE_index_1 = 0
                DNASE_index_2 = 101
                ATAC_index_1 = 101
                ATAC_index_2 = 228
                CHIP_index_1 = 228
                CHIP_index_2 = 1286
                CAGE_index_1 = 1286
                CAGE_index_2 = 1643

            
            for it , one_seq in pbar:
                
                # print("")
                t = torch.cuda.get_device_properties(0).total_memory
                r = torch.cuda.memory_reserved(0)
                a = torch.cuda.memory_allocated(0)
                f = r-a  # free inside reserved
                # print(" Where 144: free inside reserved", f)
                print("144 reserved", r)
                # print(" total: ", t)
                # print("")

                x = one_seq[0].long().clone().detach()
                #x = torch.tensor(x,dtype=torch.long)
                x = x.to(self.device)
                
                r = torch.cuda.memory_reserved(0)
                print("154 reserved", r)

                targets = one_seq[1].clone().detach()
                targets = targets.to(self.device)

                r = torch.cuda.memory_reserved(0)
                print("160 reserved", r)

                b, d, m, n = targets.size()
                targets = targets.view(b,m,n)

                # forward the model
                with torch.set_grad_enabled(True):
                    
                    if config.lr_decay:
                        self.tokens += 1000000#(targets >= 0).sum() # number of tokens processed this step (i.e. label is not -100)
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
                    
                    r = torch.cuda.memory_reserved(0)
                    print("187 reserved", r)
                    logits = model(x)
                    #logits = model.predict_on_batch(x)
                    #If we are given some desired targets also calculate the loss
                    loss = None
                    r = torch.cuda.memory_reserved(0)
                    print("193 reserved", r)
                    
                    if targets is not None:
                        loss = loss_function(logits,targets)
                    r = torch.cuda.memory_reserved(0)
                    print("201 reserved", r)
                    #Backprop and update the parameters
                    #Zero all of the gradients for the variables it will update
                    optimizer.zero_grad() #Should this be like this or model.zero_grad()
                    r = torch.cuda.memory_reserved(0)
                    print("206 reserved", r)
                    #BackwardPass: compute gradient of the loss with respect to model
                    loss.backward()
                    r = torch.cuda.memory_reserved(0)
                    print("209 reserved", r)
                    #gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)

                    optimizer.step()  #update the parameters
                    r = torch.cuda.memory_reserved(0)
                    print("215 reserved", r)
                    #Speed 
                    current_time = time.monotonic()
                    delta_time = current_time - last_time
                    last_time = current_time

                    
                    #TensorBoard
                    #writer.add_scalar('Accuracy', accuracy, it_total)
                    writer.add_scalar('Loss', loss, it_total)
                    writer.add_scalar('Learning rate',lr, it_total)
                    writer.add_scalar('Iteration/second', 1.0/delta_time, it_total)
                    it_total = it_total+1
                    
                    #Returns the loses
                    running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                    #pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. , running loss {running_loss:0.5f}, Iteration/second {1.0/delta_time}")
                    pbar.set_description(f"epoch {epoch+1} iter {it}")

            ##########################################################################
            #
            # training evaluation starts 
            #
            ##########################################################################

            # train_metric.update_state(targets.detach().cpu(), logits.detach().cpu())
            # train_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].detach().cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].detach().cpu())
            # train_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].detach().cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].detach().cpu())
            # train_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].detach().cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].detach().cpu())
            # train_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].detach().cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].detach().cpu())
                    #print("problem 220")
                    r = torch.cuda.memory_reserved(0)
                    print("241 reserved", r)
                    targets= targets.detach().cpu()
                    logits= logits.detach().cpu()
                    r = torch.cuda.memory_reserved(0)
                    print("245 reserved", r)
                    t = torch.cuda.get_device_properties(0).total_memory
                    
                    a = torch.cuda.memory_allocated(0)
                    f = r-a  # free inside reserved
                    #print(" Where 229: free inside reserved", f)
                    #print(" total: ", t)
                    r = torch.cuda.memory_reserved(0)
                    print("251 reserved", r)
                    #print("")
                    # print(" 258 reserved", r) 
            train_metric.update_state(targets, logits)
            r = torch.cuda.memory_reserved(0)
            print(" 261 reserved", r)
            train_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2], logits[:,:,DNASE_index_1:DNASE_index_2])
            train_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2], logits[:,:,ATAC_index_1:ATAC_index_2])
            train_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2], logits[:,:,CHIP_index_1:CHIP_index_2])
            train_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2], logits[:,:,CAGE_index_1:CAGE_index_2])
            r = torch.cuda.memory_reserved(0)
            print(" 267 reserved", r)
    
            metrics_results = train_metric.result()
            metric_CAGE_result = train_metric_CAGE.result()
            metric_DNASE_result = train_metric_DNASE.result()
            metric_ATAC_result = train_metric_ATAC.result()
            metric_CHIP_result = train_metric_CHIP.result()

            r = torch.cuda.memory_reserved(0)
            print(" 271 reserved", r)
    
            for k, v in metrics_results.items():
                # print(k, v.numpy().mean())
                writer.add_scalar(k, v.numpy().mean(), it_total)

            for k, v in metric_CAGE_result.items():
                # print(k, v.numpy().mean())
                writer.add_scalar(k, v.numpy().mean(), it_total)

            for k, v in metric_DNASE_result.items():
                # print(k, v.numpy().mean())
                writer.add_scalar(k, v.numpy().mean(), it_total)

            for k, v in metric_CHIP_result.items():
                # print(k, v.numpy().mean())
                writer.add_scalar(k, v.numpy().mean(), it_total)
            
            for k, v in metric_ATAC_result.items():
                # print(k, v.numpy().mean())
                writer.add_scalar(k, v.numpy().mean(), it_total)

            
            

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
                
                validation_metric = eval_enformer.MetricDict({'validation_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                
                if self.type=='human':
                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_CAGE = eval_enformer.MetricDict({'validation_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    DNASE_index_1 = 0
                    DNASE_index_2 = 674
                    ATAC_index_1 = 674
                    ATAC_index_2 = 684
                    CHIP_index_1 = 684
                    CHIP_index_2 = 4675
                    CAGE_index_1 = 4675
                    CAGE_index_2 = 5313

                elif self.type == 'mouse':
                    
                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1))})
                    DNASE_index_1 = 0
                    DNASE_index_2 = 101
                    ATAC_index_1 = 101
                    ATAC_index_2 = 228
                    CHIP_index_1 = 228
                    CHIP_index_2 = 1286
                    CAGE_index_1 = 1286
                    CAGE_index_2 = 1643


                validation_loss_sum=0
                validation_it_total=0
                for it , one_seq in validation_pbar:
                    
                    x = one_seq[0].long().clone().detach()
                    
                    x = x.to(self.device)
                    targets = one_seq[1].clone().detach()
                    targets = targets.to(self.device)

                    b, d, m, n = targets.size()
                    #print("b, d, m, n ",b, d, m, n )
                    targets = targets.view(b,m,n)
                    
                    
                    # forward the model
                    with torch.set_grad_enabled(False):
                        
                        logits = model(x)
                        
                        validation_loss_sum += loss_function(logits,targets)
                        validation_it_total = validation_it_total+1

                        validation_metric.update_state(targets.cpu(), logits.cpu())
                        # print("targets.size()",targets.size())
                        # m = targets[:,:,0:673]
                        # print("targets[:,:,0:673].size()",m.size())
                        
                        validation_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].cpu())
                        validation_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].cpu())
                        validation_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].cpu())
                        validation_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].cpu())
                
                
                writer.add_scalar('Validation_Loss', validation_loss_sum/validation_it_total, it_total)
                
                # metric = eval_enformer.MetricDict({'PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                # metric.update_state(targets.cpu(), logits.cpu())
                
                metrics_results = validation_metric.result()
                metric_CAGE_result = validation_metric_CAGE.result()
                metric_DNASE_result = validation_metric_DNASE.result()
                metric_ATAC_result = validation_metric_ATAC.result()
                metric_CHIP_result = validation_metric_CHIP.result()

                
                for k, v in metrics_results.items():
                    writer.add_scalar(k, v.numpy().mean(), it_total)

                for k, v in metric_CAGE_result.items():
                    # print(k, v.numpy().mean())
                    writer.add_scalar(k, v.numpy().mean(), it_total)

                for k, v in metric_DNASE_result.items():
                    # print(k, v.numpy().mean())
                    writer.add_scalar(k, v.numpy().mean(), it_total)

                for k, v in metric_CHIP_result.items():
                    # print(k, v.numpy().mean())
                    writer.add_scalar(k, v.numpy().mean(), it_total)
                
                for k, v in metric_ATAC_result.items():
                    # print(k, v.numpy().mean())
                    writer.add_scalar(k, v.numpy().mean(), it_total)
                

                ##########################################################################
            validate()
            self.validation_dataset.restart()
            self.train_dataset.restart()
            
            return it_total

        it_total = 0
        for epoch in range(config.epochs):
            
            it_total= run_epoch(it_total)
            
        
        # Eventually, final model 
        torch.save(model, config.model_name)
