import sys
import abc
import time
import torch
import wandb
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset
from torch.cuda.amp import autocast, GradScaler
import os
import torch.optim as optim
import time

validpath = lambda pth: os.path.exists(os.path.dirname(pth))
hours = lambda: time.monotonic()/3.6e3
class TrainerConfig():
    def __init__(self,**kwargs):
        '''
        parameters for optimizing computations, API config, and quality-of-life
        args:
            epochs: epochs to run when calling Trainer.train()
            max_grad_norm: if specified, will scale down gradients to this norm
                before backward pass
            dloader_workers: number of dataloader workers to use. I should probably
                depreciate this since we're probably not going to use more than 1 GPU
            batch_size: specifies batch size for dataloader
            use_autocast: enable to perform forward pass with torch.autocast
            record_fn: called after every iteration. Will be passed model output
            save_pth: save torch parameters here. Trainer will add .pt extension
            save_interval: Length of time (in hours) to wait in between saving model
                parameters (will check at the end of every epoch)
            use_eval_test: disable if you would like to call model.train() before
                running test
        '''
        # Training parameters
        self.epochs = None
        self.max_grad_norm = None

        # Performance
        self.dloader_workers = 0
        self.batch_size = 32
        self.use_autocast = True

        # Logging, saving
        self.record_fn = None
        self.save_pth = None
        self.save_interval = None #in hours

        # Misc
        self.use_eval_test = True # If false, model.train() will be called before testing
        
        # for internal use
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        for k,v in kwargs.items():
            if not hasattr(self,k):
                raise AttributeError(f"TrainerConfig does not have attribute {k}")
            setattr(self, k, v)

        if self.save_pth is not None and not validpath(self.save_pth):
            print("self.save_pth",self.save_pth)
            raise ValueError("{self.save_pth} is not a valid path (save_pth)")
        

class Trainer():
    def __init__(self,
                model: torch.nn.Module,
                config: TrainerConfig,
                loss_fn = None,
                optimizer: optim.Optimizer = None,
                lr_scheduler: optim.lr_scheduler = None,
		        train_data: Dataset = None,
                test_data: Dataset = None):
        """
        args:
            model: instance of model to train. Must produce dict output
                and accept features and targets as args
            config: instance of TrainerConfig
            loss_fn: must accept model output directly and produce 
                torch.tensor as output. If not specified. Model output
                must contain 'loss' field
            optimizer: instance of optimizer
            lr_scheduler: instance of lr scheduler
            train_data: dataset instance of training data. Must contain 'x' and 'y' fields
            test_data: dataset instance of testing data. Must contain 'x' and 'y' fields
        """
        self.model = model.to(config.device)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_data = train_data
        self.test_data = test_data
        self.config = config
        self.loss_fn = loss_fn


    def train(self):
        config = self.config
        assert self.train_data is not None, "Must have included train data to train"
        if self.config.epochs is None:
            epochs = 1
        else:
            epochs = self.config.epochs

        self.last_time = hours()
        self.model.train()
        save_en = config.save_pth is not None and config.save_interval is not None
        

        #gonna remove this, but want to make sure
        if not save_en:
            raise ValueError("save not enabled")

        for epoch in range(epochs):
            self.run_epoch('train')
            if save_en and config.save_interval>(hours()-self.last_time) and epoch+1 < epochs:
                torch.save(model.state_dict(),config.save_pth+f"-epoch-{epoch}.pt")
                self.last_time = hours()
        if config.save_pth is not None:
            torch.save(model.state_dict(),config.save_pth+".pt")


    def run_epoch(self,mode):
        device = self.config.device
        model = self.model
        config = self.config
        record_fn = config.record_fn
        dataset = self.train_data if mode=='train' else self.test_data
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            num_workers = self.config.dloader_workers
        )
        optimizer = self.optimizer
        
        if device=='cuda' and config.use_autocast:
            scaler = GradScaler()
            forward_context = autocast
        else:
            forward_context = nocontext   
 
        assert mode == 'train' or mode == 'test', "epochs can only train or test"

        print("before the loop")
        for it, data in enumerate(dataloader):
            #forward pass
            print("it", it)
            features = data['features']
            targets = data['targets']
            
            if not isinstance(features,torch.Tensor):
                assert TypeError(f"data['features'] is not torch.Tensor (got {type(features)})")
            if not isinstance(targets,torch.Tensor):
                assert TypeError(f"data['targets'] is not torch.Tensor (got {type(targets)})")
            
            features = features.to(config.device)
            targets = targets.to(config.device)
            with forward_context():
                model_output = model(features,targets)

                if not isinstance(model_output,dict):
                    raise TypeError(f"model passed to trainer must produce dictionary output (got {type(model_output)}")
                if self.loss_fn is not None:
                    model_output['loss'] = self.loss_fn(model_output)
                

            #bookkeeping
            if record_fn is not None:
                model_output['loss'] 
                record_fn(model_output)
                

            #backward pass
            if mode == 'train':       
                loss = model_output['loss']
                optimizer.zero_grad()
                if forward_context==nocontext: 
                    loss.backward()
                    if config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm)
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if config.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),config.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                
                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()
    
    def test(self):
        self.current_write_interval = self.config.write_interval
        assert self.test_data is not None, "Must have included test data to perform test"
        
        self.model.load_state_dict(torch.load(self.config.ckpt_pth+".pt"))

        if self.config.use_eval_test:
            self.model.eval()
        else:
            self.model.train()
        self.run_epoch('test')
        
class nocontext:
    def __enter__(self):
        pass
    def __exit__(self,*args):
        pass       