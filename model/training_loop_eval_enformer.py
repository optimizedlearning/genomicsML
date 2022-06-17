from tracemalloc import start
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
# from torch.utils.tensorboard import SummaryWriter
from torch.nn import functional as F
import time #Speed
import math
from model.helpers import cparam
#from model.evaluate_enformer import evaluate_model
import model.evaluate_enformer as eval_enformer
import wandb
import tensorflow as tf
import os
import model.enformer as enformer
import numpy as np
#from loader.expanded_basenji import DataLoader


class TrainerConfig:
    # optimization parameters
    epochs = 1000
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.95) #default (0.9, 0.999)
    grad_norm_clip = 1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs/'
    organism = 'human'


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
    def __init__(self, train_dataset,validation_dataset, config):
        # self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.reg_or_classify = 'reg'
        self.tokens = 0
        self.organism = config.organism
        #self.pretrain_tag=pretrain_tag
        self.device = 'cpu'# if no GPU then it is cpu

        checkpoint_gs_path = 'gs://dm-enformer/models/enformer/sonnet_weights/*'
        checkpoint_path = '/tmp/enformer_checkpoint'

        # ''''use this line when running it for the first time '''

        # os.mkdir(checkpoint_path)

        # ''''use the above when running it for the first time '''

        # # Copy checkpoints from GCS to temporary directory.
        # # This will take a while as the checkpoint is ~ 1GB.
        for file_path in tf.io.gfile.glob(checkpoint_gs_path):
            print(file_path)
            file_name = os.path.basename(file_path)
            tf.io.gfile.copy(file_path, f'{checkpoint_path}/{file_name}', overwrite=True)

        enformer_model = enformer.Enformer()
        checkpoint = tf.train.Checkpoint(module=enformer_model)
        

        #'''
        np.random.seed(42)
        EXTENDED_SEQ_LENGTH = 393_216
        SEQ_LENGTH = 196_608
        inputs = np.array(np.random.random((1, EXTENDED_SEQ_LENGTH, 4)), dtype=np.float32)
        inputs_cropped = enformer.TargetLengthCrop1D(SEQ_LENGTH)(inputs)
        # #'''

        # restored_predictions = enformer_model(inputs_cropped, is_training=False)
        # print("1", restored_predictions)

        latest = tf.train.latest_checkpoint(checkpoint_path)
        print(latest)
        status = checkpoint.restore(latest)

        self.model=enformer_model
        restored_predictions = enformer_model(inputs_cropped, is_training=False)
        print("1", restored_predictions)

        # if torch.cuda.is_available():
        #     #torch.cuda.empty_cache()
        #     # print("torch._C._cuda_getDevice()",torch._C._cuda_getDevice())
        #     # print("torch.cuda.current_device()", torch.cuda.current_device() )
        #     print("Let's use", torch.cuda.device_count(), "GPUs!")
        #     #with torch.cuda.device(0):
        #     # self.device = torch.cuda.current_device() # if there is GPU then use GPU  #torch.device("cuda")#

        #     print("in training loop self.device", self.device)
        #     # if pretrain_tag=="none":
        #     #     self.model = torch.nn.DataParallel(self.model)#.to(self.device)
        #     # self.model.to(self.device)
        #     #self.model.to(1)





    def train(self):
        model, config = self.model, self.config
        #config =self.config

        # total_params = cparam(model)
        # print("Total_Params:", total_params)
        # print("")
        # optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas)

        if self.reg_or_classify=='classify':
            loss_function= torch.nn.CrossEntropyLoss()
        else :
            loss_function= torch.nn.PoissonNLLLoss()#torch.nn.MSELoss()

        # writer = SummaryWriter(config.logdir)
        wandb.init()
        
        def run_epoch(it_total=0, ex_total=0):

            
            ##########################################################################
            # model.train
            data = self.train_dataset
            # loader = DataLoader(dataset, batch_size=2, num_workers=4)
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            #Assuming progress bar is always TRUE
            pbar = tqdm(enumerate(loader), total=len(loader))
            running_loss = 0.0
            last_time = time.monotonic()

            printed = False


            train_metric = eval_enformer.MetricDict({'train_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

            if self.organism =='human':
                train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                DNASE_index_1 = 0
                DNASE_index_2 = 674
                ATAC_index_1 = 674
                ATAC_index_2 = 684
                CHIP_index_1 = 684
                CHIP_index_2 = 4675
                CAGE_index_1 = 4675
                CAGE_index_2 = 5313

            elif self.organism == 'mouse':

                train_metric_DNASE = eval_enformer.MetricDict({'train_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_ATAC = eval_enformer.MetricDict({'train_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_CHIP = eval_enformer.MetricDict({'train_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                train_metric_CAGE = eval_enformer.MetricDict({'train_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                DNASE_index_1 = 0
                DNASE_index_2 = 101
                ATAC_index_1 = 101
                ATAC_index_2 = 228
                CHIP_index_1 = 228
                CHIP_index_2 = 1286
                CAGE_index_1 = 1286
                CAGE_index_2 = 1643

            def get_one_hot_encoded_seq(sequence):
                    """Convert a 4 base letter sequence to 4-row x-cols hot coded sequence"""
                    # initialise empty
                    b,length= sequence.shape
                    hotsequence = np.zeros((b,length,4))
                    # print("hotsequence.shape",hotsequence.shape)
                    # set hot code 1 according to gathered sequence
                    for j in range(b):
                        for i in range(length):
                            # print("sequence[b,i]",sequence[j,i])
                            if sequence[j,i] == '0':
                                hotsequence[j,i,0] = 1
                            elif sequence[j,i] == '1':
                                hotsequence[j,i,1] = 1
                            elif sequence[j,i] == '2':
                                hotsequence[j,i,2] = 1
                            elif sequence[j,i] == '3':
                                hotsequence[j,i,3] = 1
                            elif sequence[j,i] == '4':
                                hotsequence[j,i,0] = 0.25
                                hotsequence[j,i,1] = 0.25
                                hotsequence[j,i,2] = 0.25
                                hotsequence[j,i,3] = 0.25
                            elif sequence[j,i] == '5':
                                hotsequence[j,i,0] = 0
                                hotsequence[j,i,1] = 0
                                hotsequence[j,i,2] = 0
                                hotsequence[j,i,3] = 0
                            # return the numpy array
                    return hotsequence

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


            for it , one_seq in pbar:

                x = one_seq[0].numpy()#.long().clone().detach()
                #x = tf.convert_to_tensor(x)
                # x = torch.tensor(x,dtype=torch.long)
                #x = x.to(self.device)

                targets = one_seq[1]#.numpy()#.clone().detach()
                
                #targets = targets.to(self.device)
                # print("targets.shape", targets.shape)
                b, d, n = targets.shape
                
                #targets = targets.view(b,m,n).numpy()
                targets = targets.numpy()
                targets = tf.convert_to_tensor(targets)
                # targets=targets.numpy()

                # forward the model
                # with torch.set_grad_enabled(True):

                    # if config.lr_decay:
                    #     self.tokens += 1000000#(targets >= 0).sum() # number of tokens processed this step (i.e. label is not -100)
                    #     if self.tokens < config.warmup_tokens:
                    #         # linear warmup
                    #         lr_mult = float(self.tokens) / float(max(1, config.warmup_tokens))
                    #     else:
                    #         if not printed:
                    #             #print("finished warmup!")
                    #             printed = True
                    #         # cosine learning rate decay
                    #         progress = float(self.tokens - config.warmup_tokens) / float(max(1, config.final_tokens - config.warmup_tokens))
                    #         lr_mult = max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))
                    #     lr = config.learning_rate * lr_mult
                    #     for param_group in optimizer.param_groups:
                    #         param_group['lr'] = lr
                    # else:
                    #     lr = config.learning_rate
                # print("x.type",x.dtype)
                # print("x",x.shape)
                # print("x",x)
                
                # print("x before",x.shape)
                x=get_one_hot_encoded_seq(x)
                # print("x after",x.shape)
                x = tf.convert_to_tensor(x,dtype='float32')
                logits = model(x, is_training=False)['human']
                # logits = model(x)
                #logits = model.predict_on_batch(x)
                #If we are given some desired targets also calculate the loss
                loss = None
                

                # if targets is not None:
                print(torch.tensor(logits.numpy()).dtype)
                print(torch.tensor(targets.numpy()).dtype)
                #loss = loss_function(torch.tensor(logits.numpy()),torch.tensor(targets.numpy()))
                loss = loss_function(torch.tensor(logits.numpy()),torch.tensor(targets.numpy()))
                    
                    # #Backprop and update the parameters
                    # #Zero all of the gradients for the variables it will update
                    # optimizer.zero_grad() #Should this be like this or model.zero_grad()
                    
                    # #BackwardPass: compute gradient of the loss with respect to model
                    # loss.backward()
                    
                    # #gradient clipping
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)

                    # optimizer.step()  #update the parameters
                    
                #Speed
                current_time = time.monotonic()
                delta_time = current_time - last_time
                last_time = current_time


                #TensorBoard
                #writer.add_scalar('Accuracy', accuracy, it_total)
                wandb.log({
                    'train/loss': loss,
                    'iterations': it_total,
                    # 'learning rate': lr,
                    'it per sec': 1.0/delta_time,
                    'examples': ex_total,
                    },
                    step=it_total)
                # writer.add_scalar('Loss', loss, it_total)
                # writer.add_scalar('Learning rate',lr, it_total)
                # writer.add_scalar('Iteration/second', 1.0/delta_time, it_total)
                it_total = it_total+1
                ex_total += b

                #Returns the loses
                running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                #pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. , running loss {running_loss:0.5f}, Iteration/second {1.0/delta_time}")
                pbar.set_description(f"epoch {epoch+1} iter {it}")

                    
                # targets= targets.detach().cpu()
                # logits= logits.detach().cpu()
                    

                if it_total >2:
                    train_metric.update_state(targets, logits)
                    
                    train_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2], logits[:,:,DNASE_index_1:DNASE_index_2])
                    train_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2], logits[:,:,ATAC_index_1:ATAC_index_2])
                    train_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2], logits[:,:,CHIP_index_1:CHIP_index_2])
                    train_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2], logits[:,:,CAGE_index_1:CAGE_index_2])


                    train_metrics = [
                            train_metric,
                            train_metric_CAGE,
                            train_metric_DNASE,
                            train_metric_ATAC,
                            train_metric_CHIP
                            ]
                    log_metrics(train_metrics, prefix='train')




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

                validation_metric = eval_enformer.MetricDict({'validation_PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})

                if self.organism =='human':
                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_human_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_human_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_human_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_CAGE = eval_enformer.MetricDict({'validation_PearsonR_human_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    DNASE_index_1 = 0
                    DNASE_index_2 = 674
                    ATAC_index_1 = 674
                    ATAC_index_2 = 684
                    CHIP_index_1 = 684
                    CHIP_index_2 = 4675
                    CAGE_index_1 = 4675
                    CAGE_index_2 = 5313

                elif self.organism == 'mouse':

                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_DNASE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_ATAC = eval_enformer.MetricDict({'validation_PearsonR_mouse_ATAC': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_CHIP = eval_enformer.MetricDict({'validation_PearsonR_mouse_CHIP': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
                    validation_metric_DNASE = eval_enformer.MetricDict({'validation_PearsonR_mouse_CAGE': eval_enformer.PearsonR(reduce_axis=(0,1),NaNdir=config.logdir)})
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

                    x = one_seq[0].numpy()#.long().clone().detach()
                    
                    targets = one_seq[1]#.numpy()#.clone().detach()
                    
                    b, d, n = targets.shape
                    targets = targets.numpy()

                    logits = model(x, is_training=False)['human']

                    validation_loss_sum += loss_function(torch.tensor(logits.numpy()),torch.tensor(targets.numpy()))
                  #(torch.from_numpy(logits.numpy()),torch.from_numpy(targets.numpy))
                    validation_it_total = validation_it_total+1

                    validation_metric.update_state(targets.cpu(), logits.cpu())
                    # print("targets.size()",targets.size())
                    # m = targets[:,:,0:673]
                    # print("targets[:,:,0:673].size()",m.size())

                    validation_metric_DNASE.update_state(targets[:,:,DNASE_index_1:DNASE_index_2].cpu(), logits[:,:,DNASE_index_1:DNASE_index_2].cpu())
                    validation_metric_ATAC.update_state(targets[:,:,ATAC_index_1:ATAC_index_2].cpu(), logits[:,:,ATAC_index_1:ATAC_index_2].cpu())
                    validation_metric_CHIP.update_state(targets[:,:,CHIP_index_1:CHIP_index_2].cpu(), logits[:,:,CHIP_index_1:CHIP_index_2].cpu())
                    validation_metric_CAGE.update_state(targets[:,:,CAGE_index_1:CAGE_index_2].cpu(), logits[:,:,CAGE_index_1:CAGE_index_2].cpu())

                validation_loss = validation_loss_sum/validation_it_total
                # writer.add_scalar('Validation_Loss', validation_loss, it_total)
                wandb.log({
                    'validation/loss': validation_loss
                    },
                    step=it_total)

                # metric = eval_enformer.MetricDict({'PearsonR': eval_enformer.PearsonR(reduce_axis=(0,1))})
                # metric.update_state(targets.cpu(), logits.cpu())

                validation_metrics = [
                        validation_metric,
                        validation_metric_CAGE,
                        validation_metric_DNASE,
                        validation_metric_ATAC,
                        validation_metric_CHIP,
                        ]
                log_metrics(validation_metrics, prefix='validation')

                ##########################################################################
            validate()
            # self.validation_dataset.restart()
            # self.train_dataset.restart()

            return it_total, ex_total

        it_total = 0
        ex_total = 0
        for epoch in range(config.epochs):

            it_total, ex_total = run_epoch(it_total, ex_total)


        # Eventually, final model
        # torch.save(model, config.model_name)
