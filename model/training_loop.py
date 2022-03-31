import torch
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard import SummaryWriter
import time #Speed 


class TrainerConfig:
    # optimization parameters
    max_epochs = 4
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.95) #default (0.9, 0.999)
    grad_norm_clip = 1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs/'

    

#For DATALOADER
    batch_size = 32
    num_workers = 0 # for DataLoader
    lr_decay = False
    warmup_tokens = 375e6 # these two numbers come from the GPT-3 paper, but may not be good defaults elsewhere
    final_tokens = 260e9 # (at what point we reach 10% of original LR)

    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k,v)


class Trainer:
    def __init__(self, model, train_dataset, config):
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.reg_or_classify = 'classify'
        #Check Points Code go here - NOT IMPLEMENTED

        self.device = 'cpu'# if no GPU then it is cpu 
        if torch.cuda.is_available():
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            self.device = torch.cuda.current_device() # if there is GPU then use GPU 
            self.model = torch.nn.DataParallel(self.model).to(self.device) 
            # I think this is a combination of 2 lines of code: 
            # 1. self.model = torch.nn.DataParallel(self.model)
            # 2. self.model.to(device)
        
        
            self.device = torch.cuda.current_device()
            self.model = torch.nn.DataParallel(self.model).to(self.device)

        self.reg_or_classify = 'classify'


    def train(self):
        model, config = self.model, self.config

        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas)

        #no_decay = ["bias", "LayerNorm.weight"]
        #raw_model = model.module
        #optimizer = raw_model.configure_optimizers(config)

        #params_decay = [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)]
        #params_nodecay = [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)]
        #optim_groups = [
        #    {"params": params_decay, "weight_decay": config.weight_decay},
        #    {"params": params_nodecay, "weight_decay": 0.0},
        #    ]
        #if config.optimizer == 'adamw':
        #    optimizer = optim.AdamW(optim_groups, lr=config.learning_rate, betas=config.betas)


        """
        Mean Squared Error Loss:
            1. Difference between model's prediction and ground truth
            2. Square it
            3. Take the average
        Input: any number of dimensions.
        Target: same shape as the input.
        """
        #loss_function = torch.nn.MSELoss()
        
        if self.reg_or_classify=='classify':
            loss_function= torch.nn.CrossEntropyLoss()
        else :
            loss_function= torch.nn.MSELoss()
        

        
        print("before run epoch")
        def run_epoch():
            model.train
            data = self.train_dataset
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            losses = []
            writer = SummaryWriter(config.logdir)

            #Assuming progress bar is always TRUE
            pbar = tqdm(enumerate(loader), total=len(loader))
            last_time = time.monotonic()

            running_loss = 0.0

            for it , example in pbar:
                
                x = example[0].float()
                # GPU setting:  data to device
                x = x.to(self.device)
                
                
                y = torch.tensor(example[1]) #y = y.float() #y = example[1]
                # GPU setting:  data to device
                y = y.to(self.device)


                # forward the model
                with torch.set_grad_enabled(True):
                    logits = model(x)
                    #predictions = model(x)#Logits: output of the model
                        #print("Predictions", predictions)
                        #print("Outside: input size", x.size(),"output_size", predictions.size()) 
                            #Outside: input size torch.Size([5, 1, 100000]) output_size torch.Size([5, 4, 100000])
                    logits_length = logits.size()[1]
                    print("Length", logits_length) #Length 4

                    #predictions = predictions.flatten()
                    logits = logits.squeeze()
                    print("Logits", logits)
                    
                    print("y size: ",y.size())
                    b, _ , s = y.size()
                    #y = y[:, :,int(s/2 - length/2): int(s/2 + length/2)]
                    print("y new shape: ",y.size())

                    print("y view shape: ",y.view(b, s).size())
                    
                    
                    print("Calculating lossss")
                    loss = loss_function(logits, y.view(b, s))#(input,output)
                    
                    losses.append(loss.item()) #return this and plot it a some point at the end
                    print('Logits Size', logits.size())
                    print('y Size', y.size())

                    #Accuracy 
        
                    #The predictions right now are the logits (output of the mode)
                    #Convert the logits to actual predictions
                    #logits might have shape [B, L, C] [BarchSize, seq_lenght, NumberOFClases]
                    
                    
                    #logits HAVE shape [B, C, L] [BarchSize, NumberOFClases, seq_lenght]
                    #RESHAPE [BL, C] BUT IT IS DOING [BC, L] WHICH IS WRONG 
                    #torch.max(logits.view(-1, logits.size(-1)), -1)

                    B, L , C = logits.size()
                 
                    _ , actualpredictions = torch.max(logits.view(-1, -1), logits.size(-1))


                    # boolean vector when the level is not -100 
                    total = torch.sum(y.view(-1) != -100) 
                    print('total', total)


                    #actualpredictions = torch.reshape(actualpredictions, [y,4])
                    print('LOOK HERE')
                    print('actualpredictions size', actualpredictions.size())
                    print('actualpredictions size', actualpredictions.view(-1).size())

                    print('y size', y.view(b, s).size())
                    print('y size -1', y.view(-1).size())

 
                  



                    correct = (actualpredictions == y.view(-1)).sum()
                    accuracy = correct/ (total+0.0000001)
                    #Backprop and update the parameters
                    #Zero all of the gradients for the variables it will update
                    optimizer.zero_grad() #Should this be like this or model.zero_grad()

                    #BackwardPass: compute gradient of the loss with respect to model
                    loss.backward()

                    #gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)

                    optimizer.step()  #update the parameters

                    lr = config.learning_rate

                    #Speed 
                    current_time = time.monotonic()
                    delta_time = current_time - last_time
                    last_time = current_time


                    #Total Number of examples
                    #total = batch_size * (1.0/delta_time)


                    #TensorBoard
                    writer.add_scalar('Loss', loss, it)
                    writer.add_scalar('Learning Rate',lr, it)
                    writer.add_scalar('Iteration/second', 1.0/delta_time, it)
                    writer.add_scalar('Accuracy', accuracy, it)
                    #writer.add_scalar('Total#ofExamples', total, it)


                    #Returns the looses
                    running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                    pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. lr {lr:e}. running loss {running_loss:0.5f}. speed {1.0/delta_time:0.5f}. accuracy{accuracy:0.5f}")

        for epoch in range(config.max_epochs):
            run_epoch()
            
        
        # Eventually, final model 
        torch.save(model, 'trained_model/test_model_20line.model')
