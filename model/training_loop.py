
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
from torch.utils.tensorboard import SummaryWriter





class TrainerConfig:
    # optimization parameters
    max_epochs = 1
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.95) #defaul (0.9, 0.999)
    grad_norm_clip = 1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights
    logdir = './runs' #DO WE NEED THIS? directory you will create data to visualize


#For DATALOADER
    batch_size = 1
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
        #Check Points Code go here - NOT IMPLEMENTED

        self.device = 'cpu'
        if torch.cuda.is_available():
            self.device = torch.cuda.current_device()
            self.model = torch.nn.DataParallel(self.model).to(self.device)

        self.reg_or_classify = 'classify'


    def train(self):
        model, config = self.model, self.config

        """
        #Link the optimizer to the model

        Adam Optimization Algorithm
        Tie together the loss function and model param by updating the model in response to the output of the loss
        line 85
        """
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
            #TENSORBOARD
            writer = SummaryWriter(config.logdir)
            #Assuming progress bar is always TRUE
            pbar = tqdm(enumerate(loader), total=len(loader))
            running_loss = 0.0

            for it , example in pbar:
                print("example len: ",len(example))
                print("example[0] len: ", len(example[0]))
                print("example[0][0] len: ",len(example[0][0]))
                print("example[0][0][0] len: ", len(example[0][0][0]))
                print("example[1] len: ",len(example[1]))
                print("example[1][0] len:",len(example[1][0]))
                x = example[0].float()
                x = x.to(self.device)
                # x = example[0].float()
                #print("example[1]: ",example[1])
                y = torch.tensor(example[1])
                y = y.float()
                y = y.to(self.device)
               # y = example[1]

                # place data on the correct device
                #x = x.to(self.device)
                #y = y.to(self.device)

                # forward the model
                with torch.set_grad_enabled(True):
                    #predictions = model(x)
                    predictions = model(x)#Logits: output of the model
                    length = predictions.size()[1]

                    #predictions = predictions.flatten()
                    predictions = predictions.squeeze()
                    print('predictions size: ',predictions.size())
                    #print('length: ',length)
                    print("y size: ",y.size())
                    b, s = y.size()
                    y = y[:, int(s/2 - length/2): int(s/2 + length/2)]
                    print("y new shape: ",y.size())

                    #loss_by_bp  = 0.5*torch.square(predictions - y)
                    #print("shape loss: ",loss_by_bp.shape())
                    #loss_by_pb = loss_by_bp.view(b, -1)
                    #print("shape loss: ",loss_by_bp.shape())

                    #loss = torch.mean(loss_by_bp)


                    loss = loss_function(predictions, y)#(input,output)
                    losses.append(loss.item()) #return this and plot it a some point at the end

                    #loss = loss.mean() # collapse all losses if they are scattered on multiple gpus

    #Backprop and update the parameters
                    #Zero all of the gradients for the variables it will update
                    optimizer.zero_grad() #Should this be like this or model.zero_grad()

                    #BackwardPass: compute gradient of the loss with respect to model
                    loss.backward()

                    #gradient clipping
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)

                    optimizer.step()  #update the parameters

                    lr = config.learning_rate

                    writer.add_scalar('Loss', loss, it)
                    writer.add_scalar('lr',lr, it)

                    #Returns the looses
                    running_loss += (loss.item() - running_loss)/min(it+1.0, 1000.0)
                    pbar.set_description(f"epoch {epoch+1} iter {it}: train loss {loss.item():.5f}. lr {lr:e}, running loss {running_loss:0.5f}")

        for epoch in range(config.max_epochs):
            run_epoch()

        torch.save(model, 'trained_model/test_model_20line.model')



