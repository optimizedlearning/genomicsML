
import torch
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader

class TrainerConfig:
    # optimization parameters
    max_epochs = 1
    batch_size = 1
    learning_rate = 3e-4
    betas = (0.9, 0.95)
    grad_norm_clip = 1.0
    #weight_decay = 0.1 # only applied on matmul weights
    # learning rate decay params: linear warmup followed by cosine decay to 10% of original
    lr_decay = False
    warmup_tokens = 375e6 # these two numbers come from the GPT-3 paper, but may not be good defaults elsewhere
    final_tokens = 260e9 # (at what point we reach 10% of original LR)
    # checkpoint settings
    #ckpt_path = None
    num_workers = 0 # for DataLoader

    def __init__(self, **kwargs):
        for k,v in kwargs.items():
            setattr(self, k,v)


class Trainer: 
    def __init__(self, model, train_dataset, config):
        self.model = model
        self.train_dataset = train_dataset
        #self.test_dataset = test_dataset
    
        #Check Points Code go here - NOT IMPLEMENTED
    def train(self, progress_bar=True):
        model, config = self.model, self.config
        optimizer = optim.AdamW(lr=config.learning_rate, betas=config.betas)

        def run_epoch(split):
            model = model.train
            data = self.train_dataset
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            losses = []
            pbar = tqdm(enumerate(loader), total=len(loader)) 
            running_loss = 0.0
            for it, (x) in pbar:

                # place data on the correct device
                x = x.to(self.device)
                #y = y.to(self.device)

                # forward the model
                with torch.set_grad_enabled(model):
                    logits= model(x)
                    loss = loss.mean() # collapse all losses if they are scattered on multiple gpus
                    losses.append(loss.item())

                    # backprop and update the parameters
                    model.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
                    optimizer.step()
