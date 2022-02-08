import torch
from tqdm import tqdm
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader
import pickle

class TrainerConfig:
    # optimization parameters
    max_epochs = 1
    learning_rate = 3e-4 #default: 1e-3
    betas = (0.9, 0.95) #defaul (0.9, 0.999)
    grad_norm_clip = 1.0
    optimizer = 'adamw'
    weight_decay = 0.1 # only applied on matmul weights



#For DATALOADER
    batch_size = 25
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

        self.device = 'cpu'# if no GPU then it is cpu 
        if torch.cuda.is_available():
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            self.device = torch.cuda.current_device() # if there is GPU then use GPU 
            self.model = torch.nn.DataParallel(self.model).to(self.device) 
            


    def train(self):
        model, config = self.model, self.config

        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=config.betas)

        

        
        loss_function = torch.nn.MSELoss()
        print("before run epoch")
        def run_epoch():
            model.train
            data = self.train_dataset
            loader = DataLoader(data, batch_size=config.batch_size, num_workers=config.num_workers)

            losses = []
            #Assuming progress bar is always TRUE
            pbar = tqdm(enumerate(loader), total=len(loader))
            running_loss = 0.0

            for it , example in pbar:
                
                
                x = example[0]
                x = x.float()
                
                # GPU setting:  data to device
                #x = x.to(self.device)
                # x = example[0].float()
                #print("hey in training loop x" , x)
                

                y = example[1]
                #y = y.float()
                #print("hey in training loop y" , y)
                # GPU setting:  data to device
                #y = y.to(self.device)

                t = example[2]
                #t = t.float()
                

                with open('100k_line_100k_len.pickle', 'ab') as f:
                    pickle.dump([x,y,t], f)
                    #print("hey in training loop " , [x,y,t])
                '''
                try:
                    output_file = open('stored_dictionary_values.txt', 'wt')
                    output_file.write([x,y,t])
                    output_file.close()
                except:
                    print("Unable to write to file")
                '''

                
        for epoch in range(config.max_epochs):
            run_epoch()


