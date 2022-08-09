import torch
from torch.optim.optimizer import Optimizer

class AdamW_bias(Optimizer):
  def __init__(self, params, lr=1.0, betas=(0.9,0.999), weight_decay=0.01, use_norm_scaling=False):
    super(AdamW_bias, self).__init__(params, {'lr': lr, 'beta1': betas[0], 'beta2': betas[1], 'weight_decay': weight_decay})


    epsilon = 1e-8

    self.use_norm_scaling = use_norm_scaling

    for group in self.param_groups:
      for p in group['params']:
        ## YOUR CODE HERE ##



        state = self.state[p]
        state['step'] = 0
        state['v'] = torch.zeros_like(p, memory_format=torch.preserve_format)
        state['A'] = torch.zeros_like(p, memory_format=torch.preserve_format)


  @torch.no_grad()
  def step(self, closure=None):
    # in this class, and also usually in practice, closure will always be None.
    loss = None
    epsilon = 1e-8
    if closure is not None:
      with torch.enable_grad():
        loss = closure()
      
    ## YOUR CODE HERE ##

    for group in self.param_groups:
      # this lr value is set up by the base class constructor if the 'params'
      # argument to __init__ is a list.
      lr = group['lr']
      beta1 = group['beta1']
      beta2 = group['beta2']
      weight_decay = group['weight_decay']

      # it is common practice to call the model parameters p in code.
      # in class we follow more closely analytical conventions, in which the
      # parameters are often called w for weights.
      for p in group['params']:
        if p.grad is None:
          continue
        
        # Update the iteration counter (again, this is not actually used in this algorithm)
        state = self.state[p]
        state['step'] += 1

        state['v'].mul_(beta1).add_(p.grad, alpha=1.0-beta1)

        state['A'].mul_(beta2).addcmul_(p.grad, p.grad, value=1.0-beta2)

        lr_scaling = lr
        if self.use_norm_scaling:
          lr_scaling = lr * torch.norm(p)
        

        p.mul_(1.0- lr_scaling * weight_decay)

        denom = torch.sqrt(state['A']).add_(epsilon)

        # if self.use_norm_scaling:
        #   denom.div_(torch.norm(p))

        p.addcdiv_(state['v'], denom, value=-lr_scaling)
