"""
contains code for modeling sequences
"""



import torch


class SimpleModel(torch.nn.Module):
  def __init__(self, inputs=4, output_classes):
    super().__init__()
    # inputs should be BxKx4, outputs have 100 tracks
    self.linear = torch.nn.Linear(inputs, output_classes)

  def forward(self, x):
    return self.linear(x)


