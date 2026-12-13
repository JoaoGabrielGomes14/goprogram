import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(36,64,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(64,64,kernel_size=3,padding=1)
        self.conv3 = nn.Conv2d(64,64,kernel_size=3,padding=1)
        self.conv4 = nn.Conv2d(64,64,kernel_size=3,padding=1)

        self.out = nn.Conv2d(64,2,kernel_size=1)
        self.policy_linear = nn.Linear(2 * 361,362)

        self.value_conv = nn.Conv2d(64,1,kernel_size=1)
        self.value_linear = nn.Linear(361,256)
        self.value_out = nn.Linear(256,1)
        
    def forward(self,x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))

        policy = F.relu(self.out(x))
        policy = policy.flatten(1)
        policy_logits = self.policy_linear(policy)

        value = F.relu(self.value_conv(x))
        value = value.flatten(1)
        value = F.relu(self.value_linear(value))
        value_logit = self.value_out(value)
      
        return policy_logits,value_logit