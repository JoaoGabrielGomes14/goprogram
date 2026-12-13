import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self,channels:int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels,channels,kernel_size=3,padding=1,bias=False)
        self.batch_norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels,channels,kernel_size=3,padding=1,bias=False)
        self.batch_norm2 = nn.BatchNorm2d(channels)

    def forward(self,x):
        original = x
        x = F.relu(self.batch_norm1(self.conv1(x)))
        x = self.batch_norm2(self.conv2(x))
        x = x + original
        x = F.relu(x)
        return x


class CNN(nn.Module):
    def __init__(self,amount_blocks:int = 10,channels:int = 128):
        super().__init__()
        self.input_conv = nn.Conv2d(36,channels,kernel_size=3,padding=1,bias=False)
        self.input_batch_norm = nn.BatchNorm2d(channels)

        self.blocks = nn.ModuleList()
        for block_number in range(amount_blocks):
            self.blocks.append(ResidualBlock(channels))

        self.policy_conv = nn.Conv2d(channels,2,kernel_size=1,bias=False)
        self.policy_batch_norm = nn.BatchNorm2d(2)
        self.policy_linear = nn.Linear(2 * 361,362)

        self.value_conv = nn.Conv2d(channels,1,kernel_size=1,bias=False)
        self.value_batch_norm = nn.BatchNorm2d(1)
        self.value_linear = nn.Linear(361,256)
        self.value_out = nn.Linear(256,1)

    def forward(self,x):
        x = F.relu(self.input_batch_norm(self.input_conv(x)))
        for block in self.blocks:
            x = block(x)

        policy = F.relu(self.policy_batch_norm(self.policy_conv(x)))
        policy = policy.flatten(1)
        policy_logits = self.policy_linear(policy)

        value = F.relu(self.value_batch_norm(self.value_conv(x)))
        value = value.flatten(1)
        value = F.relu(self.value_linear(value))
        value_logit = self.value_out(value)

        return policy_logits,value_logit