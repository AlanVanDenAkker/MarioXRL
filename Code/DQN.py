import os

import torch
from torch import nn
import numpy as np

class AgentNN(nn.Module):
    def __init__(self, input_shape, num_actions, freeze=False):
        super(AgentNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.LeakyReLU(negative_slope=0.01)
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.fc_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU()
        )

        self.network = nn.Sequential(
            self.conv_layers,
            self.fc_encoder,
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

        if freeze:
            self._freeze()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)


    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def _freeze(self):
        for param in self.network.parameters():
            param.requires_grad = False

    def forward(self, s):
        return self.network(s)

    def numel(self):
        return sum(p.numel() for p in self.parameters())


class Surrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(15 * 10 * 10, 64),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(64, 7)
        )

    def forward(self, x):
        return self.fc(x)

class MarioEncoder(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.LeakyReLU(negative_slope=0.01),
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc(x)
        return x

    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))


