"""
A small convolutional network for reading the search map.

Each drone's view is an image (probability left, teammates, map edge),
so a CNN can spot patterns like "unsearched hot zone up and to the left,
and a teammate is already heading there" much faster than a plain
fully-connected network.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class GridCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, channels, size, features_dim=128):
        super().__init__(observation_space, features_dim)
        self.channels, self.size = channels, size
        self.cnn = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, stride=2), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, channels, size, size)).shape[1]
        self.head = nn.Sequential(nn.Linear(n, features_dim), nn.ReLU())

    def forward(self, obs):
        x = obs.view(-1, self.channels, self.size, self.size)
        return self.head(self.cnn(x))
