"""Historical Transformer architecture and lazy neural sequence dataset."""
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset


class NeuralSequences(Dataset):
    def __init__(self, features, positions, targets, seq_len=100):
        self.features = np.asarray(features, dtype=np.float32)
        self.positions = np.asarray(positions, dtype=np.float32)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        t = int(self.targets[index])
        return (torch.from_numpy(self.features[t-self.seq_len:t]),
                torch.from_numpy(self.positions[t]))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model=64, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(max_len).unsqueeze(1)
        divisor = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.) / d_model))
        pe[:, 0::2] = torch.sin(position * divisor)
        pe[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TimeSeriesTransformer(nn.Module):
    def __init__(self, feature_dim=32):
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, 64)
        self.pos_encoder = PositionalEncoding(64)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.regressor = nn.Linear(64, 2)

    def forward(self, src):
        x = self.pos_encoder(self.input_proj(src))
        x = self.transformer_encoder(x.permute(1, 0, 2))
        return self.regressor(x[-1])
