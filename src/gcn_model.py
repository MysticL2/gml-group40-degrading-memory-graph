"""Two-layer GCN for classifying each memory's accessibility state."""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv

from gcn_data import NUM_NODE_FEATURES


class MemoryGCN(nn.Module):
    """Predict accessible, hard-to-reach, or lost for every memory node."""

    def __init__(
        self,
        input_dim=NUM_NODE_FEATURES,
        hidden_dim=64,
        num_classes=3,
        dropout=0.5,
    ):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or num_classes <= 0:
            raise ValueError("model dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index):
        """Return unnormalised class scores with shape [num_nodes, 3]."""
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    @torch.no_grad()
    def predict_proba(self, x, edge_index):
        """Return class probabilities while preserving the current train/eval mode."""
        was_training = self.training
        self.eval()
        probabilities = F.softmax(self(x, edge_index), dim=-1)
        self.train(was_training)
        return probabilities
