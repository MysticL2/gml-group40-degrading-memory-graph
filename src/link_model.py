"""Link scorer for task 2: how likely each healthy link still works after damage."""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import SAGEConv

from gcn_data import NUM_NODE_FEATURES
from link_data import NUM_LINK_FEATURES


class LinkScorer(nn.Module):
    """Score every healthy link with the chance that it still works.

    A two-layer GraphSAGE encoder of its own (not shared with the task 1 model) turns each
    memory into a vector. For a link between memories a and b, a small network reads
    ``[h_a * h_b, |h_a - h_b|, link features]``, which is the same when a and b swap places.
    """

    def __init__(
        self,
        input_dim=NUM_NODE_FEATURES,
        link_dim=NUM_LINK_FEATURES,
        hidden_dim=64,
        dropout=0.5,
    ):
        super().__init__()
        if input_dim <= 0 or link_dim < 0 or hidden_dim <= 0:
            raise ValueError("model dimensions must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim + link_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.dropout = dropout

    def encode(self, x, edge_index):
        """Return one vector per memory, shape [num_nodes, hidden_dim]."""
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

    def forward(self, x, edge_index, link_index, link_attr):
        """Return one unnormalised score per link, shape [num_links]."""
        h = self.encode(x, edge_index)
        # index_select, not h[link_index[0]]: on CPU the gradient of plain indexing sums repeated
        # memories in a different order each run, so results would not repeat exactly
        a, b = h.index_select(0, link_index[0]), h.index_select(0, link_index[1])
        pair = torch.cat((a * b, (a - b).abs(), link_attr), dim=1)
        return self.head(pair).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x, edge_index, link_index, link_attr):
        """Return the chance each link works, preserving the current train/eval mode."""
        was_training = self.training
        self.eval()
        probabilities = torch.sigmoid(self(x, edge_index, link_index, link_attr))
        self.train(was_training)
        return probabilities
