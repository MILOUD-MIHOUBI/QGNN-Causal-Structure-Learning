import torch
import torch.nn as nn
from .quantum_encoder import QuantumTemporalEncoder


class TemporalQGNN(nn.Module):
    def __init__(self, num_vars, window_size=50, num_qubits=4, depth=3, hidden_dim=64):
        super().__init__()
        self.num_vars = num_vars

        self.encoder = QuantumTemporalEncoder(
            window_size=window_size,
            num_qubits=num_qubits,
            depth=depth
        )

        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * num_qubits, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, windows):
        H = [self.encoder(windows[i]) for i in range(self.num_vars)]
        H = torch.stack(H, dim=0)

        logits = torch.zeros(self.num_vars, self.num_vars)
        for i in range(self.num_vars):
            for j in range(self.num_vars):
                logits[i, j] = self.edge_mlp(torch.cat([H[i], H[j]]))
        return logits
