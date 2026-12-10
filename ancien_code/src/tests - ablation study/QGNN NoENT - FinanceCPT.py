import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

import torch
import torch.nn as nn
import torch.optim as optim

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
from qiskit.visualization import circuit_drawer


# ============================================================
# 1. Quantum Temporal Encoder
# ============================================================

class QuantumTemporalEncoder(nn.Module):
    """
    Takes a time-window of shape (L,)
    Outputs an embedding of dimension = num_qubits
    """
    def __init__(self, window_size=50, num_qubits=4, depth=3):
        super().__init__()
        self.window_size = window_size
        self.num_qubits = num_qubits

        # Parameters for angle embedding
        x = ParameterVector("x", window_size)

        # Trainable parameters
        theta = ParameterVector("θ", depth * num_qubits * 3)

        qc = QuantumCircuit(num_qubits, name="TemporalEncoder")

        # ----- Angle embedding -----
        per_q = int(np.ceil(window_size / num_qubits))
        idx = 0
        for q in range(num_qubits):
            for _ in range(per_q):
                if idx >= window_size:
                    break
                qc.ry(x[idx], q)
                idx += 1
        qc.barrier()

        # ----- Processing layers -----
        idx = 0
        for d in range(depth):
            for q in range(num_qubits):
                qc.ry(theta[idx], q); idx += 1
                qc.rz(theta[idx], q); idx += 1
                qc.rx(theta[idx], q); idx += 1

            qc.barrier()   #QGNN NO ENTANGLEMENT

        # Observables = Z on each qubit
        observables = []
        for q in range(num_qubits):
            pauli = ['I'] * num_qubits
            pauli[q] = 'Z'
            pauli = ''.join(reversed(pauli))
            observables.append(SparsePauliOp(pauli))

        qnn = EstimatorQNN(
            circuit=qc,
            observables=observables,
            input_params=list(x),
            weight_params=list(theta)
        )

        self.connector = TorchConnector(qnn)

    def forward(self, window):
        if window.dim() == 1:
            window = window.unsqueeze(0)
        out = self.connector(window)
        return out.squeeze(0)


# ============================================================
# 2. Temporal QGNN
# ============================================================

class TemporalQGNN(nn.Module):
    def __init__(self,
                 num_vars,
                 window_size=50,
                 num_qubits=4,
                 depth=3,
                 hidden_dim=64):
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

        #self.edge_mlp = nn.Linear(2 * num_qubits, 1) # <- for ablation study


    def forward(self, windows):
        H = []
        for i in range(self.num_vars):
            H.append(self.encoder(windows[i]))
        H = torch.stack(H, dim=0)

        logits = torch.zeros(self.num_vars, self.num_vars, dtype=torch.float32)
        for i in range(self.num_vars):
            for j in range(self.num_vars):
                pair = torch.cat([H[i], H[j]], dim=0)
                logits[i, j] = self.edge_mlp(pair)

        return logits


# ============================================================
# 3. Metrics + plotting
# ============================================================

def compute_metrics(gt, pred_bin):
    tp = np.sum((gt == 1) & (pred_bin == 1))
    tn = np.sum((gt == 0) & (pred_bin == 0))
    fp = np.sum((gt == 0) & (pred_bin == 1))
    fn = np.sum((gt == 1) & (pred_bin == 0))

    eps = 1e-10
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + eps)

    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall,
            "accuracy": accuracy, "f1": f1}


def plot_adjacency_matrices(adj_gt, adj_pred, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.title("GT adjacency")
    plt.imshow(adj_gt, cmap="Blues", vmin=0, vmax=1)

    plt.subplot(1, 3, 2)
    plt.title("Predicted probs")
    plt.imshow(adj_pred, cmap="Reds", vmin=0, vmax=1)

    plt.subplot(1, 3, 3)
    plt.title("|GT - Pred|")
    plt.imshow(np.abs(adj_gt - adj_pred), cmap="Purples", vmin=0, vmax=1)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "adjacency_comparison.png"))
    plt.close()


def plot_graphs_side_by_side(adj_gt_bin, adj_pred_bin, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    num_vars = adj_gt_bin.shape[0]
    G_gt, G_pred = nx.DiGraph(), nx.DiGraph()
    G_gt.add_nodes_from(range(num_vars))
    G_pred.add_nodes_from(range(num_vars))

    for i in range(num_vars):
        for j in range(num_vars):
            if adj_gt_bin[i, j] == 1: G_gt.add_edge(i, j)
            if adj_pred_bin[i, j] == 1: G_pred.add_edge(i, j)

    pos = nx.spring_layout(G_gt, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    nx.draw(G_gt, pos, with_labels=True, node_color="lightblue", arrows=True, ax=axes[0])
    axes[0].set_title("Ground Truth")

    nx.draw(G_pred, pos, with_labels=True, node_color="salmon", arrows=True, ax=axes[1])
    axes[1].set_title("Predicted")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "graph_comparison.png"))
    plt.close()


# ============================================================
# Save the quantum circuit
# ============================================================


from qiskit.visualization import circuit_drawer

def save_quantum_circuit(model, output_dir):
    """
    Extract and save the quantum circuit from the TemporalQGNN model.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "quantum_circuit.png")

    connector = model.encoder.connector


    if hasattr(connector, "_neural_network"):
        qnn = connector._neural_network
        try:
            qc = qnn.circuit
            from qiskit.visualization import circuit_drawer
            circuit_drawer(
                qc,
                output="mpl",
                filename=save_path,
                scale=0.8,
                fold=30
            )
            print(f"Quantum circuit saved at: {save_path}")
            return
        except Exception as e:
            print(f"ERROR: Could not draw circuit: {e}")
            return

    print("ERROR: No usable QNN found in connector (_neural_network missing).")


# ============================================================
# 4. Train on SINGLE FINANCE dataset
# ============================================================

def train_single_finance_dataset(
    timeseries_csv,
    adjacency_csv,
    output_dir,
    window_size=50,
    num_qubits=4,
    depth=3,
    epochs=70,
    lr=0.03,
    threshold=0.5
):

    os.makedirs(output_dir, exist_ok=True)

    # ----- Load -----
    df = pd.read_csv(timeseries_csv, header=None)
    data = df.values
    T, N = data.shape

    adj_gt = pd.read_csv(adjacency_csv, header=None).values.astype(float)

    # ----- Build windows -----
    windows = []
    for v in range(N):
        series = data[:, v]

        if len(series) < window_size:
            pad_len = window_size - len(series)
            series = np.pad(series, (pad_len, 0), mode='edge')
        else:
            series = series[-window_size:]

        series = (series - series.mean()) / (series.std() + 1e-8)
        series = np.clip(series, -3, 3)
        series = (series / 3.0) * np.pi

        windows.append(series)

    windows = torch.tensor(windows, dtype=torch.float32)
    y_true = torch.tensor(adj_gt, dtype=torch.float32)

    # ----- Model -----
    model = TemporalQGNN(
        num_vars=N,
        window_size=window_size,
        num_qubits=num_qubits,
        depth=depth,
        hidden_dim=64
    )

    num_pos = adj_gt.sum()
    num_total = adj_gt.size
    num_neg = num_total - num_pos

    pos_weight = torch.tensor(num_neg / (num_pos + 1e-8), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ----- Training -----
    start_time = time.time()
    print("\nStarting training...")

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(windows)
        loss = loss_fn(logits, y_true)

        loss.backward()
        optimizer.step()

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"Epoch {epoch:3d} | Loss = {loss.item():.6f}")

    end_time = time.time()
    training_time = end_time - start_time
    print(f"\nTraining time: {training_time:.2f} seconds\n")

    # ----- Evaluation -----
    model.eval()
    with torch.no_grad():
        logits = model(windows)
        probs = torch.sigmoid(logits).numpy()

    adj_pred_probs = probs
    adj_pred_bin = (probs >= threshold).astype(float)
    adj_gt_bin = adj_gt.astype(float)

    # Metrics
    metrics = compute_metrics(adj_gt_bin.reshape(-1),
                              adj_pred_bin.reshape(-1))

    print("===== FINAL METRICS =====")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")

    # ----- Save results -----
    np.savetxt(os.path.join(output_dir, "adjacency_gt.csv"),
               adj_gt, delimiter=",", fmt="%.0f")
    np.savetxt(os.path.join(output_dir, "adjacency_pred_probs.csv"),
               adj_pred_probs, delimiter=",", fmt="%.6f")
    np.savetxt(os.path.join(output_dir, "adjacency_pred_bin.csv"),
               adj_pred_bin, delimiter=",", fmt="%.0f")

    plot_adjacency_matrices(adj_gt_bin, adj_pred_probs, output_dir)
    plot_graphs_side_by_side(adj_gt_bin, adj_pred_bin, output_dir)

    #print("\n--- TorchConnector attributes ---")
    #print(dir(model.encoder.connector))
    #print("---------------------------------\n")


    # Save circuit
    save_quantum_circuit(model, output_dir)

    # Save metrics + training time
    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write(f"training_time_seconds: {training_time}\n")

    print(f"\nResults saved in: {output_dir}")


# ============================================================
# 5. Main
# ============================================================

if __name__ == "__main__":
    timeseries_csv = "/Users/mohamedsaoudi/Desktop/stage/Implementation2/FinanceCPT/returns/random-rels_20_1A_returns30007000.csv"
    adjacency_csv = "/Users/mohamedsaoudi/Desktop/stage/Implementation2/FinanceCPT/Treated_Ground_Truth/random-rels_20_1A_returns30007000/adjacency_matrix.csv"
    output_dir    = "/Users/mohamedsaoudi/Desktop/stage/Implementation2/code/Resultats_Finance/random/qgnn_20_1A_30007000"

    train_single_finance_dataset(
        timeseries_csv=timeseries_csv,
        adjacency_csv=adjacency_csv,
        output_dir=output_dir,
        window_size=50,
        num_qubits=4,
        depth=3,
        epochs=70,
        lr=0.03,
        threshold=0.5
    )
