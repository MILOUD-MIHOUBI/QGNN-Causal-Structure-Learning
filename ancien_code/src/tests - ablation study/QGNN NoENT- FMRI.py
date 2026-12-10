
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

from qiskit.primitives import Estimator
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
from qiskit.quantum_info import Pauli
from qiskit.quantum_info import Statevector

# ============================================================
# 1. Quantum Temporal Encoder
#    - takes a 1D time window (length L)
#    - outputs a vector of size num_qubits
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
        # Pack window into qubits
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
            # Local rotations
            for q in range(num_qubits):
                qc.ry(theta[idx], q); idx += 1
                qc.rz(theta[idx], q); idx += 1
                qc.rx(theta[idx], q); idx += 1

            qc.barrier()  #QGNN NO ENTANGLEMENT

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
        out = self.connector(window)  # (batch, num_qubits)
        return out.squeeze(0)         # (num_qubits,)

# ============================================================
# 2. Temporal QGNN for a single dataset
#    - uses QuantumTemporalEncoder per node
#    - classical MLP on concatenated embeddings for edges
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
            nn.Linear(hidden_dim, 1)   # logits
        )

        #self.edge_mlp = nn.Linear(2 * num_qubits, 1) # <- for ablation study


    def forward(self, windows):
        """
        windows: tensor of shape (num_vars, window_size)
        returns: logits of shape (num_vars, num_vars)
        """
        H = []
        for i in range(self.num_vars):
            h_i = self.encoder(windows[i])  # (num_qubits,)
            H.append(h_i)
        H = torch.stack(H, dim=0)  # (num_vars, num_qubits)

        logits = torch.zeros(self.num_vars, self.num_vars, dtype=torch.float32)
        for i in range(self.num_vars):
            for j in range(self.num_vars):
                pair = torch.cat([H[i], H[j]], dim=0)  # (2 * num_qubits,)
                logits[i, j] = self.edge_mlp(pair)
        return logits


# ============================================================
# 3. Metrics + simple plotting helpers
# ============================================================

def compute_metrics(gt, pred_bin):
    """
    gt, pred_bin: 1D arrays of 0/1
    """
    tp = np.sum((gt == 1) & (pred_bin == 1))
    tn = np.sum((gt == 0) & (pred_bin == 0))
    fp = np.sum((gt == 0) & (pred_bin == 1))
    fn = np.sum((gt == 1) & (pred_bin == 0))

    eps = 1e-10
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + eps)

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1
    }


def plot_adjacency_matrices(adj_gt, adj_pred, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.title("GT adjacency")
    plt.imshow(adj_gt, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(1, 3, 2)
    plt.title("Predicted probs")
    plt.imshow(adj_pred, cmap="Reds", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(1, 3, 3)
    plt.title("|GT - Pred|")
    diff = np.abs(adj_gt - adj_pred)
    plt.imshow(diff, cmap="Purples", vmin=0, vmax=1)
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "adjacency_comparison.png"), dpi=150)
    plt.close()


def plot_graphs_side_by_side(adj_gt_bin, adj_pred_bin, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    num_vars = adj_gt_bin.shape[0]
    G_gt = nx.DiGraph()
    G_pred = nx.DiGraph()
    G_gt.add_nodes_from(range(num_vars))
    G_pred.add_nodes_from(range(num_vars))

    for i in range(num_vars):
        for j in range(num_vars):
            if adj_gt_bin[i, j] == 1:
                G_gt.add_edge(i, j)
            if adj_pred_bin[i, j] == 1:
                G_pred.add_edge(i, j)

    pos = nx.spring_layout(G_gt, seed=42)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    nx.draw(G_gt, pos,
            with_labels=True,
            node_color="lightblue",
            edge_color="black",
            arrows=True,
            ax=axes[0])
    axes[0].set_title("Ground Truth")

    nx.draw(G_pred, pos,
            with_labels=True,
            node_color="salmon",
            edge_color="black",
            arrows=True,
            ax=axes[1])
    axes[1].set_title("Predicted")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "graph_comparison.png"), dpi=150)
    plt.close()


# ============================================================
# 4. Save the quantum circuit (same trick that worked before)
# ============================================================

def save_quantum_circuit(model, output_dir):
    """
    Extract and save the quantum circuit from TemporalQGNN model.
    """
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "quantum_circuit.png")

    connector = model.encoder.connector

    
    qnn = getattr(connector, "_neural_network", None)
    if qnn is None:
        print("ERROR: No usable QNN found in connector (_neural_network missing).")
        return

    try:
        qc = qnn.circuit
        circuit_drawer(
            qc,
            output="mpl",
            filename=save_path,
            scale=0.8,
            fold=30
        )
        print(f"Quantum circuit saved at: {save_path}")
    except Exception as e:
        print(f"ERROR: Could not draw circuit: {e}")


###########measurements##################

def plot_quantum_measurements(model, windows, output_dir):
    """
    Plot expectation values of Z for each qubit in the trained encoder.
    """
    import seaborn as sns
    import matplotlib.pyplot as plt

    model.eval()
    with torch.no_grad():
        qubit_outputs = []
        for i in range(windows.shape[0]):
            h_i = model.encoder(windows[i])  # (num_qubits,)
            qubit_outputs.append(h_i.numpy())
    
    qubit_outputs = np.stack(qubit_outputs, axis=0)  # (num_nodes, num_qubits)

    plt.figure(figsize=(6, 4))
    sns.heatmap(qubit_outputs, annot=True, cmap="coolwarm",
                cbar_kws={'label': 'Expectation ⟨Z⟩'})
    plt.xlabel("Qubit")
    plt.ylabel("Node")
    plt.title("Learned Quantum State - Qubit Measurements")
    os.makedirs(output_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "quantum_measurements.png"), dpi=150)
    plt.close()
    print(f"Quantum measurement figure saved at: {output_dir}/quantum_measurements.png")



# ============================================================
# 5. Train on a SINGLE FMRI dataset
# ============================================================

def train_single_fmri_dataset(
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
    """
    Train TemporalQGNN on one FMRI dataset (one brain network).

    Assumes:
      - timeseries_csv: T x N (rows=time, cols=regions)
      - adjacency_csv : N x N adjacency matrix (0/1)
    """

    os.makedirs(output_dir, exist_ok=True)

    # ----- Load data -----
    df = pd.read_csv(timeseries_csv, header=None)
    data = df.values          # shape (T, N)
    T, N = data.shape

    adj_gt = pd.read_csv(adjacency_csv, header=None).values.astype(float)
    assert adj_gt.shape == (N, N), "Adjacency must be N x N"

    # ----- Build windows (last window_size points per node) -----
    windows_list = []
    for v in range(N):
        series = data[:, v]

        if len(series) < window_size:
            pad_len = window_size - len(series)
            series = np.pad(series, (pad_len, 0), mode="edge")
        else:
            series = series[-window_size:]

        # normalize & map to angles
        series = (series - series.mean()) / (series.std() + 1e-8)
        series = np.clip(series, -3, 3)
        series = (series / 3.0) * np.pi

        windows_list.append(series)

    windows_np = np.stack(windows_list, axis=0)      # (N, window_size)
    windows = torch.tensor(windows_np, dtype=torch.float32)
    y_true = torch.tensor(adj_gt, dtype=torch.float32)

    # ----- Build model -----
    model = TemporalQGNN(
        num_vars=N,
        window_size=window_size,
        num_qubits=num_qubits,
        depth=depth,
        hidden_dim=64
    )

    # class imbalance
    num_pos = float(adj_gt.sum())
    num_total = float(adj_gt.size)
    num_neg = num_total - num_pos
    pos_weight = torch.tensor(num_neg / (num_pos + 1e-8), dtype=torch.float32)

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # ----- Training -----
    print("\nStarting training...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        logits = model(windows)     # (N, N)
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
    adj_pred_bin = (adj_pred_probs >= threshold).astype(float)
    adj_gt_bin = adj_gt.astype(float)

    metrics = compute_metrics(adj_gt_bin.reshape(-1),
                              adj_pred_bin.reshape(-1))

    print("===== FINAL METRICS =====")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:10s}: {v:.4f}")
        else:
            print(f"{k:10s}: {v}")

    # ----- Save outputs -----
    np.savetxt(os.path.join(output_dir, "adjacency_gt.csv"),
               adj_gt, delimiter=",", fmt="%.0f")
    np.savetxt(os.path.join(output_dir, "adjacency_pred_probs.csv"),
               adj_pred_probs, delimiter=",", fmt="%.6f")
    np.savetxt(os.path.join(output_dir, "adjacency_pred_bin.csv"),
               adj_pred_bin, delimiter=",", fmt="%.0f")

    plot_adjacency_matrices(adj_gt_bin, adj_pred_probs, output_dir)
    plot_graphs_side_by_side(adj_gt_bin, adj_pred_bin, output_dir)

    # Save circuit
    save_quantum_circuit(model, output_dir)

    # Save metrics + training time
    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write(f"training_time_seconds: {training_time}\n")

    print(f"\nResults saved in: {output_dir}")

    # ===== SAVE CIRCUIT + TRAINED PARAMETERS =====
    connector = model.encoder.connector
    qnn = connector._neural_network

    from qiskit.qasm2 import dumps  

    # Save circuit to QASM2
    qasm_path = os.path.join(output_dir, "encoder_circuit.qasm")
    with open(qasm_path, "w") as f:
        f.write(dumps(qnn.circuit))

    print(f"Saved QASM circuit at: {qasm_path}")


    np.save(os.path.join(output_dir, "trained_weights.npy"),
            connector._weights.detach().numpy())

    np.save(os.path.join(output_dir, "example_window.npy"),
            windows[0].detach().numpy())

    print("Saved circuit + weights + example window!")


    # After evaluation and plotting adjacency matrices
    plot_quantum_measurements(model, windows, output_dir)



    





# ============================================================
# 6. Main entry point 
# ============================================================

if __name__ == "__main__":
    timeseries_csv = (
        "/Users/mohamedsaoudi/Desktop/stage/Implementation2/"
        "dataset3/Dataset_FMRI/timeseries3.csv"
    )
    adjacency_csv = (
        "/Users/mohamedsaoudi/Desktop/stage/Implementation2/"
        "dataset3/Treated_Ground_Truth2/sim3/adjacency_matrix.csv"
    )
    output_dir = (
        "/Users/mohamedsaoudi/Desktop/stage/Implementation2/"
        "code/Resultats_FMRI/f_model/random/test"
    )

    train_single_fmri_dataset(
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

   