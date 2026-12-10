import torch
import pandas as pd
import numpy as np
import time
import os

from src.models.temporal_qgnn import TemporalQGNN
from src.evaluation.metrics import compute_metrics, confusion_matrix
from src.evaluation.plots import (
    plot_adjacency_matrices,
    plot_graphs_side_by_side,
    plot_quantum_measurements,
    plot_confusion_matrix
)
from src.utils.io import save_quantum_circuit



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
    Train TemporalQGNN on a single fMRI dataset.

    Assumes:
      - timeseries_csv: T x N (rows=time, cols=brain regions)
      - adjacency_csv : N x N directed causal adjacency matrix
    """

    os.makedirs(output_dir, exist_ok=True)

    # =====================
    # Load data
    # =====================
    data = pd.read_csv(timeseries_csv, header=None).values
    adj = pd.read_csv(adjacency_csv, header=None).values.astype(float)
    T, N = data.shape

    # =====================
    # Build windows
    # =====================
    windows = []
    for i in range(N):
        series = data[:, i]

        # Keep last window_size points
        if len(series) < window_size:
            pad_len = window_size - len(series)
            series = np.pad(series, (pad_len, 0), mode="edge")
        else:
            series = series[-window_size:]

        # Normalize → clip → map to angles
        series = (series - series.mean()) / (series.std() + 1e-8)
        series = np.clip(series, -3, 3)
        series = (series / 3.0) * np.pi

        windows.append(series)

    windows = torch.tensor(np.array(windows), dtype=torch.float32)
    y_true = torch.tensor(adj, dtype=torch.float32)

    # =====================
    # Model
    # =====================
    model = TemporalQGNN(
        num_vars=N,
        window_size=window_size,
        num_qubits=num_qubits,
        depth=depth
    )

    # Class imbalance (important in sparse brain graphs)
    num_pos = adj.sum()
    num_total = adj.size
    num_neg = num_total - num_pos
    pos_weight = torch.tensor(num_neg / (num_pos + 1e-8), dtype=torch.float32)

    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # =====================
    # Training
    # =====================
    print("\nStarting fMRI training...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(windows)
        loss = loss_fn(logits, y_true)
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch:3d} | Loss = {loss.item():.6f}")

    training_time = time.time() - start_time
    print(f"\nTraining time: {training_time:.2f}s")

    # =====================
    # Evaluation
    # =====================
    model.eval()
    with torch.no_grad():
        logits = model(windows)
        probs = torch.sigmoid(logits).numpy()

    pred_bin = (probs >= threshold).astype(float)

    #metrics = compute_metrics(
    #    adj.flatten(),
    #    pred_bin.flatten()
    #)

    gt_flat = adj.flatten()
    pred_flat = pred_bin.flatten()
    metrics = compute_metrics(gt_flat, pred_flat)
    cm = confusion_matrix(gt_flat, pred_flat)

    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        f.write("=== Metrics ===\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

        f.write("\n=== Confusion Matrix ===\n")
        f.write("TN FP\n")
        f.write(f"{cm[0,0]} {cm[0,1]}\n")
        f.write("FN TP\n")
        f.write(f"{cm[1,0]} {cm[1,1]}\n")
        f.write(f"\ntraining_time_seconds: {training_time}\n")


    plot_confusion_matrix(cm, output_dir)



    print("\n===== FINAL METRICS =====")
    for k, v in metrics.items():
        print(f"{k:10s}: {v:.4f}")

    # =====================
    # Save results
    # =====================
    np.savetxt(
        os.path.join(output_dir, "adjacency_gt.csv"),
        adj, delimiter=",", fmt="%.0f"
    )
    np.savetxt(
        os.path.join(output_dir, "adjacency_pred_probs.csv"),
        probs, delimiter=",", fmt="%.6f"
    )
    np.savetxt(
        os.path.join(output_dir, "adjacency_pred_bin.csv"),
        pred_bin, delimiter=",", fmt="%.0f"
    )

    plot_adjacency_matrices(adj, probs, output_dir)
    plot_graphs_side_by_side(adj, pred_bin, output_dir)
    plot_quantum_measurements(model, windows, output_dir)
    save_quantum_circuit(model, output_dir)

    with open(os.path.join(output_dir, "metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write(f"training_time_seconds: {training_time}\n")

    print(f"\nResults saved in: {output_dir}")

if __name__ == "__main__":
    # 🔥 TEMPORARY SMOKE TEST — REMOVE LATER 🔥

    timeseries_csv =  "/Users/mohamedsaoudi/Desktop/stage/Temporal-QGNN/datasets/FMRI/Dataset_FMRI/timeseries3.csv"
    adjacency_csv  = "/Users/mohamedsaoudi/Desktop/stage/Temporal-QGNN/datasets/FMRI/Treated_Ground_Truth/sim3/adjacency_matrix.csv"
    output_dir     = "/Users/mohamedsaoudi/Desktop/stage/Temporal-QGNN/crash-test3"

    train_single_fmri_dataset(
        timeseries_csv=timeseries_csv,
        adjacency_csv=adjacency_csv,
        output_dir=output_dir,
        window_size=50,   
        num_qubits=4,
        depth=3,
        epochs=3,
        lr=0.03,
        threshold=0.5
    )
