import os
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns


def plot_adjacency_matrices(gt, pred, out_dir):
    """
    Plot ground-truth, predicted, and absolute difference adjacency matrices.
    """
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(10, 4))
    for i, (mat, title) in enumerate(
        [(gt, "GT"), (pred, "Predicted"), (np.abs(gt - pred), "|GT - Pred|")]
    ):
        plt.subplot(1, 3, i + 1)
        plt.imshow(mat, vmin=0, vmax=1)
        plt.title(title)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "adjacency_comparison.png"))
    plt.close()


def plot_graphs_side_by_side(gt, pred, out_dir):
    """
    Plot ground-truth and predicted causal graphs side by side.
    """
    os.makedirs(out_dir, exist_ok=True)
    G1, G2 = nx.DiGraph(), nx.DiGraph()
    n = gt.shape[0]
    G1.add_nodes_from(range(n))
    G2.add_nodes_from(range(n))

    for i in range(n):
        for j in range(n):
            if gt[i, j]: G1.add_edge(i, j)
            if pred[i, j]: G2.add_edge(i, j)

    pos = nx.spring_layout(G1, seed=42)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    nx.draw(G1, pos, with_labels=True, ax=ax[0])
    nx.draw(G2, pos, with_labels=True, ax=ax[1])
    ax[0].set_title("Ground Truth")
    ax[1].set_title("Predicted")
    plt.savefig(os.path.join(out_dir, "graph_comparison.png"))
    plt.close()


def plot_quantum_measurements(model, windows, out_dir):
    """
    Visualize learned quantum measurements for each node.
    """
    os.makedirs(out_dir, exist_ok=True)
    values = [model.encoder(w).detach().numpy() for w in windows]
    sns.heatmap(values, cmap="coolwarm")
    plt.savefig(os.path.join(out_dir, "quantum_measurements.png"))
    plt.close()

def plot_confusion_matrix(cm, out_dir):
    """
    cm: 2x2 confusion matrix
    """
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(4, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["GT 0", "GT 1"]
    )
    plt.xlabel("Prediction")
    plt.ylabel("Ground Truth")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
