import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ====== CONFIG ======
root_dir = "..." #path to the folder with individual results
output_dir = "..." #path to the output folder
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, "agg_metrics_fmri.txt")
confusion_fig = os.path.join(output_dir, "global_confusion_matrix.png")
metric_keys = ["TP", "TN", "FP", "FN", "precision", "recall", "accuracy", "f1", "training_time_seconds"]

# ====== FUNCTIONS ======
def read_metrics(file_path):
    """Reads metrics.txt and returns a dictionary with float values"""
    metrics = {}
    with open(file_path, "r") as f:
        for line in f:
            key, value = line.strip().split(":")
            metrics[key.strip()] = float(value.strip())
    return metrics

def plot_confusion_from_counts(TP, TN, FP, FN, save_path):
    """Generate confusion matrix figure from TP, TN, FP, FN"""
    all_trues = np.array([1]*int(TP) + [0]*int(TN) + [0]*int(FP) + [1]*int(FN))
    all_preds = np.array([1]*int(TP) + [0]*int(TN) + [1]*int(FP) + [0]*int(FN))
    cm = confusion_matrix(all_trues, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negative", "Positive"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Global Confusion Matrix")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

# ====== AGGREGATE ======
all_metrics = []
weights = []
sum_counts = {"TP":0, "TN":0, "FP":0, "FN":0}

for folder in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder)
    if not os.path.isdir(folder_path):
        continue
    metrics_file = os.path.join(folder_path, "metrics.txt")
    if os.path.exists(metrics_file):
        m = read_metrics(metrics_file)
        all_metrics.append(m)
        # weight = total number of edges in the file
        weights.append(m["TP"] + m["TN"] + m["FP"] + m["FN"])
        # sum counts for confusion matrix
        sum_counts["TP"] += m["TP"]
        sum_counts["TN"] += m["TN"]
        sum_counts["FP"] += m["FP"]
        sum_counts["FN"] += m["FN"]

# ====== UNWEIGHTED AVERAGE ======
unweighted_avg = {}
for key in metric_keys:
    unweighted_avg[key] = sum(m[key] for m in all_metrics) / len(all_metrics)

# ====== WEIGHTED AVERAGE ======
weighted_avg = {}
total_weight = sum(weights)
for key in metric_keys:
    weighted_avg[key] = sum(m[key] * w for m, w in zip(all_metrics, weights)) / total_weight

# ====== OUTPUT ======
with open(output_file, "w") as f:
    f.write("===== UNWEIGHTED AVERAGE METRICS =====\n")
    for k, v in unweighted_avg.items():
        f.write(f"{k}: {v:.6f}\n")

    f.write("\n===== WEIGHTED AVERAGE METRICS =====\n")
    for k, v in weighted_avg.items():
        f.write(f"{k}: {v:.6f}\n")

    f.write("\n===== SUM OF TP/TN/FP/FN =====\n")
    for k, v in sum_counts.items():
        f.write(f"{k}: {v}\n")

print(f"Aggregated metrics saved in: {output_file}")

# ====== PLOT GLOBAL CONFUSION MATRIX ======
plot_confusion_from_counts(
    TP=sum_counts["TP"],
    TN=sum_counts["TN"],
    FP=sum_counts["FP"],
    FN=sum_counts["FN"],
    save_path=confusion_fig
)


