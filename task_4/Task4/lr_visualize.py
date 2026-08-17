import os
import re
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


import os

BASE_PATH = os.getcwd()

# WORD2ID_PATH = os.path.join(BASE_PATH, "word_to_id_unique.json")
# EMBED_PATH = os.path.join(BASE_PATH, "abhishek_atharv_utkarsh", "best_global_vectors_d200_unique.npy")
RESULT_DIR = os.path.join(BASE_PATH, "results")

# RESULT_DIR = "/Nasbackup/lab_kshitij/anaskhan/cs728/results/"
LEARNING_RATES = [0.001, 0.0003, 0.003]


# ----------------------------
# Extract Macro-F1
# ----------------------------
def extract_macro_f1(file_path):
    with open(file_path, "r") as f:
        for line in f:
            if "Macro-F1" in line:
                return float(line.split(":")[1].strip())
    return None


# ----------------------------
# Collect data grouped by learning rate
# ----------------------------
def collect_data():
    lr_data = defaultdict(list)

    for fname in os.listdir(RESULT_DIR):
        if not fname.endswith(".txt"):
            continue

        name = fname.lower()

        # Extract learning rate (lrX)
        # lr_match = re.search(r"lr([0-9.]+)", name)
        lr_match = re.search(r"lr([0-9]*\.?[0-9]+)", name)
        if not lr_match:
            continue

        lr = float(lr_match.group(1))

        if lr not in LEARNING_RATES:
            continue

        f1 = extract_macro_f1(os.path.join(RESULT_DIR, fname))
        if f1 is not None:
            lr_data[lr].append(f1)

    return lr_data


# ----------------------------
# Plot boxplot
# ----------------------------
def plot_boxplot(lr_data):

    data = [lr_data[lr] for lr in LEARNING_RATES]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, positions=range(len(LEARNING_RATES)))

    # Overlay mean values
    means = [np.mean(lr_data[lr]) for lr in LEARNING_RATES]
    plt.scatter(range(len(LEARNING_RATES)), means)

    plt.xticks(range(len(LEARNING_RATES)), LEARNING_RATES)
    plt.xlabel("Learning Rate")
    plt.ylabel("Macro-F1")
    plt.title("Effect of Learning Rate on Macro-F1")
    plt.tight_layout()
    plt.savefig("learning_rate_boxplot.png", dpi=300)
    plt.show()


# ----------------------------
# MAIN
# ----------------------------
def main():
    lr_data = collect_data()
    plot_boxplot(lr_data)


if __name__ == "__main__":
    main()
