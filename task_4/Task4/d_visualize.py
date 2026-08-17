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
DIMENSIONS = [50, 100, 200, 300]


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
# Collect data grouped by dimension
# ----------------------------
def collect_data():
    dim_data = defaultdict(list)

    for fname in os.listdir(RESULT_DIR):
        if not fname.endswith(".txt"):
            continue

        name = fname.lower()

        # Extract dimension (dXX)
        dim_match = re.search(r"d(\d+)", name)
        if not dim_match:
            continue

        dim = int(dim_match.group(1))

        if dim not in DIMENSIONS:
            continue

        f1 = extract_macro_f1(os.path.join(RESULT_DIR, fname))
        if f1 is not None:
            dim_data[dim].append(f1)

    return dim_data


# ----------------------------
# Plot boxplot
# ----------------------------
def plot_boxplot(dim_data):

    data = [dim_data[d] for d in DIMENSIONS]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, positions=range(len(DIMENSIONS)))

    # Overlay mean values
    means = [np.mean(dim_data[d]) for d in DIMENSIONS]
    plt.scatter(range(len(DIMENSIONS)), means)

    plt.xticks(range(len(DIMENSIONS)), DIMENSIONS)
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Macro-F1")
    plt.title("Effect of Embedding Dimension on Macro-F1")
    plt.tight_layout()
    plt.savefig("dimension_boxplot.png", dpi=300)
    plt.show()


# ----------------------------
# MAIN
# ----------------------------
def main():
    dim_data = collect_data()
    plot_boxplot(dim_data)


if __name__ == "__main__":
    main()
