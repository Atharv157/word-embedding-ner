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
BATCH_SIZES = [128, 256, 512, 1024]


def extract_macro_f1(file_path):
    with open(file_path, "r") as f:
        for line in f:
            if "Macro-F1" in line:
                return float(line.split(":")[1].strip())
    return None


def collect_data():
    batch_data = defaultdict(list)

    for fname in os.listdir(RESULT_DIR):
        if not fname.endswith(".txt"):
            continue

        name = fname.lower()
        bs_match = re.search(r"bs(\d+)", name)
        if not bs_match:
            continue

        bs = int(bs_match.group(1))
        if bs not in BATCH_SIZES:
            continue

        f1 = extract_macro_f1(os.path.join(RESULT_DIR, fname))
        if f1 is not None:
            batch_data[bs].append(f1)

    return batch_data


def plot_boxplot(batch_data):

    data = [batch_data[bs] for bs in BATCH_SIZES]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, positions=range(len(BATCH_SIZES)))

    # Overlay mean values
    means = [np.mean(batch_data[bs]) for bs in BATCH_SIZES]
    plt.scatter(range(len(BATCH_SIZES)), means)

    plt.xticks(range(len(BATCH_SIZES)), BATCH_SIZES)
    plt.xlabel("Batch Size")
    plt.ylabel("Macro-F1")
    plt.title("Effect of Batch Size on Macro-F1")
    plt.tight_layout()
    plt.savefig("batch_size_boxplot.png", dpi=300)
    plt.show()


def main():
    batch_data = collect_data()
    plot_boxplot(batch_data)


if __name__ == "__main__":
    main()
