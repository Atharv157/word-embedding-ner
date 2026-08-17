import os
import re

import os

BASE_PATH = os.getcwd()

# WORD2ID_PATH = os.path.join(BASE_PATH, "word_to_id_unique.json")
# EMBED_PATH = os.path.join(BASE_PATH, "abhishek_atharv_utkarsh", "best_global_vectors_d200_unique.npy")
RESULT_DIR = os.path.join(BASE_PATH, "results")


# RESULT_DIR = "/Nasbackup/lab_kshitij/anaskhan/cs728/results/"

def extract_metrics(file_path):
    token_acc = None
    macro_f1 = None

    with open(file_path, "r") as f:
        for line in f:
            if "Token Acc" in line:
                token_acc = float(line.split(":")[1].strip())
            elif "Macro-F1" in line:
                macro_f1 = float(line.split(":")[1].strip())

    return token_acc, macro_f1


def find_top_results(result_dir, top_k=5):
    results = []

    for fname in os.listdir(result_dir):
        if not fname.endswith(".txt"):
            continue

        path = os.path.join(result_dir, fname)
        token_acc, macro_f1 = extract_metrics(path)

        if token_acc is not None and macro_f1 is not None:
            results.append({
                "file": fname,
                "token_acc": token_acc,
                "macro_f1": macro_f1
            })

    # Sort: primary = Macro-F1, secondary = Token Accuracy
    results.sort(
        key=lambda x: (x["macro_f1"], x["token_acc"]),
        reverse=True
    )

    return results[:top_k]


def main():
    top_results = find_top_results(RESULT_DIR, top_k=5)

    print("\n===== TOP 5 BEST PERFORMING MODELS =====\n")
    for rank, r in enumerate(top_results, start=1):
        print(f"Rank {rank}")
        print(f"File       : {r['file']}")
        print(f"Macro-F1   : {r['macro_f1']:.4f}")
        print(f"Token Acc  : {r['token_acc']:.4f}")
        print("-" * 40)


if __name__ == "__main__":
    main()
