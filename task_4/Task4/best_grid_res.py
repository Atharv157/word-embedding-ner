import os
import re
from collections import defaultdict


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


def parse_filename(fname):
    name = fname.lower()

    # Embedding
    embedding = "SVD" if "svd" in name else "GloVe"

    # Variant
    if "nonunique" in name or "non_unique" in name:
        variant = "Non-Unique"
    elif "unique" in name:
        variant = "Unique"
    else:
        return None  # skip unknown

    # Dimension
    dim_match = re.search(r"d(\d+)", name)
    if not dim_match:
        return None
    dim = dim_match.group(1)

    # MLP Type
    if "mlp_256_128" in name:
        mlp_type = "2-layer (256-128)"
    else:
        hd_match = re.search(r"hd(\d+)", name)
        if hd_match:
            mlp_type = f"1-layer ({hd_match.group(1)})"
        else:
            return None

    return embedding, variant, dim, mlp_type


def main():
    best_results = {}

    for fname in os.listdir(RESULT_DIR):
        if not fname.endswith(".txt"):
            continue
        if "result" not in fname.lower():
            continue

        parsed = parse_filename(fname)
        if parsed is None:
            continue

        embedding, variant, dim, mlp_type = parsed
        path = os.path.join(RESULT_DIR, fname)

        acc, f1 = extract_metrics(path)
        if acc is None or f1 is None:
            continue

        key = (embedding, variant, dim)

        # Keep best macro-f1 per (embedding, variant, dim)
        if key not in best_results or f1 > best_results[key]["f1"]:
            best_results[key] = {
                "mlp_type": mlp_type,
                "acc": acc,
                "f1": f1
            }

    # Sort by embedding -> variant -> dimension
    sorted_keys = sorted(
        best_results.keys(),
        key=lambda x: (x[0], x[1], int(x[2]))
    )

    # -------- PRINT LATEX TABLE --------
    print("\\begin{table*}[t]")
    print("\\centering")
    print("\\small")
    print("\\begin{tabular}{l l c l c c}")
    print("\\toprule")
    print("Embedding & Variant & Dim & MLP Type & Token Acc & Macro-F1 \\\\")
    print("\\midrule")

    current_embedding = None

    for embedding, variant, dim in sorted_keys:
        row = best_results[(embedding, variant, dim)]

        print(f"{embedding} & {variant} & {dim} & "
              f"{row['mlp_type']} & "
              f"{row['acc']:.4f} & {row['f1']:.4f} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\caption{Overall performance comparison across embedding methods and MLP architectures. Best hyperparameters are selected for each configuration.}")
    print("\\end{table*}")


if __name__ == "__main__":
    main()
