import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import sklearn_crfsuite
from seqeval.metrics import f1_score
from sklearn.metrics import accuracy_score

from utils import set_seed
from data_prep import prepare_data
from features import sent_features



# Configuration


RESULTS_DIR = "results"
WINDOW_SIZES = [1, 2, 3, 4]
BIGRAM_OPTIONS = [True, False]

C1 = 0.1
C2 = 0.1
MAX_ITER = 200


def flatten(seqs):
    return [x for seq in seqs for x in seq]


def train_and_eval(
    sents_train, tags_train,
    sents_val, tags_val,
    sents_test, tags_test,
    window, use_bigrams
):
    X_tr = [sent_features(s, window=window, use_bigrams=use_bigrams) for s in sents_train]
    X_va = [sent_features(s, window=window, use_bigrams=use_bigrams) for s in sents_val]
    X_te = [sent_features(s, window=window, use_bigrams=use_bigrams) for s in sents_test]

    model = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=C1,
        c2=C2,
        max_iterations=MAX_ITER,
        all_possible_transitions=True
    )

    t0 = time.time()
    model.fit(X_tr, tags_train)
    train_time = time.time() - t0

    pred_va = model.predict(X_va)
    pred_te = model.predict(X_te)

    return {
        "window": window,
        "bigrams": use_bigrams,
        "val_f1": float(f1_score(tags_val, pred_va)),
        "test_f1": float(f1_score(tags_test, pred_te)),
        "val_tok_acc": float(accuracy_score(flatten(tags_val), flatten(pred_va))),
        "test_tok_acc": float(accuracy_score(flatten(tags_test), flatten(pred_te))),
        "train_time_sec": float(train_time),
    }



# Plotting Functions


def plot_f1_vs_window(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for bg in BIGRAM_OPTIONS:
        sub = df[df["bigrams"] == bg].sort_values("window")
        axes[0].plot(sub["window"], sub["val_f1"], marker="o", label=f"bigrams={bg}")
        axes[1].plot(sub["window"], sub["test_f1"], marker="o", label=f"bigrams={bg}")

    axes[0].set_title("Validation F1 vs Window")
    axes[1].set_title("Test F1 vs Window")

    for ax in axes:
        ax.set_xlabel("Window size (±k)")
        ax.set_ylabel("Entity F1")
        ax.set_xticks(WINDOW_SIZES)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_f1_vs_window.png"), dpi=200)
    plt.close()


def plot_time_vs_window(df):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    for bg in BIGRAM_OPTIONS:
        sub = df[df["bigrams"] == bg].sort_values("window")
        ax.plot(sub["window"], sub["train_time_sec"], marker="o", label=f"bigrams={bg}")

    ax.set_title("Training Time vs Window")
    ax.set_xlabel("Window size (±k)")
    ax.set_ylabel("Train Time (seconds)")
    ax.set_xticks(WINDOW_SIZES)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_time_vs_window.png"), dpi=200)
    plt.close()


def plot_tradeoff_scatter(df):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))

    ax.scatter(df["train_time_sec"], df["test_f1"])

    for _, r in df.iterrows():
        ax.text(
            r["train_time_sec"],
            r["test_f1"],
            f"w={r['window']},bg={r['bigrams']}",
            fontsize=8
        )

    ax.set_title("Tradeoff: Train Time vs Test F1")
    ax.set_xlabel("Train Time (seconds)")
    ax.set_ylabel("Test F1")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_tradeoff.png"), dpi=200)
    plt.close()


def plot_grouped_bar(df):
    df_sorted = df.sort_values("val_f1", ascending=False).reset_index(drop=True)

    labels = [f"w={int(r.window)},bg={bool(r.bigrams)}" for r in df_sorted.itertuples()]
    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars1 = ax.bar(x - width/2, df_sorted["val_f1"], width, label="Val F1")
    bars2 = ax.bar(x + width/2, df_sorted["test_f1"], width, label="Test F1")

    ax.set_title("Entity-level F1 (Grouped Comparison)")
    ax.set_ylabel("F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "ablation_grouped_bar.png"), dpi=200)
    plt.close()



# Main


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed()

    (
        sents_train, tags_train,
        sents_val, tags_val,
        sents_test, tags_test,
        _
    ) = prepare_data(save_stats=True, results_dir=RESULTS_DIR)

    rows = []
    for w in WINDOW_SIZES:
        for bg in BIGRAM_OPTIONS:
            rows.append(
                train_and_eval(
                    sents_train, tags_train,
                    sents_val, tags_val,
                    sents_test, tags_test,
                    window=w, use_bigrams=bg
                )
            )

    df = pd.DataFrame(rows)

    df.to_csv(os.path.join(RESULTS_DIR, "ablation_results.csv"), index=False)

    # Save all plots
    plot_f1_vs_window(df)
    plot_time_vs_window(df)
    plot_tradeoff_scatter(df)
    plot_grouped_bar(df)

    print("Ablation completed. All plots saved in results/ directory.")


if __name__ == "__main__":
    main()
