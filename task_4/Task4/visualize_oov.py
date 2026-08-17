# import os
# import matplotlib.pyplot as plt
# import numpy as np

# RESULT_DIR = "/Nasbackup/lab_kshitij/anaskhan/cs728/results/"


# def extract_metrics(file_path):
#     token_acc = None
#     macro_f1 = None

#     with open(file_path, "r") as f:
#         for line in f:
#             if "Token Acc" in line:
#                 token_acc = float(line.split(":")[1].strip())
#             elif "Macro-F1" in line:
#                 macro_f1 = float(line.split(":")[1].strip())
#     return token_acc, macro_f1


# def find_all_pairs():
#     files = [f for f in os.listdir(RESULT_DIR) if f.endswith(".txt")]
#     file_set = set(files)

#     pairs = []

#     for fname in files:
#         if "_npz" in fname:
#             non_npz_name = fname.replace("_npz", "")
#             if non_npz_name in file_set:
#                 pairs.append((fname, non_npz_name))

#     return sorted(pairs)


# def main():
#     pairs = find_all_pairs()

#     if not pairs:
#         print("No matching _npz pairs found.")
#         return

#     handled_f1 = []
#     not_handled_f1 = []
#     handled_acc = []
#     not_handled_acc = []

#     for npz_file, normal_file in pairs:
#         npz_path = os.path.join(RESULT_DIR, npz_file)
#         normal_path = os.path.join(RESULT_DIR, normal_file)

#         npz_acc, npz_f1 = extract_metrics(npz_path)
#         normal_acc, normal_f1 = extract_metrics(normal_path)

#         handled_f1.append(normal_f1)
#         not_handled_f1.append(npz_f1)
#         handled_acc.append(normal_acc)
#         not_handled_acc.append(npz_acc)

#     x = np.arange(1, len(pairs) + 1)

#     # ------------------- Macro-F1 Plot -------------------
#     plt.figure(figsize=(8, 4))
#     plt.plot(x, handled_f1, marker="o", label="OOV Handled")
#     plt.plot(x, not_handled_f1, marker="s", label="OOV Not Handled")

#     plt.xlabel("Model Index")
#     plt.ylabel("Macro-F1")
#     plt.title("Impact of OOV Handling on Macro-F1")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig("macro_f1_line_plot.png", dpi=300)
#     plt.show()

#     # ------------------- Token Accuracy Plot -------------------
#     plt.figure(figsize=(8, 4))
#     plt.plot(x, handled_acc, marker="o", label="OOV Handled")
#     plt.plot(x, not_handled_acc, marker="s", label="OOV Not Handled")

#     plt.xlabel("Model Index")
#     plt.ylabel("Token Accuracy")
#     plt.title("Impact of OOV Handling on Token Accuracy")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig("token_accuracy_line_plot.png", dpi=300)
#     plt.show()


# if __name__ == "__main__":
#     main()


import os
import matplotlib.pyplot as plt
import numpy as np

RESULT_DIR = "/Nasbackup/lab_kshitij/anaskhan/cs728/results/"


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


def find_all_pairs():
    files = [f for f in os.listdir(RESULT_DIR) if f.endswith(".txt")]
    file_set = set(files)

    pairs = []

    for fname in files:
        if "_npz" in fname:
            non_npz_name = fname.replace("_npz", "")
            if non_npz_name in file_set:
                pairs.append((fname, non_npz_name))

    return sorted(pairs)


def main():
    pairs = find_all_pairs()

    if not pairs:
        print("No matching _npz pairs found.")
        return

    handled_f1 = []
    not_handled_f1 = []
    handled_acc = []
    not_handled_acc = []

    for npz_file, normal_file in pairs:
        npz_path = os.path.join(RESULT_DIR, npz_file)
        normal_path = os.path.join(RESULT_DIR, normal_file)

        npz_acc, npz_f1 = extract_metrics(npz_path)
        normal_acc, normal_f1 = extract_metrics(normal_path)

        handled_f1.append(normal_f1)
        not_handled_f1.append(npz_f1)
        handled_acc.append(normal_acc)
        not_handled_acc.append(npz_acc)

    x = np.arange(1, len(pairs) + 1)

    # ---------------- SINGLE COMBINED FIGURE ----------------
    fig, ax1 = plt.subplots(figsize=(9, 4.5))

    # Macro-F1 (Left Axis)
    line1 = ax1.plot(x, handled_f1, marker="o", linestyle="-", label="F1 (Handled)")
    line2 = ax1.plot(x, not_handled_f1, marker="s", linestyle="--", label="F1 (Not Handled)")
    ax1.set_xlabel("Model Index")
    ax1.set_ylabel("Macro-F1")

    # Token Accuracy (Right Axis)
    ax2 = ax1.twinx()
    line3 = ax2.plot(x, handled_acc, marker="^", linestyle="-", label="Acc (Handled)")
    line4 = ax2.plot(x, not_handled_acc, marker="v", linestyle="--", label="Acc (Not Handled)")
    ax2.set_ylabel("Token Accuracy")

    # Combine legends
    lines = line1 + line2 + line3 + line4
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="best")
    ax1.axhline(y=0.4, linestyle=":", linewidth=1)

    plt.title("Impact of OOV Handling on Macro-F1 and Token Accuracy")
    plt.tight_layout()

    # High-resolution export
    plt.savefig("oov_combined_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()
