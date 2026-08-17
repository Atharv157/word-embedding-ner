# import os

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


# def filename_matches(fname, keywords):
#     """
#     Simple substring match.
#     Each keyword must appear somewhere in filename.
#     """
#     name = fname.lower()

#     return all(keyword.lower() in name for keyword in keywords)


# def find_top_results(result_dir, keywords, top_k=5):
#     results = []

#     for fname in os.listdir(result_dir):
#         if not fname.endswith(".txt"):
#             continue

#         if not filename_matches(fname, keywords):
#             continue

#         path = os.path.join(result_dir, fname)
#         token_acc, macro_f1 = extract_metrics(path)

#         if token_acc is not None and macro_f1 is not None:
#             results.append({
#                 "file": fname,
#                 "token_acc": token_acc,
#                 "macro_f1": macro_f1
#             })

#     results.sort(
#         key=lambda x: (x["macro_f1"], x["token_acc"]),
#         reverse=True
#     )

#     return results[:top_k]


# def main():
#     user_input = input(
#         "Enter keywords separated by comma (e.g. hd,result,200): "
#     )

#     # ONLY comma is delimiter
#     keywords = [k.strip() for k in user_input.split(",") if k.strip()]

#     top_results = find_top_results(RESULT_DIR, keywords, top_k=5)

#     print("\n===== TOP 5 BEST PERFORMING MODELS =====\n")

#     if not top_results:
#         print("No matching files found.")
#         return

#     for rank, r in enumerate(top_results, start=1):
#         print(f"Rank {rank}")
#         print(f"File       : {r['file']}")
#         print(f"Macro-F1   : {r['macro_f1']:.4f}")
#         print(f"Token Acc  : {r['token_acc']:.4f}")
#         print("-" * 40)


# if __name__ == "__main__":
#     main()


import os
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


def filename_matches(fname, include_keywords, exclude_keywords):
    """
    - All include_keywords must appear in filename.
    - None of exclude_keywords should appear.
    """
    name = fname.lower()

    include_check = all(k.lower() in name for k in include_keywords)
    exclude_check = any(k.lower() in name for k in exclude_keywords)

    return include_check and not exclude_check


def find_top_results(result_dir, include_keywords, exclude_keywords, top_k=5):
    results = []

    for fname in os.listdir(result_dir):
        if not fname.endswith(".txt"):
            continue

        if not filename_matches(fname, include_keywords, exclude_keywords):
            continue

        path = os.path.join(result_dir, fname)
        token_acc, macro_f1 = extract_metrics(path)

        if token_acc is not None and macro_f1 is not None:
            results.append({
                "file": fname,
                "token_acc": token_acc,
                "macro_f1": macro_f1
            })

    results.sort(
        key=lambda x: (x["macro_f1"], x["token_acc"]),
        reverse=True
    )

    return results[:top_k]


def main():
    include_input = input(
        "Enter keywords that MUST appear (comma separated): "
    )

    exclude_input = input(
        "Enter keywords that must NOT appear (comma separated, optional): "
    )

    include_keywords = [k.strip() for k in include_input.split(",") if k.strip()]
    exclude_keywords = [k.strip() for k in exclude_input.split(",") if k.strip()]

    top_results = find_top_results(
        RESULT_DIR,
        include_keywords,
        exclude_keywords,
        top_k=5
    )

    print("\n===== TOP 5 BEST PERFORMING MODELS =====\n")

    if not top_results:
        print("No matching files found.")
        return

    for rank, r in enumerate(top_results, start=1):
        print(f"Rank {rank}")
        print(f"File       : {r['file']}")
        print(f"Macro-F1   : {r['macro_f1']:.4f}")
        print(f"Token Acc  : {r['token_acc']:.4f}")
        print("-" * 40)


if __name__ == "__main__":
    main()
