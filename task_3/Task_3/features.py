import string
import os


def shape_pattern(tok: str) -> str:
    """
    Convert token into shape pattern:
      Upper -> X
      Lower -> x
      Digit -> d
      Other -> keep char
    """
    out = []
    for ch in tok:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    return "".join(out)


def token_features(sent, i, window=1, use_bigrams=True):
    w = sent[i]
    w_lower = w.lower()

    feats = {
        "bias": 1.0,
        "w.lower": w_lower,

        "isupper": w.isupper(),
        "istitle": w.istitle(),
        "isdigit": w.isdigit(),
        "hasdigit": any(c.isdigit() for c in w),
        "hasdash": "-" in w,
        "haspunct": any(c in string.punctuation for c in w),
        "len": len(w),
        "shape": shape_pattern(w),

        "pref2": w_lower[:2],
        "pref3": w_lower[:3],
        "pref4": w_lower[:4] if len(w_lower) >= 4 else w_lower,
        "suf2": w_lower[-2:] if len(w_lower) >= 2 else w_lower,
        "suf3": w_lower[-3:] if len(w_lower) >= 3 else w_lower,
        "suf4": w_lower[-4:] if len(w_lower) >= 4 else w_lower,
    }

    for offset in range(1, window + 1):
        # Previous
        j = i - offset
        if j >= 0:
            wp = sent[j]
            feats.update({
                f"-{offset}:w.lower": wp.lower(),
                f"-{offset}:istitle": wp.istitle(),
                f"-{offset}:isupper": wp.isupper(),
                f"-{offset}:shape": shape_pattern(wp),
            })
        else:
            feats[f"BOS{offset}"] = True

        # Next
        j = i + offset
        if j < len(sent):
            wn = sent[j]
            feats.update({
                f"+{offset}:w.lower": wn.lower(),
                f"+{offset}:istitle": wn.istitle(),
                f"+{offset}:isupper": wn.isupper(),
                f"+{offset}:shape": shape_pattern(wn),
            })
        else:
            feats[f"EOS{offset}"] = True

    if use_bigrams:
        if i > 0:
            feats["bg:-1|0"] = sent[i-1].lower() + "|" + w_lower
        else:
            feats["bg:-1|0"] = "__BOS__|" + w_lower

        if i < len(sent) - 1:
            feats["bg:0|+1"] = w_lower + "|" + sent[i+1].lower()
        else:
            feats["bg:0|+1"] = w_lower + "|__EOS__"

    return feats


def sent_features(sent, window=1, use_bigrams=True):
    return [token_features(sent, i, window, use_bigrams) for i in range(len(sent))]


def collect_feature_keys(sentences, window=1, use_bigrams=True, max_sents=50):
    feature_keys = set()

    for sent in sentences[:max_sents]:
        for feats in sent_features(sent, window, use_bigrams):
            feature_keys.update(feats.keys())

    return sorted(feature_keys)


def save_feature_inventory(sentences, window=1, use_bigrams=True, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)

    feature_keys = collect_feature_keys(sentences, window, use_bigrams)

    with open(os.path.join(results_dir, "feature_inventory.txt"), "w") as f:
        f.write("Feature Inventory\n")
        f.write("=================\n\n")
        f.write(f"Window: {window}\n")
        f.write(f"Use bigrams: {use_bigrams}\n\n")
        f.write(f"Total feature templates: {len(feature_keys)}\n\n")

        for k in feature_keys:
            f.write(k + "\n")
