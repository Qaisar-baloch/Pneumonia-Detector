"""Binary classifier scoring utilities. No patient data or model needed."""
import math


def polarity(mapping):
    if mapping == {"NORMAL": 0, "PNEUMONIA": 1}:
        return 1
    if mapping == {"NORMAL": 1, "PNEUMONIA": 0}:
        return -1
    raise ValueError("Expected NORMAL and PNEUMONIA with distinct binary indices")


def check_score(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite value between zero and one")
    return value


def evaluate(rows, threshold):
    threshold = check_score(threshold)
    counts = dict(TP=0, TN=0, FP=0, FN=0)
    for row in rows:
        label = row["label"].strip().upper()
        if label not in ("NORMAL", "PNEUMONIA"):
            raise ValueError("Unknown label")
        positive = check_score(row["score"]) >= threshold
        correct = positive == (label == "PNEUMONIA")
        counts[("T" if correct else "F") + ("P" if positive else "N")] += 1
    if not sum(counts.values()):
        raise ValueError("Empty file")
    for name, a, b in [("Sensitivity", "TP", "FN"), ("Specificity", "TN", "FP"),
                       ("Precision", "TP", "FP")]:
        total = counts[a] + counts[b]
        counts[name] = counts[a] / total if total else None
    return counts
