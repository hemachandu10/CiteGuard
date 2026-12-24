"""Standard reproducible research evaluation metrics (pure Python)."""

from __future__ import annotations

from typing import Iterable, Sequence


def classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, object]:
    """Compute accuracy, per-class P/R/F1, and macro-F1."""
    if not y_true or len(y_true) != len(y_pred):
        return {
            "count": 0,
            "accuracy": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "per_class": {},
        }
    class_list = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    per_class: dict[str, dict[str, float | int]] = {}
    ps: list[float] = []
    rs: list[float] = []
    f1s: list[float] = []
    for cls in class_list:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }
        ps.append(p)
        rs.append(r)
        f1s.append(f1)

    return {
        "count": len(y_true),
        "accuracy": round(correct / len(y_true), 4),
        "macro_precision": round(sum(ps) / len(ps), 4) if ps else 0.0,
        "macro_recall": round(sum(rs) / len(rs), 4) if rs else 0.0,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_class": per_class,
    }


def mismatch_detection_metrics(
    gold_categories: Sequence[str | None],
    pred_categories: Sequence[list[str]],
) -> dict[str, float | int]:
    """Compute binary mismatch detection P/R/F1, FPR, and exact category accuracy."""
    if not gold_categories or len(gold_categories) != len(pred_categories):
        return {
            "count": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "false_positive_rate": 0.0,
            "category_accuracy": 0.0,
        }
    tp = fp = tn = fn = cat_hits = cat_total = 0
    for gold, preds in zip(gold_categories, pred_categories):
        has_gold = gold is not None
        has_pred = bool(preds)
        if has_gold and has_pred:
            tp += 1
        elif not has_gold and has_pred:
            fp += 1
        elif has_gold and not has_pred:
            fn += 1
        else:
            tn += 1
        if has_gold:
            cat_total += 1
            if gold in preds:
                cat_hits += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    cat_acc = cat_hits / cat_total if cat_total > 0 else 0.0
    return {
        "count": len(gold_categories),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "category_accuracy": round(cat_acc, 4),
    }


def recall_at_k(
    gold_doc_ids: Sequence[set[str]],
    retrieved_doc_lists: Sequence[Sequence[str]],
    k: int = 5,
) -> float:
    """Compute average Recall@K across queries with known gold evidence IDs."""
    if not gold_doc_ids or len(gold_doc_ids) != len(retrieved_doc_lists):
        return 0.0
    scores: list[float] = []
    for gold, retrieved in zip(gold_doc_ids, retrieved_doc_lists):
        if not gold:
            continue
        top_k = set(list(retrieved)[:k])
        scores.append(len(gold & top_k) / len(gold))
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def verification_agreement_rate(
    pass1_verdicts: Iterable[str | None],
    pass2_verdicts: Iterable[str | None],
) -> dict[str, float | int]:
    """Compute agreement and changed-verdict rate between dual verification passes."""
    pairs = [(a, b) for a, b in zip(pass1_verdicts, pass2_verdicts) if a and b]
    if not pairs:
        return {"pairs": 0, "agreement_rate": 0.0, "changed_verdict_rate": 0.0}
    agree = sum(1 for a, b in pairs if a == b)
    return {
        "pairs": len(pairs),
        "agreement_rate": round(agree / len(pairs), 4),
        "changed_verdict_rate": round(1.0 - (agree / len(pairs)), 4),
    }
