"""Đánh giá mô hình phân loại thư rác. Dùng chung cho cả hai mô hình.

Lớp dương (positive) là Spam (nhãn 1). Các chỉ số tính trực tiếp từ ma trận nhầm lẫn:
    Accuracy  = (TP + TN) / (TP + TN + FP + FN)
    Precision = TP / (TP + FP)
    Recall    = TP / (TP + FN)
    F1        = 2 * Precision * Recall / (Precision + Recall)
FP là email bình thường bị báo nhầm là spam, FN là spam bị bỏ sót.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_NAMES = ["Ham", "Spam"]


def _safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def confusion_counts(y_true, y_pred):
    """Trả về dict TN, FP, FN, TP (lớp dương là Spam = 1)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true và y_pred có số mẫu khác nhau")
    return {
        "TN": int(np.sum((y_true == 0) & (y_pred == 0))),
        "FP": int(np.sum((y_true == 0) & (y_pred == 1))),
        "FN": int(np.sum((y_true == 1) & (y_pred == 0))),
        "TP": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def evaluate(y_true, y_pred):
    """Tính Accuracy, Precision, Recall, F1 (lớp Spam) cùng số TN, FP, FN, TP."""
    c = confusion_counts(y_true, y_pred)
    total = c["TN"] + c["FP"] + c["FN"] + c["TP"]
    precision = _safe_divide(c["TP"], c["TP"] + c["FP"])
    recall = _safe_divide(c["TP"], c["TP"] + c["FN"])
    return {
        "accuracy": _safe_divide(c["TP"] + c["TN"], total),
        "precision": precision,
        "recall": recall,
        "f1": _safe_divide(2 * precision * recall, precision + recall),
        **c,
    }


def log_loss_score(y_true, p_spam, eps=1e-15):
    """Log loss trung bình từ xác suất spam, có cắt xác suất để tránh log(0)."""
    y_true = np.asarray(y_true).astype(float).ravel()
    p = np.clip(np.asarray(p_spam, dtype=float).ravel(), eps, 1 - eps)
    return float(np.mean(-(y_true * np.log(p) + (1 - y_true) * np.log(1 - p))))


def confusion_matrix_table(y_true, y_pred):
    """Ma trận nhầm lẫn dạng bảng: hàng là nhãn thật, cột là nhãn dự đoán."""
    c = confusion_counts(y_true, y_pred)
    return pd.DataFrame(
        [[c["TN"], c["FP"]], [c["FN"], c["TP"]]],
        index=[f"Thực tế: {n}" for n in CLASS_NAMES],
        columns=[f"Dự đoán: {n}" for n in CLASS_NAMES],
    )


def print_report(name, metrics):
    """In các chỉ số của một mô hình."""
    print(f"KẾT QUẢ ĐÁNH GIÁ - {name}:")
    print(f"- Accuracy : {metrics['accuracy']:.4f}")
    print(f"- Precision: {metrics['precision']:.4f}")
    print(f"- Recall   : {metrics['recall']:.4f}")
    print(f"- F1-score : {metrics['f1']:.4f}")
    print(f"- TN = {metrics['TN']:,} | FP = {metrics['FP']:,} | "
          f"FN = {metrics['FN']:,} | TP = {metrics['TP']:,}")


def metrics_table(results):
    """Bảng so sánh nhiều mô hình. results là dict {tên mô hình: dict từ evaluate}."""
    rows = []
    for name, m in results.items():
        rows.append({
            "Mô hình": name,
            "Accuracy": round(m["accuracy"], 4),
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "F1-score": round(m["f1"], 4),
            "FP": m["FP"],
            "FN": m["FN"],
        })
    return pd.DataFrame(rows)


def _draw_confusion(ax, y_true, y_pred, title):
    c = confusion_counts(y_true, y_pred)
    matrix = np.array([[c["TN"], c["FP"]], [c["FN"], c["TP"]]])
    row_share = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if row_share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{matrix[i, j]:,}\n({row_share[i, j] * 100:.1f}%)",
                    ha="center", va="center", color=color, fontsize=11)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thực tế")
    ax.set_title(title)


def plot_confusion_pair(y_true, pred_a, pred_b, name_a, name_b, path=None, show=True):
    """Hình 5.2: ma trận nhầm lẫn của hai mô hình cạnh nhau (số lượng và tỉ lệ theo hàng)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    _draw_confusion(axes[0], y_true, pred_a, f"(a) {name_a}")
    _draw_confusion(axes[1], y_true, pred_b, f"(b) {name_b}")
    fig.tight_layout()

    if path is not None:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
