"""Hình 5.1: accuracy và log loss (train, valid) của mô hình tự cài đặt và scikit-learn trên cùng một hình.

Mô hình tự cài đặt có lịch sử theo epoch (history_). scikit-learn (lbfgs) không lưu lịch sử,
nên đường cong của nó được dựng bằng cách huấn luyện lại từ đầu với max_iter = k tại các
mốc k tăng dần. Mỗi lần huấn luyện bắt đầu từ cùng điểm xuất phát nên kết quả đúng bằng
trạng thái của lbfgs sau k vòng lặp.

Lưu ý khi đọc: trục hoành là số vòng lặp của từng thuật toán (epoch của gradient descent,
vòng lặp của lbfgs). Hai đơn vị này không bằng nhau về khối lượng tính toán, nên đồ thị dùng
để so sánh hình dạng và điểm hội tụ, không dùng để so tốc độ.
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning

from src.evaluation import log_loss_score
from src.model_sklearn import create_sklearn_model

COLOR_SCRATCH = "tab:blue"
COLOR_SKLEARN = "tab:red"


def _checkpoints(max_iter, n_points=15):
    """Các mốc số vòng lặp, dày ở đầu (thang log), luôn gồm 1 và max_iter."""
    pts = np.unique(np.round(np.geomspace(1, max(max_iter, 1), n_points)).astype(int))
    return [int(p) for p in pts]


def sklearn_history(C, seed, X_train, y_train, X_val, y_val, max_iter, tol=1e-6,
                    n_points=15, verbose=True):
    """Dựng lịch sử của scikit-learn bằng cách huấn luyện lại với max_iter tăng dần.

    max_iter: số vòng lặp mà mô hình sklearn đã hội tụ dùng (int(sk.n_iter_[0])).
    Trả về dict: iters, train_loss, val_loss, train_accuracy, val_accuracy (mảng numpy).
    """
    hist = {k: [] for k in ("iters", "train_loss", "val_loss", "train_accuracy", "val_accuracy")}
    steps = _checkpoints(max_iter, n_points)
    for k in steps:
        model = create_sklearn_model(C=C, seed=seed, max_iter=k, tol=tol)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)   # dừng sớm có chủ ý
            model.fit(X_train, y_train)
        p_train = model.predict_proba(X_train)[:, 1]
        p_val = model.predict_proba(X_val)[:, 1]
        hist["iters"].append(int(np.ravel(model.n_iter_)[0]))
        hist["train_loss"].append(log_loss_score(y_train, p_train))
        hist["val_loss"].append(log_loss_score(y_val, p_val))
        hist["train_accuracy"].append(float(np.mean((p_train >= 0.5) == np.asarray(y_train))))
        hist["val_accuracy"].append(float(np.mean((p_val >= 0.5) == np.asarray(y_val))))
        if verbose:
            print(f"  sklearn max_iter={k:>4}: valid loss {hist['val_loss'][-1]:.5f}, "
                  f"valid acc {hist['val_accuracy'][-1]:.4f}")
    return {k: np.asarray(v) for k, v in hist.items()}


def _draw(ax, scratch_hist, sk_hist, key_train, key_val, ylabel, title):
    ep = np.arange(1, len(scratch_hist[key_train]) + 1)
    ax.plot(ep, scratch_hist[key_train], color=COLOR_SCRATCH, label="Tự cài đặt - train")
    ax.plot(ep, scratch_hist[key_val], color=COLOR_SCRATCH, linestyle="--", label="Tự cài đặt - valid")
    ax.plot(sk_hist["iters"], sk_hist[key_train], color=COLOR_SKLEARN, marker="o", markersize=3,
            label="scikit-learn - train")
    ax.plot(sk_hist["iters"], sk_hist[key_val], color=COLOR_SKLEARN, marker="o", markersize=3,
            linestyle="--", label="scikit-learn - valid")
    ax.set_xscale("log")
    ax.set_xlabel("Số vòng lặp (epoch / vòng lặp lbfgs), thang log")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()


def plot_model_curves(scratch, sk_hist, out_dir=None, show=True):
    """Hình 5.1: (a) accuracy và (b) log loss trên tập train và tập valid của hai mô hình.

    scratch: LogisticRegressionScratch đã fit kèm tập valid (history_ có train_accuracy).
    sk_hist: kết quả của sklearn_history.
    Lưu fig_5_1_curves.png vào out_dir nếu có.
    """
    h = scratch.history_
    for key in ("train_loss", "val_loss", "train_accuracy", "val_accuracy"):
        if key not in h or len(h[key]) == 0:
            raise ValueError(f"history_ thiếu '{key}': hãy huấn luyện lại với X_val, y_val.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    _draw(axes[0], h, sk_hist, "train_accuracy", "val_accuracy", "Accuracy",
          "(a) Accuracy theo số vòng lặp")
    _draw(axes[1], h, sk_hist, "train_loss", "val_loss", "Log loss",
          "(b) Log loss theo số vòng lặp")
    fig.tight_layout()

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(os.path.join(out_dir, "fig_5_1_curves.png"), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    print("\nGiá trị cuối:")
    print(f"- Tự cài đặt ({len(h['train_loss'])} epoch): "
          f"loss train {h['train_loss'][-1]:.5f} / valid {h['val_loss'][-1]:.5f}; "
          f"accuracy train {h['train_accuracy'][-1]:.4f} / valid {h['val_accuracy'][-1]:.4f}")
    print(f"- scikit-learn ({sk_hist['iters'][-1]} vòng lặp): "
          f"loss train {sk_hist['train_loss'][-1]:.5f} / valid {sk_hist['val_loss'][-1]:.5f}; "
          f"accuracy train {sk_hist['train_accuracy'][-1]:.4f} / valid {sk_hist['val_accuracy'][-1]:.4f}")
