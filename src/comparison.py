"""So sánh mô hình Logistic Regression tự cài đặt với scikit-learn.

Hai mô hình phải dùng cùng tập train, cùng ma trận TF-IDF, cùng ngưỡng 0.5 và cùng
hàm mục tiêu (l2 = l2_from_sklearn_c(C, số mẫu train)). Ngoài các chỉ số phân loại,
file này đo thêm: thời gian huấn luyện, độ đồng nhất của dự đoán, độ giống nhau của
hệ số, và khoảng cách hàm mục tiêu để biết mô hình tự cài đã hội tụ chưa.
"""
import os
import time

import numpy as np
import pandas as pd

from src.evaluation import evaluate, log_loss_score, metrics_table


def time_it(func, *args, **kwargs):
    """Chạy func và trả về (kết quả, số giây)."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    return result, time.perf_counter() - start


def objective_value(X, y, w, b, l2):
    """Hàm mục tiêu: log loss trung bình + (l2/2)*||w||^2 (không phạt bias).

    Dùng chung công thức cho cả hai mô hình để so sánh trực tiếp.
    """
    z = np.asarray(X @ w).ravel() + b
    y = np.asarray(y, dtype=float).ravel()
    data_loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
    return data_loss + 0.5 * l2 * float(w @ w)


def prediction_agreement(pred_a, pred_b):
    """Tỉ lệ email hai mô hình dự đoán giống nhau và số email khác nhau."""
    pred_a = np.asarray(pred_a).ravel()
    pred_b = np.asarray(pred_b).ravel()
    diff = int(np.sum(pred_a != pred_b))
    return {"agreement": 1.0 - diff / len(pred_a), "n_different": diff}


def probability_gap(p_a, p_b):
    """Chênh lệch xác suất spam giữa hai mô hình."""
    d = np.abs(np.asarray(p_a).ravel() - np.asarray(p_b).ravel())
    return {"mean_abs_diff": float(d.mean()), "max_abs_diff": float(d.max())}


def coefficient_similarity(w_a, w_b):
    """Độ giống nhau của vector hệ số: tương quan Pearson, cosine, chênh lệch lớn nhất."""
    w_a = np.asarray(w_a, dtype=float).ravel()
    w_b = np.asarray(w_b, dtype=float).ravel()
    denom = np.linalg.norm(w_a) * np.linalg.norm(w_b)
    return {
        "pearson": float(np.corrcoef(w_a, w_b)[0, 1]),
        "cosine": float(w_a @ w_b / denom) if denom > 0 else 0.0,
        "max_abs_diff": float(np.abs(w_a - w_b).max()),
        "norm_scratch": float(np.linalg.norm(w_a)),
        "norm_sklearn": float(np.linalg.norm(w_b)),
    }


def run_comparison(scratch, sk_model, X_train, y_train, X_test, y_test,
                   l2, time_scratch, time_sklearn, out_dir=None):
    """So sánh hai mô hình đã huấn luyện. Trả về dict kết quả, lưu bảng và đồ thị vào out_dir.

    time_scratch, time_sklearn: thời gian huấn luyện (giây), đo bằng time_it.
    Chỉ số phân loại tính trên tập test; hàm mục tiêu tính trên tập train. Chỉ lưu bảng, không vẽ hình.
    """
    pred_s = scratch.predict(X_test)
    pred_k = sk_model.predict(X_test)
    p_s = scratch.predict_proba(X_test)[:, 1]
    p_k = sk_model.predict_proba(X_test)[:, 1]

    m_s = evaluate(y_test, pred_s)
    m_k = evaluate(y_test, pred_k)
    table = metrics_table({"Tự cài đặt": m_s, "scikit-learn": m_k})
    table["Log loss (test)"] = [round(log_loss_score(y_test, p_s), 4),
                                round(log_loss_score(y_test, p_k), 4)]
    table["Thời gian huấn luyện (s)"] = [round(time_scratch, 2), round(time_sklearn, 2)]
    table["Số vòng lặp"] = [int(scratch.n_epochs_run_), int(np.ravel(sk_model.n_iter_)[0])]

    w_s = np.ravel(scratch.coef_)
    w_k = np.ravel(sk_model.coef_)
    b_s = float(np.ravel(scratch.intercept_)[0])
    b_k = float(np.ravel(sk_model.intercept_)[0])
    obj_s = objective_value(X_train, y_train, w_s, b_s, l2)
    obj_k = objective_value(X_train, y_train, w_k, b_k, l2)

    agree = prediction_agreement(pred_s, pred_k)
    prob = probability_gap(p_s, p_k)
    coef = coefficient_similarity(w_s, w_k)
    objective = {
        "objective_scratch": obj_s,
        "objective_sklearn": obj_k,
        "gap": obj_s - obj_k,
        "relative_gap": (obj_s - obj_k) / abs(obj_k) if obj_k != 0 else float("nan"),
    }

    print("SO SÁNH TRÊN TẬP TEST:")
    print(table.to_string(index=False))
    print("\nĐỘ ĐỒNG NHẤT:")
    print(f"- Dự đoán giống nhau: {agree['agreement'] * 100:.2f}% "
          f"({agree['n_different']:,} email khác nhau)")
    print(f"- Chênh lệch xác suất spam: trung bình {prob['mean_abs_diff']:.2e}, "
          f"lớn nhất {prob['max_abs_diff']:.2e}")
    print("\nHỆ SỐ MÔ HÌNH:")
    print(f"- Tương quan Pearson: {coef['pearson']:.6f} | cosine: {coef['cosine']:.6f}")
    print(f"- Chênh lệch tuyệt đối lớn nhất: {coef['max_abs_diff']:.4f}")
    print(f"- Chuẩn ||w||: tự cài {coef['norm_scratch']:.4f} | sklearn {coef['norm_sklearn']:.4f}")
    print("\nHÀM MỤC TIÊU TRÊN TẬP TRAIN (cùng l2):")
    print(f"- Tự cài đặt : {obj_s:.8f}")
    print(f"- scikit-learn: {obj_k:.8f}")
    print(f"- Chênh lệch  : {objective['gap']:+.2e} (tương đối {objective['relative_gap']:+.2e})")
    if objective["relative_gap"] > 1e-3:
        print("  Mô hình tự cài còn cao hơn nghiệm tối ưu của sklearn đáng kể: chưa hội tụ. "
              "Cân nhắc tăng n_epochs.")
    else:
        print("  Mô hình tự cài đã hội tụ gần nghiệm của sklearn (khoảng cách tương đối <= 1e-3).")
    print(f"- Thời gian: tự cài {time_scratch:.2f}s | sklearn {time_sklearn:.2f}s")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        table.to_csv(os.path.join(out_dir, "comparison_table.csv"), index=False, encoding="utf-8-sig")
    if out_dir is not None:
        print(f"\nĐã lưu comparison_table.csv vào: {out_dir}")

    return {
        "table": table, "metrics_scratch": m_s, "metrics_sklearn": m_k,
        "agreement": agree, "probability": prob, "coef": coef, "objective": objective,
        "pred_scratch": pred_s, "pred_sklearn": pred_k,
    }
