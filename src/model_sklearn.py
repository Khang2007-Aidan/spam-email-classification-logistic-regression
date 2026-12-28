"""Mô hình Logistic Regression của scikit-learn, dùng để đối chiếu với mô hình tự cài đặt.

Để so sánh công bằng, hai mô hình phải dùng CÙNG tập train, CÙNG ma trận TF-IDF
và CÙNG hàm mục tiêu: LogisticRegression(C) tương đương mô hình tự cài với
l2 = l2_from_sklearn_c(C, số mẫu train) (xem src/logistic_regression_scratch.py).
"""
import os

import joblib
from sklearn.linear_model import LogisticRegression


def create_sklearn_model(C, seed, max_iter=1000, tol=1e-6):
    """Tạo LogisticRegression, solver lbfgs. Phạt L2 là mặc định, độ mạnh do C quyết định.

    max_iter và tol được đặt chặt hơn mặc định của scikit-learn (100 và 1e-4)
    để mô hình hội tụ gần nghiệm tối ưu, tránh ConvergenceWarning khi so sánh.
    """
    return LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=max_iter,
        tol=tol,
        random_state=seed,
    )


def train_sklearn_model(model, X_train, y_train):
    """Huấn luyện mô hình trên tập train."""
    return model.fit(X_train, y_train)


def save_sklearn_model(model, path):
    """Lưu mô hình đã huấn luyện."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    joblib.dump(model, path)


def load_sklearn_model(path):
    """Nạp mô hình đã lưu."""
    return joblib.load(path)
