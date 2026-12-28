"""Kiểm thử mô hình Logistic Regression tự cài đặt.

Chạy từ thư mục gốc của project:  python -m pytest tests -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.logistic_regression_scratch import LogisticRegressionScratch, l2_from_sklearn_c


def make_data(n_samples=600, n_features=60, density=0.1, seed=0):
    """Ma trận thưa có mỗi hàng chuẩn hóa L2 (giống TF-IDF) và nhãn 0/1 ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    X = sp.random(n_samples, n_features, density=density, format="csr", random_state=seed)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    X = sp.csr_matrix(sp.diags(1.0 / norms) @ X)
    w_true = rng.normal(size=n_features) * 3
    p = 1.0 / (1.0 + np.exp(-(X @ w_true) * 4))
    y = (rng.random(n_samples) < p).astype(int)
    return X, y


def test_gradient_matches_numerical_gradient():
    """Gradient giải tích phải khớp gradient số (sai phân hữu hạn trung tâm)."""
    X, y = make_data(n_samples=40, n_features=30)
    y = y.astype(float)
    model = LogisticRegressionScratch(l2=0.05)
    rng = np.random.default_rng(1)
    w = rng.normal(size=X.shape[1]) * 0.1
    b = 0.3

    grad_w, grad_b = model._gradient(X, y, w, b)

    def objective(w_, b_):
        return model._loss(X, y, w_, b_)[1]

    eps = 1e-6
    num_w = np.zeros_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        num_w[j] = (objective(w + step, b) - objective(w - step, b)) / (2 * eps)
    num_b = (objective(w, b + eps) - objective(w, b - eps)) / (2 * eps)

    rel_error = np.linalg.norm(grad_w - num_w) / (np.linalg.norm(grad_w) + np.linalg.norm(num_w))
    assert rel_error < 1e-6
    assert grad_b == pytest.approx(num_b, rel=1e-5, abs=1e-8)


def test_loss_matches_sklearn_log_loss():
    """Log loss tự tính phải bằng log_loss của scikit-learn khi không có phạt."""
    X, y = make_data()
    w = np.random.default_rng(2).normal(size=X.shape[1])
    b = -0.2
    model = LogisticRegressionScratch(l2=0.0)
    data_loss, _ = model._loss(X, y.astype(float), w, b)
    p = LogisticRegressionScratch._sigmoid(X @ w + b)
    assert data_loss == pytest.approx(log_loss(y, p), rel=1e-8)


def test_sigmoid_is_numerically_stable():
    z = np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0])
    p = LogisticRegressionScratch._sigmoid(z)
    assert np.all(np.isfinite(p))
    assert p[0] == pytest.approx(0.0, abs=1e-12)
    assert p[2] == pytest.approx(0.5)
    assert p[-1] == pytest.approx(1.0)


def test_plain_gradient_descent_decreases_objective():
    """Gradient descent thuần (full-batch, không momentum) phải làm hàm mục tiêu giảm đều."""
    X, y = make_data()
    model = LogisticRegressionScratch(lr=1.0, n_epochs=100, l2=1e-3).fit(X, y)
    objective = model.history_["objective"]
    assert np.all(np.diff(objective) <= 1e-12)
    assert objective[-1] < objective[0]


def test_converges_to_same_solution_as_sklearn():
    """Cùng hàm mục tiêu (qua l2_from_sklearn_c) thì phải ra cùng nghiệm."""
    X, y = make_data(n_samples=1000, n_features=100, seed=3)
    C = 10.0
    mine = LogisticRegressionScratch(
        lr=2.0, n_epochs=30000, l2=l2_from_sklearn_c(C, X.shape[0]),
        momentum=0.9, tol=1e-12,
    ).fit(X, y)
    sk = LogisticRegression(C=C, solver="lbfgs", tol=1e-10, max_iter=10000).fit(X, y)

    assert np.mean(mine.predict(X) == sk.predict(X)) >= 0.99
    assert np.abs(mine.predict_proba(X) - sk.predict_proba(X)).max() < 1e-2


def test_mini_batch_is_reproducible_with_same_seed():
    X, y = make_data()
    kwargs = dict(lr=0.5, n_epochs=10, l2=1e-3, batch_size=64, momentum=0.9, seed=7)
    a = LogisticRegressionScratch(**kwargs).fit(X, y)
    b = LogisticRegressionScratch(**kwargs).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)
    assert np.allclose(a.intercept_, b.intercept_)


def test_save_and_load_roundtrip(tmp_path):
    X, y = make_data()
    model = LogisticRegressionScratch(lr=1.0, n_epochs=20, l2=1e-3).fit(X, y, X[:50], y[:50])
    path = str(tmp_path / "model.npz")
    model.save(path)
    loaded = LogisticRegressionScratch.load(path)
    assert np.array_equal(model.predict(X), loaded.predict(X))
    assert loaded.batch_size is None
    assert "val_loss" in loaded.history_


def test_rejects_invalid_labels():
    X, _ = make_data(n_samples=20)
    with pytest.raises(ValueError):
        LogisticRegressionScratch().fit(X, np.arange(20))


def test_predict_before_fit_raises():
    X, _ = make_data(n_samples=20)
    with pytest.raises(RuntimeError):
        LogisticRegressionScratch().predict(X)
