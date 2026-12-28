"""Logistic Regression nhị phân tự cài đặt (chỉ dùng numpy và scipy.sparse).

Hàm mục tiêu (tối thiểu hóa), với m mẫu:
    J(w, b) = (1/m) * sum_i [ log(1 + exp(z_i)) - y_i * z_i ] + (l2 / 2) * ||w||^2
    z_i = w . x_i + b
Số hạng đầu chính là cross-entropy -[y log p + (1-y) log(1-p)] viết ở dạng ổn
định số học. Hệ số chặn b không bị phạt.

Cập nhật tham số (gradient descent, có thể kèm momentum):
    w <- w - lr * [ (1/m) * X^T (p - y) + l2 * w ]
    b <- b - lr * (1/m) * sum(p - y)
"""
import os

import numpy as np
import scipy.sparse as sp


def l2_from_sklearn_c(C, n_samples):
    """Quy đổi hệ số C của sklearn sang l2 của mô hình này.

    sklearn tối thiểu hóa 0.5*||w||^2 + C * sum(loss_i). Chia cho C*m ta được
    mean(loss) + (1/(2*C*m))*||w||^2, tức l2 = 1 / (C * m). Dùng giá trị này
    để hai mô hình tối ưu CÙNG một hàm mục tiêu khi so sánh.
    """
    return 1.0 / (C * n_samples)


class LogisticRegressionScratch:
    """Logistic Regression nhị phân, huấn luyện bằng (mini-batch) gradient descent.

    Tham số:
        lr         tốc độ học.
        n_epochs   số epoch tối đa (1 epoch = một lượt qua toàn bộ tập train).
        l2         hệ số phạt L2 (xem l2_from_sklearn_c để quy đổi từ C của sklearn).
        batch_size None = dùng toàn bộ dữ liệu mỗi bước (full-batch, tất định);
                   số nguyên = mini-batch ngẫu nhiên.
        momentum   hệ số momentum (0 = gradient descent thuần).
        tol        dừng khi hàm mục tiêu thay đổi tuyệt đối giữa hai epoch nhỏ hơn tol.
        seed       seed cho việc xáo trộn mini-batch.
        verbose    in tiến trình sau mỗi `verbose` epoch (0 = không in).

    Thuộc tính sau khi fit (cùng tên và hình dạng với scikit-learn):
        coef_       mảng (1, n_features)
        intercept_  mảng (1,)
        history_    dict: train_loss (log loss, không tính phạt), objective
                    (log loss cộng phạt L2), val_loss, val_accuracy (nếu có tập valid)
    """

    def __init__(self, lr=1.0, n_epochs=500, l2=0.0, batch_size=None,
                 momentum=0.0, tol=1e-7, seed=42, verbose=0):
        self.lr = lr
        self.n_epochs = n_epochs
        self.l2 = l2
        self.batch_size = batch_size
        self.momentum = momentum
        self.tol = tol
        self.seed = seed
        self.verbose = verbose

        self.coef_ = None
        self.intercept_ = None
        self.history_ = None
        self.n_epochs_run_ = 0

    # ------------------------------------------------------------------
    # Thành phần toán học
    # ------------------------------------------------------------------
    @staticmethod
    def _sigmoid(z):
        """sigmoid(z) = 1 / (1 + e^-z), cắt z để tránh tràn số."""
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def _check_X(X):
        if not sp.issparse(X):
            X = sp.csr_matrix(X)
        return X.tocsr().astype(np.float64, copy=False)

    def _loss(self, X, y, w, b):
        """Trả về (log loss trung bình, hàm mục tiêu có phạt L2)."""
        z = X @ w + b
        data_loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
        objective = data_loss + 0.5 * self.l2 * float(w @ w)
        return data_loss, objective

    def _gradient(self, X, y, w, b):
        """Gradient của hàm mục tiêu theo w và b trên (X, y)."""
        z = X @ w + b
        err = self._sigmoid(z) - y
        grad_w = (X.T @ err) / X.shape[0] + self.l2 * w
        grad_b = float(err.mean())
        return grad_w, grad_b

    # ------------------------------------------------------------------
    # Huấn luyện
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None):
        """Huấn luyện trên (X, y). Nếu có (X_val, y_val) thì ghi lại loss/accuracy valid
        sau mỗi epoch (chỉ để theo dõi, không ảnh hưởng quá trình huấn luyện)."""
        X = self._check_X(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("X và y có số mẫu khác nhau")
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("Nhãn y phải là 0 hoặc 1")

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val = self._check_X(X_val)
            y_val = np.asarray(y_val, dtype=np.float64).ravel()

        m, n = X.shape
        w = np.zeros(n)
        b = 0.0
        vw = np.zeros(n)
        vb = 0.0
        rng = np.random.default_rng(self.seed)

        history = {"train_loss": [], "objective": [], "train_accuracy": [],
                   "val_loss": [], "val_accuracy": []}
        prev_objective = np.inf

        for epoch in range(1, self.n_epochs + 1):
            if self.batch_size is None or self.batch_size >= m:
                batches = [None]
            else:
                perm = rng.permutation(m)
                batches = [perm[s:s + self.batch_size]
                           for s in range(0, m, self.batch_size)]

            for idx in batches:
                if idx is None:
                    Xb, yb = X, y
                else:
                    Xb, yb = X[idx], y[idx]
                grad_w, grad_b = self._gradient(Xb, yb, w, b)
                vw = self.momentum * vw - self.lr * grad_w
                vb = self.momentum * vb - self.lr * grad_b
                w = w + vw
                b = b + vb

            data_loss, objective = self._loss(X, y, w, b)
            if not np.isfinite(objective):
                raise FloatingPointError(
                    f"Loss không hữu hạn ở epoch {epoch}: hãy giảm lr")
            history["train_loss"].append(data_loss)
            history["objective"].append(objective)
            train_pred = (X @ w + b >= 0).astype(np.float64)
            history["train_accuracy"].append(float(np.mean(train_pred == y)))

            if has_val:
                val_loss, _ = self._loss(X_val, y_val, w, b)
                val_pred = (X_val @ w + b >= 0).astype(np.float64)
                history["val_loss"].append(val_loss)
                history["val_accuracy"].append(float(np.mean(val_pred == y_val)))

            if self.verbose and epoch % self.verbose == 0:
                msg = f"epoch {epoch:>5} | loss {data_loss:.6f} | mục tiêu {objective:.6f}"
                if has_val:
                    msg += (f" | valid loss {history['val_loss'][-1]:.6f}"
                            f" | valid acc {history['val_accuracy'][-1]:.4f}")
                print(msg)

            self.n_epochs_run_ = epoch
            if abs(prev_objective - objective) < self.tol:
                break
            prev_objective = objective

        self.coef_ = w.reshape(1, -1)
        self.intercept_ = np.array([b])
        self.history_ = {k: np.array(v) for k, v in history.items()}
        return self

    # ------------------------------------------------------------------
    # Dự đoán
    # ------------------------------------------------------------------
    def _check_fitted(self):
        if self.coef_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện: hãy gọi fit trước")

    def decision_function(self, X):
        """z = w . x + b cho từng mẫu."""
        self._check_fitted()
        X = self._check_X(X)
        return X @ self.coef_.ravel() + self.intercept_[0]

    def predict_proba(self, X):
        """Mảng (n, 2): cột 0 là P(ham), cột 1 là P(spam) (giống scikit-learn)."""
        p_spam = self._sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p_spam, p_spam])

    def predict(self, X, threshold=0.5):
        """Nhãn 0/1: spam nếu P(spam) >= threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    # ------------------------------------------------------------------
    # Lưu / nạp
    # ------------------------------------------------------------------
    def save(self, path):
        """Lưu tham số, siêu tham số và lịch sử huấn luyện vào file .npz."""
        self._check_fitted()
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        np.savez(
            path,
            coef_=self.coef_,
            intercept_=self.intercept_,
            lr=self.lr,
            n_epochs=self.n_epochs,
            l2=self.l2,
            batch_size=0 if self.batch_size is None else self.batch_size,
            momentum=self.momentum,
            tol=self.tol,
            seed=self.seed,
            n_epochs_run=self.n_epochs_run_,
            **{f"history_{k}": v for k, v in self.history_.items()},
        )

    @classmethod
    def load(cls, path):
        """Nạp mô hình đã lưu bằng save."""
        d = np.load(path)
        batch_size = int(d["batch_size"])
        model = cls(
            lr=float(d["lr"]),
            n_epochs=int(d["n_epochs"]),
            l2=float(d["l2"]),
            batch_size=None if batch_size == 0 else batch_size,
            momentum=float(d["momentum"]),
            tol=float(d["tol"]),
            seed=int(d["seed"]),
        )
        model.coef_ = d["coef_"]
        model.intercept_ = d["intercept_"]
        model.n_epochs_run_ = int(d["n_epochs_run"])
        model.history_ = {k[len("history_"):]: d[k] for k in d.files if k.startswith("history_")}
        return model
