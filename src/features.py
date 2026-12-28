"""Xây dựng đặc trưng TF-IDF.

Bộ từ vựng và giá trị idf CHỈ được học từ tập train. Valid và test chỉ được
biến đổi (transform) bằng bộ từ vựng đó, để không rò rỉ thông tin.
"""
import os

import joblib
import numpy as np
from scipy.sparse.linalg import norm as sparse_norm
from sklearn.feature_extraction.text import TfidfVectorizer


def build_vectorizer(min_df, max_features):
    """Tạo TfidfVectorizer: bỏ stopword tiếng Anh, bỏ từ hiếm, giới hạn số đặc trưng.

    Các tham số còn lại giữ mặc định của scikit-learn: chuẩn hóa L2 mỗi vector,
    idf có làm trơn, chỉ giữ từ có từ 2 ký tự trở lên.
    """
    return TfidfVectorizer(
        stop_words="english",
        min_df=min_df,
        max_features=max_features,
    )


def fit_transform_features(train_df, val_df, test_df, min_df, max_features,
                           text_col="text_clean"):
    """Fit vectorizer trên train, rồi transform cả ba tập.

    Trả về (vectorizer, X_train, X_val, X_test). Nhãn lấy từ cột "label" của
    từng DataFrame, thứ tự dòng của X khớp với thứ tự dòng của DataFrame.
    """
    vectorizer = build_vectorizer(min_df, max_features)
    X_train = vectorizer.fit_transform(train_df[text_col])
    X_val = vectorizer.transform(val_df[text_col])
    X_test = vectorizer.transform(test_df[text_col])
    return vectorizer, X_train, X_val, X_test


def vocabulary_size_min_df(train_df, min_df, text_col="text_clean"):
    """Kích thước bộ từ vựng chỉ với ngưỡng min_df (chưa giới hạn max_features).

    Dùng để so với max_features, ví dụ "min_df = 5 cho 58.270 từ, giữ 20.000".
    """
    vectorizer = TfidfVectorizer(stop_words="english", min_df=min_df)
    vectorizer.fit(train_df[text_col])
    return len(vectorizer.vocabulary_)


def describe_features(vectorizer, X_train, X_val, X_test, n_words=10):
    """In các chỉ tiêu của ma trận đặc trưng như mục 3.4 của báo cáo."""
    print("KÍCH THƯỚC MA TRẬN ĐẶC TRƯNG:")
    print(f"- train: {X_train.shape[0]:,} x {X_train.shape[1]:,}")
    print(f"- valid: {X_val.shape[0]:,} x {X_val.shape[1]:,}")
    print(f"- test : {X_test.shape[0]:,} x {X_test.shape[1]:,}")
    print(f"- kiểu lưu trữ: {X_train.format.upper()} (ma trận thưa)")

    n_rows, n_cols = X_train.shape
    nnz_per_row = np.diff(X_train.indptr)
    sparsity = (1 - X_train.nnz / (n_rows * n_cols)) * 100
    print("\nĐỘ THƯA (tập train):")
    print(f"- số đặc trưng khác 0 mỗi email: trung bình {nnz_per_row.mean():.1f}, "
          f"trung vị {np.median(nnz_per_row):.0f}, nhỏ nhất {nnz_per_row.min()}, "
          f"lớn nhất {nnz_per_row.max():,}")
    print(f"- độ thưa: {sparsity:.3f}% phần tử bằng 0")

    sparse_mb = (X_train.data.nbytes + X_train.indices.nbytes + X_train.indptr.nbytes) / 1e6
    dense_gb = n_rows * n_cols * 8 / 1e9
    print(f"- dung lượng dạng thưa: {sparse_mb:.1f} MB "
          f"(dạng dày đặc cần khoảng {dense_gb:.1f} GB)")

    norms = sparse_norm(X_train, axis=1)
    nonzero_norms = norms[norms > 0]
    print(f"- chuẩn L2 của email có đặc trưng: nhỏ nhất {nonzero_norms.min():.4f}, "
          f"lớn nhất {nonzero_norms.max():.4f}")

    print("\nEMAIL KHÔNG CÓ ĐẶC TRƯNG NÀO (vector toàn 0):")
    for name, X in [("train", X_train), ("valid", X_val), ("test", X_test)]:
        n_empty = int((np.diff(X.indptr) == 0).sum())
        print(f"- {name}: {n_empty:,} / {X.shape[0]:,}")

    words = vectorizer.get_feature_names_out()
    idf = vectorizer.idf_
    order = np.argsort(idf)
    lowest = [f"{words[i]} ({idf[i]:.3f})" for i in order[:n_words]]
    highest = [f"{words[i]} ({idf[i]:.3f})" for i in order[::-1][:n_words]]
    print(f"\n{n_words} TỪ CÓ IDF THẤP NHẤT: " + ", ".join(lowest))
    print(f"{n_words} TỪ CÓ IDF CAO NHẤT: " + ", ".join(highest))


def save_vectorizer(vectorizer, path):
    """Lưu vectorizer đã fit. Bắt buộc phải có để dự đoán email mới."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    joblib.dump(vectorizer, path)


def load_vectorizer(path):
    """Nạp vectorizer đã lưu."""
    return joblib.load(path)
