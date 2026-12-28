"""Dự đoán một email mới là thư rác hay thư thường.

Dùng đúng `clean_text` của bước huấn luyện và vectorizer TF-IDF đã lưu, nên email mới
được xử lý giống hệt dữ liệu train.

Chạy từ thư mục gốc của project:
    python -m src.prediction --text "Congratulations, you won a free prize, click now"
    python -m src.prediction --file email.txt --model sklearn
    python -m src.prediction            # chế độ nhập tay, gõ 'q' để thoát
"""
import argparse
import os

import numpy as np

from src.features import load_vectorizer
from src.logistic_regression_scratch import LogisticRegressionScratch
from src.model_sklearn import load_sklearn_model
from src.preprocessing import clean_text

MODEL_DIR = "models"
THRESHOLD = 0.5
MIN_WORDS = 3   # phải bằng MIN_WORDS trong main.py

LABEL_NAMES = {0: "Thư bình thường (Ham)", 1: "Thư rác (Spam)"}


def load_models(model_dir=MODEL_DIR):
    """Nạp vectorizer và hai mô hình đã lưu bởi main.py."""
    vectorizer = load_vectorizer(os.path.join(model_dir, "tfidf_vectorizer.joblib"))
    scratch = LogisticRegressionScratch.load(os.path.join(model_dir, "lr_scratch.npz"))
    sk = load_sklearn_model(os.path.join(model_dir, "lr_sklearn.joblib"))
    return vectorizer, {"scratch": scratch, "sklearn": sk}


def top_contributing_words(x_row, coef, vocab, n_top=5):
    """Các từ trong email đóng góp nhiều nhất vào điểm spam hoặc ham.

    Đóng góp của từ = giá trị TF-IDF trong email x trọng số của từ trong mô hình.
    """
    contrib = x_row.data * np.ravel(coef)[x_row.indices]
    words = np.asarray(vocab)[x_row.indices]
    order = np.argsort(contrib)
    spam = [(words[i], float(contrib[i])) for i in order[::-1][:n_top] if contrib[i] > 0]
    ham = [(words[i], float(contrib[i])) for i in order[:n_top] if contrib[i] < 0]
    return spam, ham


def predict_email(text, model, vectorizer, threshold=THRESHOLD, n_top=5):
    """Dự đoán một email. Trả về dict gồm nhãn, xác suất spam, cảnh báo và từ đóng góp."""
    cleaned = clean_text(text)
    n_words = len(cleaned.split())
    X = vectorizer.transform([cleaned]).tocsr()

    warnings = []
    if n_words < MIN_WORDS:
        warnings.append(f"Email chỉ có {n_words} từ sau làm sạch (< {MIN_WORDS}), "
                        "mô hình không được huấn luyện trên email ngắn như vậy.")
    if X.nnz == 0:
        warnings.append("Không có từ nào nằm trong từ vựng TF-IDF, kết quả chỉ dựa vào hệ số chặn.")

    p_spam = float(model.predict_proba(X)[0, 1])
    label = int(p_spam >= threshold)
    spam_words, ham_words = top_contributing_words(
        X[0], model.coef_, vectorizer.get_feature_names_out(), n_top)
    return {"label": label, "p_spam": p_spam, "warnings": warnings,
            "spam_words": spam_words, "ham_words": ham_words}


def print_prediction(name, result):
    print(f"\n[{name}] {LABEL_NAMES[result['label']]} | xác suất spam = {result['p_spam']:.4f}")
    if result["spam_words"]:
        print("  Từ đẩy về phía spam: "
              + ", ".join(f"{w} ({c:+.3f})" for w, c in result["spam_words"]))
    if result["ham_words"]:
        print("  Từ đẩy về phía ham : "
              + ", ".join(f"{w} ({c:+.3f})" for w, c in result["ham_words"]))
    for w in result["warnings"]:
        print(f"  Cảnh báo: {w}")


def run(text, models, vectorizer, which):
    names = ["scratch", "sklearn"] if which == "both" else [which]
    display = {"scratch": "Tự cài đặt", "sklearn": "scikit-learn"}
    for key in names:
        print_prediction(display[key], predict_email(text, models[key], vectorizer))


def main():
    parser = argparse.ArgumentParser(description="Phân loại một email là spam hoặc ham.")
    parser.add_argument("--text", help="nội dung email")
    parser.add_argument("--file", help="đường dẫn file văn bản chứa email")
    parser.add_argument("--model", choices=["scratch", "sklearn", "both"], default="both")
    parser.add_argument("--model-dir", default=MODEL_DIR)
    args = parser.parse_args()

    vectorizer, models = load_models(args.model_dir)

    if args.text:
        run(args.text, models, vectorizer, args.model)
    elif args.file:
        with open(args.file, encoding="utf-8", errors="replace") as f:
            run(f.read(), models, vectorizer, args.model)
    else:
        print("Nhập nội dung email (một dòng), gõ 'q' để thoát.")
        while True:
            text = input("\n> ").strip()
            if text.lower() in ("q", "quit", "exit"):
                break
            if text:
                run(text, models, vectorizer, args.model)


if __name__ == "__main__":
    main()
