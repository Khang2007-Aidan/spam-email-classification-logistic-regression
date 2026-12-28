"""Chạy toàn bộ pipeline: phân loại thư rác bằng Logistic Regression.

combined_data.csv -> EDA -> làm sạch, lọc email ngắn, loại trùng -> chia train/valid/test
-> TF-IDF (fit trên train) -> Logistic Regression tự cài + scikit-learn
-> so sánh -> đánh giá -> phân tích lỗi.

Chạy từ thư mục gốc của project:  python main.py
"""
import os

from src.comparison import run_comparison, time_it
from src.curve_comparison import plot_model_curves, sklearn_history
from src.data_loader import load_data
from src.eda import run_eda_clean, run_eda_raw
from src.error_analysis import run_error_analysis
from src.evaluation import evaluate, plot_confusion_pair, print_report
from src.features import describe_features, fit_transform_features, save_vectorizer
from src.logistic_regression_scratch import LogisticRegressionScratch, l2_from_sklearn_c
from src.model_sklearn import create_sklearn_model, save_sklearn_model, train_sklearn_model
from src.preprocessing import preprocess, split_data

# ----------------------------------------------------------------------------
# Hằng số của thí nghiệm (đổi ở đây, không sửa trong các module)
# ----------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "combined_data.csv")  # tải từ Kaggle, xem data/README.md
OUT_DIR = "outputs"
MODEL_DIR = "models"

SEED = 42
VAL_SIZE = 0.1        # 10% tổng dữ liệu cho valid (chỉ để theo dõi, không tinh chỉnh)
TEST_SIZE = 0.2       # 20% tổng dữ liệu cho test (dùng một lần ở cuối)
MIN_WORDS = 3         # bỏ email ít hơn 3 từ sau làm sạch

MIN_DF = 5            # từ phải xuất hiện trong ít nhất 5 email train
MAX_FEATURES = 20000  # tối đa 20.000 đặc trưng TF-IDF

C = 1.0               # độ mạnh phạt L2 theo quy ước của scikit-learn
LR = 2.0              # tốc độ học của mô hình tự cài
MOMENTUM = 0.95       # momentum của gradient descent
N_EPOCHS = 3000       # số epoch tối đa của mô hình tự cài

SHOW = False          # False: chỉ lưu đồ thị ra file (phù hợp khi chạy bằng !python main.py)


def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Tải dữ liệu
    section("1. TẢI DỮ LIỆU")
    df = load_data(DATA_PATH)
    print(f"Đã tải {len(df):,} email từ {DATA_PATH}")

    # 2. Khám phá dữ liệu gốc (chỉ mô tả, không dùng để ra quyết định xử lý)
    section("2. KHÁM PHÁ DỮ LIỆU GỐC")
    run_eda_raw(df, os.path.join(OUT_DIR, "eda_raw"), show=SHOW)

    # 3. Làm sạch, lọc email ngắn, loại trùng, rồi chia train/valid/test
    section("3. TIỀN XỬ LÝ VÀ CHIA DỮ LIỆU")
    df_clean = preprocess(df, MIN_WORDS)
    train_df, val_df, test_df = split_data(df_clean, VAL_SIZE, TEST_SIZE, SEED)

    # 4. Khảo sát từ vựng chỉ trên tập train, để không để lộ thông tin tập test
    section("4. KHẢO SÁT TỪ VỰNG (CHỈ TẬP TRAIN)")
    run_eda_clean(df.loc[train_df.index], train_df, os.path.join(OUT_DIR, "eda_clean"), show=SHOW)

    # 5. TF-IDF: học từ vựng và idf chỉ trên train
    section("5. TRÍCH XUẤT ĐẶC TRƯNG TF-IDF")
    vectorizer, X_train, X_val, X_test = fit_transform_features(
        train_df, val_df, test_df, MIN_DF, MAX_FEATURES)
    describe_features(vectorizer, X_train, X_val, X_test)
    save_vectorizer(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    # 6. Huấn luyện hai mô hình trên cùng dữ liệu và cùng hàm mục tiêu
    section("6. HUẤN LUYỆN")
    l2 = l2_from_sklearn_c(C, X_train.shape[0])
    print(f"C = {C} tương ứng l2 = {l2:.3e} cho mô hình tự cài (m = {X_train.shape[0]:,})")

    print("\nMô hình tự cài đặt:")
    scratch = LogisticRegressionScratch(lr=LR, n_epochs=N_EPOCHS, l2=l2, momentum=MOMENTUM,
                                        seed=SEED, verbose=100)
    _, t_scratch = time_it(scratch.fit, X_train, y_train, X_val, y_val)
    print(f"Đã chạy {scratch.n_epochs_run_} epoch trong {t_scratch:.2f}s")

    print("\nMô hình scikit-learn:")
    sk = create_sklearn_model(C=C, seed=SEED)
    _, t_sk = time_it(train_sklearn_model, sk, X_train, y_train)
    print(f"Hoàn thành trong {t_sk:.2f}s")

    scratch.save(os.path.join(MODEL_DIR, "lr_scratch.npz"))
    save_sklearn_model(sk, os.path.join(MODEL_DIR, "lr_sklearn.joblib"))

    # 7. Kết quả trên tập valid (chỉ để theo dõi, không dùng để chọn lại siêu tham số)
    section("7. KẾT QUẢ TRÊN TẬP VALID (CHỈ THEO DÕI)")
    print_report("Tự cài đặt", evaluate(y_val, scratch.predict(X_val)))
    print_report("scikit-learn", evaluate(y_val, sk.predict(X_val)))

    # 8. So sánh trên tập test (dùng một lần)
    section("8. SO SÁNH HAI MÔ HÌNH TRÊN TẬP TEST")
    result = run_comparison(scratch, sk, X_train, y_train, X_test, y_test,
                            l2, t_scratch, t_sk, out_dir=OUT_DIR)

    # Hình 5.1: accuracy và log loss (train, valid) của hai mô hình
    sk_hist = sklearn_history(C, SEED, X_train, y_train, X_val, y_val,
                              max_iter=int(sk.n_iter_[0]), verbose=False)
    plot_model_curves(scratch, sk_hist, out_dir=OUT_DIR, show=SHOW)

    # 9. Đánh giá chi tiết và ma trận nhầm lẫn
    section("9. ĐÁNH GIÁ CHI TIẾT")
    print_report("Tự cài đặt", result["metrics_scratch"])
    print_report("scikit-learn", result["metrics_sklearn"])
    # Hình 5.2: ma trận nhầm lẫn của hai mô hình trên tập test
    plot_confusion_pair(y_test, result["pred_scratch"], result["pred_sklearn"],
                        "Tự cài đặt", "scikit-learn",
                        os.path.join(OUT_DIR, "fig_5_2_confusion.png"), show=SHOW)

    # 10. Phân tích lỗi cho từng mô hình
    section("10. PHÂN TÍCH LỖI")
    vocab = vectorizer.get_feature_names_out()
    run_error_analysis(
        df, test_df, result["pred_scratch"], scratch.predict_proba(X_test)[:, 1],
        scratch.coef_, vocab, os.path.join(OUT_DIR, "scratch"),
        pred_other=result["pred_sklearn"], model_name="Tự cài đặt", other_name="scikit-learn")
    run_error_analysis(
        df, test_df, result["pred_sklearn"], sk.predict_proba(X_test)[:, 1],
        sk.coef_, vocab, os.path.join(OUT_DIR, "sklearn"),
        pred_other=result["pred_scratch"], model_name="scikit-learn", other_name="Tự cài đặt")

    section("HOÀN THÀNH")
    print(f"Kết quả: {OUT_DIR}/ | Mô hình đã lưu: {MODEL_DIR}/")


if __name__ == "__main__":
    main()
