# Phân loại thư rác bằng Logistic Regression

Phân loại email thành **Spam** (thư rác) hoặc **Ham** (thư thường). Văn bản được biểu diễn bằng **TF-IDF**; mô hình **Logistic Regression được tự cài đặt** bằng NumPy/SciPy (gradient descent có momentum, phạt L2) và đối chiếu với `LogisticRegression` của Scikit-learn.

Đồ án học phần Học Máy – Trường ĐH Ngoại ngữ – Tin học TP.HCM (HUFLIT), học kỳ 1 năm học 2026–2027.

## Kết quả chính (tập test: 16 219 email)

| Mô hình | Accuracy | Precision | Recall | F1 | Thời gian huấn luyện |
|---|---|---|---|---|---|
| Tự cài đặt (gradient descent + momentum) | **98,49%** | 98,03% | 99,16% | **98,59%** | ≈ 110 s (2 534 epoch) |
| Scikit-learn (L-BFGS) | 98,51% | 98,06% | 99,17% | 98,61% | ≈ 5 s (30 vòng lặp) |

- Hai mô hình **dự đoán trùng 99,98%** trên tập test; giá trị hàm mục tiêu chỉ chênh **0,046%**.
- Mô hình tự cài đạt **9/9 bài kiểm thử** (pytest), gồm gradient checking (sai số tương đối < 10⁻⁶).

![Ma trận nhầm lẫn](figures/confusion_matrix.png)

![Accuracy và log loss theo số vòng lặp](figures/training_curves.png)

## Nhận xét từ phân tích lỗi

- **Chặn nhầm nhiều hơn bỏ sót:** 172 thư thường bị chặn nhầm (FP) so với 73 thư rác bị lọt (FN), gấp khoảng 2,4 lần. Hướng cải thiện: nâng ngưỡng phân loại trên 0,5, chọn trên tập valid.
- **Email ngắn khó đoán nhất:** email từ 20 từ trở xuống có tỷ lệ lỗi cao nhất (5,54%).
- **Mô hình dựa một phần vào nguồn dữ liệu:** từ có trọng số lớn nhất là “enron” (tên công ty có hộp thư dùng làm dữ liệu Ham), nên kết quả có thể giảm trên email từ nguồn khác. Một số ca chặn nhầm thực chất là thư quảng cáo bị gán nhãn Ham.

## Quy trình

![Quy trình xử lý dữ liệu](figures/pipeline.png)

- **Dữ liệu:** 83 448 email → làm sạch, loại email dưới 3 từ, nhãn mâu thuẫn và trùng lặp → còn 81 095 email; chia train/valid/test = 70/10/20 (stratify, seed 42).
- **Đặc trưng:** TF-IDF (bỏ stop words tiếng Anh, `min_df = 5`, tối đa 20 000 từ, chuẩn hóa L2), chỉ học trên tập train; lưu dạng ma trận thưa CSR.
- **Mô hình tự cài:** sigmoid, log loss ổn định số học, phạt L2 với λ = 1/(C·m), momentum (η = 2, β = 0,95), dừng khi |ΔJ| < 10⁻⁷.
- **Đối chiếu:** Scikit-learn với cùng hàm mục tiêu (C = 1), so sánh chỉ số, dự đoán và trọng số.

## Cấu trúc thư mục

```
├── main.py                          # chạy toàn bộ pipeline
├── requirements.txt
├── data/                            # đặt combined_data.csv tại đây (xem data/README.md)
├── src/
│   ├── data_loader.py               # đọc CSV, kiểm tra cột và nhãn
│   ├── eda.py                       # khám phá dữ liệu
│   ├── preprocessing.py             # làm sạch, lọc, chia tập
│   ├── features.py                  # TF-IDF
│   ├── logistic_regression_scratch.py  # Logistic Regression tự cài đặt
│   ├── model_sklearn.py             # Logistic Regression của Scikit-learn
│   ├── evaluation.py                # Accuracy, Precision, Recall, F1, ma trận nhầm lẫn
│   ├── comparison.py                # so sánh hai mô hình
│   ├── curve_comparison.py          # đồ thị loss/accuracy theo vòng lặp
│   ├── error_analysis.py            # phân tích lỗi FP/FN, trọng số từ
│   └── prediction.py                # dự đoán email mới
├── tests/test_gradient.py           # 9 bài kiểm thử cho mô hình tự cài
├── notebooks/experiment_colab.ipynb # notebook chạy trên Google Colab (có sẵn kết quả)
├── figures/                         # hình kết quả
└── report/BaoCao_PhanLoaiThuRac.pdf # báo cáo đầy đủ
```

## Cách chạy

```bash
pip install -r requirements.txt
# tải dữ liệu vào data/combined_data.csv (xem data/README.md)
python -m pytest tests -q   # 9 bài kiểm thử
python main.py              # toàn bộ pipeline, khoảng 15–20 phút
python -m src.prediction --text "Congratulations! You have won a free prize. Click here to claim your reward now"
```

`src.prediction` dùng mô hình đã lưu trong `models/` (được tạo khi chạy `main.py`).

## Công cụ

Python · NumPy · SciPy (sparse) · Pandas · Scikit-learn · Matplotlib · joblib · pytest · Google Colab

## Thành viên

| Thành viên | Phần việc chính |
|---|---|
| **Đỗ Nguyên Khang** | Cài đặt mô hình tự xây dựng và mô hình Scikit-learn, kiểm thử, đánh giá và so sánh mô hình, dự đoán email mới; cùng phụ trách phân tích lỗi, tích hợp và chạy thực nghiệm |
| **Trần Vũ Đăng Khôi** | Cơ sở lý thuyết, khám phá dữ liệu, tiền xử lý và xây dựng đặc trưng TF-IDF, viết báo cáo; cùng phụ trách phân tích lỗi, tích hợp và chạy thực nghiệm |

Giảng viên hướng dẫn: ThS. Huỳnh Thành Lộc.
