import pandas as pd

REQUIRED_COLUMNS = ["label", "text"]


def load_data(file_path):
    """Đọc CSV và kiểm tra cấu trúc cơ bản (cột, kiểu nhãn).

    Không reset index: chỉ số của DataFrame chính là số thứ tự dòng trong
    file gốc, dùng để truy vết email ở bước phân tích lỗi.
    """
    df = pd.read_csv(file_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Thiếu cột {missing}. Các cột hiện có: {df.columns.tolist()}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    n_missing_text = int(df["text"].isna().sum())
    if n_missing_text:
        print(f"Cảnh báo: {n_missing_text} email thiếu text, đã thay bằng chuỗi rỗng.")
    df["text"] = df["text"].fillna("").astype(str)

    labels = set(df["label"].unique())
    if not labels <= {0, 1}:
        raise ValueError(f"Nhãn phải là 0 hoặc 1, nhưng có: {labels}")

    return df
