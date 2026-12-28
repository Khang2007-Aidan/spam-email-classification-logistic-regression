"""Tiền xử lý dữ liệu cho bài toán phân loại thư rác.

Thứ tự:
1. preprocess: làm sạch -> loại email quá ngắn -> loại nhãn mâu thuẫn
   -> loại trùng lặp (trên văn bản đã làm sạch).
2. split_data: chia train / valid / test, stratify theo nhãn.

Các bước ở (1) chỉ là quy tắc cố định, không học thông số từ dữ liệu nên không
gây rò rỉ. Các bước học từ dữ liệu (TF-IDF, chọn siêu tham số) phải nằm sau
bước chia và chỉ dùng tập train.
"""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

PLACEHOLDERS = ("escapenumber", "escapelong")
_NON_LETTER = re.compile(r"[^a-z]")


# ----------------------------------------------------------------------------
# Làm sạch văn bản
# ----------------------------------------------------------------------------
def clean_text(text):
    """Xóa ký hiệu escapenumber/escapelong, chỉ giữ chữ cái a-z.

    Các bước: chuyển chữ thường, xóa escapenumber / escapelong, thay mọi ký tự
    còn lại không phải a-z bằng khoảng trắng, bỏ các từ chỉ có một chữ cái,
    rồi gộp khoảng trắng.
    - Chữ số và dấu câu: bị loại.
    - Ký tự ngoài ASCII và ký tự điều khiển C1: bị loại. Phần lớn là văn bản
      lỗi mã hóa (ví dụ tiếng Trung bị đọc như Latin-1). Không bỏ dấu (NFKD)
      vì sẽ biến chúng thành các mảnh chữ vô nghĩa lọt qua bộ lọc email ngắn.
    - Từ một chữ cái: bị loại. Đây chủ yếu là chữ lẻ còn sót lại khi ký tự lạ
      bị thay bằng khoảng trắng. TfidfVectorizer mặc định cũng bỏ các từ này,
      nên không mất đặc trưng; email chỉ gồm chữ rác trở nên quá ngắn và bị
      filter_short loại mà không cần quy tắc riêng.
    - Khoảng trắng đầu/cuối: bị loại, vì dữ liệu gốc lệch về nhãn ham (72,7%
      các dòng bắt đầu bằng dấu cách là ham) nên có thể thành tín hiệu giả.
    Hàm này cũng phải được dùng trong prediction.py cho email mới.
    """
    text = text.lower()
    for placeholder in PLACEHOLDERS:
        text = text.replace(placeholder, " ")
    text = _NON_LETTER.sub(" ", text)
    return " ".join(w for w in text.split() if len(w) > 1)


def clean_dataframe(df, text_col="text", out_col="text_clean"):
    """Thêm cột văn bản đã làm sạch. Giữ nguyên cột gốc để phân tích lỗi."""
    df = df.copy()
    df[out_col] = df[text_col].map(clean_text)
    return df


def _letters_only(text):
    """Văn bản sau khi chuyển chữ thường, xóa placeholder và thay ký tự không phải a-z
    bằng khoảng trắng (chưa bỏ từ một chữ cái). Dùng cho cleaning_table, khớp với
    các bước đầu của clean_text."""
    text = text.str.lower()
    for placeholder in PLACEHOLDERS:
        text = text.str.replace(placeholder, " ", regex=False)
    return text.str.replace(r"[^a-z]", " ", regex=True)


def cleaning_table(df, text_col="text"):
    """Số email bị ảnh hưởng bởi từng quy tắc làm sạch trong clean_text.

    Đếm độc lập trên văn bản gốc nên một email có thể bị ảnh hưởng bởi nhiều quy
    tắc và các dòng không cộng lại thành tổng. Riêng quy tắc bỏ từ một chữ cái
    được đếm trên văn bản đã qua các quy tắc trước đó.
    """
    text = df[text_col].fillna("")
    letters = _letters_only(text)
    rules = [
        ("Chuyển chữ thường", text != text.str.lower()),
        ("Xóa khoảng trắng đầu/cuối", text != text.str.strip()),
        ("Xóa escapenumber / escapelong",
         text.str.contains("|".join(PLACEHOLDERS), regex=True)),
        ("Xóa chữ số", text.str.contains(r"[0-9]", regex=True)),
        ("Xóa dấu câu và ký hiệu ASCII",
         text.str.contains(r"[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e]", regex=True)),
        ("Xóa ký tự ngoài ASCII (gồm C1)", text.str.contains(r"[^\x00-\x7f]", regex=True)),
        ("Bỏ từ một chữ cái", letters.str.contains(r"(?:^| )[a-z](?: |$)", regex=True)),
    ]
    rows = []
    for name, mask in rules:
        rows.append({
            "Quy tắc làm sạch": name,
            "Số Email bị ảnh hưởng": int(mask.sum()),
            "Spam": int((mask & (df["label"] == 1)).sum()),
            "Ham": int((mask & (df["label"] == 0)).sum()),
            "Tỷ lệ (%)": round(mask.mean() * 100, 2),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Lọc email ngắn, loại nhãn mâu thuẫn và trùng lặp
# ----------------------------------------------------------------------------
def short_email_table(df, thresholds, text_col="text_clean"):
    """Số email có ít hơn từng ngưỡng số từ, chia theo nhãn."""
    n_words = df[text_col].str.split().str.len()
    rows = []
    for k in sorted(set(thresholds)):
        mask = n_words < k
        rows.append({
            "Điều kiện": f"Dưới {k} từ",
            "Số Email": int(mask.sum()),
            "Ham": int((mask & (df["label"] == 0)).sum()),
            "Spam": int((mask & (df["label"] == 1)).sum()),
        })
    return pd.DataFrame(rows)


def filter_short(df, min_words, text_col="text_clean"):
    """Loại email có ít hơn min_words từ (đếm sau khi làm sạch)."""
    n_words = df[text_col].str.split().str.len()
    return df[n_words >= min_words]


def remove_conflicting(df, text_col="text_clean"):
    """Xóa mọi bản ghi có cùng văn bản sạch nhưng xuất hiện với nhiều nhãn.

    Không xác định được nhãn đúng nên xóa tất cả các bản sao.
    """
    n_labels = df.groupby(text_col)["label"].transform("nunique")
    return df[n_labels == 1]


def remove_duplicates(df, text_col="text_clean"):
    """Giữ bản đầu tiên của mỗi văn bản sạch trùng lặp (cùng nhãn).

    Gọi sau remove_conflicting và trước khi chia tập, để không còn văn bản nào
    xuất hiện ở hai tập khác nhau.
    """
    return df.drop_duplicates(subset=text_col, keep="first")


def _step_row(name, df, n_prev):
    return {
        "Bước": name,
        "Số Email còn lại": len(df),
        "Spam": int((df["label"] == 1).sum()),
        "Ham": int((df["label"] == 0).sum()),
        "Số Email bị loại": 0 if n_prev is None else n_prev - len(df),
    }


def preprocess(df, min_words):
    """Làm sạch, lọc, loại nhãn mâu thuẫn và trùng lặp; in bảng thống kê từng bước.

    Ngưỡng min_words nên được chọn dựa vào bảng email quá ngắn in ra ở bước này.
    min_words phải >= 1: dữ liệu gốc có email chỉ gồm ký hiệu, chữ số hoặc
    văn bản lỗi mã hóa, sau khi làm sạch thành chuỗi rỗng, và chuỗi rỗng không
    được giữ lại.
    Trả về DataFrame có thêm cột text_clean, giữ nguyên chỉ số dòng của file gốc.
    """
    if min_words < 1:
        raise ValueError("min_words phải >= 1 để loại email rỗng sau khi làm sạch")

    steps = [_step_row("Dữ liệu ban đầu", df, None)]

    print("CÁC QUY TẮC LÀM SẠCH VĂN BẢN (một email có thể bị ảnh hưởng bởi nhiều quy tắc):")
    print(cleaning_table(df).to_string(index=False))

    df = clean_dataframe(df)
    steps.append(_step_row("Bước 1-3: Làm sạch văn bản (clean_text)", df,
                           steps[-1]["Số Email còn lại"]))
    print("\nEMAIL QUÁ NGẮN SAU LÀM SẠCH:")
    print(short_email_table(df, (1, min_words, 5, 10)).to_string(index=False))

    df = filter_short(df, min_words)
    steps.append(_step_row(f"Bước 4: Loại Email dưới {min_words} từ", df,
                           steps[-1]["Số Email còn lại"]))

    df = remove_conflicting(df)
    steps.append(_step_row("Bước 5: Loại văn bản có nhãn mâu thuẫn", df,
                           steps[-1]["Số Email còn lại"]))

    df = remove_duplicates(df)
    steps.append(_step_row("Bước 6: Loại văn bản trùng lặp (giữ bản đầu)", df,
                           steps[-1]["Số Email còn lại"]))

    print("\nCÁC BƯỚC TIỀN XỬ LÝ:")
    print(pd.DataFrame(steps).to_string(index=False))
    n_start = steps[0]["Số Email còn lại"]
    removed = n_start - len(df)
    print(f"\nTổng cộng {removed:,} email bị loại ({removed / n_start * 100:.2f}% dữ liệu).")
    return df


# ----------------------------------------------------------------------------
# Chia tập dữ liệu
# ----------------------------------------------------------------------------
def _split_table(parts):
    total = sum(len(d) for _, d in parts)
    rows = []
    for name, d in parts:
        rows.append({
            "Tập": name,
            "Số Email": len(d),
            "Ham": int((d["label"] == 0).sum()),
            "Spam": int((d["label"] == 1).sum()),
            "Tỷ lệ Spam (%)": round(d["label"].mean() * 100, 2),
            "Tỷ lệ so với tổng (%)": round(len(d) / total * 100, 2),
        })
    return pd.DataFrame(rows).to_string(index=False)


def split_data(df, val_size, test_size, seed):
    """Chia train / valid / test, stratify theo nhãn.

    val_size và test_size là tỉ lệ so với TOÀN BỘ dữ liệu
    (val_size=0.1, test_size=0.2 cho tỉ lệ 70/10/20).
    Trả về ba DataFrame để giữ văn bản gốc và chỉ số dòng cho phân tích lỗi.
    """
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size phải nhỏ hơn 1")

    rest_df, test_df = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["label"]
    )
    train_df, val_df = train_test_split(
        rest_df,
        test_size=val_size / (1 - test_size),
        random_state=seed,
        stratify=rest_df["label"],
    )
    print(_split_table([("train", train_df), ("valid", val_df), ("test", test_df)]))
    return train_df, val_df, test_df
