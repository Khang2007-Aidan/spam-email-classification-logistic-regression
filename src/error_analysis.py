"""Phân tích lỗi của mô hình phân loại thư rác trên tập test.

Nội dung:
- Danh sách FP (email thường bị báo là spam) và FN (spam bị bỏ sót), kèm văn bản gốc.
- Tỉ lệ lỗi theo độ dài email.
- Từ có trọng số lớn nhất, và trọng số của các từ đặc thù nguồn thư (enron, samba, ...)
  để kiểm tra mô hình có dựa vào dấu hiệu nguồn thay vì nội dung spam thật sự không.
- Số email hai mô hình cùng sai hoặc chỉ một mô hình sai.

Văn bản gốc lấy lại qua chỉ số dòng (index) mà data_loader và preprocessing đã giữ nguyên.
"""
import os

import numpy as np
import pandas as pd

# Các từ đặc thù nguồn thư đã phát hiện ở bước EDA (có thể thay bằng kết quả skewed_words)
SOURCE_WORDS = ("enron", "ethz", "samba", "kaminski", "viewcvs")
TYPE_NAMES = {"FP": "Thư thường bị báo là spam", "FN": "Spam bị bỏ sót"}


def collect_errors(df_raw, test_df, y_pred, p_spam):
    """Bảng các email dự đoán sai, sắp xếp theo mức độ tự tin sai giảm dần.

    df_raw: DataFrame gốc từ load_data (index = số dòng trong file CSV).
    test_df: tập test (giữ index gốc), thứ tự khớp với y_pred và p_spam.
    """
    y_true = test_df["label"].to_numpy()
    y_pred = np.asarray(y_pred).ravel()
    p_spam = np.asarray(p_spam).ravel()
    wrong = y_true != y_pred

    errors = pd.DataFrame({
        "row": test_df.index[wrong],
        "type": np.where(y_true[wrong] == 0, "FP", "FN"),
        "p_spam": p_spam[wrong].round(4),
        "n_words_clean": test_df["text_clean"].str.split().str.len().to_numpy()[wrong],
        "text": df_raw.loc[test_df.index[wrong], "text"].to_numpy(),
    })
    # Mức tự tin sai: FP thì p_spam càng cao càng sai nặng, FN thì p_spam càng thấp càng sai nặng
    errors["wrong_confidence"] = np.where(errors["type"] == "FP",
                                          errors["p_spam"], 1 - errors["p_spam"]).round(4)
    return errors.sort_values("wrong_confidence", ascending=False).reset_index(drop=True)


def show_errors(errors, n_show=5, max_chars=250):
    """In một số email sai nặng nhất của mỗi loại lỗi."""
    for kind in ("FP", "FN"):
        part = errors[errors["type"] == kind]
        print(f"\n{kind} - {TYPE_NAMES[kind]}: {len(part):,} email. "
              f"{min(n_show, len(part))} email sai nặng nhất:")
        for _, r in part.head(n_show).iterrows():
            snippet = " ".join(str(r["text"]).split())[:max_chars]
            print(f"  [dòng {r['row']}] p_spam={r['p_spam']:.3f}, {r['n_words_clean']} từ: {snippet}")


def errors_by_length(test_df, y_pred, bins=(0, 20, 50, 100, 300, 1000, np.inf)):
    """Tỉ lệ lỗi theo số từ (sau làm sạch) của email trong tập test."""
    y_true = test_df["label"].to_numpy()
    y_pred = np.asarray(y_pred).ravel()
    n_words = test_df["text_clean"].str.split().str.len().to_numpy()

    labels = [f"{int(lo)+1}-{int(hi)}" if np.isfinite(hi) else f">{int(lo)}"
              for lo, hi in zip(bins[:-1], bins[1:])]
    group = pd.cut(n_words, bins=list(bins), labels=labels, include_lowest=True)
    d = pd.DataFrame({"group": group, "FP": (y_true == 0) & (y_pred == 1),
                      "FN": (y_true == 1) & (y_pred == 0)})
    table = d.groupby("group", observed=False).agg(
        so_email=("FP", "size"), FP=("FP", "sum"), FN=("FN", "sum")).reset_index()
    table["Tỉ lệ lỗi (%)"] = ((table["FP"] + table["FN"]) / table["so_email"].clip(lower=1) * 100).round(2)
    table = table.rename(columns={"group": "Số từ", "so_email": "Số email"})
    print("\nTỈ LỆ LỖI THEO ĐỘ DÀI EMAIL:")
    print(table.to_string(index=False))
    return table


def top_weight_words(coef, vocab, n_top=20):
    """Các từ có trọng số lớn nhất về phía spam (dương) và phía ham (âm)."""
    coef = np.asarray(coef).ravel()
    vocab = np.asarray(vocab)
    order = np.argsort(coef)
    rows = []
    for name, idx in (("Spam", order[::-1][:n_top]), ("Ham", order[:n_top])):
        for rank, i in enumerate(idx, start=1):
            rows.append({"Hướng": name, "Hạng": rank, "Từ": vocab[i], "Trọng số": round(float(coef[i]), 4)})
    table = pd.DataFrame(rows)
    for name in ("Spam", "Ham"):
        part = table[table["Hướng"] == name]
        print(f"\n{n_top} từ có trọng số lớn nhất về phía {name}: "
              + ", ".join(f"{w} ({c:+.2f})" for w, c in zip(part["Từ"], part["Trọng số"])))
    return table


def source_word_weights(coef, vocab, words=SOURCE_WORDS):
    """Trọng số và thứ hạng theo |trọng số| của các từ đặc thù nguồn thư.

    Từ có hạng nhỏ (gần 1) nghĩa là mô hình dựa nhiều vào từ đó. Từ không có trong
    từ vựng TF-IDF (do min_df hoặc max_features) được ghi nhận riêng.
    """
    coef = np.asarray(coef).ravel()
    vocab_list = list(vocab)
    abs_rank = np.empty(len(coef), dtype=int)
    abs_rank[np.argsort(-np.abs(coef))] = np.arange(1, len(coef) + 1)

    rows = []
    for w in words:
        if w in vocab_list:
            i = vocab_list.index(w)
            rows.append({"Từ": w, "Trọng số": round(float(coef[i]), 4),
                         "Hạng theo |trọng số|": int(abs_rank[i]),
                         "Hướng": "Spam" if coef[i] > 0 else "Ham"})
        else:
            rows.append({"Từ": w, "Trọng số": None, "Hạng theo |trọng số|": None,
                         "Hướng": "Không có trong từ vựng"})
    table = pd.DataFrame(rows)
    print(f"\nTRỌNG SỐ CỦA TỪ ĐẶC THÙ NGUỒN THƯ (tổng {len(coef):,} từ):")
    print(table.to_string(index=False))
    return table


def error_overlap(y_true, pred_a, pred_b, name_a="Tự cài đặt", name_b="scikit-learn"):
    """Số email cả hai mô hình cùng sai, hoặc chỉ một mô hình sai."""
    y_true = np.asarray(y_true).ravel()
    wrong_a = np.asarray(pred_a).ravel() != y_true
    wrong_b = np.asarray(pred_b).ravel() != y_true
    table = pd.DataFrame([
        ("Cả hai cùng sai", int(np.sum(wrong_a & wrong_b))),
        (f"Chỉ {name_a} sai", int(np.sum(wrong_a & ~wrong_b))),
        (f"Chỉ {name_b} sai", int(np.sum(~wrong_a & wrong_b))),
        ("Cả hai cùng đúng", int(np.sum(~wrong_a & ~wrong_b))),
    ], columns=["Trường hợp", "Số email"])
    print("\nSỰ TRÙNG LẶP LỖI GIỮA HAI MÔ HÌNH:")
    print(table.to_string(index=False))
    return table


def run_error_analysis(df_raw, test_df, y_pred, p_spam, coef, vocab, out_dir,
                       pred_other=None, model_name="Tự cài đặt", other_name="scikit-learn",
                       n_show=5, n_top=20):
    """Chạy toàn bộ phân tích lỗi cho một mô hình, lưu bảng vào out_dir/error_analysis/.

    pred_other: dự đoán của mô hình còn lại (tùy chọn) để so sánh lỗi chung.
    coef, vocab: hệ số của mô hình và danh sách từ của vectorizer (get_feature_names_out()).
    """
    folder = os.path.join(out_dir, "error_analysis")
    os.makedirs(folder, exist_ok=True)

    def save(table, name):
        table.to_csv(os.path.join(folder, name), index=False, encoding="utf-8-sig")

    print(f"PHÂN TÍCH LỖI - {model_name}")
    errors = collect_errors(df_raw, test_df, y_pred, p_spam)
    show_errors(errors, n_show=n_show)
    save(errors[errors["type"] == "FP"], "false_positives.csv")
    save(errors[errors["type"] == "FN"], "false_negatives.csv")

    by_length = errors_by_length(test_df, y_pred)
    save(by_length, "errors_by_length.csv")
    top_words = top_weight_words(coef, vocab, n_top=n_top)
    save(top_words, "top_weight_words.csv")
    source = source_word_weights(coef, vocab)
    save(source, "source_word_weights.csv")

    result = {"errors": errors, "by_length": by_length, "top_words": top_words, "source_words": source}
    if pred_other is not None:
        overlap = error_overlap(test_df["label"].to_numpy(), y_pred, pred_other, model_name, other_name)
        save(overlap, "error_overlap.csv")
        result["overlap"] = overlap

    print(f"\nĐã lưu kết quả vào: {folder}")
    return result
