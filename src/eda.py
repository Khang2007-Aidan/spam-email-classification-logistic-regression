"""Khám phá dữ liệu (EDA) theo chương 3 của báo cáo.

Gồm hai phần:
- run_eda_raw: chạy trên dữ liệu gốc, trước khi làm sạch. Vẽ Hình 3.2, 3.3, 3.4.
- run_eda_clean: khảo sát từ vựng sau khi làm sạch (cần cả dữ liệu gốc và sạch). Vẽ Hình 3.5.
Các hàm không sửa df đầu vào. Kết quả in ra màn hình, bảng lưu .csv và hình lưu .png
(tên file fig_<số hình>_...) vào out_dir.
"""
import collections
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

LABEL_NAMES = {0: "Thư bình thường", 1: "Thư rác"}
COLORS = {0: "#4C78A8", 1: "#F58518"}


def _ensure_dir(out_dir):
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)


def _save(table, out_dir, filename, index=False):
    if out_dir is not None:
        table.to_csv(os.path.join(out_dir, filename), index=index, encoding="utf-8-sig")


def _with_lengths(df):
    df = df.copy()
    df["n_chars"] = df["text"].str.len()
    df["n_words"] = df["text"].str.split().str.len()
    return df


# ----------------------------------------------------------------------------
# Phần 1: dữ liệu gốc
# ----------------------------------------------------------------------------
def data_quality(df, out_dir=None):
    """Bảng chất lượng dữ liệu trên văn bản thô (không chuẩn hóa, không sửa df).

    Gồm: giá trị thiếu, trùng lặp và nhãn mâu thuẫn theo nguyên văn, khoảng trắng
    đầu/cuối, dòng ngắn, token escape*, ký tự ngoài ASCII và ký tự điều khiển C1.
    """
    text = df["text"].fillna("")
    n_labels = df.groupby("text")["label"].nunique()
    conflict_texts = n_labels[n_labels > 1].index

    table = pd.DataFrame([
        ("Tổng số bản ghi", f"{len(df):,}"),
        ("Số thuộc tính", df.shape[1]),
        ("Giá trị thiếu ở label", int(df["label"].isna().sum())),
        ("Giá trị thiếu ở text", int(df["text"].isna().sum())),
        ("Số dòng trùng lặp hoàn toàn", int(df.duplicated(subset=["label", "text"]).sum())),
        ("Số nội dung có nhãn mâu thuẫn", len(conflict_texts)),
        ("Số dòng có khoảng trắng đầu/cuối", int((text != text.str.strip()).sum())),
        ("Số dòng bắt đầu bằng dấu cách", int(text.str.startswith(" ").sum())),
        ("Số dòng <= 3 từ", int((text.str.split().str.len() <= 3).sum())),
        ("Số dòng chứa token escape* (escapenumber, escapelong)",
         int(text.str.contains("escapenumber|escapelong", regex=True).sum())),
        ("Số dòng có ký tự ngoài ASCII", int(text.map(lambda s: any(ord(c) > 127 for c in s)).sum())),
        ("Số dòng có ký tự điều khiển C1 (lỗi mã hóa)",
         int(text.str.contains(r"[\x80-\x9f]", regex=True).sum())),
    ], columns=["Tiêu chí", "Kết quả"])
    print("CHẤT LƯỢNG DỮ LIỆU:")
    print(table.to_string(index=False))

    if len(conflict_texts) > 0:
        sample = df[df["text"].isin(conflict_texts)][["label", "text"]].head(10)
        print("\nCác nội dung có nhãn mâu thuẫn (tối đa 10 dòng):")
        print(sample.assign(text=sample["text"].str[:100]).to_string())

    short = df[text.str.split().str.len() <= 3]
    print("\nPhân bố nhãn của các dòng <= 3 từ:")
    print(short["label"].value_counts().sort_index().to_string())

    lead = df[text.str.startswith(" ")]["label"].value_counts(normalize=True).sort_index()
    print("\nTỷ lệ nhãn trong các dòng bắt đầu bằng dấu cách:")
    print(lead.round(3).to_string())
    _save(table, out_dir, "data_quality.csv")
    return table


def label_distribution(df, out_dir=None):
    """Bảng phân bố nhãn."""
    counts = df["label"].value_counts().sort_index()
    table = pd.DataFrame({
        "Nhãn": counts.index,
        "Loại email": [LABEL_NAMES[l] for l in counts.index],
        "Số lượng": counts.values,
        "Tỷ lệ (%)": (counts.values / len(df) * 100).round(2),
    })
    print("\nPHÂN BỐ DỮ LIỆU THEO NHÃN:")
    print(table.to_string(index=False))
    _save(table, out_dir, "label_distribution.csv")
    return table


def length_stats(df, out_dir=None):
    """Thống kê số ký tự, số từ: toàn bộ và theo nhãn."""
    d = _with_lengths(df)
    names = {"count": "Số lượng", "mean": "Trung bình", "std": "Độ lệch chuẩn",
             "min": "Nhỏ nhất", "25%": "Phân vị 25%", "50%": "Trung vị 50%",
             "75%": "Phân vị 75%", "max": "Lớn nhất"}

    overall = d[["n_chars", "n_words"]].describe().round(2).rename(index=names)
    overall.columns = ["Số ký tự", "Số từ"]
    print("\nTHỐNG KÊ ĐỘ DÀI EMAIL:")
    print(overall.to_string())
    _save(overall, out_dir, "length_overall.csv", index=True)

    for col, title in [("n_words", "SỐ TỪ"), ("n_chars", "SỐ KÝ TỰ")]:
        by_label = d.groupby("label")[col].describe().round(1)
        by_label.index = [LABEL_NAMES[l] for l in by_label.index]
        print(f"\nTHỐNG KÊ {title} THEO NHÃN:")
        print(by_label.to_string())
        _save(by_label, out_dir, f"length_by_label_{col}.csv", index=True)


def _finish(fig, out_dir, filename, show):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_quality(df, out_dir, show=True):
    """Hình 3.2: số email bị ảnh hưởng bởi từng vấn đề chất lượng dữ liệu."""
    text = df["text"].fillna("")
    items = [
        ("Chứa escapenumber / escapelong", int(text.str.contains("escapenumber|escapelong", regex=True).sum())),
        ("Có khoảng trắng đầu/cuối", int((text != text.str.strip()).sum())),
        ("Có ký tự ngoài ASCII", int(text.map(lambda s: any(ord(c) > 127 for c in s)).sum())),
        ("Bắt đầu bằng dấu cách", int(text.str.startswith(" ").sum())),
        ("Có ký tự điều khiển C1 (lỗi mã hóa)", int(text.str.contains(r"[\x80-\x9f]", regex=True).sum())),
        ("Có tối đa 3 từ", int((text.str.split().str.len() <= 3).sum())),
    ]
    items.sort(key=lambda t: t[1])            # thanh dài nhất nằm trên cùng
    total = len(df)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(items))
    values = [v for _, v in items]
    ax.barh(y, values, color="#4C72B0", edgecolor="black", linewidth=0.8, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in items])
    for yi, v in zip(y, values):
        ax.text(v + total * 0.01, yi, f"{v:,} ({v / total * 100:.2f}%)", va="center", fontsize=9)
    ax.set_xlim(0, max(values) * 1.35)
    ax.set_xlabel(f"Số email (trên tổng {total:,})")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _finish(fig, out_dir, "fig_3_2_quality.png", show)


def plot_label_distribution(df, out_dir, show=True):
    """Hình 3.3: phân bố email theo nhãn."""
    labels = sorted(df["label"].unique())
    counts = df["label"].value_counts().reindex(labels)

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    bars = ax.bar([f"{LABEL_NAMES[l]}\n(nhãn {l})" for l in labels], counts.values,
                  color=[COLORS[l] for l in labels], edgecolor="black", linewidth=0.8, width=0.55)
    for bar, c in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, c, f"{c:,}\n({c / len(df) * 100:.2f}%)",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.set_ylabel("Số email")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _finish(fig, out_dir, "fig_3_3_label_distribution.png", show)


def plot_length_box(df, out_dir, show=True):
    """Hình 3.4: phân bố số từ và số ký tự theo nhãn (hộp Q1-Q3, râu nhỏ nhất - lớn nhất, thang log)."""
    d = _with_lengths(df)
    labels = sorted(d["label"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, (col, title) in zip(axes, [("n_words", "Số từ mỗi email"), ("n_chars", "Số ký tự mỗi email")]):
        data = [d.loc[d["label"] == l, col] for l in labels]
        bp = ax.boxplot(data, whis=(0, 100), showmeans=True, patch_artist=True,
                        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5),
                        medianprops=dict(color="black", linewidth=1.5))
        for patch, l in zip(bp["boxes"], labels):
            patch.set_facecolor(COLORS[l])
            patch.set_alpha(0.75)
        ax.set_xticklabels([LABEL_NAMES[l] for l in labels])
        ax.set_yscale("log")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Thang log")
    fig.text(0.5, -0.02, "Hộp: Q1-Q3, vạch đen: trung vị, hình thoi: trung bình; râu: nhỏ nhất - lớn nhất",
             ha="center", fontsize=8.5)
    _finish(fig, out_dir, "fig_3_4_length_box.png", show)


def plot_raw(df, out_dir, show=True):
    """Ba hình của phần khám phá dữ liệu gốc: Hình 3.2, 3.3 và 3.4."""
    _ensure_dir(out_dir)
    plot_quality(df, out_dir, show)
    plot_label_distribution(df, out_dir, show)
    plot_length_box(df, out_dir, show)


def run_eda_raw(df, out_dir, show=True):
    """Chạy phần EDA trên dữ liệu gốc (trước khi làm sạch)."""
    _ensure_dir(out_dir)
    data_quality(df, out_dir)
    label_distribution(df, out_dir)
    length_stats(df, out_dir)
    plot_raw(df, out_dir, show=show)
    print(f"\nĐã lưu kết quả vào: {out_dir}")


# ----------------------------------------------------------------------------
# Phần 2: khảo sát từ vựng (sau khi làm sạch)
# ----------------------------------------------------------------------------
def _doc_term_matrix(df_clean, text_col="text_clean"):
    """Ma trận email x từ (nhị phân), đã bỏ stopword tiếng Anh của scikit-learn."""
    cv = CountVectorizer(stop_words="english", binary=True)
    X = cv.fit_transform(df_clean[text_col]).tocsr()
    return X, np.array(cv.get_feature_names_out())


def vocabulary_survey(df_raw, df_clean, X, out_dir=None, text_col="text_clean", show=True):
    """Kích thước từ vựng trước/sau làm sạch và số từ theo ngưỡng số email."""
    raw = collections.Counter(w for t in df_raw["text"] for w in t.split())
    clean = collections.Counter(w for t in df_clean[text_col] for w in t.split())

    def singles(c):
        return sum(1 for v in c.values() if v == 1)

    vocab_table = pd.DataFrame({
        "Chỉ tiêu": ["Số từ phân biệt", "Tổng số từ", "Số từ chỉ xuất hiện 1 lần"],
        "Dữ liệu gốc": [len(raw), sum(raw.values()), singles(raw)],
        "Sau làm sạch": [len(clean), sum(clean.values()), singles(clean)],
    })
    print("\nKHẢO SÁT TỪ VỰNG:")
    print(vocab_table.to_string(index=False))
    shrink = (1 - len(clean) / len(raw)) * 100
    stop_share = sum(v for w, v in clean.items() if w in ENGLISH_STOP_WORDS) / sum(clean.values())
    print(f"Làm sạch giảm kích thước từ vựng {shrink:.2f}%.")
    print(f"Từ chỉ xuất hiện 1 lần chiếm {singles(clean) / len(clean) * 100:.2f}% từ vựng sau làm sạch.")
    print(f"Từ dừng chiếm {stop_share * 100:.2f}% tổng số từ sau làm sạch.")

    doc_freq = np.asarray(X.sum(axis=0)).ravel()
    df_table = pd.DataFrame({
        "Điều kiện": [f"Xuất hiện trong ít nhất {k} Email" for k in (1, 5, 10, 50)],
        "Số từ (đã bỏ stopword)": [int((doc_freq >= k).sum()) for k in (1, 5, 10, 50)],
    })
    print("\nSỐ TỪ THEO NGƯỠNG SỐ EMAIL:")
    print(df_table.to_string(index=False))
    _save(vocab_table, out_dir, "vocabulary_survey.csv")
    _save(df_table, out_dir, "vocabulary_doc_freq.csv")
    if out_dir is not None:
        plot_vocab_threshold(df_table, out_dir, show)


def plot_vocab_threshold(df_table, out_dir, show=True):
    """Hình 3.5: số từ phân biệt theo ngưỡng số email tối thiểu chứa từ (min_df)."""
    labels = [f"≥ {k} email" for k in (1, 5, 10, 50)]
    values = df_table["Số từ (đã bỏ stopword)"].to_numpy()

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    bars = ax.bar(labels, values, color=["#8C8C8C"] + ["#4C72B0"] * 3,
                  edgecolor="black", linewidth=0.8, width=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + values.max() * 0.012, f"{v:,}",
                ha="center", fontsize=10)
    ax.set_ylim(0, values.max() * 1.15)
    ax.set_ylabel("Số từ (đã bỏ stopword)")
    ax.set_xlabel("Từ xuất hiện trong ít nhất")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    _ensure_dir(out_dir)
    _finish(fig, out_dir, "fig_3_5_vocab_min_df.png", show)


def top_words_by_class(X, vocab, y, n_top=10, out_dir=None):
    """Các từ xuất hiện trong nhiều email nhất ở mỗi lớp (đếm số email, không đếm số lần)."""
    rows = []
    for label in (0, 1):
        doc_freq = np.asarray(X[y == label].sum(axis=0)).ravel()
        order = np.argsort(-doc_freq)[:n_top]
        print(f"\n{n_top} từ phổ biến nhất - {LABEL_NAMES[label]}: "
              + ", ".join(vocab[order]))
        for rank, i in enumerate(order, start=1):
            rows.append({"Lớp": LABEL_NAMES[label], "Hạng": rank,
                         "Từ": vocab[i], "Số email": int(doc_freq[i])})
    table = pd.DataFrame(rows)
    _save(table, out_dir, "top_words_by_class.csv")
    return table


def skewed_words(X, vocab, y, min_df=300, max_other=1, n_top=10, out_dir=None):
    """Từ xuất hiện trong ít nhất min_df email nhưng gần như chỉ thuộc một lớp.

    Điều kiện: lớp còn lại có không quá max_other email chứa từ đó. Các từ này
    thường là đặc thù của một nguồn thư (ví dụ tên công ty), mô hình có thể dựa
    vào đó thay vì học nội dung spam thật sự.
    """
    ham = np.asarray(X[y == 0].sum(axis=0)).ravel()
    spam = np.asarray(X[y == 1].sum(axis=0)).ravel()
    total = ham + spam

    result = {}
    for label, mask, major in [(0, (total >= min_df) & (spam <= max_other), ham),
                               (1, (total >= min_df) & (ham <= max_other), spam)]:
        idx = np.where(mask)[0]
        idx = idx[np.argsort(-major[idx])][:n_top]
        result[label] = pd.DataFrame({
            "Từ": vocab[idx], "Ham": ham[idx], "Spam": spam[idx],
        })
        print(f"\nTừ nghiêng về {LABEL_NAMES[label]} (xuất hiện >= {min_df} email, "
              f"lớp kia <= {max_other}):")
        print(result[label].to_string(index=False))
        _save(result[label], out_dir, f"skewed_words_{'ham' if label == 0 else 'spam'}.csv")
    return result


def run_eda_clean(df_raw, df_clean, out_dir, show=True):
    """Khảo sát từ vựng, từ phổ biến và từ lệch nhãn trên văn bản đã làm sạch."""
    _ensure_dir(out_dir)
    X, vocab = _doc_term_matrix(df_clean)
    y = df_clean["label"].values
    vocabulary_survey(df_raw, df_clean, X, out_dir, show=show)
    top_words_by_class(X, vocab, y, n_top=10, out_dir=out_dir)
    skewed_words(X, vocab, y, min_df=300, max_other=1, n_top=10, out_dir=out_dir)
    print(f"\nĐã lưu kết quả vào: {out_dir}")
