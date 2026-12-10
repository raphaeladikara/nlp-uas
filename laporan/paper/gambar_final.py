"""Gambar untuk paper final (revisi dosen 5 Des): flowchart dengan Mulai/Selesai, EDA, dan grafik loss tuning.

Pakai: python laporan/paper/gambar_final.py
Grafik loss hanya dibuat kalau hasil kernel tuning sudah ada di data/10_tuning/.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Polygon, Ellipse

ROOT = Path(__file__).resolve().parents[2]
FIG, D = ROOT / "figures", ROOT / "data"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
GARIS = "#334155"


def koma(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


# Flowchart: oval untuk Mulai/Selesai, belah ketupat untuk keputusan
langkah = [
    ("oval", "Mulai", ""),
    ("kotak", "Pengumpulan data", "X, Instagram, YouTube, TikTok, 22 Okt - 14 Nov 2026"),
    ("kotak", "Filter data", "8 gerbang, kandidat buang dicek manual, penandaan buzzer"),
    ("kotak", "Sampling", "acak bertingkat per platform"),
    ("kotak", "Pelabelan oleh 3 LLM", "Claude Opus, Sonnet, Haiku, terpisah"),
    ("ketupat", "Sepakat bulat?", ""),
    ("kotak", "Dataset final", "label sentimen terhadap Raffi: negatif, netral, positif"),
    ("kotak", "Preprocessing dan input", "teks saja / teks + judul unggahan"),
    ("kotak", "Grouped stratified 5-fold CV", "augmentasi Skenario 1-5 hanya di fold latih"),
    ("kotak", "Pelatihan model", "baseline, TF-IDF, embedding, BiLSTM, fine-tune transformer"),
    ("kotak", "Hyperparameter tuning", "model terbaik, dipilih dari data validasi"),
    ("kotak", "Evaluasi", "macro-F1, F1 positif, AP, analisis kesalahan"),
    ("oval", "Selesai", ""),
]
n = len(langkah)
fig, ax = plt.subplots(figsize=(6.4, 10.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, n * 0.9 + 0.2)
ax.axis("off")
ys = [n * 0.9 - 0.4 - i * 0.9 for i in range(n)]
for i, (bentuk, judul, isi) in enumerate(langkah):
    y = ys[i]
    if bentuk == "oval":
        ax.add_patch(Ellipse((5, y), 2.6, 0.55, fc="#e2e8f0", ec=GARIS, lw=1))
        ax.text(5, y, judul, ha="center", va="center", fontweight="bold")
    elif bentuk == "ketupat":
        ax.add_patch(Polygon([(5, y + 0.36), (6.6, y), (5, y - 0.36), (3.4, y)], fc="#fef9c3", ec=GARIS, lw=1))
        ax.text(5, y, judul, ha="center", va="center", fontsize=8.5, fontweight="bold")
        # cabang "tidak": review 3 orang di samping, lalu masuk ke dataset final
        ax.add_patch(FancyBboxPatch((7.05, y - 0.31), 2.6, 0.62, boxstyle="round,pad=0.02", fc="#eef2f7", ec=GARIS, lw=0.8))
        ax.text(8.35, y + 0.1, "Review 3 orang", ha="center", va="center", fontweight="bold", fontsize=8)
        ax.text(8.35, y - 0.14, "mayoritas, Fleiss' kappa", ha="center", va="center", fontsize=7)
        ax.annotate("", xy=(7.03, y), xytext=(6.6, y), arrowprops=dict(arrowstyle="->", color=GARIS, lw=0.8))
        ax.text(6.62, y + 0.07, "tidak", fontsize=7)
        ax.annotate("", xy=(7.9, ys[i + 1] + 0.34), xytext=(7.9, y - 0.33),
                    arrowprops=dict(arrowstyle="->", color=GARIS, lw=0.8))
        ax.text(5.12, y - 0.5, "ya", fontsize=7.5)
    else:
        ax.add_patch(FancyBboxPatch((1.8, y - 0.3), 6.4, 0.62, boxstyle="round,pad=0.02", fc="#eef2f7", ec=GARIS, lw=0.8))
        ax.text(5, y + 0.12, judul, ha="center", va="center", fontweight="bold")
        ax.text(5, y - 0.14, isi, ha="center", va="center", fontsize=7.3)
    if i < n - 1:
        atas = y - (0.28 if bentuk == "oval" else 0.36 if bentuk == "ketupat" else 0.32)
        bawah = ys[i + 1] + (0.28 if langkah[i + 1][0] == "oval" else 0.36 if langkah[i + 1][0] == "ketupat" else 0.34)
        ax.annotate("", xy=(5, bawah), xytext=(5, atas), arrowprops=dict(arrowstyle="->", color=GARIS, lw=0.8))
fig.tight_layout()
fig.savefig(FIG / "f10_flowchart.png", dpi=200)
plt.close(fig)

# EDA: volume harian per fase dan panjang komentar per label
df = pd.read_csv(D / "05_final" / "dataset_prepro.csv")
tgl = pd.read_csv(D / "05_final" / "semua_label.csv", usecols=["id", "tanggal"])
df = df.merge(tgl, on="id", how="left")
df["tanggal"] = pd.to_datetime(df.tanggal)
df["n_kata"] = df.text.str.split().str.len()
warna_fase = {"pra": "#94a3b8", "puncak": "#b91c1c", "pasca": "#1d4ed8"}

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
harian = df.groupby(["tanggal", "fase"]).size().reset_index(name="n")
for fase in ["pra", "puncak", "pasca"]:
    g = harian[harian.fase == fase]
    axs[0].bar(g.tanggal, g.n, color=warna_fase[fase], label=f"{fase} ({int(g.n.sum())} teks)", width=0.8)
puncak = harian.loc[harian.n.idxmax()]
axs[0].text(puncak.tanggal, puncak.n + 8, str(int(puncak.n)), ha="center", fontsize=7.5)
axs[0].set_title("(a) Jumlah teks per hari")
axs[0].set_ylabel("jumlah teks")
axs[0].legend(fontsize=7.5, frameon=False)
axs[0].tick_params(axis="x", labelrotation=45, labelsize=7)
axs[0].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d/%m"))

label = ["negatif", "netral", "positif"]
data = [df.loc[df.label == k, "n_kata"] for k in label]
bp = axs[1].boxplot(data, tick_labels=label, showfliers=False, patch_artist=True, medianprops=dict(color="black"))
for b, w in zip(bp["boxes"], ["#b91c1c", "#94a3b8", "#15803d"]):
    b.set_facecolor(w)
    b.set_alpha(0.6)
for i, s in enumerate(data, start=1):
    axs[1].text(i + 0.28, s.median(), f"median {int(s.median())}", va="center", fontsize=7)
axs[1].set_title("(b) Panjang komentar (kata)")
axs[1].set_ylabel("jumlah kata")
fig.tight_layout()
fig.savefig(FIG / "f11_eda.png", dpi=200)
plt.close(fig)

# Grafik loss tuning (kalau hasil kernel sudah diunduh)
T = D / "10_tuning"
if (T / "loss_per_epoch.csv").exists() and (T / "tuning_ringkas.csv").exists():
    L = pd.read_csv(T / "loss_per_epoch.csv")
    r = pd.read_csv(T / "tuning_ringkas.csv").sort_values("val_macro_f1", ascending=False)
    lr, b = r.iloc[0].lr, int(r.iloc[0].batch)
    pilih = L[(L.lr == lr) & (L.batch == b)]
    m = pilih.groupby("epoch")[["train_loss", "val_loss", "val_macro_f1"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for kol, w, nama in [("train_loss", "#1d4ed8", "train loss"), ("val_loss", "#ea580c", "validation loss")]:
        for _, g in pilih.groupby("fold"):
            axs[0].plot(g.epoch, g[kol], color=w, alpha=0.2, lw=0.8)
        axs[0].plot(m.index, m[kol], color=w, lw=2, marker="o", ms=3, label=nama)
        for e in [m.index.min(), m.index.max()]:
            geser = 0.09 if (kol == "val_loss" or e == m.index.max()) else -0.16
            axs[0].text(e, m.loc[e, kol] + geser, koma(m.loc[e, kol], 2), ha="center", fontsize=7, color=w)
    ep = int(m.val_loss.idxmin())
    axs[0].text(ep, m.val_loss.min() + 0.09, koma(m.val_loss.min(), 2), ha="center", fontsize=7, color="#ea580c")
    for a_ in axs:
        a_.axvline(ep, color="#64748b", ls="--", lw=0.8)
    axs[0].text(ep + 0.15, axs[0].get_ylim()[1] * 0.92, f"val loss terendah\nepoch {ep}", fontsize=7)
    nama_lr = f"{lr:.0e}".replace("e-0", "e-")
    axs[0].set(xlabel="epoch", ylabel="loss", title=f"(a) Loss IndoBERT (lr {nama_lr}, batch {b})")
    axs[0].legend(fontsize=7.5, frameon=False)
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v, 1)))
    axs[1].plot(m.index, m.val_macro_f1, color="#15803d", lw=2, marker="o", ms=3)
    eb = int(m.val_macro_f1.idxmax())
    axs[1].text(eb, m.val_macro_f1.max() + 0.005, koma(m.val_macro_f1.max(), 3), ha="center", fontsize=7)
    axs[1].text(ep + 0.15, m.val_macro_f1.loc[ep] - 0.012, koma(m.val_macro_f1.loc[ep], 3), fontsize=7)
    axs[1].yaxis.set_major_locator(plt.MultipleLocator(0.05))
    axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v, 2)))
    axs[1].set(xlabel="epoch", ylabel="macro-F1 validasi", title="(b) Macro-F1 validasi per epoch")
    fig.tight_layout()
    fig.savefig(FIG / "f12_loss_tuning.png", dpi=200)
    plt.close(fig)
    print("grafik loss dibuat")
print("gambar selesai")

# Grafik penanganan overfitting (kalau hasil kernel overfitting sudah diunduh)
O = D / "11_overfitting"
if (O / "loss_per_epoch.csv").exists():
    L = pd.read_csv(O / "loss_per_epoch.csv")
    m = L.groupby(["konfig", "epoch"])[["train_loss", "val_loss", "val_macro_f1"]].mean()
    gaya = {"dasar": ("#64748b", "dasar"), "regularisasi": ("#1d4ed8", "weight decay + dropout"),
            "label_smoothing": ("#ea580c", "label smoothing"), "llrd": ("#7c3aed", "layer-wise LR decay"),
            "gabungan": ("#15803d", "gabungan")}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for k, (w, nama) in gaya.items():
        g = m.loc[k]
        axs[0].plot(g.index, g.val_loss, color=w, lw=2 if k in ("dasar", "label_smoothing") else 1.3,
                    marker="o", ms=3, label=nama)
        axs[1].plot(g.index, g.val_macro_f1, color=w, lw=2 if k in ("dasar", "label_smoothing") else 1.3,
                    marker="o", ms=3, label=nama)
    axs[0].set(xlabel="epoch", ylabel="validation loss", title="(a) Validation loss per epoch")
    axs[1].set(xlabel="epoch", ylabel="macro-F1 validasi", title="(b) Macro-F1 validasi per epoch")
    axs[0].legend(fontsize=7, frameon=False)
    axs[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v, 1)))
    axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: koma(v, 2)))
    for a_ in axs:
        a_.set_xticks(range(1, 11))
    fig.tight_layout()
    fig.savefig(FIG / "f13_overfitting.png", dpi=200)
    plt.close(fig)
    print("grafik overfitting dibuat")
