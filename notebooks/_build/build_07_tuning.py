"""Membuat kernel Kaggle untuk hyperparameter tuning IndoBERT + pencatatan loss per epoch.

Hasil: notebooks/_kaggle/indobert_tuning/notebook.ipynb (+ kernel-metadata.json).
Jalankan:  python notebooks/_build/build_07_tuning.py
Push:      kaggle kernels push -p notebooks/_kaggle/indobert_tuning
"""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "_kaggle" / "indobert_tuning"
DIR.mkdir(parents=True, exist_ok=True)

sel = []


def md(t):
    sel.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    sel.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


md("""
# Hyperparameter Tuning IndoBERT dan Grafik Loss

**Nama:** Raphael Angelo Adikara Purnama
**NIM:** 164241055
**Mata kuliah:** Natural Language Processing (UAS)
**Topik:** Analisis sentimen warganet terhadap Raffi Ahmad setelah kasus "mahasiswa bayaran" (29 Oktober 2026)

Di notebook 03 hyperparameter IndoBERT dikunci di awal (learning rate 2e-5, batch 16, 5 epoch), dan yang dicatat per epoch hanya macro-F1 validasi. Dosen meminta dua hal tambahan: hyperparameter tuning pada model terbaik, dan grafik loss saat training untuk menunjukkan bahwa training sudah optimal.

Notebook ini mengerjakan keduanya untuk model terbaik, yaitu IndoBERT fine-tune dengan input teks + judul dan augmentasi Skenario 5 (komentar positif dari akun Raffi + pelabelan terarah):

- Grid learning rate {1e-5, 2e-5, 3e-5, 5e-5} dan batch size {16, 32}, jadi 8 kombinasi.
- Setiap kombinasi dilatih sampai 10 epoch di kelima fold yang sama dengan notebook 03.
- Setiap epoch mencatat train loss, validation loss, dan macro-F1 validasi.
- Bobot yang dipakai untuk menguji fold adalah bobot dari epoch dengan macro-F1 validasi tertinggi (early stopping berbasis checkpoint).
- **Kombinasi terbaik dipilih dari macro-F1 validasi, bukan dari fold uji**, supaya angka uji tetap jujur.
""")

code(r'''
import glob
import time
import random
import itertools
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, average_precision_score

hf_logging.set_verbosity_error()
DI_KAGGLE = Path("/kaggle/input").exists()
if DI_KAGGLE:
    DATA = Path(glob.glob("/kaggle/input/**/dataset_prepro.csv", recursive=True)[0]).parent
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().parent
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "10_tuning"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("data dari:", DATA, "| device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
''')

md("""
## Pengaturan

Yang dituning hanya learning rate dan batch size, karena dua hal ini yang paling berpengaruh pada fine-tuning BERT ukuran base. Warmup 10%, weight decay 0,01, panjang input 256 token, dan class weight seimbang dibuat tetap seperti notebook 03. Kombinasi lama (2e-5, batch 16) dijalankan paling awal sebagai pembanding.
""")

code(r'''
MODEL_NAMA = "indobenchmark/indobert-base-p1"
MAX_LEN, EPOCH_MAKS, WARMUP, WD, SEED = 256, 10, 0.1, 0.01, 42
LABEL = ["negatif", "netral", "positif"]
SUMBER_AUG = ["jalur_b", "terarah"]          # Skenario 4
GRID = [(2e-5, 16)] + [(lr, b) for lr, b in itertools.product([1e-5, 2e-5, 3e-5, 5e-5], [16, 32])
                       if (lr, b) != (2e-5, 16)]


def set_seed(s=SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


df = pd.read_csv(DATA / "dataset_prepro.csv", dtype={"grup": str}).fillna({"judul_bert": "", "teks_bert": ""})
aug = pd.read_csv(DATA / "augmentasi_prepro.csv", dtype={"grup": str}).fillna({"judul_bert": "", "teks_bert": ""})
aug = aug[aug.sumber.isin(SUMBER_AUG)]
print("data utama:", df.shape, df.label.value_counts().to_dict())
print("augmentasi:", aug.sumber.value_counts().to_dict())
print("grid:", GRID)
''')

md("""
## Data latih, validasi, dan uji

Pembagian sama persis dengan notebook 03. Fold uji memakai kolom `fold`. Dari sisa data, 10% dipisah per grup sebagai data validasi. Data validasi dipakai untuk tiga hal: menghitung validation loss, memilih epoch terbaik, dan memilih kombinasi hyperparameter terbaik. Augmentasi hanya masuk data latih.
""")

code(r'''
tok = AutoTokenizer.from_pretrained(MODEL_NAMA)
semua = pd.concat([df.assign(sumber="utama", id_asal=df.id), aug], ignore_index=True)
y_semua = semua.label.map({c: i for i, c in enumerate(LABEL)}).values
n_utama = len(df)
enc = tok(list(semua.teks_bert), list(semua.judul_bert), truncation="longest_first", max_length=MAX_LEN)
collator = DataCollatorWithPadding(tok)


def loader(idx, batch, acak):
    data = [{k: enc[k][i] for k in enc.keys()} | {"labels": int(y_semua[i])} for i in idx]
    return DataLoader(data, batch_size=batch if acak else 64, shuffle=acak, collate_fn=collator)


def indeks(k):
    idx_latih = np.where(df.fold != k)[0]
    sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    a, v = next(sgk.split(idx_latih, y_semua[idx_latih], df.grup.values[idx_latih]))
    idx_tr, idx_val = idx_latih[a], idx_latih[v]
    terlarang = set(df.id.values[np.concatenate([np.where(df.fold == k)[0], idx_val])])
    pakai = semua.index[n_utama:][~semua.id_asal[n_utama:].isin(terlarang).values]
    return np.concatenate([idx_tr, pakai.values]), idx_val, np.where(df.fold == k)[0]


@torch.no_grad()
def nilai(model, idx, loss_fn):
    """Probabilitas dan rata-rata loss (dengan class weight yang sama seperti saat latih)."""
    model.eval()
    prob, total, n = [], 0.0, 0
    for b in loader(idx, 64, acak=False):
        b = {k: v.to(DEVICE) for k, v in b.items()}
        label = b.pop("labels")
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = model(**b).logits.float()
        total += loss_fn(logits, label).item() * len(label)
        n += len(label)
        prob.append(torch.softmax(logits, -1).cpu().numpy())
    return np.concatenate(prob), total / n
''')

md("""
## Training dengan pencatatan loss

Train loss adalah rata-rata loss semua batch dalam satu epoch. Validation loss dihitung di akhir epoch dengan fungsi loss yang sama (cross-entropy dengan class weight). Kalau train loss terus turun tapi validation loss mulai naik, model mulai menghafal data latih (overfitting), dan epoch sebelum titik itu adalah titik yang paling optimal.
""")

code(r'''
def latih(k, lr, batch):
    idx_tr, idx_val, idx_uji = indeks(k)
    set_seed()
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAMA, num_labels=3).to(DEVICE)
    bobot = compute_class_weight("balanced", classes=np.arange(3), y=y_semua[idx_tr])
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float, device=DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    dl = loader(idx_tr, batch, acak=True)
    total = len(dl) * EPOCH_MAKS
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    terbaik, simpanan, log = -1.0, None, []
    for ep in range(1, EPOCH_MAKS + 1):
        model.train()
        jml, n = 0.0, 0
        for b in dl:
            b = {kk: v.to(DEVICE) for kk, v in b.items()}
            label = b.pop("labels")
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), label)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            jml += loss.item() * len(label)
            n += len(label)
        p_val, loss_val = nilai(model, idx_val, loss_fn)
        f1_val = f1_score(y_semua[idx_val], p_val.argmax(1), average="macro")
        log.append({"lr": lr, "batch": batch, "fold": k, "epoch": ep, "train_loss": jml / n,
                    "val_loss": loss_val, "val_macro_f1": f1_val})
        if f1_val > terbaik:
            terbaik = f1_val
            simpanan = {kk: t.detach().cpu().clone() for kk, t in model.state_dict().items()}
    model.load_state_dict(simpanan)
    p_uji, _ = nilai(model, idx_uji, loss_fn)
    del model, opt
    torch.cuda.empty_cache()
    return p_uji, idx_uji, log
''')

md("""
## Menjalankan grid

Setiap kombinasi dilatih di 5 fold. Hasil disimpan ke CSV setiap kali satu kombinasi selesai, jadi kalau sesi Kaggle berhenti di tengah jalan, kombinasi yang sudah selesai tidak hilang.
""")

code(r'''
semua_log, ringkas = [], []
for lr, batch in GRID:
    prob = np.zeros((n_utama, 3))
    mulai = time.time()
    for k in range(5):
        p, idx_uji, log = latih(k, lr, batch)
        prob[idx_uji] = p
        y, t = y_semua[idx_uji], p.argmax(1)
        f1 = f1_score(y, t, labels=range(3), average=None, zero_division=0)
        val = pd.DataFrame(log)
        ep_best = int(val.val_macro_f1.idxmax()) + 1
        ringkas.append({"lr": lr, "batch": batch, "fold": k, "epoch_terbaik": ep_best,
                        "val_macro_f1": val.val_macro_f1.max(), "uji_macro_f1": f1.mean(),
                        "uji_f1_negatif": f1[0], "uji_f1_netral": f1[1], "uji_f1_positif": f1[2],
                        "uji_akurasi": accuracy_score(y, t), "uji_ap_positif": average_precision_score(y == 2, p[:, 2])})
        semua_log += log
        print(f"lr {lr:.0e} batch {batch} fold {k}: val {val.val_macro_f1.max():.3f} (epoch {ep_best}), "
              f"uji macro-F1 {f1.mean():.3f}, F1 positif {f1[2]:.3f}", flush=True)
    print(f"  selesai {time.time() - mulai:.0f} detik", flush=True)
    pd.DataFrame({"id": df.id, "label": df.label, "prediksi": np.array(LABEL)[prob.argmax(1)],
                  **{f"prob_{c}": prob[:, i] for i, c in enumerate(LABEL)}}).to_csv(
        OUT / f"prediksi_tuning_lr{lr:.0e}_b{batch}.csv", index=False)
    pd.DataFrame(semua_log).to_csv(OUT / "loss_per_epoch.csv", index=False)
    pd.DataFrame(ringkas).to_csv(OUT / "tuning_per_fold.csv", index=False)
''')

md("""
## Hasil tuning

Kombinasi diurutkan dari macro-F1 validasi. Kolom uji ditampilkan untuk transparansi, tetapi tidak dipakai untuk memilih.
""")

code(r'''
r = pd.DataFrame(ringkas)
tabel = r.groupby(["lr", "batch"]).agg(
    val_macro_f1=("val_macro_f1", "mean"), uji_macro_f1=("uji_macro_f1", "mean"), sd_uji=("uji_macro_f1", "std"),
    uji_f1_positif=("uji_f1_positif", "mean"), uji_ap_positif=("uji_ap_positif", "mean"),
    epoch_terbaik=("epoch_terbaik", "mean")).round(3).sort_values("val_macro_f1", ascending=False)
tabel.to_csv(OUT / "tuning_ringkas.csv")
print(tabel.to_string())
lr_best, b_best = tabel.index[0]
print(f"\nkombinasi terpilih (dari validasi): lr {lr_best:.0e}, batch {b_best}")
''')

md("""
## Grafik loss kombinasi terpilih

Garis tipis adalah setiap fold, garis tebal adalah rata-ratanya.
""")

code(r'''
import matplotlib.pyplot as plt

L = pd.DataFrame(semua_log)
pilih = L[(L.lr == lr_best) & (L.batch == b_best)]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for kol, warna, nama in [("train_loss", "tab:blue", "train loss"), ("val_loss", "tab:orange", "validation loss")]:
    for _, g in pilih.groupby("fold"):
        ax[0].plot(g.epoch, g[kol], color=warna, alpha=0.25)
    m = pilih.groupby("epoch")[kol].mean()
    ax[0].plot(m.index, m.values, color=warna, lw=2.5, marker="o", label=nama)
ax[0].set(xlabel="epoch", ylabel="loss", title=f"Loss IndoBERT (lr {lr_best:.0e}, batch {b_best})")
ax[0].legend()
m = pilih.groupby("epoch").val_macro_f1.mean()
ax[1].plot(m.index, m.values, color="tab:green", lw=2.5, marker="o")
ax[1].set(xlabel="epoch", ylabel="macro-F1 validasi", title="Macro-F1 validasi per epoch")
plt.tight_layout()
plt.savefig(OUT / "grafik_loss_terbaik.png", dpi=200)
plt.show()
''')

nb = {"cells": sel, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(DIR / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(DIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "raphaeladikara/uas-nlp-raffi-indobert-tuning", "title": "uas-nlp-raffi-indobert-tuning",
    "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "dataset_sources": ["raphaeladikara/uas-nlp-raffi-v2"],
    "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
print("ditulis ke", DIR)
