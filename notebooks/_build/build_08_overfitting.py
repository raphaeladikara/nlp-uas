"""Membuat kernel Kaggle untuk eksperimen penanganan overfitting IndoBERT.

Hasil: notebooks/_kaggle/indobert_overfitting/notebook.ipynb (+ kernel-metadata.json).
Jalankan:  python notebooks/_build/build_08_overfitting.py
Push:      kaggle kernels push -p notebooks/_kaggle/indobert_overfitting
"""
import json
from pathlib import Path

DIR = Path(__file__).resolve().parents[1] / "_kaggle" / "indobert_overfitting"
DIR.mkdir(parents=True, exist_ok=True)

sel = []


def md(t):
    sel.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})


def code(t):
    sel.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})


md("""
# Penanganan Overfitting IndoBERT

**Nama:** Raphael Angelo Adikara Purnama
**NIM:** 164241055
**Mata kuliah:** Natural Language Processing (UAS)

Di notebook tuning, grafik loss menunjukkan overfitting: validation loss paling rendah di epoch 2 lalu naik terus, sementara train loss turun sampai hampir 0. Notebook ini menguji apakah overfitting itu bisa ditekan tanpa menurunkan macro-F1.

Semua konfigurasi memakai model, input (teks + judul), augmentasi (Skenario 5), fold, dan data validasi yang sama dengan notebook tuning, dengan learning rate 2e-5 dan batch 16. Yang diubah hanya cara melatih:

- **dasar**: pengaturan lama (weight decay 0,01, dropout 0,1, tanpa label smoothing).
- **regularisasi**: weight decay 0,1 dan dropout 0,2.
- **label_smoothing**: label smoothing 0,1, supaya model tidak terlalu yakin.
- **llrd**: layer-wise learning rate decay 0,9, supaya lapisan bawah IndoBERT berubah lebih pelan.
- **gabungan**: regularisasi + label smoothing + llrd.

Setiap konfigurasi diuji dengan dua cara memilih epoch dari data validasi: epoch dengan macro-F1 validasi tertinggi (cara lama) dan epoch dengan validation loss terendah (early stopping berbasis loss). Training berhenti lebih awal kalau validation loss dan macro-F1 validasi sama-sama tidak membaik selama 3 epoch.
""")

code(r'''
import glob
import time
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, AutoConfig, DataCollatorWithPadding,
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
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "11_overfitting"
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("data dari:", DATA, "| device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "")
''')

code(r'''
MODEL_NAMA = "indobenchmark/indobert-base-p1"
MAX_LEN, EPOCH_MAKS, WARMUP, SEED, LR, BATCH, SABAR = 256, 10, 0.1, 42, 2e-5, 16, 3
LABEL = ["negatif", "netral", "positif"]
SUMBER_AUG = ["jalur_b", "terarah"]          # Skenario 5
KONFIG = {
    "dasar":           dict(wd=0.01, dropout=0.1, smooth=0.0, llrd=1.0),
    "regularisasi":    dict(wd=0.1,  dropout=0.2, smooth=0.0, llrd=1.0),
    "label_smoothing": dict(wd=0.01, dropout=0.1, smooth=0.1, llrd=1.0),
    "llrd":            dict(wd=0.01, dropout=0.1, smooth=0.0, llrd=0.9),
    "gabungan":        dict(wd=0.1,  dropout=0.2, smooth=0.1, llrd=0.9),
}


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
''')

md("""
## Data latih, validasi, dan uji

Sama persis dengan notebook tuning. Validation loss selalu dihitung dengan cross-entropy berbobot kelas **tanpa** label smoothing, supaya angkanya bisa dibandingkan antar-konfigurasi.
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


def ece(prob, y, bins=10):
    """Expected calibration error: selisih rata-rata antara keyakinan model dan akurasinya."""
    yakin, tebak = prob.max(1), prob.argmax(1)
    batas = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(batas[:-1], batas[1:]):
        m = (yakin > a) & (yakin <= b)
        if m.any():
            e += m.mean() * abs((tebak[m] == y[m]).mean() - yakin[m].mean())
    return e
''')

md("""
## Training

Layer-wise learning rate decay (LLRD): lapisan classifier memakai learning rate penuh, lalu setiap lapisan encoder di bawahnya dikali 0,9, sampai embedding di paling bawah. Bobot dari dua epoch disimpan: epoch dengan macro-F1 validasi tertinggi dan epoch dengan validation loss terendah.
""")

code(r'''
def grup_param(model, wd, llrd):
    n_layer = model.config.num_hidden_layers
    grup = []
    for nama, p in model.named_parameters():
        if "classifier" in nama or "pooler" in nama:
            skala = 1.0
        elif "encoder.layer." in nama:
            skala = llrd ** (n_layer - int(nama.split("encoder.layer.")[1].split(".")[0]))
        else:
            skala = llrd ** (n_layer + 1)
        tanpa_wd = nama.endswith("bias") or "LayerNorm" in nama
        grup.append({"params": [p], "lr": LR * skala, "weight_decay": 0.0 if tanpa_wd else wd})
    return grup


def latih(k, nama_k, c):
    idx_tr, idx_val, idx_uji = indeks(k)
    set_seed()
    cfg = AutoConfig.from_pretrained(MODEL_NAMA, num_labels=3, hidden_dropout_prob=c["dropout"],
                                     attention_probs_dropout_prob=c["dropout"])
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAMA, config=cfg).to(DEVICE)
    bobot = torch.tensor(compute_class_weight("balanced", classes=np.arange(3), y=y_semua[idx_tr]),
                         dtype=torch.float, device=DEVICE)
    loss_latih = torch.nn.CrossEntropyLoss(weight=bobot, label_smoothing=c["smooth"])
    loss_val_fn = torch.nn.CrossEntropyLoss(weight=bobot)
    opt = torch.optim.AdamW(grup_param(model, c["wd"], c["llrd"]))
    dl = loader(idx_tr, BATCH, acak=True)
    total = len(dl) * EPOCH_MAKS
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
    f1_best, loss_best, simpan_f1, simpan_loss, log, diam = -1.0, 1e9, None, None, [], 0
    for ep in range(1, EPOCH_MAKS + 1):
        model.train()
        jml, n = 0.0, 0
        for b in dl:
            b = {kk: v.to(DEVICE) for kk, v in b.items()}
            label = b.pop("labels")
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                logits = model(**b).logits
            loss = loss_latih(logits.float(), label)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            jml += loss.item() * len(label)
            n += len(label)
        p_val, l_val = nilai(model, idx_val, loss_val_fn)
        f1_val = f1_score(y_semua[idx_val], p_val.argmax(1), average="macro")
        log.append({"konfig": nama_k, "fold": k, "epoch": ep, "train_loss": jml / n,
                    "val_loss": l_val, "val_macro_f1": f1_val})
        membaik = False
        if f1_val > f1_best:
            f1_best, membaik = f1_val, True
            simpan_f1 = {kk: t.detach().cpu().clone() for kk, t in model.state_dict().items()}
        if l_val < loss_best:
            loss_best, membaik = l_val, True
            simpan_loss = {kk: t.detach().cpu().clone() for kk, t in model.state_dict().items()}
        diam = 0 if membaik else diam + 1
        if diam >= SABAR:
            break
    hasil = {}
    for cara, simpanan in [("f1", simpan_f1), ("loss", simpan_loss)]:
        model.load_state_dict(simpanan)
        hasil[cara], _ = nilai(model, idx_uji, loss_val_fn)
    del model, opt, simpan_f1, simpan_loss
    torch.cuda.empty_cache()
    return hasil, idx_uji, log
''')

code(r'''
semua_log, ringkas = [], []
for nama_k, c in KONFIG.items():
    prob = {"f1": np.zeros((n_utama, 3)), "loss": np.zeros((n_utama, 3))}
    mulai = time.time()
    for k in range(5):
        hasil, idx_uji, log = latih(k, nama_k, c)
        val = pd.DataFrame(log)
        y = y_semua[idx_uji]
        for cara, p in hasil.items():
            prob[cara][idx_uji] = p
            f1 = f1_score(y, p.argmax(1), labels=range(3), average=None, zero_division=0)
            ep = int(val.val_macro_f1.idxmax() if cara == "f1" else val.val_loss.idxmin()) + 1
            ringkas.append({"konfig": nama_k, "pilih_epoch": cara, "fold": k, "epoch_dipakai": ep,
                            "epoch_dijalankan": len(val), "val_macro_f1": val.val_macro_f1.iloc[ep - 1],
                            "val_loss": val.val_loss.iloc[ep - 1], "uji_macro_f1": f1.mean(),
                            "uji_f1_positif": f1[2], "uji_akurasi": accuracy_score(y, p.argmax(1)),
                            "uji_ap_positif": average_precision_score(y == 2, p[:, 2]), "uji_ece": ece(p, y)})
        semua_log += log
        r = pd.DataFrame(ringkas).query("konfig == @nama_k and fold == @k").set_index("pilih_epoch")
        print(f"{nama_k} fold {k}: {len(val)} epoch | uji macro-F1 (pilih F1) {r.loc['f1','uji_macro_f1']:.3f}, "
              f"(pilih loss) {r.loc['loss','uji_macro_f1']:.3f}", flush=True)
    print(f"  selesai {time.time() - mulai:.0f} detik", flush=True)
    for cara in prob:
        pd.DataFrame({"id": df.id, "label": df.label, "prediksi": np.array(LABEL)[prob[cara].argmax(1)],
                      **{f"prob_{c}": prob[cara][:, i] for i, c in enumerate(LABEL)}}).to_csv(
            OUT / f"prediksi_{nama_k}_{cara}.csv", index=False)
    pd.DataFrame(semua_log).to_csv(OUT / "loss_per_epoch.csv", index=False)
    pd.DataFrame(ringkas).to_csv(OUT / "overfitting_per_fold.csv", index=False)
''')

md("""
## Hasil

Kolom `celah_loss` adalah selisih validation loss di epoch terakhir yang dijalankan dengan validation loss terendah. Makin kecil, makin sedikit overfitting.
""")

code(r'''
L = pd.DataFrame(semua_log)
akhir = L.sort_values("epoch").groupby(["konfig", "fold"]).tail(1).groupby("konfig").val_loss.mean()
minimum = L.groupby(["konfig", "fold"]).val_loss.min().groupby("konfig").mean()
celah = (akhir - minimum).rename("celah_loss")
r = pd.DataFrame(ringkas)
tabel = r.groupby(["konfig", "pilih_epoch"]).agg(
    val_macro_f1=("val_macro_f1", "mean"), val_loss=("val_loss", "mean"),
    uji_macro_f1=("uji_macro_f1", "mean"), sd_uji=("uji_macro_f1", "std"),
    uji_f1_positif=("uji_f1_positif", "mean"), uji_ap_positif=("uji_ap_positif", "mean"),
    uji_ece=("uji_ece", "mean"), epoch_dipakai=("epoch_dipakai", "mean"),
    epoch_dijalankan=("epoch_dijalankan", "mean")).reset_index().merge(celah, on="konfig").round(3)
tabel.to_csv(OUT / "overfitting_ringkas.csv", index=False)
print(tabel.to_string(index=False))
''')

code(r'''
import matplotlib.pyplot as plt

urut = list(KONFIG)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for nama_k, warna in zip(urut, plt.cm.tab10.colors):
    m = L[L.konfig == nama_k].groupby("epoch")[["train_loss", "val_loss", "val_macro_f1"]].mean()
    ax[0].plot(m.index, m.train_loss, marker="o", color=warna, label=nama_k)
    ax[1].plot(m.index, m.val_loss, marker="o", color=warna, label=nama_k)
    ax[2].plot(m.index, m.val_macro_f1, marker="o", color=warna, label=nama_k)
ax[0].set(xlabel="epoch", ylabel="train loss", title="(a) Train loss")
ax[1].set(xlabel="epoch", ylabel="validation loss", title="(b) Validation loss")
ax[2].set(xlabel="epoch", ylabel="macro-F1 validasi", title="(c) Macro-F1 validasi")
ax[1].legend()
plt.tight_layout()
plt.savefig(OUT / "grafik_overfitting.png", dpi=200)
plt.show()
''')

md("""
## Model final untuk demo

Untuk demo inferensi, kami melatih satu model dari seluruh data utama + augmentasi Skenario 5 (tanpa fold uji). Konfigurasi dan cara memilih epoch diambil dari baris dengan macro-F1 validasi tertinggi di tabel di atas, dan jumlah epoch-nya memakai rata-rata `epoch_dipakai` dari kelima fold. Model dan tokenizer disimpan ke folder `model_final`.
""")

code(r'''
terpilih = tabel.sort_values("val_macro_f1", ascending=False).iloc[0]
c = KONFIG[terpilih.konfig]
n_epoch = max(1, int(round(terpilih.epoch_dipakai)))
print("konfigurasi final:", terpilih.konfig, "| pilih epoch:", terpilih.pilih_epoch, "| epoch:", n_epoch)
set_seed()
idx_final = np.arange(len(semua))
cfg = AutoConfig.from_pretrained(MODEL_NAMA, num_labels=3, hidden_dropout_prob=c["dropout"],
                                 attention_probs_dropout_prob=c["dropout"],
                                 id2label=dict(enumerate(LABEL)), label2id={l: i for i, l in enumerate(LABEL)})
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAMA, config=cfg).to(DEVICE)
bobot = torch.tensor(compute_class_weight("balanced", classes=np.arange(3), y=y_semua), dtype=torch.float, device=DEVICE)
loss_latih = torch.nn.CrossEntropyLoss(weight=bobot, label_smoothing=c["smooth"])
opt = torch.optim.AdamW(grup_param(model, c["wd"], c["llrd"]))
dl = loader(idx_final, BATCH, acak=True)
sched = get_linear_schedule_with_warmup(opt, int(WARMUP * len(dl) * n_epoch), len(dl) * n_epoch)
scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda")
for ep in range(n_epoch):
    model.train()
    for b in dl:
        b = {kk: v.to(DEVICE) for kk, v in b.items()}
        label = b.pop("labels")
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits = model(**b).logits
        loss = loss_latih(logits.float(), label)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
    print("epoch", ep + 1, "selesai", flush=True)
model.save_pretrained(OUT / "model_final")
tok.save_pretrained(OUT / "model_final")
pd.Series({"konfig": terpilih.konfig, "pilih_epoch": terpilih.pilih_epoch, "epoch": n_epoch}).to_json(
    OUT / "model_final" / "info_training.json")
print("model disimpan ke", OUT / "model_final")
''')

nb = {"cells": sel, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                 "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(DIR / "notebook.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
(DIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "raphaeladikara/uas-nlp-raffi-indobert-overfitting", "title": "uas-nlp-raffi-indobert-overfitting",
    "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_internet": True, "dataset_sources": ["raphaeladikara/uas-nlp-raffi-v2"],
    "competition_sources": [], "kernel_sources": []}, indent=1), encoding="utf-8")
print("ditulis ke", DIR)
