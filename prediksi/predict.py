"""Prediksi sikap terhadap Raffi Ahmad (negatif / netral / positif) untuk teks baru.

Satu teks:
    python prediksi/predict.py "kerja namany itu proooo dunia gak ada gratisss" --judul "Raffi Ahmad klarifikasi soal deklarasi"

Satu berkas CSV (kolom `text`, kolom `judul` opsional):
    python prediksi/predict.py --csv komentar.csv --out hasil.csv

Model default adalah TF-IDF + LogReg dari `models/tfidf_logreg.joblib` (buat dulu dengan
`python prediksi/latih_tfidf.py`). Untuk memakai IndoBERT hasil fine-tune, beri folder model Hugging Face
(hasil `save_pretrained`, urutan label negatif, netral, positif):
    python prediksi/predict.py "..." --indobert models/indobert
Mode IndoBERT butuh `pip install -r requirements-gpu.txt`.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prediksi"))
from prepro import siapkan  # noqa: E402

LABEL = ["negatif", "netral", "positif"]
MODEL_TFIDF = ROOT / "models" / "tfidf_logreg.joblib"


def prediksi_tfidf(teks, judul):
    import joblib
    if not MODEL_TFIDF.exists():
        sys.exit(f"{MODEL_TFIDF.relative_to(ROOT)} belum ada. Jalankan dulu: python prediksi/latih_tfidf.py")
    model = joblib.load(MODEL_TFIDF)
    p = siapkan(teks, judul)
    proba = model.predict_proba(pd.DataFrame({"teks": p["teks_lengkap"], "judul": p["judul_lengkap"]}))
    return pd.DataFrame(proba, columns=list(model.classes_))[LABEL]


def prediksi_indobert(teks, judul, folder, batch=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(folder)
    model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
    p = siapkan(teks, judul)
    pakai_judul = any(j.strip() for j in p["judul_bert"])
    hasil = []
    for i in range(0, len(teks), batch):
        t = p["teks_bert"][i:i + batch]
        if pakai_judul:  # sama dengan kernel Kaggle: [CLS] teks [SEP] judul [SEP], maksimal 256 token
            enc = tok(t, p["judul_bert"][i:i + batch], truncation="longest_first", max_length=256,
                      padding=True, return_tensors="pt")
        else:
            enc = tok(t, truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad():
            hasil.append(torch.softmax(model(**enc).logits, -1))
    return pd.DataFrame(torch.cat(hasil).numpy(), columns=LABEL)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("teks", nargs="?", help="satu teks komentar")
    ap.add_argument("--judul", default="", help="judul unggahan / video / tweet yang dibalas (opsional)")
    ap.add_argument("--csv", help="berkas CSV dengan kolom text (dan judul, opsional)")
    ap.add_argument("--out", help="simpan hasil CSV ke sini")
    ap.add_argument("--indobert", metavar="FOLDER", help="folder model IndoBERT hasil fine-tune")
    a = ap.parse_args()

    if a.csv:
        d = pd.read_csv(a.csv, keep_default_na=False)
        if "text" not in d:
            sys.exit("CSV harus punya kolom text")
        teks, judul = d.text.astype(str).tolist(), d.get("judul", pd.Series([""] * len(d))).astype(str).tolist()
    elif a.teks:
        d = pd.DataFrame({"text": [a.teks], "judul": [a.judul]})
        teks, judul = [a.teks], [a.judul]
    else:
        ap.error("beri satu teks atau --csv")

    proba = prediksi_indobert(teks, judul, a.indobert) if a.indobert else prediksi_tfidf(teks, judul)
    d = d.reset_index(drop=True)
    d["prediksi"] = proba.idxmax(axis=1)
    for c in LABEL:
        d[f"p_{c}"] = proba[c].round(3)

    if a.out:
        d.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(f"{len(d)} teks diprediksi, disimpan ke {a.out}")
        print(d.prediksi.value_counts().to_string())
    else:
        with pd.option_context("display.max_colwidth", 60, "display.width", 160):
            print(d[["text", "prediksi"] + [f"p_{c}" for c in LABEL]].to_string(index=False))


if __name__ == "__main__":
    main()
