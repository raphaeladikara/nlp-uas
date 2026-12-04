"""Latih model TF-IDF + LogReg akhir untuk prediksi teks baru.

Konfigurasinya sama dengan TF-IDF terbaik di notebook 02 (teks + judul, augmentasi jalur B + terarah, macro-F1 0,603),
tapi dilatih di seluruh 3.329 teks, bukan per fold. C dipilih dengan 3-fold grouped CV seperti di notebook.

    python prediksi/latih_tfidf.py          # latih dan simpan ke models/tfidf_logreg.joblib
    python prediksi/latih_tfidf.py --cek    # cek preprocessing prepro.py sama dengan dataset_prepro.csv
    python prediksi/latih_tfidf.py --cv     # ulang 5-fold CV, harus keluar macro-F1 sekitar 0,603
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prediksi"))
from prepro import siapkan  # noqa: E402

FINAL = ROOT / "data" / "05_final"
MODEL = ROOT / "models" / "tfidf_logreg.joblib"
LABEL = ["negatif", "netral", "positif"]
AUG = ["jalur_b", "terarah"]


def muat():
    df = pd.read_csv(FINAL / "dataset_prepro.csv", encoding="utf-8-sig", keep_default_na=False)
    aug = pd.read_csv(FINAL / "augmentasi_prepro.csv", encoding="utf-8-sig", keep_default_na=False)
    aug = aug[aug.sumber.isin(AUG)].reset_index(drop=True)
    aug["fold_asal"] = pd.to_numeric(aug.fold_asal, errors="coerce")
    df["fold"] = df.fold.astype(int)
    return df, aug


def fitur():
    teks = FeatureUnion([
        ("kata", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("huruf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
    ])
    return ColumnTransformer([("teks", teks, "teks"),
                              ("judul", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "judul")],
                             transformer_weights={"teks": 1.0, "judul": 0.5})


def buat_model():
    pipe = Pipeline([("fitur", fitur()), ("clf", LogisticRegression(class_weight="balanced", max_iter=3000))])
    return GridSearchCV(pipe, {"clf__C": [0.3, 1, 3, 10]}, scoring="f1_macro", n_jobs=-1,
                        cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42))


def X(d):
    return pd.DataFrame({"teks": d.teks_lengkap, "judul": d.judul_lengkap})


def cek(df):
    hasil = siapkan(df.text.tolist(), df.judul.tolist())
    ok = True
    for k, v in hasil.items():
        beda = int((pd.Series(v) != df[k]).sum())
        print(f"{k:14s} beda {beda} dari {len(df)}")
        ok &= beda == 0
    print("SAMA" if ok else "ADA YANG BEDA: samakan prepro.py dengan notebook 02")
    return ok


def cv(df, aug):
    skor = []
    for k in range(5):
        latih, uji = df.fold != k, df.fold == k
        pilih = aug.fold_asal.ne(k)
        Xl = pd.concat([X(df[latih]), X(aug[pilih])])
        yl = pd.concat([df.label[latih], aug.label[pilih]])
        gl = pd.concat([df.grup[latih], aug.grup[pilih]])
        m = buat_model().fit(Xl, yl, groups=gl)
        f1 = f1_score(df.label[uji], m.predict(X(df[uji])), labels=LABEL, average=None)
        skor.append(f1)
        print(f"fold {k}: macro-F1 {f1.mean():.3f}, F1 positif {f1[2]:.3f}, C={m.best_params_['clf__C']}")
    skor = np.array(skor)
    print(f"rata-rata: macro-F1 {skor.mean(1).mean():.3f} ± {skor.mean(1).std(ddof=1):.3f}, "
          f"F1 positif {skor[:, 2].mean():.3f}")


def latih(df, aug):
    Xl = pd.concat([X(df), X(aug)])
    yl = pd.concat([df.label, aug.label])
    gl = pd.concat([df.grup, aug.grup])
    m = buat_model().fit(Xl, yl, groups=gl)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(m.best_estimator_, MODEL)
    print(f"dilatih di {len(df)} teks + {len(aug)} augmentasi ({', '.join(AUG)}), C={m.best_params_['clf__C']}")
    print("disimpan ke", MODEL.relative_to(ROOT))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cek", action="store_true", help="cek preprocessing saja")
    ap.add_argument("--cv", action="store_true", help="ulang 5-fold CV saja")
    a = ap.parse_args()
    df, aug = muat()
    if a.cek:
        sys.exit(0 if cek(df) else 1)
    elif a.cv:
        cv(df, aug)
    else:
        latih(df, aug)
