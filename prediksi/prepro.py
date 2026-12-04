"""Preprocessing untuk teks baru, disalin dari notebook 02 (notebooks/_build/build_02.py) supaya hasilnya sama persis.

- teks_lengkap / judul_lengkap: input TF-IDF (huruf kecil, emoji jadi token, tawa disamakan, slang, stopword).
- teks_bert / judul_bert: input IndoBERT (tanpa lowercase, emoji jadi kata bahasa Indonesia).

Kalau fungsi di notebook 02 diubah, ubah juga di sini, lalu jalankan `python prediksi/latih_tfidf.py --cek`.
"""
import json
import re
from pathlib import Path

import emoji

RES = Path(__file__).resolve().parents[1] / "resources"

slang = json.load(open(RES / "slang_map.json", encoding="utf-8"))
NEGASI = {"tidak", "tdk", "gak", "ga", "gk", "nggak", "ngga", "enggak", "engga", "g", "bukan", "bkn",
          "jangan", "jgn", "belum", "blm", "tak", "kurang"}
stopword = set(open(RES / "stopwords.txt", encoding="utf-8").read().split()) - NEGASI


def bersih_ringan(t):
    t = str(t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", "@user", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    t = re.sub(r"([a-zA-Z])\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def untuk_bert(t):
    """Ringan + emoji jadi kata bahasa Indonesia. Huruf besar tidak diubah."""
    t = emoji.demojize(bersih_ringan(t), language="id", delimiters=(" ", " "))
    return re.sub(r"\s+", " ", t.replace("_", " ")).strip()


def ke_token(t):
    t = bersih_ringan(t).lower()
    t = emoji.demojize(t, language="id", delimiters=(" emo_", " "))
    t = re.sub(r"\b(?:wk)+w?\b|\b(?:ha){2,}h?\b|\b(?:he){2,}h?\b|\b(?:xi){2,}\b", " tawa ", t)
    t = re.sub(r"[^a-z0-9_@ ]", " ", t)
    return " ".join(slang.get(w, w) for w in t.split()).split()


def bersih_lengkap(t):
    return " ".join(w for w in ke_token(t) if w not in stopword)


def isi_judul(t):
    # buang awalan "Caption unggahan @akun:" atau "Judul video channel:" supaya yang tersisa isinya saja
    return re.sub(r"^[^:]{0,60}:\s*", "", str(t))


def siapkan(teks, judul):
    """teks dan judul: list string (judul boleh string kosong). Mengembalikan dict kolom hasil preprocessing."""
    judul = ["" if j is None else str(j) for j in judul]
    return {
        "teks_lengkap": [bersih_lengkap(t) for t in teks],
        "judul_lengkap": [bersih_lengkap(isi_judul(j)) for j in judul],
        "teks_bert": [untuk_bert(t) for t in teks],
        "judul_bert": [untuk_bert(isi_judul(j)) for j in judul],
    }
