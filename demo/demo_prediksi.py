"""Demo inferensi: klasifikasi sentimen komentar terhadap Raffi Ahmad dengan IndoBERT final.

Model diunduh dari output kernel Kaggle raphaeladikara/uas-nlp-raffi-indobert-overfitting (folder model_final).

Contoh:
    python demo/demo_prediksi.py --model model_final --teks "tetap semangat Aa Raffi" --judul "Klarifikasi Raffi Ahmad"
    python demo/demo_prediksi.py --model model_final            # mode interaktif
    python demo/demo_prediksi.py --model model_final --csv contoh.csv   # kolom: teks, judul (opsional)
"""
import argparse
import re

import emoji
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Preprocessing sama dengan notebook 02 (teks_bert dan judul_bert)
def bersih_ringan(t):
    t = str(t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", "@user", t)
    t = re.sub(r"#(\w+)", r"\1", t)
    t = re.sub(r"([a-zA-Z])\1{2,}", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def untuk_bert(t):
    t = emoji.demojize(bersih_ringan(t), language="id", delimiters=(" ", " "))
    return re.sub(r"\s+", " ", t.replace("_", " ")).strip()


def isi_judul(t):
    return re.sub(r"^[^:]{0,60}:\s*", "", str(t))


class Prediktor:
    def __init__(self, folder):
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
        self.label = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @torch.no_grad()
    def prediksi(self, teks, judul=None):
        teks = [untuk_bert(t) for t in teks]
        judul = [untuk_bert(isi_judul(j)) if j else "" for j in (judul or [""] * len(teks))]
        enc = self.tok(teks, judul, truncation="longest_first", max_length=256, padding=True, return_tensors="pt")
        prob = torch.softmax(self.model(**enc).logits, -1).numpy()
        return pd.DataFrame({"teks": teks, "prediksi": [self.label[i] for i in prob.argmax(1)],
                             **{f"prob_{c}": prob[:, i].round(3) for i, c in enumerate(self.label)}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_final", help="folder model hasil Kaggle")
    ap.add_argument("--teks")
    ap.add_argument("--judul", default="")
    ap.add_argument("--csv", help="file CSV dengan kolom teks (dan judul, opsional)")
    a = ap.parse_args()
    p = Prediktor(a.model)
    pd.set_option("display.max_colwidth", 80)
    if a.csv:
        d = pd.read_csv(a.csv).fillna("")
        hasil = p.prediksi(list(d.teks), list(d.judul) if "judul" in d else None)
        if "label_harapan" in d:
            hasil.insert(2, "label_harapan", d.label_harapan.values)
            print(f"benar {int((hasil.prediksi == hasil.label_harapan).sum())} dari {len(hasil)}")
        print(hasil.to_string(index=False))
    elif a.teks:
        print(p.prediksi([a.teks], [a.judul]).to_string(index=False))
    else:
        print("Ketik komentar (kosongkan untuk keluar).")
        while True:
            t = input("komentar> ").strip()
            if not t:
                break
            j = input("judul unggahan (boleh kosong)> ").strip()
            print(p.prediksi([t], [j]).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
