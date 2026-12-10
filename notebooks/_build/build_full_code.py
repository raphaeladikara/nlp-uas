"""Gabungkan notebook 02-06 dan kernel Kaggle (transformer, embedding/BiLSTM, tuning, overfitting)
menjadi satu notebook pengumpulan: notebooks/Full Code.ipynb.

Notebook hasil membaca data dari tiga dataset Kaggle publik:
  raphaeladikara/uas-nlp-raffi-data-mentah, raphaeladikara/uas-nlp-raffi-data-berlabel,
  raphaeladikara/uas-nlp-raffi-model-final
Bagian yang butuh GPU dilewati kalau LATIH_ULANG = False dan memakai hasil training dari dataset model.

Pakai:  python notebooks/_build/build_full_code.py
"""
import json
import re
import textwrap
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1]
K = NB / "_kaggle"


def muat(p):
    return json.load(open(p, encoding="utf-8"))["cells"]


N02, N05, N06 = muat(NB / "02_preprocessing_baseline.ipynb"), muat(NB / "05_perbandingan_analisis_kesalahan.ipynb"), \
    muat(NB / "06_analisis_sentimen.ipynb")
K03, K04 = muat(K / "indobert" / "notebook.ipynb"), muat(K / "embed_bilstm" / "notebook.ipynb")
KT, KO = muat(K / "indobert_tuning" / "notebook.ipynb"), muat(K / "indobert_overfitting" / "notebook.ipynb")

sel = []
RUJUK = [("notebook 02", "Bagian 2"), ("notebook 03", "Bagian 3"), ("notebook 04", "Bagian 4"),
         ("notebook 05", "Bagian 5"), ("notebook 06", "Bagian 8"), ("notebook tuning", "Bagian 6"),
         ("Notebook 02", "Bagian 2"), ("Notebook 03", "Bagian 3"), ("Notebook 04", "Bagian 4"),
         ("Notebook 05", "Bagian 5"), ("Notebook ini", "Bagian ini"), ("notebook ini", "bagian ini"),
         ("Skenario 4 (komentar positif dari akun Raffi + pelabelan terarah)",
          "Skenario 5 (komentar positif dari akun Raffi + pelabelan terarah)")]


def rapikan_md(s):
    for a, b in RUJUK:
        s = s.replace(a, b)
    s = re.sub(r"\bsaya\b", "kami", s)
    s = re.sub(r"\bSaya\b", "Kami", s)
    s = re.sub(r"\baku\b", "kami", s)
    s = re.sub(r"^## ", "### ", s, flags=re.M)
    return s


def md(s):
    sel.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))


def kode(s):
    sel.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))


def ambil(cells, idx, ganti=()):
    """Ambil sel dari notebook sumber; ganti = daftar (lama, baru) untuk sel kode."""
    c = cells[idx]
    s = "".join(c["source"])
    if c["cell_type"] == "markdown":
        md(rapikan_md(s))
        return
    for a, b in ganti:
        assert a in s, (idx, a[:60])
        s = s.replace(a, b)
    kode(s)


def indent(s, n=4):
    return textwrap.indent(textwrap.dedent(s).strip(), " " * n)


# ---------------------------------------------------------------- pembuka
md("""
# Full Code: Analisis Sentimen Warganet terhadap Raffi Ahmad setelah Kasus "Mahasiswa Bayaran"

**UAS Natural Language Processing, Kelompok J (10)**
Mikael Ardiyanta Widyadana Purniawan, Raphael Angelo Adikara Purnama, Aditya Naufal Jay Putra,
Najwa Yasyfa Dhiya Sugina, Exsalia Eka Nevita

Notebook ini berisi seluruh kode yang kami pakai dari dataset berlabel sampai hasil akhir:

1. Data mentah dan data berlabel
2. Preprocessing, augmentasi kelas positif, dan baseline (kelas terbanyak, leksikon InSet, TF-IDF)
3. Fine-tuning IndoBERTweet, IndoBERT, dan XLM-RoBERTa
4. IndoBERT embedding + Logistic Regression, dan BiLSTM + attention
5. Perbandingan model dan analisis kesalahan
6. Hyperparameter tuning IndoBERT dan grafik loss
7. Penanganan overfitting
8. Analisis sentimen per fase, platform, dan akun Raffi
9. Demo prediksi dengan model final

**Cara menjalankan di Kaggle:** tambahkan tiga dataset berikut lewat *Add Input*, nyalakan *Internet*, lalu *Run All*.

- `raphaeladikara/uas-nlp-raffi-data-mentah`
- `raphaeladikara/uas-nlp-raffi-data-berlabel`
- `raphaeladikara/uas-nlp-raffi-model-final`

Bagian 3, 4, 6, dan 7 melatih model di GPU dan totalnya memakan waktu beberapa jam. Dengan `LATIH_ULANG = False`
(bawaan), sel training di bagian itu dilewati dan hasil training kami di Kaggle (GPU T4) dimuat dari dataset
`uas-nlp-raffi-model-final`, jadi notebook bisa dijalankan sampai habis tanpa GPU. Log training aslinya ikut
ditampilkan. Ubah ke `True` kalau ingin melatih ulang semuanya (perlu GPU).

Pembagian skenario augmentasi di laporan dan nama varian di kode:
Skenario 1 = `tanpa augmentasi`, Skenario 2 = `parafrase` (back-translation), Skenario 3 = `jalur B`
(komentar positif dari akun Instagram Raffi), Skenario 4 = `jalur B + parafrase`, Skenario 5 = `jalur B + terarah`.
""")

kode("""
%pip install -q Sastrawi emoji
""")

kode('''
import os
import re
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

LATIH_ULANG = False  # True = latih ulang semua model GPU (Bagian 3, 4, 6, 7), butuh GPU dan beberapa jam

DI_KAGGLE = Path("/kaggle/input").exists()
INPUT = Path("/kaggle/input") if DI_KAGGLE else Path(os.environ.get("UAS_INPUT", "input"))
ROOT = Path("/kaggle/working") if DI_KAGGLE else Path("kerja")
D, RES, FIG = ROOT / "data", ROOT / "resources", ROOT / "figures"


def cari_folder(nama, penanda=None):
    for p in sorted(INPUT.rglob(nama)):
        if p.is_dir():
            return p
    for p in sorted(INPUT.rglob(penanda or "-")):  # dataset tanpa subfolder: pakai folder berkas penandanya
        return p.parent
    raise FileNotFoundError(f"folder {nama} tidak ada di {INPUT}. Tambahkan ketiga dataset Kaggle sebagai input.")


# susun ulang isi ketiga dataset menjadi struktur folder kerja
PETA = {"02_csv": "data/02_csv", "04_labeled": "data/04_labeled", "05_final": "data/05_final",
        "resources": "resources", "augmentasi": "augmentasi", "terarah": "labeling/terarah",
        "07_transformer": "data/07_transformer", "08_embedding_bilstm": "data/08_embedding_bilstm",
        "10_tuning": "data/10_tuning", "11_overfitting": "data/11_overfitting"}
for nama, tujuan in PETA.items():
    shutil.copytree(cari_folder(nama, "gabungan.csv" if nama == "02_csv" else None), ROOT / tujuan, dirs_exist_ok=True)
for f in (D / "06_baseline", D / "09_perbandingan", FIG):
    f.mkdir(parents=True, exist_ok=True)
MODEL_FINAL = cari_folder("model_final")  # model besar tidak disalin, cukup dibaca dari input


def tampilkan_log(folder, kata):
    """Cetak baris output training asli dari log Kaggle yang memuat kata tertentu."""
    for f in sorted(Path(folder).glob("*.log")):
        try:
            teks = f.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:  # satu log tersimpan dengan encoding Windows
            teks = f.read_text(encoding="cp1252").strip()
        if not teks:
            print(f"{f.name}: log kosong (tidak tersimpan dari Kaggle), hasilnya tetap ada di CSV\\n")
            continue
        baris = [b for x in json.loads(teks) if x.get("stream_name") == "stdout"
                 for b in x["data"].splitlines() if kata in b]
        print(f"{f.name}:")
        print("\\n".join(baris), "\\n")


warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_colwidth", 110)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print("data siap di folder", ROOT.as_posix(), "| LATIH_ULANG:", LATIH_ULANG)
''')

# ---------------------------------------------------------------- bagian 1
md("""
## Bagian 1. Data mentah dan data berlabel

Komentar diambil dari X, Instagram, YouTube, dan TikTok pada 22 Oktober sampai 14 November 2026. Jalur A adalah
komentar di unggahan berita dan diskusi publik (data utama), jalur B adalah komentar di dua akun Instagram Raffi
(hanya dipakai sebagai tambahan data positif). Nama akun sudah di-hash.
""")
kode("""
mentah = pd.read_csv(D / "02_csv" / "gabungan.csv", encoding="utf-8-sig", low_memory=False)
print("data mentah:", len(mentah), "teks")
display(pd.crosstab(mentah.platform, mentah.jalur, margins=True))
mentah[["platform", "jalur", "created_at", "konteks", "text_raw"]].sample(5, random_state=1)
""")
md("""
Data mentah lalu disaring (duplikat, rentang tanggal, komentar pemilik unggahan, teks kosong, bahasa asing dan spam,
relevansi, duplikat teks, dan buzzer), diambil sampelnya, lalu dilabeli tiga LLM dan ditinjau tiga anggota kelompok
untuk teks yang tidak disepakati. Hasil akhirnya adalah `dataset_model.csv` dengan 3.329 teks yang dipakai di
semua bagian berikutnya.
""")

# ---------------------------------------------------------------- bagian 2
md("## Bagian 2. Preprocessing, augmentasi, dan baseline")
FINALIZE = '''
def kunci(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", "", str(t).lower().replace("@user", "")).split())


def grup(df):
    """Union-find: akun yang sama ATAU teks identik masuk satu grup (sama dengan saat fold dibuat)."""
    induk = {}

    def akar(x):
        induk.setdefault(x, x)
        while induk[x] != x:
            induk[x] = induk[induk[x]]
            x = induk[x]
        return x

    for a, k in zip(df.author_hash.fillna(df.id), df.kunci):
        induk[akar("a:" + a)] = akar("k:" + k)
    return df.author_hash.fillna(df.id).map(lambda a: akar("a:" + a))
'''
ambil(N02, 1, [
    ("ROOT = Path.cwd().parent\n", ""),
    ('RES, FIG, FINAL = ROOT / "resources", ROOT / "figures", ROOT / "data" / "05_final"', 'FINAL = D / "05_final"'),
    ('HASIL = ROOT / "data" / "06_baseline"', 'HASIL = D / "06_baseline"'),
    ('# fungsi pengelompokan yang sama dengan yang dipakai finalize.py saat membuat fold\n'
     'sys.path.insert(0, str(ROOT / "labeling"))\nfrom finalize import kunci, grup\n', FINALIZE),
])
for i in range(2, 42):
    if i == 23:
        ambil(N02, i, [('# salinan untuk dataset Kaggle (notebook 03 dan 04)\nfor f in ("dataset_prepro.csv", '
                        '"augmentasi_prepro.csv"):\n    (ROOT / "augmentasi" / "kaggle_data" / f).write_bytes((FINAL / f)'
                        '.read_bytes())\n', "")])
    else:
        ambil(N02, i)
ambil(N02, 42)

# ---------------------------------------------------------------- bagian 3
md("""
## Bagian 3. Fine-tuning IndoBERTweet, IndoBERT, dan XLM-RoBERTa

Ketiga model dilatih dengan kode dan pengaturan yang sama, hanya nama modelnya yang berbeda. Training dijalankan
di Kaggle (GPU T4).
""")
ambil(K03, 1, [
    ('''DI_KAGGLE = Path("/kaggle/input").exists()
if DI_KAGGLE:
    DATA = Path(glob.glob("/kaggle/input/**/dataset_prepro.csv", recursive=True)[0]).parent
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().parent
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "07_transformer"
''', 'DATA, OUT = D / "05_final", D / "07_transformer"\n'),
])
ambil(K03, 2)
ambil(K03, 3, [
    ('MODEL_KEY = "indobert"\nMODEL_NAMA = {"indobertweet": "indolem/indobertweet-base-uncased", '
     '"indobert": "indobenchmark/indobert-base-p1", "xlmr": "FacebookAI/xlm-roberta-base"}[MODEL_KEY]',
     'MODEL_BERT = {"indobertweet": "indolem/indobertweet-base-uncased", "indobert": "indobenchmark/indobert-base-p1",\n'
     '              "xlmr": "FacebookAI/xlm-roberta-base"}'),
    ('print(MODEL_KEY, MODEL_NAMA)\n', ''),
])
ambil(K03, 4)
kode('''
for MODEL_KEY, MODEL_NAMA in MODEL_BERT.items():
    tok = AutoTokenizer.from_pretrained(MODEL_NAMA)
    print(f"{MODEL_KEY}: do_lower_case di tokenizer = {getattr(tok, 'do_lower_case', None)}")
    for t in ["BOIKOT RANS", "boikot rans"]:
        print(f"   {t!r:15} -> {tok.tokenize(t)}")
print("contoh emoji :", df.teks_bert[df.teks_ringan.str.contains("😂", na=False)].iloc[0][:120])
''')
ambil(K03, 6)
ambil(K03, 7)
ambil(K03, 8, [("collator = DataCollatorWithPadding(tok)\n", "")])
ambil(K03, 9)
s = "".join(K03[10]["source"])
kode(f'''
if LATIH_ULANG:
    for MODEL_KEY, MODEL_NAMA in MODEL_BERT.items():
        tok = AutoTokenizer.from_pretrained(MODEL_NAMA)
        collator = DataCollatorWithPadding(tok)
{indent(s, 8)}
else:
    print("LATIH_ULANG = False: training dilewati, hasil dimuat dari dataset model. Log training asli di Kaggle:")
    tampilkan_log(OUT, "| fold")
''')
ambil(K03, 11)
kode('''
r = pd.concat([pd.read_csv(OUT / f"hasil_per_fold_{k}.csv") for k in MODEL_BERT])
print(r.groupby(["model", "input", "augmentasi"], sort=False).agg(
    macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"), f1_negatif=("f1_negatif", "mean"),
    f1_netral=("f1_netral", "mean"), f1_positif=("f1_positif", "mean"), n_aug=("n_aug", "mean")).round(3).to_string())
''')

# ---------------------------------------------------------------- bagian 4
md("## Bagian 4. IndoBERT embedding + Logistic Regression, dan BiLSTM + attention")
md(rapikan_md("".join(K04[0]["source"]).split("**Topik:**")[1].split("\n", 1)[1]))
ambil(K04, 1, [
    ('''DI_KAGGLE = Path("/kaggle/input").exists()
if DI_KAGGLE:
    DATA = Path(glob.glob("/kaggle/input/**/dataset_prepro.csv", recursive=True)[0]).parent
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().parent
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "08_embedding_bilstm"
''', 'DATA, OUT = D / "05_final", D / "08_embedding_bilstm"\n'),
])
for i in (2, 3, 4):
    ambil(K04, i)
kode(f'''
tok = AutoTokenizer.from_pretrained(MODEL_NAMA)
if LATIH_ULANG:
{indent("".join(K04[5]["source"]).replace("tok = AutoTokenizer.from_pretrained(MODEL_NAMA)", ""))}
else:
    print("LATIH_ULANG = False: embedding tidak dihitung ulang.")
''')
ambil(K04, 6)
kode(f'''
if LATIH_ULANG:
{indent("".join(K04[7]["source"]))}
else:
    print("LATIH_ULANG = False: training dilewati. Log asli di Kaggle:")
    tampilkan_log(OUT, "embedding+LogReg")
''')
ambil(K04, 8)
ambil(K04, 9, [("emb_bert = AutoModel.from_pretrained(MODEL_NAMA).embeddings.word_embeddings.weight.detach().clone()\n",
                "if LATIH_ULANG:\n    emb_bert = AutoModel.from_pretrained(MODEL_NAMA).embeddings.word_embeddings.weight"
                ".detach().clone()\n")])
kode(f'''
if LATIH_ULANG:
{indent("".join(K04[10]["source"]))}
else:
    print("LATIH_ULANG = False: training dilewati. Log asli di Kaggle:")
    tampilkan_log(OUT, "BiLSTM+attention")
''')
ambil(K04, 11)
kode(f'''
if LATIH_ULANG:
{indent("".join(K04[12]["source"]))}
else:
    tampilkan_log(OUT, "->")
''')
ambil(K04, 13)
kode('''
r = pd.read_csv(OUT / "hasil_per_fold_embed_bilstm.csv")
print(r.groupby(["model", "input", "augmentasi"], sort=False).agg(
    macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"), f1_negatif=("f1_negatif", "mean"),
    f1_netral=("f1_netral", "mean"), f1_positif=("f1_positif", "mean")).round(3).to_string())
''')

# ---------------------------------------------------------------- bagian 5
md("""
## Bagian 5. Perbandingan model dan analisis kesalahan

Bagian ini menggabungkan hasil semua model dari Bagian 2, 3, dan 4. Semua model dievaluasi di 5 fold yang sama,
jadi bisa dibandingkan per fold.
""")
ambil(N05, 1, [("ROOT = Path.cwd().parent\nD, FIG = ROOT / \"data\", ROOT / \"figures\"\n", "")])
for i in range(2, 45):
    ambil(N05, i)
ambil(N05, 47)

# ---------------------------------------------------------------- bagian 6
md("## Bagian 6. Hyperparameter tuning IndoBERT dan grafik loss")
md(rapikan_md("".join(KT[0]["source"]).split("(29 Oktober 2026)")[1].strip()))
ambil(KT, 1, [
    ('''DI_KAGGLE = Path("/kaggle/input").exists()
if DI_KAGGLE:
    DATA = Path(glob.glob("/kaggle/input/**/dataset_prepro.csv", recursive=True)[0]).parent
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().parent
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "10_tuning"
''', 'DATA, OUT = D / "05_final", D / "10_tuning"\n'),
])
ambil(KT, 2)
ambil(KT, 3, [("# Skenario 4", "# Skenario 5")])
for i in range(4, 9):
    ambil(KT, i)
kode(f'''
if LATIH_ULANG:
{indent("".join(KT[9]["source"]))}
else:
    print("LATIH_ULANG = False: training dilewati, hasil dimuat dari dataset model. Log asli di Kaggle:")
    tampilkan_log(OUT, "fold")
    ringkas = pd.read_csv(OUT / "tuning_per_fold.csv").to_dict("records")
    semua_log = pd.read_csv(OUT / "loss_per_epoch.csv").to_dict("records")
''')
for i in range(10, 14):
    ambil(KT, i)

# ---------------------------------------------------------------- bagian 7
md("## Bagian 7. Penanganan overfitting")
md(rapikan_md("".join(KO[0]["source"]).split("(UAS)")[1].strip()))
ambil(KO, 1, [
    ('''DI_KAGGLE = Path("/kaggle/input").exists()
if DI_KAGGLE:
    DATA = Path(glob.glob("/kaggle/input/**/dataset_prepro.csv", recursive=True)[0]).parent
    OUT = Path("/kaggle/working")
else:
    ROOT = Path.cwd().parent
    DATA, OUT = ROOT / "data" / "05_final", ROOT / "data" / "11_overfitting"
''', 'DATA, OUT = D / "05_final", D / "11_overfitting"\n'),
])
for i in range(2, 7):
    ambil(KO, i)
kode(f'''
if LATIH_ULANG:
{indent("".join(KO[7]["source"]))}
else:
    print("LATIH_ULANG = False: training dilewati, hasil dimuat dari dataset model. Log asli di Kaggle:")
    tampilkan_log(OUT, "fold")
    ringkas = pd.read_csv(OUT / "overfitting_per_fold.csv").to_dict("records")
    semua_log = pd.read_csv(OUT / "loss_per_epoch.csv").to_dict("records")
''')
for i in range(8, 12):
    ambil(KO, i)
kode(f'''
if LATIH_ULANG:
{indent("".join(KO[12]["source"]))}
    MODEL_FINAL = OUT / "model_final"
else:
    print("LATIH_ULANG = False: model final dimuat dari dataset model:", MODEL_FINAL.relative_to(INPUT).as_posix())
    print(json.loads((MODEL_FINAL / "info_training.json").read_text()))
''')

# ---------------------------------------------------------------- bagian 8
md("## Bagian 8. Analisis sentimen per fase, platform, dan akun Raffi")
ambil(N06, 1, [("ROOT = Path.cwd().parent\nFIG = ROOT / \"figures\"\n", "")])
for i in range(2, 27):
    ambil(N06, i)

# ---------------------------------------------------------------- bagian 9
md("""
## Bagian 9. Demo prediksi dengan model final

Model final adalah IndoBERT (teks + judul, Skenario 5) yang dilatih dari seluruh data. Input-nya komentar dan judul
unggahan, dengan preprocessing yang sama seperti `teks_bert` dan `judul_bert` di Bagian 2. Enam komentar di bawah
adalah komentar baru yang tidak ada di dataset. Model berjalan di CPU.
""")
kode('''
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tok_final = AutoTokenizer.from_pretrained(MODEL_FINAL)
model_final = AutoModelForSequenceClassification.from_pretrained(MODEL_FINAL).eval()
LABEL_FINAL = [model_final.config.id2label[i] for i in range(model_final.config.num_labels)]


@torch.no_grad()
def prediksi_sentimen(teks, judul):
    teks_b = [untuk_bert(t) for t in teks]
    judul_b = [untuk_bert(isi_judul(j)) if j else "" for j in judul]
    enc = tok_final(teks_b, judul_b, truncation="longest_first", max_length=256, padding=True, return_tensors="pt")
    prob = torch.softmax(model_final(**enc).logits, -1).numpy()
    return pd.DataFrame({"komentar": teks, "prediksi": [LABEL_FINAL[i] for i in prob.argmax(1)],
                         **{f"prob_{c}": prob[:, i].round(3) for i, c in enumerate(LABEL_FINAL)}})


contoh = pd.DataFrame([
    ("semoga Aa Raffi diberi kesabaran, orang baik pasti ada aja yang fitnah 🤲",
     "Raffi Ahmad buka suara soal acara Sumpah Pemuda di Bundaran HI", "positif"),
    ("udah lah balikin aja duit rakyat 14 M itu",
     "ICW ungkap kontrak jasa influencer Rp14,7 miliar dari dua kementerian", "negatif"),
    ("yang bayar mahasiswanya siapa sih sebenernya? polisi harus usut tuntas",
     "Polisi selidiki dugaan mahasiswa bayaran di Bundaran HI", "netral"),
    ("makin hari makin ga respect, artis kok jadi corong pemerintah 🙄",
     "Raffi Ahmad minta maaf soal kehadirannya di Bundaran HI", "negatif"),
    ("kasian juga sih dia cuma diundang doang tapi semua kesalahan dilempar ke dia",
     "RAKYAT MUAK BANGET sama Raffi Ahmad", "positif"),
    ("nonton dari sini aja sambil makan gorengan 🍿", "Ramai kasus mahasiswa bayaran di Bundaran HI", "netral"),
], columns=["teks", "judul", "label_harapan"])
hasil_demo = prediksi_sentimen(list(contoh.teks), list(contoh.judul))
hasil_demo.insert(2, "label_harapan", contoh.label_harapan)
print(f"benar {int((hasil_demo.prediksi == hasil_demo.label_harapan).sum())} dari {len(hasil_demo)}")
hasil_demo
''')
md("""
Untuk mencoba komentar lain, ganti isi `teks` dan `judul` di sel berikut lalu jalankan.
""")
kode('''
prediksi_sentimen(["netizen harusnya paham bedanya tamu undangan sama peserta aksi"],
                  ["MUAK BANGET sama Raffi Ahmad"])
''')

nb = nbf.v4.new_notebook(cells=sel, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
keluar = NB / "Full Code.ipynb"
nbf.write(nb, keluar)
print("tersimpan:", keluar, "|", len(sel), "sel")

# Ganti sel markdown dengan versi yang sudah ditulis ulang (_build/markdown.md); "HAPUS" = sel dibuang
teks_md = (Path(__file__).parent / "markdown.md").read_text(encoding="utf-8")
ganti_md = {int(b.split("\n", 1)[0]): b.split("\n", 1)[1].strip() for b in teks_md.split("@@@ ")[1:]}
nb = nbf.read(keluar, as_version=4)
for i, isi in ganti_md.items():
    assert nb.cells[i].cell_type == "markdown", i
    nb.cells[i].source = isi
nb.cells = [c for c in nb.cells if c.source != "HAPUS"]
nbf.write(nb, keluar)
print("markdown ditulis ulang:", len(ganti_md), "| total sel:", len(nb.cells))
