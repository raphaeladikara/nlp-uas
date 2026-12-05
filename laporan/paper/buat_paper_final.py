"""Paper final UAS NLP (revisi dosen 5 Desember 2026) di atas template dokumen/template/Format UAS FP Paper.docx.

Pakai : python laporan/paper/gambar_final.py && python laporan/paper/buat_paper_final.py
Output: dokumen/3_final (5 Des)/Paper UAS NLP - Kelompok J (Final).docx

Bagian hyperparameter tuning diisi dari data/10_tuning/ (hasil kernel Kaggle uas-nlp-raffi-indobert-tuning).
Selama berkas itu belum ada, kalimat yang bergantung padanya ditandai kuning.
"""
import copy
import re
from pathlib import Path

import docx
import numpy as np
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

ROOT = Path(__file__).resolve().parents[2]
D, FIG = ROOT / "data", ROOT / "figures"
TEMPLATE = ROOT / "dokumen" / "template" / "Format UAS FP Paper.docx"
OUT = ROOT / "dokumen" / "3_final (5 Des)" / "Paper UAS NLP - Kelompok J (Final).docx"
T = D / "10_tuning"
ADA_TUNING = (T / "tuning_ringkas.csv").exists() and (T / "loss_per_epoch.csv").exists()

d = docx.Document(TEMPLATE)
body = d.element.body
P = d.paragraphs
PROTO = {"judul": P[0], "penulis": P[2], "h1": P[20], "isi": P[21], "h2": P[28], "abs": P[7], "kw": P[17],
         "caption": P[35]}
PROTO = {k: copy.deepcopy(v._p) for k, v in PROTO.items()}
for el in list(body.iterchildren()):
    if el.tag != qn("w:sectPr"):
        body.remove(el)
sect = body.find(qn("w:sectPr"))


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def f1(x):
    return f"{x:.1f}".replace(".", ",")


def _baru(jenis, teks="", align=None):
    """Paragraf baru dengan format prototipe template. **tebal** dan [[kuning]] dikenali di teks."""
    p_el = copy.deepcopy(PROTO[jenis])
    for r in p_el.findall(qn("w:r")):
        p_el.remove(r)
    sect.addprevious(p_el)
    p = docx.text.paragraph.Paragraph(p_el, d._body)
    rpr = PROTO[jenis].find(qn("w:r"))
    rpr = rpr.find(qn("w:rPr")) if rpr is not None else None
    for bagian in re.split(r"(\*\*.*?\*\*|\[\[.*?\]\])", teks):
        if not bagian:
            continue
        tebal, kuning = bagian.startswith("**"), bagian.startswith("[[")
        isi = bagian[2:-2] if (tebal or kuning) else bagian
        r = p.add_run(isi)
        if rpr is not None:
            r._r.insert(0, copy.deepcopy(rpr))
        r.bold = True if tebal else (False if jenis in ("abs", "isi") else None)
        if kuning:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if align is not None:
        p.alignment = align
    return p


def bab(t):
    p = _baru("h1", t)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)


def subbab(t):
    p = _baru("h2", t)
    ppr = p._p.find(qn("w:pPr"))
    num = ppr.find(qn("w:numPr")) if ppr is not None else None
    if num is not None:
        ppr.remove(num)
        p.paragraph_format.left_indent = Cm(0)
        p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True


def subsub(t):
    p = _baru("isi", f"**{t}**")
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.keep_with_next = True


def para(t):
    p = _baru("isi", t, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    p.paragraph_format.first_line_indent = Cm(0.75)


def caption(t, ikut=True):
    p = _baru("caption", t)
    p.paragraph_format.keep_with_next = ikut


def gambar(nama, lebar, teks):
    p = _baru("isi", "", align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(str(FIG / nama), width=Cm(lebar))
    p.paragraph_format.keep_with_next = True
    caption(teks, ikut=False)


LEBAR_TEKS = 16.5  # cm, lebar area teks template (21,59 - 2 x 2,54)


def _angka(s):
    return bool(re.fullmatch(r"[-+]?[\d.,]+( ± [\d.,]+)?|-|\d+e-\d+", str(s).strip()))


def tabel(judul, baris, lebar=None, ukuran=10):
    """Tabel selebar teks: font sama dengan isi, header tebal berlatar abu muda dan diulang di halaman baru,
    spasi rapat, angka rata tengah, teks rata kiri."""
    caption(judul)
    n = len(baris[0])
    lebar = lebar or [1] * n
    lebar = [w * LEBAR_TEKS / sum(lebar) for w in lebar]
    t = d.add_table(rows=len(baris), cols=n)
    t.style = d.styles["Table Grid"]
    t.autofit = False
    sect.addprevious(t._tbl)
    tblpr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblCellMar"):
        el = tblpr.find(qn(tag))
        if el is not None:
            tblpr.remove(el)
    tblpr.append(docx.oxml.parse_xml(
        f'<w:tblW {docx.oxml.ns.nsdecls("w")} w:w="{int(LEBAR_TEKS * 567)}" w:type="dxa"/>'))
    tblpr.append(docx.oxml.parse_xml(f'<w:tblLayout {docx.oxml.ns.nsdecls("w")} w:type="fixed"/>'))
    tblpr.append(docx.oxml.parse_xml(
        f'<w:tblCellMar {docx.oxml.ns.nsdecls("w")}><w:top w:w="40" w:type="dxa"/><w:left w:w="85" w:type="dxa"/>'
        f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="85" w:type="dxa"/></w:tblCellMar>'))
    for j, col in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        col.set(qn("w:w"), str(int(lebar[j] * 567)))
    # kolom angka dikenali dari isinya (semua baris data berupa angka)
    rata_tengah = [all(_angka(row[j]) for row in baris[1:]) for j in range(n)]
    for i, row in enumerate(baris):
        tr = t.rows[i]._tr
        trpr = tr.get_or_add_trPr()
        trpr.append(docx.oxml.parse_xml(f'<w:cantSplit {docx.oxml.ns.nsdecls("w")}/>'))
        if i == 0:
            trpr.append(docx.oxml.parse_xml(f'<w:tblHeader {docx.oxml.ns.nsdecls("w")}/>'))
        for j, isi in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(lebar[j])
            c.vertical_alignment = docx.enum.table.WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                c._tc.get_or_add_tcPr().append(docx.oxml.parse_xml(
                    f'<w:shd {docx.oxml.ns.nsdecls("w")} w:val="clear" w:color="auto" w:fill="E7E9EC"/>'))
            p = c.paragraphs[0]
            p.text = ""
            pf = p.paragraph_format
            pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (i == 0 or rata_tengah[j]) else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(isi))
            r.font.name = "Calibri"  # gaya Table Grid template memaksa Times New Roman, disamakan dengan isi paper
            r.font.size = Pt(ukuran)
            r.bold = i == 0
            if i < len(baris) - 1 and sum(len(str(x)) for row_ in baris for x in row_) < 1500:
                pf.keep_with_next = True  # tabel pendek tidak terpotong ke halaman berikutnya
    _baru("isi", "")


# Angka hasil tuning (kalau sudah ada)
if ADA_TUNING:
    TR = pd.read_csv(T / "tuning_ringkas.csv").sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    TF = pd.read_csv(T / "tuning_per_fold.csv")
    LS = pd.read_csv(T / "loss_per_epoch.csv")
    B = TR.iloc[0]
    LR_B, BT_B = float(B.lr), int(B.batch)
    LAMA = TR[(TR.lr == 2e-5) & (TR.batch == 16)].iloc[0]
    pilih = LS[(LS.lr == LR_B) & (LS.batch == BT_B)].groupby("epoch")[["train_loss", "val_loss", "val_macro_f1"]].mean()
    EP_VL = int(pilih.val_loss.idxmin())
    EP_F1 = int(pilih.val_macro_f1.idxmax())
    fb = TF[(TF.lr == LR_B) & (TF.batch == BT_B)]
    TUN = dict(lr=f"{LR_B:.0e}".replace("e-0", "e-"), batch=BT_B, val=f3(B.val_macro_f1), uji=f3(B.uji_macro_f1),
               sd=f3(B.sd_uji), pos=f3(B.uji_f1_positif), ap=f3(B.uji_ap_positif), ep=f1(B.epoch_terbaik),
               uji_lama=f3(LAMA.uji_macro_f1), val_lama=f3(LAMA.val_macro_f1),
               tl0=f3(pilih.train_loss.iloc[0]), tl1=f3(pilih.train_loss.iloc[-1]),
               vl_min=f3(pilih.val_loss.min()), vl_akhir=f3(pilih.val_loss.iloc[-1]), ep_vl=EP_VL, ep_f1=EP_F1,
               f1_ep_vl=f3(pilih.val_macro_f1.loc[EP_VL]), f1_maks=f3(pilih.val_macro_f1.max()),
               val_maks=f3(TR.val_macro_f1.max()), val_min=f3(TR.val_macro_f1.min()),
               uji_maks=f3(TR.uji_macro_f1.max()), uji_min=f3(TR.uji_macro_f1.min()),
               lr_ujimaks=f"{TR.loc[TR.uji_macro_f1.idxmax(), 'lr']:.0e}".replace("e-0", "e-"),
               b_ujimaks=int(TR.loc[TR.uji_macro_f1.idxmax(), "batch"]))
    # P dan R macro kombinasi terpilih, dihitung per fold uji lalu dirata-rata seperti tabel perbandingan
    from sklearn.metrics import precision_recall_fscore_support
    _pt = pd.read_csv(sorted(T.glob(f"prediksi_tuning_lr{LR_B:.0e}_b{BT_B}.csv"))[0]).merge(
        pd.read_csv(D / "05_final" / "dataset_prepro.csv", usecols=["id", "fold"]), on="id")
    _prf = np.mean([precision_recall_fscore_support(g.label, g.prediksi, average="macro", zero_division=0)[:2]
                    for _, g in _pt.groupby("fold")], axis=0)
    TUN["P"], TUN["R"] = f3(_prf[0]), f3(_prf[1])
else:
    TUN = None
# Analisis kesalahan tetap memakai model utama (tanpa tuning), karena tuning tidak menaikkan skor uji
P_FINAL = D / "07_transformer" / "prediksi_indobert_teks__judul_jalur_B__terarah.csv"


def tun(teks_ada, teks_belum):
    """Kalimat yang bergantung pada hasil tuning."""
    return teks_ada.format(**TUN) if TUN else f"[[{teks_belum}]]"


# JUDUL DAN PENULIS
_baru("judul", "Analisis Sentimen Warganet terhadap Raffi Ahmad setelah Kasus “Mahasiswa Bayaran” "
               "Menggunakan IndoBERT dan Augmentasi Data Kelas Positif")
_baru("isi", "")
_baru("penulis", "Mikael Ardiyanta Widyadana Purniawan, Raphael Angelo Adikara Purnama, Aditya Naufal Jay Putra, "
                  "Najwa Yasyfa Dhiya Sugina, Exsalia Eka Nevita")
_baru("isi", "")

# ABSTRACT
_baru("h1", "Abstract")
_baru("abs", "**Background:** Public figure yang terseret skandal langsung dinilai warganet lewat ribuan komentar, dan "
             "penilaian ini berdampak ke reputasi dan bisnisnya. Kasus “mahasiswa bayaran” pada 29 Oktober 2026 "
             "menyeret Raffi Ahmad. Membaca komentar satu per satu tidak mungkin, tetapi model sentimen biasa juga mudah "
             "salah karena komentar yang mendukung Raffi hanya 2,5% dan pembelaan sering ditulis dengan nada marah.")
_baru("abs", "**Objective:** Penelitian ini membangun model analisis sentimen tiga kelas (negatif, netral, positif) "
             "terhadap Raffi Ahmad dan menguji apakah judul unggahan dan augmentasi data kelas positif memperbaiki "
             "hasilnya.")
_baru("abs", "**Methods:** Sebanyak 7.020 teks dari X, Instagram, YouTube, dan TikTok (22 Oktober sampai 14 November "
             "2026) dibagi ke fase pra, puncak, dan pasca, lalu difilter dan dilabeli tiga LLM. Teks yang tidak disepakati "
             "bulat dinilai tiga orang, sehingga diperoleh 3.329 teks. Sembilan model dibandingkan dengan grouped "
             "stratified 5-fold cross-validation, dua jenis input, dan lima skenario augmentasi. Learning rate dan batch "
             "size model terbaik lalu dituning dari data validasi.")
_baru("abs", "**Results:** Fine-tuning IndoBERT dengan input komentar dan judul unggahan serta tambahan komentar positif "
             "asli mendapat macro-F1 tertinggi untuk model tunggal, yaitu 0,616 (F1 positif 0,352). "
             + tun("Tuning menaikkan macro-F1 validasi menjadi {val}, tetapi macro-F1 uji tetap {uji}, jadi "
                   "pengaturan awal sudah cukup. ",
                   "Hasil tuning menunggu kernel Kaggle. ")
             + "Judul unggahan menaikkan macro-F1 IndoBERT sebesar 0,048. Komentar positif asli membantu di delapan dari "
               "sembilan konfigurasi, sedangkan back-translation hanya membantu satu. Porsi komentar negatif naik dari "
               "63,2% di fase puncak menjadi 69,3% di fase pasca.")
_baru("abs", "**Conclusion:** Konteks unggahan dan contoh positif asli lebih berpengaruh daripada pilihan model. "
             "Pembelaan yang ditulis dengan nada marah masih menjadi sumber kesalahan utama.")
_baru("kw", "**Keywords:** analisis sentimen; public figure; IndoBERT; augmentasi data; ketidakseimbangan kelas")

# INTRODUCTION
bab("Introduction")
para("Public figure punya pengaruh besar ke opini pengikutnya, jadi ketika terseret skandal, reaksi warganet bisa "
     "langsung berdampak nyata, misalnya ajakan boikot, kontrak yang dibatalkan, atau tekanan untuk mundur dari jabatan "
     "(Saldanha et al., 2022). Reaksi itu juga tidak seragam. Sebagian pengikut tetap membela walaupun pelanggarannya "
     "jelas (Karg et al., 2022), dan cara public figure merespons, misalnya meminta maaf atau menyangkal, ikut mengubah "
     "isi komentar sesudahnya (Maligenova & Veloso Da Silva, 2026). Karena itu analisis sentimen terhadap public figure "
     "tidak cukup menghitung berapa orang yang marah. Yang juga perlu dilihat adalah siapa yang masih mendukung dan "
     "bagaimana sentimen berubah dari sebelum, saat, sampai setelah kasus memuncak.")
para("Kasus yang kami teliti terjadi pada 29 Oktober 2026. Sekelompok orang yang mengaku mahasiswa membacakan deklarasi "
     "di Bundaran HI, lalu beredar pengakuan bahwa sebagian peserta dibayar. Raffi Ahmad ikut terseret karena hadir di "
     "acara itu dan menjabat utusan khusus presiden. Kasusnya lalu melebar ke klarifikasi Raffi, ajakan boikot RANS, dan "
     "temuan ICW soal kontrak Rp14,7 miliar. Komentar tentang kasus ini tersebar di ribuan unggahan di empat platform, "
     "jadi perlu model yang bisa mengklasifikasikan sentimennya secara otomatis.")
para("Ada dua hal yang membuat kasus ini sulit untuk model sentimen. Pertama, komentar positif sangat sedikit, hanya 84 "
     "dari 3.329 teks (2,5%), dan model cenderung mengabaikan kelas sekecil ini (Henning et al., 2023). Kedua, yang kami "
     "ukur adalah sentimen terhadap Raffi, bukan nada kalimatnya. Pembelaan sering ditulis dengan nada marah ke "
     "pengkritik Raffi, misalnya “kerja namany itu proooo dunia gak ada gratisss”. Nadanya negatif, tetapi sentimennya "
     "ke Raffi positif. Masalah seperti ini dekat dengan analisis sentimen berbasis target (Zhang et al., 2023) dan stance "
     "detection (Alturayeif et al., 2023). Kalau tidak ditangani, model akan melebih-lebihkan kemarahan publik dan "
     "melewatkan pendukung yang justru ingin kami temukan.")
para("Untuk teks media sosial, model pralatih berbasis transformer sudah menggantikan leksikon dan fitur kata sebagai "
     "pendekatan utama (Wankhade et al., 2022; Tan et al., 2023; Antypas et al., 2023). Untuk bahasa Indonesia tersedia "
     "IndoBERT (Wilie et al., 2020) dan IndoBERTweet (Koto et al., 2021), dan IndoBERT sudah dipakai untuk membaca opini "
     "publik terhadap tokoh, misalnya calon presiden 2024 (Tanaja et al., 2024). Kami tidak memakai LLM sebagai "
     "classifier utama, karena LLM tanpa fine-tuning masih tertinggal dari model kecil yang di-fine-tune untuk sentimen "
     "yang butuh pemahaman target (Zhang et al., 2024), walaupun LLM juga mulai dipakai langsung untuk analisis sentimen "
     "(Krugmann & Hartmann, 2024). LLM kami pakai untuk membantu pelabelan. Untuk kelas positif yang langka, augmentasi data adalah pilihan yang paling umum (Bayer et al., 2022; "
     "Li et al., 2022), tetapi belum jelas apakah teks sintetis atau teks asli tambahan yang lebih membantu.")
para("Karena itu kami mengusulkan analisis sentimen tiga kelas terhadap Raffi Ahmad dengan fine-tuning IndoBERT. Datanya "
     "3.329 komentar publik dari empat platform yang dibagi ke fase pra, puncak, dan pasca. Kami membandingkan sembilan "
     "model, dua jenis input (komentar saja dan komentar dengan judul unggahan), dan lima skenario augmentasi kelas "
     "positif, lalu menuning model terbaik. Hipotesis kami ada tiga. H1: IndoBERT yang di-fine-tune lebih baik dari "
     "leksikon dan TF-IDF. H2: judul unggahan menaikkan macro-F1, karena banyak komentar baru jelas sasarannya kalau "
     "unggahannya diketahui. H3: augmentasi dengan komentar positif asli lebih membantu daripada teks hasil "
     "back-translation.")

# RELATED WORKS
bab("Related Works")
para("Penelitian opini publik terhadap sebuah peristiwa biasanya membagi waktu ke beberapa tahap, karena isu dan "
     "sentimen di setiap tahap berbeda. Liu dan Wu (2023) menggambarkan opini publik di media sosial sebagai siklus "
     "yang muncul, memuncak, menyebar, lalu mereda, dan Ma et al. (2023) menunjukkan karakteristik sentimen warganet "
     "berubah dari waktu ke waktu mengikuti perkembangan peristiwanya. Untuk skandal public figure, Karg et al. (2022) membandingkan komentar pengikut sebelum "
     "dan sesudah skandal, dan Maligenova dan Veloso Da Silva (2026) menunjukkan respons public figure ikut membentuk "
     "komentar setelahnya. Pembagian fase pra, puncak, dan pasca di penelitian ini mengikuti cara pandang tersebut.")
para("Untuk bahasa Indonesia, IndoNLU merilis IndoBERT beserta benchmark (Wilie et al., 2020), IndoBERTweet dilatih "
     "dari tweet Indonesia (Koto et al., 2021), dan NusaX, NusaCrowd, serta SEACrowd memperluas data bahasa Indonesia dan "
     "daerah (Winata et al., 2023; Cahyawijaya et al., 2023; Lovenia et al., 2024). Bahasa media sosial Indonesia penuh "
     "singkatan, campur bahasa daerah, dan sarkasme (Aji et al., 2022). Model multibahasa seperti XLM-RoBERTa (Conneau "
     "et al., 2020) dan XLM-T (Barbieri et al., 2022) sering dipakai sebagai pembanding. Leksikon InSet (Koto & "
     "Rahmaningtyas, 2017) kami pakai sebagai baseline tanpa pembelajaran.")
para("Untuk pelabelan, LLM terbukti bisa menjadi annotator yang murah dan cukup akurat untuk teks media sosial (Gilardi "
     "et al., 2023; Törnberg, 2023; Ding et al., 2023; Tan et al., 2024). Namun hasilnya tidak stabil antar tugas "
     "(Zhu et al., 2023; Kocoń et al., 2023), jadi label LLM perlu divalidasi manusia (Pangakis et al., 2023; Ziems et "
     "al., 2024). Kesepakatan antar penilai kami ukur dengan Fleiss' kappa (Fleiss, 1971). Untuk kelas tidak seimbang, "
     "pilihan yang umum adalah pembobotan kelas, resampling, dan augmentasi (Henning et al., 2023). Back-translation "
     "termasuk augmentasi yang paling sering dipakai, tetapi maknanya bisa bergeser (Bayer et al., 2022; Chen et al., "
     "2023). Memilih teks yang paling informatif untuk dilabeli, seperti di active learning (Zhang et al., 2022), adalah "
     "cara lain untuk menambah contoh kelas langka. Terakhir, penyaringan buzzer kami dasarkan pada pola pasukan siber di "
     "Indonesia (Sastramidjaja & Wijayanto, 2022) dan temuan bahwa aturan sederhana dari fitur akun bisa menyamai model "
     "rumit (Hays et al., 2023).")

# METHODS
bab("Methods")
para("Bagian ini dibagi dua. Material menjelaskan sumber data, alasan pembagian fase, aturan label, dan cara data "
     "disaring. Methodology menjelaskan alur penelitian, skenario augmentasi, model, tuning, dan cara evaluasinya. "
     "Semua angka hasil dari setiap tahap kami laporkan di bab Result.")

subbab("1. Material")
para("Data diambil dari X, Instagram, YouTube, dan TikTok pada 22 Oktober sampai 14 November 2026. Di X kami mengambil "
     "tweet yang memuat kata kunci kasus. Di tiga platform lain kami mencari unggahan atau video tentang kasus ini, lalu "
     "mengambil komentar di bawahnya. Komentar di unggahan berita dan diskusi publik menjadi data utama. Komentar di dua "
     "akun Instagram Raffi sendiri disimpan terpisah dan hanya dipakai sebagai sumber augmentasi, karena yang "
     "berkomentar di sana kebanyakan pengikutnya, jadi tidak mewakili percakapan publik.")
para("Rentang waktu dibagi tiga fase: pra (22 sampai 28 Oktober), puncak (29 Oktober sampai 2 November), dan pasca (3 "
     "sampai 14 November). Pembagian ini kami pakai karena opini publik terhadap sebuah peristiwa bergerak dalam "
     "siklus, dari muncul, memuncak, lalu mereda, dan sentimen di setiap tahap berbeda (Liu & Wu, 2023; Ma et al., 2023). "
     "Fase pra menjadi pembanding sebelum kasus. Fase puncak mencakup deklarasi sampai klarifikasi Raffi. Fase pasca "
     "mencakup ajakan boikot dan temuan ICW. Dengan pembagian ini kami bisa melihat apakah klarifikasi Raffi meredakan "
     "sentimen negatif, seperti yang ditemukan pada skandal public figure lain (Maligenova & Veloso Da Silva, 2026), "
     "atau justru sebaliknya.")
para("Setiap teks diberi label sentimen terhadap Raffi: negatif, netral, positif, atau tidak relevan. Aturan terpentingnya "
     "adalah cek sasaran. Label negatif atau positif hanya diberikan kalau yang disikapi memang Raffi, yaitu dirinya, "
     "jabatannya, RANS, atau klarifikasinya. Komentar yang hanya mengejek mahasiswa bayaran atau pihak lain dilabeli "
     "netral. Pembelaan terhadap Raffi dilabeli positif walaupun nadanya marah. Semua aturan ditulis di codebook.")
para("Data mentah disaring dengan delapan gerbang: ID kembar, rentang tanggal, komentar pemilik unggahan, teks tanpa "
     "isi, bahasa asing dan spam, relevansi (khusus X), duplikat, dan buzzer. Aturan di setiap gerbang hanya menandai "
     "kandidat. Setiap kandidat dibaca anggota tim, lalu diputuskan dibuang atau dipertahankan, dan alasannya dicatat per "
     "teks. Gerbang relevansi menandai tweet yang teks dan tweet induknya tidak memuat satu pun kata kunci kasus, "
     "misalnya raffi, RANS, mahasewa, deklarasi, 14 M, atau ICW. Penandaan buzzer dibuat tiga lapis (Tabel 1). Istilah "
     "“terindikasi buzzer” berarti polanya menyerupai pesan terkoordinasi, bukan klaim bahwa akunnya dibayar.")
tabel("Tabel 1. Aturan penandaan buzzer", [
    ["Lapis", "Indikator", "Keputusan"],
    ["Aturan keras", "Akun X berumur kurang dari 30 hari; satu akun memposting teks hampir sama 3 kali atau lebih; teks "
                     "minimal 5 kata yang hampir sama (cosine >= 0,85) dari 3 akun atau lebih; akun bot menurut X",
     "Langsung dikeluarkan"],
    ["Skor poin", "Umur akun < 3 bulan (+2) atau < 6 bulan (+1); 6 teks atau lebih (+2) atau 3-5 teks (+1) soal isu ini; "
                  "teks mirip akun lain (+2); following > 10 kali followers, username generik, akun kosong, tanpa bio "
                  "dengan followers < 50, > 100 tweet per hari, 3 hashtag atau lebih (masing-masing +1)",
     "Skor >= 4 dikeluarkan; skor 2-3 dinilai isinya"],
    ["Penilaian isi", "Teks berbunyi seperti pesan pesanan, misalnya template pembelaan atau ajakan seragam dengan "
                      "hashtag kampanye. Komentar kasar dari orang biasa tidak dianggap buzzer",
     "Dinilai 3 LLM, lalu 3 orang"],
], lebar=[2.6, 10.0, 3.6], ukuran=9.5)
para("Teks yang lolos filter diambil sampelnya secara acak bertingkat per platform, dengan strata tanggal untuk X dan "
     "strata unggahan untuk platform lain, bukan berdasarkan like terbanyak, supaya komentar yang tidak populer tetap "
     "terwakili. Sampel dilabeli tiga LLM (Claude Opus, Sonnet, dan Haiku) secara terpisah. Judul unggahan ditulis di "
     "atas setiap kelompok komentar, karena komentar seperti “14M” baru jelas maknanya kalau unggahannya diketahui. Teks "
     "yang disepakati bulat langsung dipakai labelnya. Teks yang tidak disepakati bulat atau ditandai buzzer oleh minimal "
     "satu LLM dinilai tiga orang dari lima anggota tim. Label akhir adalah pilihan minimal dua dari tiga orang, dan kalau "
     "ketiganya berbeda, label diputuskan lewat diskusi tim. Kesepakatan penilai diukur dengan Fleiss' kappa.")

subbab("2. Methodology")
para("Alur penelitian kami ada di Gambar 1. Setiap tahap punya skrip atau notebook sendiri, dan hasil antaranya disimpan "
     "sebagai berkas supaya bisa dicek ulang.")
gambar("f10_flowchart.png", 10.5, "Gambar 1. Flowchart penelitian")

subsub("Pembagian data dan metrik")
para("Data dibagi dengan grouped stratified 5-fold cross-validation. Teks dari akun yang sama dan teks identik selalu "
     "berada di fold yang sama, supaya model tidak menghafal gaya satu akun lalu diuji di akun itu juga. Semua model "
     "memakai pembagian fold yang sama. Dari setiap fold latih, 10% dipisah per grup sebagai data validasi untuk memilih "
     "epoch dan hyperparameter. Metrik utamanya macro-F1, karena model yang selalu menebak negatif sudah mendapat akurasi "
     "0,663 tanpa pernah benar di kelas lain. Untuk kelas positif kami juga melaporkan F1 positif dan average precision "
     "(AP), karena AP menilai seberapa baik model menaruh teks positif di urutan atas, jadi tidak ikut terangkat oleh "
     "banyaknya teks negatif yang mudah ditebak.")

subsub("Preprocessing dan input")
para("Untuk TF-IDF, teks di-lowercase, URL dan mention diganti token, dan huruf berulang dipendekkan. Untuk model BERT, "
     "URL dibuang, mention diganti @user, tanda # dibuang, huruf berulang dipendekkan, dan emoji diubah menjadi kata "
     "bahasa Indonesia, misalnya 😂 menjadi “wajah gembira berurai air mata”. Setiap model diuji dengan dua input: "
     "komentar saja, dan komentar + judul unggahan dengan format [CLS] komentar [SEP] judul [SEP]. Contohnya komentar "
     "TikTok “Kan mereka bekerja, ya pasti harus dibayar”. Dibaca sendiri, tidak jelas siapa “mereka”. Komentar ini ada "
     "di bawah video “ICW Temukan Rp 14,7 Miliar Uang Negara Yang Mengalir ke Perusahaan Raffi Ahmad”, jadi maksudnya "
     "membela perusahaan Raffi dan labelnya positif. Panjang maksimal input 128 token untuk komentar saja dan 256 token "
     "untuk komentar + judul. Untuk TF-IDF, judul dijadikan vektor terpisah dengan bobot 0,5.")

subsub("Skenario augmentasi data kelas positif")
para("Setiap fold latih hanya berisi sekitar 67 teks positif. Untuk menambah contoh positif, kami menguji lima skenario "
     "augmentasi data. Semua data tambahan berlabel positif dan hanya masuk ke fold latih. Fold uji selalu berisi "
     "komentar publik asli tanpa tambahan, jadi angka evaluasi tetap mengukur kemampuan model di data yang sebenarnya.")
para("**Skenario 1 (tanpa augmentasi).** Model hanya dibantu class weight balanced, yaitu kesalahan di kelas positif "
     "diberi bobot lebih besar di fungsi loss. Skenario ini menjadi pembanding untuk skenario lain.")
para("**Skenario 2 (augmentasi back-translation).** Setiap teks positif diterjemahkan ke bahasa Inggris dengan model "
     "OPUS-MT opus-mt-id-en (Tiedemann et al., 2023) memakai nucleus sampling (top-p 0,9, temperature 0,9) sebanyak "
     "empat kali, supaya hasil terjemahannya bervariasi. Keempat hasil itu diterjemahkan kembali ke bahasa Indonesia "
     "dengan opus-mt-en-id (beam search 4). Hasil yang sama dengan teks asli atau dengan hasil lain dibuang, dan "
     "setiap teks mendapat paling banyak tiga parafrase. Judul unggahan ikut disalin dari teks aslinya. Parafrase dari "
     "teks yang sedang berada di fold uji atau data validasi tidak dipakai, supaya model tidak melihat versi lain dari "
     "teks yang sedang diuji.")
para("**Skenario 3 (oversampling dengan data asli dari akun Raffi).** Kami menambahkan komentar berlabel positif dari "
     "unggahan dua akun Instagram Raffi (@raffinagita1717 dan @ukp_mudaseni_raffiahmad). Komentar ini dilabeli dengan alur "
     "yang sama dengan data utama. Yang diambil hanya komentar positif, karena kelas negatif dan netral sudah cukup "
     "banyak. Akun atau teks yang juga ada di data utama dibuang supaya tidak bocor ke fold uji.")
para("**Skenario 4 (gabungan Skenario 2 dan 3).** Komentar positif dari akun Raffi ditambah parafrase back-translation "
     "dari teks positif data utama dan dari akun Raffi.")
para("**Skenario 5 (Skenario 3 + pelabelan terarah).** Teks yang lolos filter tetapi tidak masuk sampel (cadangan) "
     "diurutkan dengan model TF-IDF + Logistic Regression berdasarkan probabilitas kelas positif. Sebanyak 250 teks "
     "dengan skor tertinggi dan 50 teks acak sebagai pembanding dilabeli dengan alur yang sama. Annotator tidak diberi "
     "tahu skor atau cara teks itu dipilih. Cara ini mengikuti ide active learning, yaitu memilih teks yang paling "
     "mungkin berguna untuk dilabeli (Zhang et al., 2022). Teks positif yang didapat ditambahkan ke fold latih bersama "
     "data Skenario 3.")

subsub("Model")
para("Kami membandingkan sembilan model. Dua baseline tanpa pembelajaran, yaitu kelas terbanyak dan leksikon InSet. Dua "
     "model TF-IDF (Logistic Regression dan Linear SVM) dengan n-gram kata dan huruf serta class weight balanced. "
     "IndoBERT embedding + Logistic Regression memakai rata-rata vektor token IndoBERT yang dibekukan. BiLSTM + attention "
     "memakai embedding kata IndoBERT yang dibekukan. Tiga model di-fine-tune, yaitu IndoBERT "
     "(indobenchmark/indobert-base-p1), IndoBERTweet (indolem/indobertweet-base-uncased), dan XLM-RoBERTa base. Model "
     "fine-tune memakai learning rate 2e-5, batch 16, 5 epoch, warmup 10%, dan class weight. Epoch terbaik dipilih "
     "dari data validasi. Kami juga menguji ensemble dengan merata-ratakan probabilitas IndoBERT dan IndoBERTweet.")

subsub("Hyperparameter tuning")
para("Setelah model terbaik diketahui, kami menuning learning rate {1e-5, 2e-5, 3e-5, 5e-5} dan batch size {16, 32}, "
     "jadi ada 8 kombinasi (grid search). Grid search kami pilih karena ruang pencariannya kecil, jadi semua kombinasi bisa "
     "dicoba dan hasilnya mudah dibandingkan (Bischl et al., 2023). Warmup, weight decay, dan panjang input dibuat tetap. Setiap kombinasi dilatih "
     "sampai 10 epoch di lima fold yang sama. Di setiap epoch kami mencatat train loss, validation loss, dan macro-F1 "
     "validasi. Bobot yang dipakai untuk fold uji adalah bobot dari epoch dengan macro-F1 validasi tertinggi. Kombinasi "
     "terbaik dipilih dari rata-rata macro-F1 validasi, bukan dari fold uji, supaya angka uji tidak bias. Grafik train "
     "loss dan validation loss dipakai untuk memeriksa apakah training sudah optimal atau mulai overfitting.")

subsub("Analisis kesalahan")
para("Prediksi model terbaik dibaca dengan confusion matrix, recall per kelas, dan akurasi per subkategori label (misalnya "
     "kritik, sindiran, membela, dan dukungan). Lalu kami mengambil contoh komentar yang benar dan salah ditebak, "
     "mencatat label ground truth (GT) dan prediksinya, dan menuliskan dugaan alasan model benar atau salah.")

# RESULT
bab("Result")
subbab("1. Hasil pengumpulan, filter, dan pelabelan data")
tabel("Tabel 2. Jumlah data dari setiap tahap", [
    ["Tahap", "Jumlah teks", "Keterangan"],
    ["Data mentah", "7.020", "X 2.197, Instagram 1.989, YouTube 2.000, TikTok 834"],
    ["Lolos filter", "6.673", "347 dibuang; 61 teks yang di versi awal terbuang diselamatkan lewat cek manual"],
    ["Dilabeli", "4.050", "3.525 komentar publik (sampel) dan 525 komentar akun Raffi"],
    ["Disepakati bulat 3 LLM", "3.169", "label langsung dipakai"],
    ["Dinilai 3 orang", "881", "Fleiss' kappa 0,286 (Po 0,569; Pe 0,396)"],
    ["Dataset final", "3.329", "14 buzzer dan 182 tidak relevan dibuang dari 3.525 komentar publik"],
], lebar=[4.2, 2.4, 9.6])
para("Dari 7.020 teks mentah, 6.673 teks lolos filter. Cek manual menyelamatkan 61 teks yang sebelumnya terbuang oleh "
     "aturan otomatis. Kesalahan terbanyak ada di gerbang tanpa isi, karena teks bergaya unicode dan huruf yang dipisah "
     "spasi seperti “B O I K O T” dianggap tidak punya huruf, dan teks “14 M” ikut terbuang padahal jelas merujuk ke "
     "kontrak Rp14,7 miliar. Gerbang spam tidak menangkap satu pun spam, karena kesepuluh kandidatnya ternyata opini "
     "yang memakai kata judi online untuk menyindir. Di gerbang relevansi, semua 61 kandidat dibaca, 55 dibuang karena "
     "membahas topik lain, dan 5 balasan pendek ikut dibuang karena tweet induknya tidak ter-scrape.")
para("Gerbang buzzer mengeluarkan 36 teks (26 karena aturan keras dan 10 karena skor 4 atau lebih), 32 di antaranya dari "
     "X. Sebanyak 580 teks masuk zona batas dan dinilai isinya. Dari 25 teks yang ditandai buzzer oleh minimal satu LLM, "
     "14 diputuskan terindikasi buzzer setelah dinilai tiga orang. Sinyal profil tidak dipakai di YouTube, karena pada "
     "percobaan pertama 78% komentar YouTube masuk zona batas hanya karena channel penonton memang kosong.")
para("Fleiss' kappa 0,286 masuk kategori cukup. Angkanya rendah karena yang dinilai manusia memang teks yang membuat tiga "
     "LLM tidak sepakat. Kappa paling rendah di kelas netral (0,219) dan paling tinggi di kelas positif (0,581). "
     "Dataset final berisi 3.329 teks: 2.206 negatif (66,3%), 1.039 netral (31,2%), dan 84 positif (2,5%).")

subbab("2. Exploratory data analysis")
gambar("p02_sebaran_label.png", 15.5, "Gambar 2. Sebaran label per platform dan per fase")
para("Kelas negatif paling banyak di semua platform (Gambar 2). X menyumbang teks terbanyak (1.266), sedangkan TikTok "
     "paling sedikit (488) tetapi porsi positifnya paling besar (30 teks, 6,1%). Fase pra hanya berisi 30 teks. Ini "
     "wajar, karena sebelum 29 Oktober belum ada kasus, jadi hampir tidak ada unggahan atau tweet yang membahasnya. "
     "Karena itu angka fase pra tidak kami tafsirkan, dan perbandingan fase kami fokuskan ke puncak dan pasca.")
gambar("f11_eda.png", 15.5, "Gambar 3. Jumlah teks per hari dan panjang komentar per label")
para("Jumlah teks memuncak pada 31 Oktober (554 teks), lalu naik lagi pada 10 November (Gambar 3a). Kenaikan kedua ini "
     "terjadi bersamaan dengan ramainya temuan ICW: 40,1% teks pada 9 sampai 11 November berada di bawah unggahan yang "
     "menyebut ICW atau angka 14 miliar. Komentar positif cenderung lebih panjang (median 18 kata) daripada komentar "
     "negatif (11 kata) dan netral (13 kata), karena pembelaan biasanya disertai alasan (Gambar 3b). Median panjang "
     "komentar paling pendek ada di Instagram (7 kata) dan TikTok (7,5 kata), dan paling panjang di X (23 kata).")
para("Ada tiga ciri data yang memengaruhi pemodelan. Pertama, 50,8% teks ditandai annotator butuh judul unggahan supaya "
     "sasarannya jelas, paling banyak di kelas netral (56,0%). Kedua, 29,1% teks juga menyebut pihak lain selain Raffi, "
     "misalnya mahasiswa bayaran, kementerian, atau polisi, dan porsinya paling besar di kelas netral (43,2%). Ketiga, "
     "separuh teks positif (42 dari 84) berupa pembelaan, yang sering menyerang pengkritik Raffi. Sisanya dukungan (22) "
     "dan simpati (16). Sarkasme hanya 4,7%, hampir semuanya di kelas negatif.")

subbab("3. Perbandingan model")
para("Setiap model dijalankan dengan dua input dan beberapa skenario augmentasi, jadi ada 57 konfigurasi. Tabel 3 "
     "mengambil satu konfigurasi terbaik untuk setiap model. P, R, dan F1 adalah nilai macro yang dirata-rata dari lima "
     "fold uji.")
prf = pd.read_csv(D / "09_perbandingan" / "perbandingan_prf.csv")
SK = {"tanpa augmentasi": "Skenario 1", "parafrase": "Skenario 2", "jalur B": "Skenario 3",
      "jalur B + parafrase": "Skenario 4", "jalur B + terarah": "Skenario 5"}
isi = [[r.F1, r.model, f"{r.input}, {SK[r.augmentasi]}", f3(r.P), f3(r.R), f"{f3(r.F1)} ± {f3(r.F1_sd)}",
        f3(r.F1_positif)] for r in prf.itertuples()]
if TUN:
    isi.append([float(B.uji_macro_f1), f"IndoBERT fine-tune + tuning (lr {TUN['lr']}, batch {TUN['batch']})",
                "teks + judul, Skenario 5", TUN["P"], TUN["R"], f"{TUN['uji']} ± {TUN['sd']}", TUN["pos"]])
isi.sort(key=lambda x: x[0])
baris = [["No", "Method", "Input, skenario", "P", "R", "F1-Score", "F1 positif"]]
baris += [[i] + r[1:] for i, r in enumerate(isi, 1)]
tabel("Tabel 3. Comparison Method", baris, lebar=[0.8, 5.0, 3.6, 1.3, 1.3, 2.4, 1.6], ukuran=9)
para("Fine-tuning IndoBERT dengan input teks + judul dan Skenario 5 mendapat macro-F1 tertinggi untuk model tunggal "
     "(0,616), diikuti IndoBERTweet (0,609) dan TF-IDF + LogReg (0,603). Ensemble IndoBERT + IndoBERTweet sedikit lebih "
     "tinggi (0,628), tetapi selisihnya masih di dalam standar deviasi antar fold, AP positifnya tidak lebih tinggi "
     "(0,381 dibanding 0,383), dan butuh dua kali waktu latih. Karena itu IndoBERT kami pilih sebagai model utama. Jarak "
     "IndoBERT ke TF-IDF hanya 0,013, jadi H1 hanya terdukung tipis. IndoBERT embedding + LogReg setara TF-IDF, artinya "
     "kenaikan baru muncul saat bobot IndoBERT ikut dilatih. BiLSTM paling rendah di antara model yang belajar karena "
     "3.329 teks terlalu sedikit untuk melatih LSTM, dan leksikon InSet hanya 0,315 karena kata negatif di pembelaan "
     "membuatnya salah arah.")

subbab("4. Hyperparameter tuning dan grafik loss")
if TUN:
    tb = [["Learning rate", "Batch", "Macro-F1 validasi", "Macro-F1 uji", "F1 positif uji", "AP positif uji",
           "Epoch terbaik"]]
    for _, r in TR.iterrows():
        tb.append([f"{r.lr:.0e}".replace("e-0", "e-"), int(r.batch), f3(r.val_macro_f1),
                   f"{f3(r.uji_macro_f1)} ± {f3(r.sd_uji)}", f3(r.uji_f1_positif), f3(r.uji_ap_positif),
                   f1(r.epoch_terbaik)])
    tabel("Tabel 4. Hasil hyperparameter tuning IndoBERT (teks + judul, Skenario 5), diurutkan dari macro-F1 validasi",
          tb, lebar=[2.0, 1.3, 2.5, 2.8, 2.3, 2.3, 2.0], ukuran=9)
para(tun("Macro-F1 validasi kedelapan kombinasi berkisar {val_min} sampai {val_maks}, sedangkan macro-F1 ujinya hanya "
         "{uji_min} sampai {uji_maks}. Kombinasi terpilih, learning rate {lr} dan batch {batch}, paling tinggi di validasi "
         "({val}), tetapi di fold uji hanya mendapat {uji} ± {sd}, hampir sama dengan model tanpa tuning (0,616). Urutan "
         "validasi dan uji juga tidak sejalan. Kombinasi {lr_ujimaks} batch {b_ujimaks} paling tinggi di fold uji "
         "({uji_maks}), tetapi tidak bisa kami pilih karena memilih dari fold uji membuat angkanya bias. Penyebabnya data "
         "validasi yang kecil, sekitar 267 teks per fold dengan hanya 6 sampai 7 teks positif, jadi satu teks positif yang "
         "benar atau salah sudah menggeser macro-F1 validasi cukup jauh. Karena itu model utama tetap IndoBERT dengan "
         "pengaturan awal (learning rate 2e-5, batch 16).",
         "Tabel hasil tuning dan pembacaannya diisi setelah kernel Kaggle selesai."))
if TUN:
    gambar("f12_loss_tuning.png", 15.5, "Gambar 4. Train loss, validation loss, dan macro-F1 validasi kombinasi terpilih")
para(tun("Train loss turun dari {tl0} di epoch 1 menjadi {tl1} di epoch 10 (Gambar 4a), jadi model sudah hafal data "
         "latihnya. Validation loss paling rendah di epoch {ep_vl} ({vl_min}), lalu naik terus sampai {vl_akhir}. Ini "
         "tanda overfitting: setelah epoch {ep_vl} model makin yakin dengan tebakannya, termasuk tebakan yang salah, "
         "sehingga loss-nya membesar. Macro-F1 validasi justru masih naik sampai epoch {ep_f1} ({f1_maks}, Gambar 4b), "
         "karena macro-F1 hanya melihat kelas yang ditebak, bukan seberapa yakin modelnya. Kalau epoch dipilih dari "
         "validation loss, model berhenti di epoch {ep_vl} dengan macro-F1 validasi hanya {f1_ep_vl}. Karena tujuan kami "
         "menangkap kelas positif, epoch tetap dipilih dari macro-F1 validasi. Konsekuensinya, probabilitas model terlalu "
         "yakin dan perlu dikalibrasi kalau mau dipakai sebagai skor.",
         "Grafik loss dan pembacaannya diisi setelah kernel Kaggle selesai."))

subbab("5. Dampak judul unggahan dan skenario augmentasi")
para("Judul unggahan menaikkan macro-F1 di semua model. Kenaikan terbesar ada di XLM-RoBERTa (+0,071), IndoBERT "
     "embedding + LogReg (+0,064), dan TF-IDF + LogReg (+0,058). IndoBERT fine-tune naik 0,048 di kelima fold, "
     "sedangkan IndoBERTweet hanya naik 0,006. Dugaan kami, IndoBERTweet dilatih dari tweet pendek, jadi kurang cocok "
     "dengan input panjang berisi judul berita. Hasil ini mendukung H2.")
tabel("Tabel 5. Macro-F1 per skenario augmentasi (input teks + judul, fold sama)", [
    ["Model", "Skenario 1", "Skenario 2", "Skenario 3", "Skenario 4", "Skenario 5"],
    ["TF-IDF + LogReg", "0,584", "0,576", "0,589", "0,584", "0,603"],
    ["TF-IDF + LinearSVM", "0,551", "-", "-", "0,587", "-"],
    ["IndoBERT fine-tune", "0,607", "0,603", "0,614", "0,606", "0,616"],
    ["IndoBERTweet fine-tune", "0,584", "0,583", "0,597", "0,595", "0,609"],
    ["XLM-RoBERTa fine-tune", "0,550", "0,568", "0,534", "0,584", "0,551"],
    ["IndoBERT embedding + LogReg", "0,585", "0,569", "0,586", "0,570", "0,570"],
    ["BiLSTM + attention", "0,507", "0,499", "0,512", "0,498", "0,505"],
], lebar=[5.0, 2.3, 2.3, 2.3, 2.3, 2.3])
para("Tanda “-” berarti kombinasi itu tidak dijalankan karena keterbatasan kuota GPU. Kalau semua konfigurasi dihitung, "
     "termasuk input teks saja, Skenario 3 menaikkan macro-F1 di 8 dari 9 konfigurasi (rata-rata +0,008) dan F1 positif "
     "rata-rata +0,016. Skenario 5 membantu di 6 dari 9 konfigurasi, terutama TF-IDF dan model fine-tune. Untuk IndoBERT, "
     "F1 positif naik dari 0,293 (Skenario 1) ke 0,352 (Skenario 5) dan AP positif dari 0,333 ke 0,383. Sebaliknya, "
     "Skenario 2 hanya membantu XLM-RoBERTa (1 dari 9) dan menurunkan F1 positif rata-rata 0,018. Dari cek manual, "
     "sekitar 1 dari 6 hasil back-translation maknanya rusak atau berbalik. Hasil ini mendukung H3.")
gambar("p03_learning_curve_positif.png", 10, "Gambar 5. Learning curve kelas positif (TF-IDF + LogReg)")
para("Gambar 5 menunjukkan F1 positif TF-IDF naik dari 0,064 dengan 17 teks positif menjadi 0,272 dengan 67 teks, dan "
     "kurvanya belum mendatar. Ini alasan kami menambahkan Skenario 5. Dari pelabelan terarah, 250 teks dengan skor "
     "tertinggi menghasilkan 33 positif (13%), sedangkan 50 teks acak hanya 2 positif (4%). Setelah teks buzzer dan "
     "teks dari akun yang sudah ada di dataset dibuang, tersisa 32 teks positif baru (Fleiss' kappa 0,260).")

subbab("6. Analisis kesalahan")
gambar("05_confusion_matrix.png", 14, "Gambar 6. Confusion matrix TF-IDF + LogReg dan IndoBERT fine-tune")
para("Recall model terbaik adalah 82,2% untuk negatif, 67,4% untuk netral, dan 35,7% untuk positif (Gambar 6). Teks "
     "positif yang salah hampir semuanya ditebak negatif (57,1% dari semua teks positif). Secara jumlah, kesalahan "
     "terbanyak ada di batas negatif dan netral (341 dan 331 teks), batas yang juga paling sering diperdebatkan penilai "
     "manusia. Di kelas positif, dukungan benar ditebak 77,3%, simpati 37,5%, dan pembelaan hanya 16,7% (7 dari 42). "
     "Tabel 6 berisi contoh komentar beserta alasan model benar atau salah.")
CONTOH = [
    ("TT_7702719407772697365", "Benar. Dukungan eksplisit dengan nama Raffi dan kata semangat, pola yang paling mudah "
                               "dikenali model."),
    ("TT_7706418711879697158", "Benar. Raffi disebut langsung sebagai sasaran ejekan, dan emoji tertawa memperkuat nada "
                               "mengejek."),
    ("YT_Ugy0xiOyzLXW4pqGToR4AaABAg", "Benar. Sasarannya Kapolda dan mahasewa, bukan Raffi, jadi model tidak terkecoh "
                                      "nada sinisnya."),
    ("IG_18120378299467933", "Salah. Ini pembelaan (Raffi hadir sebagai tamu undangan), tetapi kalimatnya menyalahkan "
                             "netizen dan judul unggahannya “MUAK BANGET sama ... Raffi Ahmad”, jadi model membaca nada "
                             "dan judul yang negatif."),
    ("YT_Ugye23eb4N6IyqbQ0Xd4AaABAg", "Salah. Kata “hargai” dan “niat baik” positif, tetapi Raffi tidak disebut dan "
                                      "contoh positif yang membahas permintaan maaf sangat sedikit di data latih."),
    ("X_2117979382694506931", "Salah. Sindiran singkat tanpa kata kasar. Perbandingan “sama kaya raffi ahmad play "
                              "victim” baru terasa negatif kalau model paham istilah play victim."),
    ("IG_17979894318149503", "Salah. Kemarahannya ditujukan ke negara, bukan ke Raffi, tetapi kalimat bernada protes "
                             "dan judul tentang uang negara untuk influencer membuat model menebak negatif."),
    ("YT_UgzC5qpqCsbM-87eb-F4AaABAg", "Salah. Setuju dengan dr. Tirta yang mendesak Raffi mundur berarti negatif, tetapi "
                                      "model terkecoh kata “netral” dan “setuju” yang terdengar positif."),
]
ds = pd.read_csv(D / "05_final" / "dataset_prepro.csv").set_index("id")
pr = pd.read_csv(P_FINAL).set_index("id")
tb = [["No", "Komentar", "Label GT", "Label prediksi", "Keterangan"]]
for i, (idx, ket) in enumerate(CONTOH, 1):
    teks = ds.loc[idx, "text"]
    teks = teks if len(teks) <= 140 else teks[:137].rsplit(" ", 1)[0] + " ..."
    tb.append([i, teks, ds.loc[idx, "label"], pr.loc[idx, "prediksi"], ket])
tabel("Tabel 6. Contoh prediksi IndoBERT (teks + judul, Skenario 5)", tb, lebar=[0.7, 5.6, 1.6, 1.7, 6.9], ukuran=9)
para("Contoh di Tabel 6 menunjukkan pola yang sama. Model sudah bisa membaca dukungan yang eksplisit dan ejekan yang "
     "menyebut Raffi langsung. Kesalahan muncul ketika nada kalimat berlawanan dengan sentimennya ke Raffi, ketika "
     "sasarannya pihak lain tetapi judulnya tentang Raffi, dan ketika maknanya bergantung pada pengetahuan di luar teks, "
     "seperti siapa dr. Tirta. Model juga paling sering salah di teks yang mengkritik pihak lain (macro-F1 0,490) dan teks "
     "yang butuh judul (0,530).")

subbab("7. Sentimen warganet per fase")
para("Dari label akhir yang sudah dicek manusia, hanya 2,5% komentar publik yang positif. Kalau ditimbang jumlah like, "
     "porsinya turun menjadi 0,2%, jadi komentar pembelaan juga jarang disukai. Dari fase puncak ke pasca, porsi negatif "
     "naik dari 63,2% menjadi 69,3% (uji chi-square p = 0,0002). Artinya setelah klarifikasi Raffi, sentimen warganet "
     "tidak melunak, justru makin negatif ketika kasus bergeser ke boikot RANS dan temuan ICW. Di akun Instagram Raffi "
     "sendiri, 78,0% komentar negatif, lebih tinggi dari komentar Instagram di unggahan publik (62,7%).")

# DISCUSSION
bab("Discussion")
para("Temuan pertama, IndoBERT yang di-fine-tune hanya sedikit lebih baik dari TF-IDF. Kami melihat dua penyebab. Data "
     "latih per fold hanya sekitar 2.660 teks dengan 67 positif, jadi kelebihan model besar belum terlihat penuh. Selain "
     "itu, label di batas negatif dan netral memang tidak konsisten (kappa netral 0,219), jadi skor maksimal yang bisa "
     "dicapai ikut dibatasi kualitas label. Fine-tuning juga tidak deterministik. Saat IndoBERTweet dijalankan ulang, skor "
     "konfigurasi yang sama bergeser dari 0,614 ke 0,597, jadi selisih di bawah 0,02 antar konfigurasi belum bisa dibaca "
     "sebagai kemenangan yang pasti. Hasil tuning menunjukkan hal yang sama, karena kombinasi terbaik di data validasi "
     "tidak menjadi yang terbaik di fold uji. Bischl et al. (2023) menyarankan nested resampling supaya hasil tuning "
     "tidak dinilai terlalu optimis.")
para("Masalah label juga bisa diperbaiki dari cara pelabelannya. Pangakis et al. (2023) menyarankan label otomatis divalidasi dengan sampel emas yang "
     "dinilai manusia sejak awal, dan Ziems et al. (2024) menunjukkan LLM paling andal kalau dipakai bersama manusia. "
     "Dengan cara ini label netral bisa dibuat lebih konsisten. Setiap konfigurasi juga perlu dijalankan dengan "
     "beberapa seed supaya selisih kecil bisa diuji secara statistik.")
para("Temuan kedua, data asli lebih berguna daripada data sintetis. Komentar positif dari akun Raffi dan pelabelan "
     "terarah menambah variasi cara orang membela Raffi, sedangkan back-translation hanya mengulang teks yang sudah ada dan "
     "sebagian maknanya rusak. Ini sejalan dengan Chen et al. (2023) yang menemukan augmentasi berbasis parafrase tidak "
     "selalu membantu model pralatih yang sudah kuat. Ding et al. (2024) merangkum cara augmentasi dengan LLM yang bisa "
     "menghasilkan teks baru dengan gaya yang lebih beragam dan tetap terkontrol labelnya. Pelabelan terarah juga hasilnya "
     "di bawah perkiraan kami, karena teks cadangan memang sisa yang tidak terpilih di sampel utama. Active learning yang "
     "memilih teks berdasarkan ketidakpastian model, bukan hanya skor positif tertinggi, bisa menemukan contoh yang lebih "
     "informatif (Zhang et al., 2022).")
para("Temuan ketiga, kelemahan utama model adalah pembelaan bernada marah. Model membaca nada kalimat, bukan sasarannya. "
     "Penelitian analisis sentimen berbasis aspek dan target mengatasi masalah ini dengan memberi tahu model secara "
     "eksplisit siapa targetnya, misalnya lewat input berpasangan “target: Raffi Ahmad” atau penanda posisi target di "
     "kalimat (Zhang et al., 2023). Burnham (2024) menunjukkan sentimen kalimat dan sikap terhadap target adalah dua hal "
     "berbeda, jadi model sentimen biasa memang mudah salah di teks seperti ini. Ia menyarankan tugas dibingkai sebagai "
     "stance detection dengan target yang ditulis jelas (lihat juga Hardalov et al., 2022). LLM yang di-fine-tune atau "
     "diberi contoh juga bisa dijadikan pembanding untuk kasus pembelaan, walaupun hasilnya tetap perlu divalidasi "
     "(Zhang et al., 2024).")
para("Ada beberapa keterbatasan lain. Data X terbatas pada tweet yang memuat kata kunci, dan tweet relevan yang tidak "
     "dikembalikan oleh pencarian tidak pernah masuk data. Penandaan buzzer hanya menunjukkan indikasi, karena umur akun "
     "tidak tersedia di Instagram dan TikTok. Feng et al. (2022) menunjukkan deteksi bot berbasis graf relasi antar akun "
     "lebih akurat daripada fitur profil saja, jadi cara ini bisa dicoba kalau data relasi akun tersedia. Penilai manusia "
     "juga bisa melihat suara ketiga LLM saat menilai, sehingga labelnya mungkin ikut terpengaruh LLM. Terakhir, "
     "pembagian fase belum bisa dipakai penuh karena fase pra hanya berisi 30 teks.")

# CONCLUSION
bab("Conclusion")
para("Model terbaik untuk analisis sentimen warganet terhadap Raffi Ahmad adalah fine-tuning IndoBERT dengan input "
     "komentar + judul unggahan dan Skenario 5 (macro-F1 0,616, F1 positif 0,352"
     + tun("; tuning learning rate dan batch size tidak menaikkannya", "") + "). H1 hanya terdukung tipis karena "
     "selisihnya dengan TF-IDF hanya 0,013. H2 terdukung, karena judul unggahan menaikkan macro-F1 IndoBERT 0,048 di "
     "kelima fold. H3 juga terdukung, karena komentar positif asli membantu di 8 dari 9 konfigurasi sedangkan "
     "back-translation hanya 1 dari 9. Dari sisi isi, hanya 2,5% komentar yang mendukung Raffi, dan sentimen negatif "
     "justru naik dari 63,2% ke 69,3% setelah klarifikasinya.")
para("Dari pembahasan di atas, ada empat pekerjaan lanjutan. Pertama, memberi model informasi target secara eksplisit di input, seperti di analisis sentimen berbasis aspek "
     "dan stance detection, untuk menangani pembelaan bernada marah. Kedua, menambah contoh positif dengan augmentasi "
     "berbasis LLM dan active learning berbasis ketidakpastian. Ketiga, memperbaiki label netral dengan sampel emas yang "
     "dinilai manusia, lalu menjalankan setiap model dengan beberapa seed dan nested cross-validation. Keempat, memperluas pengambilan data ke "
     "sebelum kasus dan memakai deteksi buzzer berbasis graf akun.")

# REFERENCES
bab("References")
REF = [
    "Aji, A. F., Winata, G. I., Koto, F., Cahyawijaya, S., Romadhony, A., Mahendra, R., Kurniawan, K., Moeljadi, D., Prasojo, R. E., Baldwin, T., Lau, J. H., & Ruder, S. (2022). One country, 700+ languages: NLP challenges for underrepresented languages and dialects in Indonesia. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (pp. 7226-7249). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.acl-long.500",
    "Alturayeif, N., Luqman, H., & Ahmed, M. (2023). A systematic review of machine learning techniques for stance detection and its applications. Neural Computing and Applications, 35(7), 5113-5144. https://doi.org/10.1007/s00521-023-08285-7",
    "Antypas, D., Ushio, A., Barbieri, F., Neves, L., Rezaee, K., Espinosa-Anke, L., Pei, J., & Camacho-Collados, J. (2023). SuperTweetEval: A challenging, unified and heterogeneous benchmark for social media NLP research. In Findings of the Association for Computational Linguistics: EMNLP 2023 (pp. 12590-12607). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.findings-emnlp.838",
    "Barbieri, F., Espinosa Anke, L., & Camacho-Collados, J. (2022). XLM-T: Multilingual language models in Twitter for sentiment analysis and beyond. In Proceedings of the Thirteenth Language Resources and Evaluation Conference (pp. 258-266). European Language Resources Association.",
    "Bayer, M., Kaufhold, M.-A., & Reuter, C. (2022). A survey on data augmentation for text classification. ACM Computing Surveys, 55(7), 1-39. https://doi.org/10.1145/3544558",
    "Bischl, B., Binder, M., Lang, M., Pielok, T., Richter, J., Coors, S., Thomas, J., Ullmann, T., Becker, M., Boulesteix, A.-L., Deng, D., & Lindauer, M. (2023). Hyperparameter optimization: Foundations, algorithms, best practices, and open challenges. WIREs Data Mining and Knowledge Discovery, 13(2), e1484. https://doi.org/10.1002/widm.1484",
    "Burnham, M. (2024). Stance detection: A practical guide to classifying political beliefs in text. Political Science Research and Methods, 13(3), 611-628. https://doi.org/10.1017/psrm.2024.35",
    "Cahyawijaya, S., Lovenia, H., Aji, A. F., Winata, G. I., Wilie, B., et al. (2023). NusaCrowd: Open source initiative for Indonesian NLP resources. In Findings of the Association for Computational Linguistics: ACL 2023 (pp. 13745-13818). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.findings-acl.868",
    "Chen, J., Tam, D., Raffel, C., Bansal, M., & Yang, D. (2023). An empirical survey of data augmentation for limited data learning in NLP. Transactions of the Association for Computational Linguistics, 11, 191-211. https://doi.org/10.1162/tacl_a_00542",
    "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (pp. 8440-8451). Association for Computational Linguistics.",
    "Ding, B., Qin, C., Liu, L., Chia, Y. K., Li, B., Joty, S., & Bing, L. (2023). Is GPT-3 a good data annotator? In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (pp. 11173-11195). Association for Computational Linguistics.",
    "Ding, B., Qin, C., Zhao, R., Luo, T., Li, X., Chen, G., Xia, W., Hu, J., Luu, A. T., & Joty, S. (2024). Data augmentation using LLMs: Data perspectives, learning paradigms and challenges. In Findings of the Association for Computational Linguistics: ACL 2024 (pp. 1679-1705). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.findings-acl.97",
    "Feng, S., Tan, Z., Wan, H., Wang, N., Chen, Z., Zhang, B., Zheng, Q., Zhang, W., Lei, Z., Yang, S., Feng, X., Zhang, Q., Wang, H., Liu, Y., Bai, Y., Wang, H., Cai, Z., Wang, Y., Zheng, L., ... Luo, M. (2022). TwiBot-22: Towards graph-based Twitter bot detection. In Advances in Neural Information Processing Systems 35 (pp. 35254-35269).",
    "Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. Psychological Bulletin, 76(5), 378-382.",
    "Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. Proceedings of the National Academy of Sciences, 120(30), e2305016120.",
    "Hardalov, M., Arora, A., Nakov, P., & Augenstein, I. (2022). A survey on stance detection for mis- and disinformation identification. In Findings of the Association for Computational Linguistics: NAACL 2022 (pp. 1259-1277). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.findings-naacl.94",
    "Hays, C., Schutzman, Z., Raghavan, M., Walk, E., & Zimmer, P. (2023). Simplistic collection and labeling practices limit the utility of benchmark datasets for Twitter bot detection. In Proceedings of the ACM Web Conference 2023 (pp. 3660-3669). Association for Computing Machinery. https://doi.org/10.1145/3543507.3583214",
    "Henning, S., Beluch, W., Fraser, A., & Friedrich, A. (2023). A survey of methods for addressing class imbalance in deep-learning based natural language processing. In Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (pp. 523-540). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.eacl-main.38",
    "Karg, S. T., Lim, M., & Schnall, S. (2022). Followers forever: Prior commitment predicts post-scandal support of a social media celebrity. Social Psychological Bulletin, 17, e8283. https://doi.org/10.32872/spb.8283",
    "Kocoń, J., Cichecki, I., Kaszyca, O., Kochanek, M., Szydło, D., Baran, J., et al. (2023). ChatGPT: Jack of all trades, master of none. Information Fusion, 99, 101861.",
    "Koto, F., Lau, J. H., & Baldwin, T. (2021). IndoBERTweet: A pretrained language model for Indonesian Twitter with effective domain-specific vocabulary initialization. In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (pp. 10660-10668). Association for Computational Linguistics.",
    "Koto, F., & Rahmaningtyas, G. Y. (2017). InSet lexicon: Evaluation of a word list for Indonesian sentiment analysis in microblogs. In 2017 International Conference on Asian Language Processing (IALP) (pp. 391-394). IEEE.",
    "Krugmann, J. O., & Hartmann, J. (2024). Sentiment analysis in the age of generative AI. Customer Needs and Solutions, 11(1), 3. https://doi.org/10.1007/s40547-024-00143-4",
    "Li, B., Hou, Y., & Che, W. (2022). Data augmentation approaches in natural language processing: A survey. AI Open, 3, 71-90. https://doi.org/10.1016/j.aiopen.2022.03.001",
    "Liu, Z., & Wu, X. (2023). Structural analysis of the evolution mechanism of online public opinion and its development stages based on machine learning and social network analysis. International Journal of Computational Intelligence Systems, 16(1), 99. https://doi.org/10.1007/s44196-023-00277-8",
    "Lovenia, H., Mahendra, R., Akbar, S. M., Miranda, L. J. V., Santoso, J., Aco, E., Fadhilah, A., Mansurov, J., Imperial, J. M., Kampman, O. P., et al. (2024). SEACrowd: A multilingual multimodal data hub and benchmark suite for Southeast Asian languages. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (pp. 5155-5203). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.emnlp-main.296",
    "Ma, N., Yu, G., Jin, X., & Zhu, X. (2023). Quantified multidimensional public sentiment characteristics on social media for public opinion management: Evidence from the COVID-19 pandemic. Frontiers in Public Health, 11, 1097796. https://doi.org/10.3389/fpubh.2023.1097796",
    "Maligenova, A., & Veloso Da Silva, A. (2026). Crisis communication on Instagram: Celebrity apologies and the role of image repair strategies in shaping public perception. Social Semiotics, 36(2), 249-267. https://doi.org/10.1080/10350330.2026.2628210",
    "Pangakis, N., Wolken, S., & Fasching, N. (2023). Automated annotation with generative AI requires validation. arXiv preprint arXiv:2306.00176.",
    "Saldanha, N., Mulye, R., & Rahman, K. (2022). Cancel culture and the consumer: A strategic marketing perspective. Journal of Strategic Marketing, 31(5), 1071-1086. https://doi.org/10.1080/0965254X.2022.2040577",
    "Sastramidjaja, Y., & Wijayanto. (2022). Cyber troops, online manipulation of public opinion and co-optation of Indonesia's cybersphere (Trends in Southeast Asia, No. 7). ISEAS-Yusof Ishak Institute.",
    "Tan, K. L., Lee, C. P., & Lim, K. M. (2023). A survey of sentiment analysis: Approaches, datasets, and future research. Applied Sciences, 13(7), 4550.",
    "Tan, Z., Li, D., Wang, S., Beigi, A., Jiang, B., Bhattacharjee, A., Karami, M., Li, J., Cheng, L., & Liu, H. (2024). Large language models for data annotation and synthesis: A survey. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (pp. 930-957). Association for Computational Linguistics. https://doi.org/10.18653/v1/2024.emnlp-main.54",
    "Tanaja, R. N., Widjaya, A., Johnny, Gunawan, A. A. S., & Setiawan, K. E. (2024). Evaluating public opinion on the 2024 Indonesian presidential election candidate: An IndoBERT approach to Twitter sentiment analysis. In 2024 10th International Conference on Smart Computing and Communication (ICSCC) (pp. 88-94). IEEE. https://doi.org/10.1109/ICSCC62041.2024.10690796",
    "Tiedemann, J., Aulamo, M., Bakshandaeva, D., Boggia, M., Grönroos, S.-A., Nieminen, T., Raganato, A., Scherrer, Y., Vázquez, R., & Virpioja, S. (2023). Democratizing neural machine translation with OPUS-MT. Language Resources and Evaluation, 58(2), 713-755. https://doi.org/10.1007/s10579-023-09704-w",
    "Törnberg, P. (2023). ChatGPT-4 outperforms experts and crowd workers in annotating political Twitter messages with zero-shot learning. arXiv preprint arXiv:2304.06588.",
    "Wankhade, M., Rao, A. C. S., & Kulkarni, C. (2022). A survey on sentiment analysis methods, applications, and challenges. Artificial Intelligence Review, 55(7), 5731-5780.",
    "Wilie, B., Vincentio, K., Winata, G. I., Cahyawijaya, S., Li, X., Lim, Z. Y., Soleman, S., Mahendra, R., Fung, P., Bahar, S., & Purwarianti, A. (2020). IndoNLU: Benchmark and resources for evaluating Indonesian natural language understanding. In Proceedings of the 1st Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics and the 10th International Joint Conference on Natural Language Processing (pp. 843-857). Association for Computational Linguistics.",
    "Winata, G. I., Aji, A. F., Cahyawijaya, S., Mahendra, R., Koto, F., Romadhony, A., et al. (2023). NusaX: Multilingual parallel sentiment dataset for 10 Indonesian local languages. In Proceedings of the 17th Conference of the European Chapter of the Association for Computational Linguistics (pp. 815-834). Association for Computational Linguistics.",
    "Zhang, W., Deng, Y., Liu, B., Pan, S. J., & Bing, L. (2024). Sentiment analysis in the era of large language models: A reality check. In Findings of the Association for Computational Linguistics: NAACL 2024 (pp. 3881-3906). Association for Computational Linguistics.",
    "Zhang, W., Li, X., Deng, Y., Bing, L., & Lam, W. (2023). A survey on aspect-based sentiment analysis: Tasks, methods, and challenges. IEEE Transactions on Knowledge and Data Engineering, 35(11), 11019-11038. https://doi.org/10.1109/TKDE.2022.3230975",
    "Zhang, Z., Strubell, E., & Hovy, E. (2022). A survey of active learning for natural language processing. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (pp. 6166-6190). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.emnlp-main.414",
    "Zhu, Y., Zhang, P., Haq, E.-U., Hui, P., & Tyson, G. (2023). Can ChatGPT reproduce human-generated labels? A study of social computing tasks. arXiv preprint arXiv:2304.10145.",
    "Ziems, C., Held, W., Shaikh, O., Chen, J., Zhang, Z., & Yang, D. (2024). Can large language models transform computational social science? Computational Linguistics, 50(1), 237-291.",
]
for ref in sorted(REF, key=lambda s: s.lower()):
    p = _baru("isi", ref, align=WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.left_indent = Cm(0.75)
    p.paragraph_format.first_line_indent = Cm(-0.75)
    p.paragraph_format.space_after = Pt(4)

d.save(OUT)
tahun = [int(re.search(r"\((\d{4})\)", r).group(1)) for r in REF]
print("tersimpan:", OUT.name, "| referensi:", len(REF), "| 2022-2026:", sum(t >= 2022 for t in tahun),
      "| tuning:", "ada" if TUN else "BELUM")
