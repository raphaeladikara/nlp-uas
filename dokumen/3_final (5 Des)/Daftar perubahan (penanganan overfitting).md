# Daftar perubahan: penanganan overfitting

Perbandingan antara `LAPORAN UAS NLP (sebelum overfitting).docx` dan `LAPORAN UAS NLP.docx` (versi baru).
Base-nya adalah versi yang sudah diedit kata-katanya oleh tim (`Downloads/LAPORAN UAS NLP (1).docx`). Semua kalimat yang diubah tim dipertahankan, lalu hasil overfitting ditambahkan di atasnya.
Setiap bagian yang berubah ditandai kuning di `LAPORAN UAS NLP (tanda perubahan).docx`.

## Yang berubah

| No | Bagian | Perubahan |
|---|---|---|
| 1 | Abstract, Results | Tambah 1 kalimat setelah "...sehingga konfigurasi awal tetap digunakan." tentang label smoothing (macro-F1 0,618, tidak ada kenaikan yang berarti). |
| 2 | Abstract, Conclusion | Tambah 1 kalimat setelah "...sehingga konfigurasi awal tetap digunakan." tentang overfitting yang bisa ditekan, dan keterbatasan utamanya adalah jumlah data positif. |
| 3 | Methods > Methodology > Model | Paragraf baru setelah paragraf hyperparameter tuning: empat cara menekan overfitting (weight decay + dropout, label smoothing, layer-wise LR decay, gabungan), dua aturan pemilihan epoch, dan ECE. |
| 4 | Result > Hyperparameter tuning dan grafik loss | Akhir paragraf "Gambar 4 mengilustrasikan..." ditambah kalimat "Cara menekan overfitting ini kami uji pada subbagian berikutnya." Tanda pisah panjang (—, –) di paragraf ini diganti koma/tanda hubung, sesuai aturan tulisan sebelumnya. |
| 5 | Result > **Penanganan overfitting** (subbagian baru) | Tabel 5 baru, Gambar 5 baru (`figures/f13_overfitting.png`), dan 3 paragraf pembahasan. |
| 6 | Nomor tabel dan gambar | Karena ada Tabel 5 dan Gambar 5 baru, nomor lama bergeser: Tabel 5 → 6, Tabel 6 → 7, Gambar 5 → 6, Gambar 6 → 7 (di caption dan di teks yang merujuknya). |
| 7 | Result > Analisis kesalahan | Paragraf baru setelah "Dari Tabel 7 terlihat polanya...": interpretasi linguistik (polaritas kata vs sikap, konjungsi "tapi", bahasa tidak baku dan pemecahan subword, sindiran dan emoji). Ini untuk poin "interpretasi linguistik" di rubrik. |
| 8 | Discussion | Paragraf baru "Temuan berikutnya berkaitan dengan overfitting..." setelah paragraf "Berdasarkan hasil analisis kesalahan..." dan sebelum paragraf keterbatasan. |
| 9 | Future Work | Kalimat "Keempat, ..." diganti: kalibrasi sudah dicoba lewat label smoothing, saran lanjutannya temperature scaling. |
| 10 | Conclusion | Tambah 1 kalimat tentang hasil label smoothing (kenaikan validation loss turun dari 1,160 menjadi 0,106). Kalimat terakhir "...dari repositori kode yang terlampir" diganti menjadi "...dari kode dan data yang kami lampirkan (Lampiran C)". |
| 11 | References | Tambah 3: Guo et al. (2017), Müller et al. (2019), Sun et al. (2019). Total 51 referensi, 39 di antaranya dari 2022-2026. |
| 12 | Lampiran B, Tabel A2 | Baris baru "Hyperparameter tuning dan grafik loss". |
| 12b | Introduction | Tanda pisah "22 Oktober–14 November" diganti "22 Oktober-14 November" (tidak ditandai kuning karena hanya satu karakter). |
| 13 | **Lampiran C** (baru) | Isi berkas zip (notebook, skrip, data) dan cara menjalankan demo. Ini untuk poin "kelengkapan lampiran kode/notebook" di rubrik. |

## Yang tetap

- Semua perubahan kata dari tim (Introduction, Related Works, Methods, Result, Discussion, dll.) dipertahankan apa adanya.
- Judul, nama anggota, Keywords, Background/Objective/Methods di Abstract.
- Introduction dan Related Works.
- Methods > Material, Pembagian data dan metrik, Preprocessing dan input, Augmentasi kelas positif (Skenario 1-5).
- Result > EDA, Hasil pengumpulan/filter/pelabelan, Perbandingan model (Tabel 3), Tabel 4 tuning, Gambar 4, Dampak judul dan skenario augmentasi (isi tidak berubah, hanya nomor tabel/gambarnya), confusion matrix, Tabel 7 (contoh prediksi), Sentimen warganet per fase.
- Discussion: semua paragraf tim (hasil IndoBERT vs TF-IDF, kualitas label, data asli vs back-translation, analisis kesalahan, keterbatasan).
- Future Work paragraf pertama.
- Lampiran A.
- Model utama tetap IndoBERT teks + judul Skenario 5 (macro-F1 0,616). Eksperimen overfitting tidak mengubah pilihan ini, karena konfigurasi dengan macro-F1 validasi tertinggi tetap pengaturan dasar.

## Angka utama eksperimen (data/11_overfitting/overfitting_ringkas.csv)

| Konfigurasi (epoch dipilih dari macro-F1 validasi) | Macro-F1 uji | ECE | Kenaikan val loss |
|---|---|---|---|
| Dasar | 0,607 ± 0,032 | 0,178 | 1,160 |
| Weight decay 0,1 + dropout 0,2 | 0,613 ± 0,034 | 0,151 | 1,074 |
| Label smoothing 0,1 | 0,618 ± 0,026 | 0,141 | 0,106 |
| Layer-wise LR decay 0,9 | 0,596 ± 0,030 | 0,077 | 0,589 |
| Gabungan | 0,584 ± 0,016 | 0,107 | 0,060 |
