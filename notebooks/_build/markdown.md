@@@ 0
# Full Code UAS NLP Kelompok J (10)

**Judul:** Analisis Sentimen Warganet terhadap Raffi Ahmad setelah Kasus "Mahasiswa Bayaran" Menggunakan IndoBERT dan Augmentasi Data Kelas Positif

**Anggota:** Mikael Ardiyanta Widyadana Purniawan, Raphael Angelo Adikara Purnama, Aditya Naufal Jay Putra, Najwa Yasyfa Dhiya Sugina, Exsalia Eka Nevita

Notebook ini berisi semua kode kami, dimulai dari dataset yang sudah dilabeli sampai demo model final. Urutannya: data, preprocessing dan baseline, fine-tuning transformer, embedding dan BiLSTM, perbandingan model, tuning, penanganan overfitting, analisis sentimen, lalu demo.

**Cara menjalankan di Kaggle:** tambahkan tiga dataset ini lewat *Add Input*, nyalakan Internet, lalu *Run All*.

- `raphaeladikara/uas-nlp-raffi-data-mentah`
- `raphaeladikara/uas-nlp-raffi-data-berlabel`
- `raphaeladikara/uas-nlp-raffi-model-final`

Training model di bagian 3, 4, 6, dan 7 butuh GPU dan totalnya beberapa jam. Karena itu `LATIH_ULANG` kami set `False`: sel training dilewati, lalu hasil training kami di Kaggle (GPU T4) dimuat dari dataset model, termasuk log aslinya. Dengan begitu notebook bisa dijalankan sampai habis di CPU. Ganti ke `True` kalau ingin melatih ulang.

Nama skenario augmentasi di laporan dan di kode: Skenario 1 = `tanpa augmentasi`, Skenario 2 = `parafrase`, Skenario 3 = `jalur B`, Skenario 4 = `jalur B + parafrase`, Skenario 5 = `jalur B + terarah`.
@@@ 3
## 1. Data

Komentar diambil dari X, Instagram, YouTube, dan TikTok pada 22 Oktober sampai 14 November 2026. Jalur A adalah komentar di unggahan berita dan diskusi publik, dan ini data utama kami. Jalur B adalah komentar di dua akun Instagram Raffi, yang hanya dipakai untuk menambah contoh positif. Nama akun sudah di-hash.
@@@ 5
Data mentah ini kami saring (duplikat, rentang tanggal, komentar pemilik unggahan, bahasa asing, spam, relevansi, dan buzzer), lalu diambil sampelnya dan dilabeli tiga LLM. Teks yang labelnya tidak disepakati ditinjau tiga anggota kelompok. Hasilnya `dataset_model.csv` berisi 3.329 teks, yang dipakai di semua bagian berikutnya.
@@@ 6
## 2. Preprocessing, augmentasi, dan baseline
@@@ 8
Dataset berisi 3.329 teks: 2.206 negatif (66,3%), 1.039 netral (31,2%), dan 84 positif (2,5%). Teks yang tidak disepakati bulat oleh ketiga AI dinilai 3 orang (881 kartu), lalu diambil suara terbanyak. Ada 29 kartu yang ketiga penilainya berbeda, dan itu kami putuskan lewat diskusi. Kolom `fold` sudah dibuat saat finalisasi data, dengan 665-666 teks per fold dan 16-17 teks positif di tiap fold.
@@@ 9
### Kolom judul

Kolom `judul` berisi teks unggahan tempat komentar itu ditulis. Isinya berbeda per platform:

| platform | isi `judul` |
|---|---|
| YouTube | judul video, diawali nama channel |
| Instagram | caption, diawali nama akun |
| TikTok | deskripsi video, diawali nama kreator |
| X | tweet yang dikutip atau dibalas, kosong kalau tweet berdiri sendiri |

Judul kami pakai karena banyak komentar yang baru jelas maknanya kalau tahu unggahannya. "14 M" tidak berarti apa-apa tanpa tahu bahwa videonya membahas kontrak Rp14,7 miliar.
@@@ 11
Komentar "wajib di Audit." tidak menyebut siapa pun, tapi judulnya "ICW Bongkar Raffi Ahmad Terima Kontrak Jasa Influencer Rp14 Miliar dari APBN", jadi yang diminta diaudit adalah kontrak Raffi. Di X, judulnya hanya tweet induk, dan kalau tweet induknya tidak ikut ter-scrape, judulnya hanya keterangan bahwa tweet itu membalas akun lain.
@@@ 13
Semua komentar Instagram, TikTok, dan YouTube punya judul, sedangkan di X hanya 52,1%. Totalnya 81,8% teks punya judul.
@@@ 15
Setengah teks hanya 12 kata atau kurang, dan 95% di bawah 63 kata. Ada 27,7% teks yang memuat emoji dan 19,0% yang memuat kata kapital minimal 4 huruf, misalnya "BOIKOT". Karena itu emoji dan huruf kapital tidak kami buang begitu saja untuk model BERT.
@@@ 16
### Preprocessing

Preprocessing dibagi tiga tingkat karena tiap model butuh input yang berbeda:

1. **Ringan**, untuk semua model: mention jadi `@user`, URL dibuang, tanda `#` dibuang, huruf yang diulang 3 kali atau lebih dipendekkan ("bangettt" jadi "banget").
2. **Lengkap**, untuk TF-IDF: ringan + lowercase, emoji jadi token (`emo_wajah_muntah`), tawa disamakan jadi `tawa`, slang dinormalisasi (kamus 711 kata), dan stopword dibuang kecuali kata negasi. TF-IDF hanya menghitung kata, jadi "BOIKOT" dan "boikot" harus disamakan.
3. **BERT**, untuk transformer, embedding, dan BiLSTM: ringan + emoji diubah ke kata bahasa Indonesia, tanpa lowercase. Tokenizer tiap model sudah mengatur huruf besar kecilnya sendiri.
@@@ 18
Di `teks_bert`, kalimat kapital tetap kapital dan emoji tertawa menjadi "wajah gembira berurai air mata". Di `teks_lengkap`, semuanya huruf kecil, emoji jadi satu token, stopword seperti "adalah" dibuang, dan "gk" menjadi "enggak".
@@@ 19
Untuk input teks + judul, TF-IDF membuat vektor teks dan vektor judul terpisah lalu menggabungkannya, dengan bobot judul 0,5. Model BERT menerima keduanya sebagai pasangan kalimat `[CLS] teks [SEP] judul [SEP]`.
@@@ 21
Komentar ini tidak menyebut Raffi, tapi labelnya negatif karena judulnya membahas acara yang dibawakan Raffi. Model yang hanya membaca teks tidak punya cara untuk mengetahui itu.
@@@ 23
Normalisasi emoji, tawa, dan slang memangkas kosakata dari 15.251 menjadi 10.141 kata unik. Membuang stopword hanya sedikit mengurangi kosakata (9.734), tapi panjang rata-rata teks turun dari 21,9 menjadi 14,8 token. Stemming memangkas paling banyak (7.469). Dampaknya ke skor model kami uji di bagian ablation.
@@@ 24
### Augmentasi kelas positif

Kelas positif hanya 84 teks, jadi model sulit belajar dari contoh sesedikit itu. Kami menambah data positif dari dua sumber:

1. **Jalur B**: komentar positif dari akun Instagram Raffi di rentang waktu yang sama. Yang dipakai hanya yang bukan buzzer dan akun maupun teksnya tidak ada di data utama, supaya model tidak hafal gaya akun yang muncul di data uji.
2. **Parafrase back-translation**: teks positif diterjemahkan ke bahasa Inggris lalu kembali ke Indonesia dengan MarianMT (`opus-mt-id-en` dan `opus-mt-en-id`), dijalankan di Kaggle.

Data tambahan ini hanya masuk ke fold latih. Data uji tetap teks jalur A asli, jadi skor sebelum dan sesudah augmentasi diukur di data yang sama.
@@@ 26
Back-translation menghasilkan 484 parafrase dari 177 teks. Saringan otomatis membuang 140 yang rusak, misalnya karena `@user` ikut diterjemahkan, kalimat terpotong, atau muncul simbol aneh. Tersisa 344 parafrase.

Saringan itu tidak bisa mengecek makna, jadi kami membaca 40 parafrase acak. Sebanyak 33 (82,5%) masih positif ke Raffi, sedangkan 7 rusak. Yang paling parah maknanya berbalik: "Ujian orang baik ,, sehat sehat a Raffi" menjadi "Raffi sangat berbahaya". Jadi kira-kira 1 dari 6 parafrase membawa label yang salah.
@@@ 28
Data augmentasi berisi 295 teks positif: 42 komentar jalur B, 172 parafrase dari data utama, dan 81 parafrase dari jalur B. Kolom `fold_asal` menyimpan fold teks aslinya, supaya parafrase dari teks yang sedang jadi data uji bisa dibuang saat training. Jalur B diberi `fold_asal` -1 karena tidak ada di data uji mana pun.
@@@ 30
### Cara evaluasi

Targetnya 3 kelas dan metrik utamanya macro-F1. Akurasi tidak kami pakai sebagai patokan karena model yang selalu menebak negatif saja sudah dapat akurasi sekitar 67%. F1 positif juga selalu kami tampilkan karena kelas ini yang paling sulit.

Evaluasinya grouped 5-fold CV memakai kolom `fold`, jadi akun yang sama dan teks identik selalu ada di fold yang sama. Hyperparameter TF-IDF dipilih dengan 3-fold CV di dalam fold latih saja (nested CV).
@@@ 32
### Baseline tanpa training

Baseline pertama selalu menebak negatif. Baseline kedua memakai leksikon InSet: skor kata positif dan negatif dijumlah, lalu di bawah 0 jadi negatif, di atas 0 jadi positif, dan 0 jadi netral. Kata negasi membalik tanda kata setelahnya.
@@@ 34
Tebak kelas terbanyak dapat macro-F1 0,266 dan InSet hanya 0,315. Median skor InSet ketiga kelas sama-sama negatif (-3, -3, dan -2), karena InSet mengukur nada kata, bukan sikap ke Raffi. Pembelaan yang ditulis dengan marah tetap dapat skor negatif.
@@@ 35
### TF-IDF dengan Logistic Regression dan Linear SVM

Fitur TF-IDF diambil dari n-gram kata (1-2) dan n-gram huruf (3-5). N-gram huruf membantu untuk salah ketik dan variasi tulisan seperti "rafi", "raffi", dan "raffy". Kedua model memakai class weight seimbang. Linear SVM hanya dijalankan untuk tanpa augmentasi dan augmentasi lengkap, karena perannya hanya sebagai pembanding.
@@@ 37
Tanpa augmentasi, LogReg teks saja dapat 0,526, lalu naik ke 0,584 ± 0,019 setelah judul ditambahkan. Linear SVM lebih rendah (0,506 dan 0,551).
@@@ 38
### Dampak augmentasi

Tabel kedua menghitung selisih setiap varian augmentasi terhadap versi tanpa augmentasi, beserta jumlah fold (dari 5) yang membaik.
@@@ 40
Konfigurasi terbaik adalah TF-IDF + LogReg teks + judul dengan jalur B (0,589 ± 0,009), tapi selisihnya tipis dengan SVM teks + judul + augmentasi lengkap (0,587) dan LogReg teks + judul tanpa augmentasi (0,584).

Efek augmentasi bergantung pada modelnya. SVM paling terbantu: augmentasi lengkap menaikkan macro-F1 0,031-0,036 dan F1 positif 0,093-0,108, karena tanpa augmentasi SVM jarang menebak positif. Jalur B menaikkan LogReg teks saja sebesar 0,025 di kelima fold. Parafrase justru menurunkan LogReg (-0,009). LogReg teks + judul hampir tidak berubah, dugaan kami karena class weight sudah memberi bobot besar ke kelas positif.
@@@ 42
Judul selalu menaikkan skor, dan selisih karena judul lebih besar daripada selisih antar varian augmentasi.
@@@ 43
### Ablation preprocessing

Model dibuat tetap (TF-IDF + LogReg, teks saja, tanpa augmentasi), lalu langkah preprocessing ditambah satu per satu. Baris terakhir menghapus class weight.
@@@ 45
Keempat versi preprocessing hampir sama (0,526-0,552), dan selisihnya lebih kecil dari standar deviasi antar fold. Yang jelas berpengaruh hanya class weight: tanpa class weight macro-F1 turun ke 0,483 dan F1 positif tinggal 0,062, karena model hampir tidak pernah menebak positif.
@@@ 47
HAPUS
@@@ 48
### Ringkasan bagian 2

Baseline terbaik adalah TF-IDF + LogReg teks + judul dengan jalur B (0,589). Judul adalah tambahan paling berpengaruh (+0,058 untuk LogReg). Jalur B lebih aman daripada parafrase, dan class weight penting. Kelas positif tetap paling lemah (F1 sekitar 0,27-0,30), karena TF-IDF tidak bisa membedakan pembelaan yang ditulis dengan marah. Karena itu bagian berikutnya memakai model yang membaca kalimat utuh.
@@@ 49
## 3. Fine-tuning IndoBERTweet, IndoBERT, dan XLM-RoBERTa

Ketiga model dilatih dengan kode dan hyperparameter yang sama, hanya nama modelnya yang diganti. Training dijalankan di Kaggle (GPU T4).
@@@ 51
Hyperparameter kami tetapkan di awal dan sama untuk ketiga model, supaya perbedaan hasil datang dari modelnya: learning rate 2e-5, batch 16, 5 epoch, warmup 10%. Epoch terbaik dipilih dari data validasi (10% data latih, dipisah per grup), bukan dari fold uji.
@@@ 53
Input BERT memakai `teks_bert` dan `judul_bert` dari bagian 2, yaitu tanpa lowercase dan emoji sudah jadi kata bahasa Indonesia (`emoji.demojize(language="id")`). Sel berikut mengecek apakah tokenizer tiap model tetap mengubah teks jadi huruf kecil.
@@@ 55
Kalau `do_lower_case` bernilai `True`, tokenizer tetap mengubah teks jadi huruf kecil, jadi "BOIKOT" dan "boikot" menjadi token yang sama. Ini berlaku untuk IndoBERTweet dan IndoBERT. Hanya XLM-RoBERTa (cased) yang bisa membedakan huruf kapital.
@@@ 56
Fungsi berikut mengambil data latih untuk tiap fold lalu menambahkan data augmentasi sesuai skenario. Parafrase dari teks yang sedang jadi data uji atau validasi tidak dipakai.
@@@ 58
Setiap kombinasi model, input, dan augmentasi dilatih dengan 5 fold yang sama dengan bagian 2. Hasil per fold dan prediksi disimpan ke CSV.
@@@ 60
Ringkasan macro-F1 dan F1 per kelas (rata-rata 5 fold) untuk semua kombinasi. Perbandingannya dibahas di bagian 5.
@@@ 62
## 4. IndoBERT embedding + Logistic Regression, dan BiLSTM + attention
@@@ 63
Dua metode ini mengisi celah antara TF-IDF dan fine-tuning:

1. **IndoBERT embedding + LogReg.** IndoBERT tidak dilatih ulang. Vektor tiap token dirata-rata jadi satu vektor 768 dimensi, lalu dipakai sebagai fitur Logistic Regression. Dari sini kelihatan seberapa besar kenaikan yang datang dari representasi IndoBERT saja.
2. **BiLSTM + attention.** Model sekuensial yang membaca teks dari dua arah, lalu attention memilih kata yang paling berpengaruh. Model ini jauh lebih kecil dari BERT dan dilatih dari nol, kecuali embedding katanya.

Keduanya memakai fold, input, dan skenario augmentasi yang sama, dan dijalankan di Kaggle (GPU T4).
@@@ 65
`indeks_latih()` mengambil data latih untuk fold uji `k` lalu menambahkan data augmentasi sesuai varian.
@@@ 67
### IndoBERT sebagai embedding

Teks dan judul diubah jadi vektor terpisah (maksimal 128 token), lalu digabung jadi 1.536 dimensi untuk input teks + judul. Kami memakai mean pooling, bukan vektor `[CLS]`, karena tanpa fine-tuning vektor `[CLS]` belum dilatih untuk merangkum kalimat.
@@@ 69
Fitur distandarkan dulu karena skala tiap dimensi embedding berbeda. Nilai `C` dipilih dengan 3-fold CV di dalam data latih.
@@@ 71
### BiLSTM + attention

- Embedding 768 dimensi diambil dari IndoBERT dan dibekukan, karena 2.600 teks latih terlalu sedikit untuk melatih embedding dari nol. Tokenizer-nya juga tokenizer IndoBERT.
- BiLSTM 128 unit per arah. Untuk teks + judul, keduanya disambung dengan `[SEP]` dan teks diletakkan di depan, jadi kalau terpotong yang hilang ujung judul.
- Attention memberi bobot ke tiap posisi, lalu output BiLSTM dirata-rata dengan bobot itu.
- Dropout 0,3, lalu satu lapisan linear ke 3 kelas.

Dilatih 10 epoch dengan Adam (lr 1e-3), batch 32, dan class weight seimbang.
@@@ 74
Bobot attention bisa dipakai untuk melihat kata mana yang paling diperhatikan model. Sel berikut menampilkan 3 kata dengan bobot tertinggi untuk beberapa teks positif di fold 0.
@@@ 76
Ringkasan kedua metode untuk semua kombinasi input dan augmentasi.
@@@ 78
## 5. Perbandingan model dan analisis kesalahan

Semua model dievaluasi di 5 fold yang sama, jadi bisa dibandingkan langsung per fold.
@@@ 80
Ada 57 konfigurasi dari 9 model. Urutan teratas diisi model fine-tune dengan input teks + judul: IndoBERT Skenario 5 (0,616), IndoBERT jalur B (0,614), dan IndoBERTweet Skenario 5 (0,609). Selisih ketiganya sangat kecil. TF-IDF terbaik ada di urutan 7 (0,603), hanya 0,013 di bawah model terbaik. XLM-RoBERTa terbaik baru di urutan 18 (0,584).

Catatan: kernel IndoBERTweet dan XLM-RoBERTa sempat dijalankan ulang di Kaggle, dan karena training di GPU tidak sepenuhnya deterministik, skornya bergeser sedikit (misalnya IndoBERTweet jalur B dari 0,614 ke 0,597). Angka di sini dari run terakhir. Pergeseran ini masih di dalam standar deviasi antar fold, jadi selisih di bawah 0,02 tidak bisa dianggap kemenangan pasti.
@@@ 81
### Konfigurasi terbaik per model
@@@ 83
Urutan per model: IndoBERT (0,616), IndoBERTweet (0,609), TF-IDF + LogReg (0,603), TF-IDF + SVM (0,587), IndoBERT embedding + LogReg (0,586), XLM-RoBERTa (0,584), dan BiLSTM (0,514). IndoBERT tanpa fine-tune setara TF-IDF, jadi kenaikannya baru muncul saat bobot IndoBERT ikut dilatih. XLM-RoBERTa kalah dari model Indonesia, kemungkinan karena kosakata bahasa gaul Indonesia-nya lebih sedikit. BiLSTM paling rendah karena 3.329 teks terlalu sedikit untuk melatih LSTM dari nol. Di semua model, F1 positif paling rendah (0,26-0,35).
@@@ 84
### Dampak augmentasi

Kolom "fold membaik" menghitung di berapa fold (dari 5) macro-F1 naik dibanding tanpa augmentasi.
@@@ 86
Jalur B menaikkan skor di hampir semua konfigurasi, walaupun kecil (IndoBERTweet teks + judul +0,013, IndoBERT +0,008). Yang turun hanya XLM-RoBERTa teks + judul (0,550 ke 0,534). Parafrase hampir selalu menurunkan skor atau tidak berpengaruh, misalnya BiLSTM teks saja turun 0,026 tanpa satu fold pun membaik. Pengecualiannya SVM dan XLM-RoBERTa, dua model yang lemah tanpa augmentasi.
@@@ 88
Dirata-rata di semua model, jalur B membaik di 8 dari 9 konfigurasi (+0,008), sedangkan parafrase hanya di 1 dari 9 (-0,007). Skenario 5 membaik di 6 dari 9 (+0,008).

Ada dua penyebab parafrase gagal. Sekitar 1 dari 6 parafrase maknanya rusak atau berbalik, dan parafrase memakai judul yang sama dengan teks aslinya, jadi model bisa menghafal judul, bukan cara orang membela Raffi. Karena itu parafrase tidak kami pakai.
@@@ 89
### Dampak judul
@@@ 91
Judul menaikkan macro-F1 di semua model, paling besar di XLM-RoBERTa (+0,071), IndoBERT embedding (+0,064), TF-IDF + LogReg (+0,058), dan IndoBERT fine-tune (+0,048), semuanya di 5 dari 5 fold. Untuk IndoBERTweet kenaikannya kecil (+0,006). Dugaan kami, IndoBERTweet dilatih dari tweet pendek, sedangkan input teks + judul bisa sampai 256 token.
@@@ 92
### Perbandingan per fold dengan baseline
@@@ 94
IndoBERT Skenario 5 unggul atas TF-IDF terbaik di 3 dari 5 fold, seri di fold 2, dan kalah di fold 4 (-0,028). Jadi keunggulannya belum konsisten. F1 positif-nya naik turun dari 0,258 sampai 0,519 karena tiap fold hanya punya 16-17 teks positif.
@@@ 95
### Kelas positif

Bagian ini mengecek seberapa jelek F1 positif sebenarnya, apakah ensemble atau menggeser ambang bisa membantu, dan apakah menambah data positif masih berguna.
@@@ 97
Kalau semua teks ditebak positif, F1 positif hanya 0,049, dan average precision (AP) tebakan acak 0,025. Model terbaik dapat AP 0,383, sekitar 15 kali tebakan acak.

Ensemble IndoBERT + IndoBERTweet (Skenario 5) dapat macro-F1 0,628, tertinggi dari semua konfigurasi, tapi AP-nya (0,381) tidak lebih tinggi dari IndoBERT sendiri. Jadi ensemble lebih banyak menstabilkan tebakan negatif dan netral. Menambahkan XLM-RoBERTa ke ensemble malah menurunkan skor (0,617 ke 0,612).

Menggeser ambang kelas positif tidak konsisten. F1 positif IndoBERT Skenario 5 malah turun dari 0,352 ke 0,340, dan bobot terbaik berbeda-beda tiap fold. Cara ini tidak kami pakai.
@@@ 98
### Learning curve

TF-IDF + LogReg dilatih ulang dengan 25%, 50%, 75%, dan 100% teks positif, sementara teks negatif dan netral tetap. Kami pakai TF-IDF karena bisa dilatih puluhan kali di laptop.
@@@ 100
F1 positif naik dari 0,064 (17 teks positif) ke 0,272 (67 teks positif), dan kurvanya belum mendatar. Jadi menambah teks positif asli kemungkinan besar masih menaikkan skor.
@@@ 101
### Mencari data positif tambahan

Ada 2.623 teks cadangan yang lolos filter tapi belum dilabeli. Sel berikut mengecek berapa banyak positif di urutan teratas kalau teks diurutkan berdasarkan skor positif dari model.
@@@ 103
Di 50 teks teratas ada 17 positif (34%), dan di 200 teratas ada 38 (19%). Kalau diambil acak, 200 teks hanya berisi sekitar 5 positif. Karena itu kami memilih pelabelan terarah dari teks cadangan, bukan scraping ulang. Teks hasil pelabelan terarah hanya dipakai di data latih, sama seperti jalur B.
@@@ 104
### Hasil pelabelan terarah

Model mengurutkan teks cadangan, lalu 250 teks dengan skor positif tertinggi dan 50 teks acak dilabeli dengan alur yang sama seperti data utama. Annotator tidak diberi tahu cara teks dipilih. Teks positif yang lolos dipakai sebagai augmentasi Skenario 5.
@@@ 107
Hasilnya di bawah perkiraan. Dari 250 teks teratas hanya 33 yang positif (13%), dan dari 50 teks acak ada 2 (4%). Setelah 2 teks dibuang karena akunnya sudah ada di dataset dan 1 dinilai buzzer, tersisa 32 teks positif baru. Fleiss' kappa di 73 kartu review 0,260, mirip review utama (0,286).

Dampaknya kecil. TF-IDF teks + judul naik 0,015 dengan F1 positif +0,047, IndoBERTweet naik 0,012, dan IndoBERT hampir sama (+0,001) tapi AP positif naik dari 0,333 ke 0,383. Sebaliknya, IndoBERT embedding turun 0,016 dan BiLSTM turun 0,006-0,016. Semua perubahan ini masih di dalam standar deviasi antar fold.
@@@ 108
Sel berikut membaca hasil `do_lower_case` dari log Kaggle bagian 3.
@@@ 110
Kedua tokenizer mencetak `do_lower_case` True, dan "BOIKOT RANS" dipecah sama persis dengan versi huruf kecilnya. Jadi percobaan dengan dan tanpa lowercase tidak perlu dijalankan untuk IndoBERTweet dan IndoBERT.
@@@ 111
### Analisis kesalahan

Kami memakai prediksi model terbaik di kelima fold uji, jadi setiap teks diprediksi tepat sekali.
@@@ 113
Recall negatif 82,2%, netral 67,4%, dan positif 35,7%. Teks positif yang salah hampir semuanya ditebak negatif (57,1% dari semua teks positif).
@@@ 115
Model paling sering salah di teks yang juga mengkritik pihak lain (macro-F1 0,490) dan teks yang butuh judul (0,530). X paling rendah di antara platform (0,536), kemungkinan karena separuh tweet tidak punya judul. Fase pasca lebih sulit dari puncak (0,569 dan 0,647) karena topiknya melebar ke kontrak Rp14,7 miliar.
@@@ 117
Dari 786 teks yang salah, kesalahan terbesar adalah negatif ditebak netral (341) dan netral ditebak negatif (331). Batas ini juga yang paling sering diperdebatkan penilai manusia. Untuk teks positif, pembelaan hanya benar 7 dari 42.
@@@ 118
Contoh acak dari tiga jenis kesalahan terbanyak.
@@@ 120
Teks positif yang ditebak negatif hampir semuanya pembelaan yang ditulis dengan kesal ke pengkritik Raffi, misalnya "netizen harusnya paham bedanya tamu undangan instansi sama peserta aksi massa". Model membaca nadanya, bukan sasarannya. Teks netral yang ditebak negatif biasanya berita yang memuat kata negatif atau kemarahan ke pihak lain. Teks negatif yang ditebak netral kebanyakan sindiran yang butuh pengetahuan kasus.
@@@ 122
Ada 428 teks yang salah di kedua model, 354 yang hanya salah di TF-IDF, dan 358 yang hanya salah di IndoBERT. Jumlah perbaikan dan kemunduran hampir sama, sesuai dengan selisih macro-F1 yang kecil. Yang diperbaiki IndoBERT kebanyakan teks netral yang memuat kata seperti "bully" atau "miris", yang oleh TF-IDF ditebak negatif.
@@@ 123
### Ringkasan bagian 5

- Model tunggal terbaik IndoBERT teks + judul Skenario 5 (0,616), dan ensemble IndoBERT + IndoBERTweet paling tinggi (0,628).
- Selisih dengan TF-IDF terbaik (0,603) kecil, dan IndoBERT hanya unggul di 3 dari 5 fold.
- Judul paling konsisten membantu. Jalur B membantu di 8 dari 9 konfigurasi, sedangkan parafrase tidak.
- Pelabelan terarah menambah 32 teks positif dan menaikkan F1 positif model fine-tune sedikit.
- Kesalahan utama ada di pembelaan yang ditulis dengan marah dan di batas negatif-netral.
@@@ 124
## 6. Hyperparameter tuning dan grafik loss
@@@ 125
Di bagian 3 hyperparameter IndoBERT dikunci di awal. Di bagian ini kami melakukan tuning pada model terbaik (IndoBERT, teks + judul, Skenario 5) dan mencatat loss tiap epoch:

- Grid learning rate {1e-5, 2e-5, 3e-5, 5e-5} dan batch size {16, 32}, jadi 8 kombinasi.
- Setiap kombinasi dilatih sampai 10 epoch di 5 fold yang sama.
- Setiap epoch mencatat train loss, validation loss, dan macro-F1 validasi.
- Kombinasi terbaik dipilih dari macro-F1 validasi, bukan dari fold uji.
@@@ 127
Yang dituning hanya learning rate dan batch size. Warmup 10%, weight decay 0,01, panjang input 256 token, dan class weight dibuat tetap seperti bagian 3.
@@@ 129
Pembagian datanya sama dengan bagian 3. Data validasi (10% data latih, per grup) dipakai untuk menghitung validation loss, memilih epoch, dan memilih kombinasi terbaik.
@@@ 131
Kalau train loss terus turun tapi validation loss mulai naik, model mulai overfitting.
@@@ 133
Hasil disimpan ke CSV setiap kali satu kombinasi selesai, jadi kalau sesi Kaggle berhenti di tengah jalan, hasil yang sudah ada tidak hilang.
@@@ 135
Kombinasi diurutkan dari macro-F1 validasi. Kolom uji hanya ditampilkan, tidak dipakai untuk memilih.
@@@ 137
Garis tipis adalah tiap fold dan garis tebal rata-ratanya.
@@@ 139
## 7. Penanganan overfitting
@@@ 140
Grafik loss di bagian 6 menunjukkan overfitting: validation loss paling rendah di epoch 2 lalu naik terus, sementara train loss turun hampir ke 0. Kami menguji lima cara training dengan data dan hyperparameter yang sama (lr 2e-5, batch 16):

- **dasar**: weight decay 0,01, dropout 0,1.
- **regularisasi**: weight decay 0,1, dropout 0,2.
- **label_smoothing**: label smoothing 0,1.
- **llrd**: layer-wise learning rate decay 0,9.
- **gabungan**: regularisasi + label smoothing + llrd.

Epoch dipilih dengan dua cara, yaitu macro-F1 validasi tertinggi atau validation loss terendah. Training berhenti kalau keduanya tidak membaik selama 3 epoch.
@@@ 143
Validation loss selalu dihitung tanpa label smoothing, supaya bisa dibandingkan antar konfigurasi.
@@@ 145
Untuk LLRD, classifier memakai learning rate penuh, lalu tiap lapisan encoder di bawahnya dikali 0,9.
@@@ 148
`celah_loss` adalah selisih validation loss di epoch terakhir dengan validation loss terendah. Makin kecil, makin sedikit overfitting.
@@@ 151
### Model final

Model final dilatih dari seluruh data utama + augmentasi Skenario 5 dengan konfigurasi terbaik dari tabel di atas. Jumlah epoch-nya rata-rata `epoch_dipakai` dari kelima fold. Model ini yang dipakai di demo bagian 9.
@@@ 153
## 8. Analisis sentimen
@@@ 155
Jalur A berisi 3.329 teks: 2.205 negatif (66,2%), 1.040 netral (31,2%), dan 84 positif (2,5%). Artinya dari setiap 40 komentar, kira-kira hanya satu yang membela atau mendukung Raffi. Jalur B (akun Raffi sendiri) berisi 514 teks, dengan 78,0% negatif dan 8,2% positif.
@@@ 156
### Per fase

Fase pra 22-28 Oktober, puncak 29 Oktober-2 November, dan pasca 3-14 November (termasuk temuan ICW soal kontrak Rp14,7 miliar). Perbedaan antarfase diuji dengan chi-square.
@@@ 158
Fase pra hanya punya 30 teks, jadi yang bisa dibandingkan hanya puncak dan pasca. Negatif naik dari 63,1% di fase puncak ke 69,3% di fase pasca (p = 0,0002), sedangkan positif tetap kecil (2,3% dan 2,7%). Jadi setelah klarifikasi Raffi, sikap warganet justru makin negatif.
@@@ 160
Pada 29 Oktober netralnya 83,3%, karena yang diejek waktu itu peserta yang mengaku dibayar. Mulai 30-31 Oktober sasaran pindah ke Raffi, dan 31 Oktober (hari klarifikasi) punya teks terbanyak (554). Negatif tertinggi ada di 9-11 November setelah temuan ICW (74,5-76,9%). Positif tidak pernah lebih dari 9%.
@@@ 161
### Per platform
@@@ 163
Perbedaan antarplatform signifikan (p sekitar 9 × 10⁻¹⁸). TikTok paling negatif (76,0%) sekaligus paling positif (6,1%). Instagram dan X paling banyak netral (sekitar 36%) karena banyak komentar yang mengejek mahasiswa bayaran atau pemerintah tanpa menyebut Raffi.
@@@ 164
### Per aspek
@@@ 166
Aspek paling negatif adalah jabatan utusan khusus (80,1%), kontrak Rp14,7 miliar (77,5%), dan klarifikasi (76,6%). Aspek mahasewa paling rendah (40,3%) karena komentarnya lebih sering mengejek peserta. Di fase pasca, kontrak Rp14,7 miliar naik dari 1,9% ke 42,9% aspek yang dibahas, sedangkan mahasewa turun dari 29,1% ke 4,1%.
@@@ 167
### Sub-kategori

Teks positif dibagi jadi membela (dengan argumen), simpati, dan dukungan.
@@@ 169
Dari 84 teks positif, 42 membela, 22 dukungan, dan 16 simpati. Argumennya berulang: Raffi hanya diundang, dan kontraknya kerja sama biasa. Teks negatif kebanyakan kritik dengan alasan (890) dan sindiran (719), sedangkan hinaan kasar 216 dan ajakan boikot 276.
@@@ 170
### Akun Raffi (jalur B)

Dugaan awal kami, komentar di akun Raffi akan jauh lebih positif karena biasanya diisi pengikutnya.
@@@ 172
Dugaan itu salah. Di akun Raffi, 78,0% komentar negatif, lebih tinggi dari Instagram jalur A (62,7%, p < 0,0001). Positifnya memang lebih banyak (8,2% dan 1,7%), tapi hanya 42 teks. Kelihatannya warganet sengaja datang ke akun Raffi untuk mengkritik langsung. Di fase pasca, 246 dari 298 komentar jalur B negatif (82,6%).
@@@ 173
### Buzzer

Teks yang ditandai buzzer tidak ikut di angka di atas. Sel berikut melihat sikap teks-teks itu.
@@@ 175
Dari 14 buzzer, 12 negatif dan 2 positif. Banyak yang memakai template yang sama, misalnya "KAMI MENDUKUNG PENUH RAFFI AHMAD DKK DIPENJARAKAN". Karena sudah dikeluarkan, buzzer tidak ikut menaikkan angka negatif 66,2%.
@@@ 176
### Ditimbang like

Proporsi sentimen juga kami hitung dengan bobot 1 + jumlah like. Angka ini hanya pelengkap karena like juga dipengaruhi jam unggah dan posisi komentar.
@@@ 178
Kalau ditimbang like, negatif hampir sama (65,1%), tapi positif turun dari 2,5% ke 0,2%. Median like komentar positif hanya 2, sedangkan negatif 7. Jadi komentar pembela Raffi bukan hanya sedikit, tapi juga jarang disetujui warganet lain.
@@@ 179
### Ringkasan bagian 8

Yang membela Raffi ada, tapi sangat sedikit: 2,5% komentar, atau 0,2% kalau ditimbang like. Sikap negatif naik setelah klarifikasi (63,1% ke 69,3%) dan memuncak setelah temuan ICW. Topiknya bergeser dari mahasiswa bayaran ke kontrak Rp14,7 miliar, dan akun Raffi sendiri juga didominasi komentar negatif (78,0%).

Keterbatasannya, angka ini dari sampel komentar yang kami scrape, bukan seluruh warganet, dan fase pra terlalu sedikit untuk dibandingkan. Kappa penilai di teks ambigu hanya 0,286, kebanyakan di batas negatif-netral, jadi persentase negatif bisa bergeser beberapa poin. Kesimpulan bahwa positif sangat kecil tetap sama, karena kelas positif punya kesepakatan paling tinggi (kappa 0,581).
@@@ 180
## 9. Demo prediksi

Model final (IndoBERT, teks + judul, Skenario 5) memprediksi enam komentar baru yang tidak ada di dataset. Preprocessing-nya sama dengan `teks_bert` dan `judul_bert` di bagian 2.
@@@ 182
Ganti isi `teks` dan `judul` di sel berikut untuk mencoba komentar lain.
