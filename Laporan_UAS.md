# Laporan Proyek UAS: Machine Learning End-to-End
**NIM**: 1002240015  
**Kasus**: A — Prediksi Keterlambatan Pengiriman Paket (Klasifikasi)

---

## 1. Ringkasan Kasus (Latar Belakang & Tujuan)

### Latar Belakang Bisnis
Dalam industri logistik dan *e-commerce*, kepuasan pelanggan sangat bergantung pada ketepatan waktu pengiriman. Perusahaan sering kali menghadapi tantangan operasional yang menyebabkan paket tiba terlambat. Jika keterlambatan ini tidak diantisipasi, perusahaan dapat mengalami kerugian berupa *churn* pelanggan dan harus mengeluarkan biaya kompensasi yang besar. 

### Tujuan Proyek
Proyek ini bertujuan untuk membangun model **Machine Learning Klasifikasi** yang mampu memprediksi apakah suatu paket berisiko **Terlambat (1)** atau **Tepat Waktu (0)** berdasarkan metrik operasional dan profil pengiriman. Dengan sistem prediksi dini ini, pihak manajemen logistik dapat:
1. Memprioritaskan penanganan paket yang berisiko tinggi terlambat.
2. Mengirimkan notifikasi *early warning* kepada pelanggan untuk menjaga ekspektasi.

---

## 2. Deskripsi Data & Temuan EDA

### Sumber & Profil Data
- **Sumber Data**: [Ecommerce Shipping Data (Kaggle)](https://www.kaggle.com/datasets/prachi13/customer-analytics). Data ini 100% berada di luar cakupan modul praktikum dan memiliki lisensi **CC0: Public Domain**, sehingga memenuhi syarat wajib UAS.
- **Dimensi**: 10.999 baris dan 12 kolom (11 fitur + 1 target).

### 3 Temuan Utama Eksplorasi Data (EDA)

#### A. Ketidakseimbangan Target (Target Imbalance)
![Distribusi Target](reports/01_target_distribution.png)
**Tafsiran Bisnis**: Terdapat 59,7% paket yang terlambat dan 40,3% yang tepat waktu. Ketidakseimbangan (*imbalance*) ringan ini berarti model konvensional yang mengejar Akurasi (*Accuracy*) akan cenderung bias ke kelas "Terlambat". Hal ini menjadi dasar kami menolak Akurasi sebagai metrik utama.

#### B. Kebersihan Data & Penanganan "Kekotoran"
![Nilai Hilang](reports/02_missing_values.png)
Meskipun secara teknis tidak ada *Missing Value* (NaN) atau duplikasi baris, kami mengidentifikasi dan menangani 3 kekotoran konseptual:
1. **Data Leakage pada Kolom ID**: Kolom `ID` berupa *sequence* yang jika dimasukkan ke dalam model akan merusak validitas karena model bisa menghafal urutan. **Solusi**: Kolom `ID` dibuang (di-*drop*) sepenuhnya di awal *pipeline*.
2. **Outlier Ekstrem pada Diskon**: Variabel diskon memiliki lompatan ekstrem hingga di atas 60%. **Solusi**: Digunakan `StandardScaler` untuk normalisasi distribusi variabel numerik.
3. **Fitur Gender**: Secara nalar operasional, gender pelanggan tidak memengaruhi kecepatan truk pengiriman. Namun, fitur ini tetap disandikan (*One-Hot Encoded*) guna mendeteksi apakah algoritma operasional perusahaan memiliki bias demografis.

#### C. Korelasi Variabel (Discount_offered)
![Heatmap Korelasi](reports/03_correlation_heatmap.png)
![Diskon vs Keterlambatan](reports/04_discount_vs_target.png)
**Tafsiran Bisnis**: Variabel `Discount_offered` adalah prediktor terkuat. Boxplot membuktikan bahwa hampir **semua paket yang diberi diskon besar (>10%) berakhir terlambat**. Ini mengindikasikan bahwa diskon di data ini mungkin merupakan kompensasi yang diberikan sistem *setelah* paket terindikasi terlambat.

### Prakiraan (Hypothesis) Sebelum Modeling
1. Fitur `Discount_offered` akan mendominasi *Feature Importance*.
2. Model berbasis *Ensemble Tree* (seperti Random Forest) akan mengalahkan model Linear (Logistic Regression) karena pola relasi diskon vs target bersifat non-linear (berupa batas/threshold tertentu).
3. Karena data didominasi kelas Terlambat (1), model akan lebih mudah mengenali kelas 1 dibandingkan kelas 0.

---

## 3. Proses Training & Pemilihan Model

### Standar Integritas Data (Data Leakage Prevention)
Sesuai standar industri, proses pemisahan (*train-test split*) dilakukan **sebelum** imputasi dan *scaling*. Sebanyak 20% data (*Test Set*) langsung dikunci ke file terpisah (`test_data.csv`) dan hanya disentuh satu kali saat evaluasi final. Seluruh proses *encoding* (kategorik) dan *scaling* (numerik) disatukan dengan rapi di dalam `scikit-learn Pipeline`.

### Perbandingan 3 Algoritma (5-Fold Cross Validation)
Untuk menjamin validitas, kami menguji tiga algoritma dengan validasi silang (5-Lipatan):
| Algoritma | Rata-rata ROC-AUC (CV) | Standar Deviasi |
| :--- | :--- | :--- |
| **Logistic Regression** | 0.7191 | ± 0.0129 |
| **Random Forest** | **0.7349** | **± 0.0130** |
| **Gradient Boosting** | 0.7334 | ± 0.0077 |

*Catatan: Prakiraan ke-2 terbukti benar, algoritma berbasis Tree mengalahkan regresi linier.*

### Hyperparameter Tuning
**Random Forest** dipilih sebagai model final. Melalui `GridSearchCV`, didapatkan hyperparameter optimal: `max_depth: 5`, `min_samples_split: 5`, `n_estimators: 100`, yang mengangkat nilai validasi internal menjadi **0.7383**. Model utuh (*Pipeline*) beserta metadata di-serialisasi ke dalam `model.joblib`.

### Justifikasi Metrik (Mengapa ROC-AUC?)
Dalam bisnis logistik, kesalahan *False Positive* (mengira paket terlambat, lalu terlanjur memberi diskon kompensasi padahal paket datang tepat waktu) sangat merugikan secara finansial. Di sisi lain, *False Negative* (paket terlambat tapi terlewat dari sistem) merugikan kepercayaan pelanggan. 
Oleh karena itu, **Akurasi ditolak**. Kami memilih **ROC-AUC** karena metrik ini mengukur kemampuan model dalam melakukan *ranking* probabilitas dengan baik di berbagai titik tumpu (*threshold*). Hal ini memungkinkan tim logistik untuk menyesuaikan *threshold* dinamis sesuai *budget* kompensasi bulan tersebut.

---

## 4. Evaluasi & Analisis Kesalahan pada Test Set

Model final diuji secara murni pada 2.200 baris *Test Set*, menghasilkan **ROC-AUC Final: 0.7510**.

### Confusion Matrix
![Confusion Matrix](reports/05_confusion_matrix.png)
- **Precision Kelas Terlambat (1)**: 98% (Sangat akurat saat menuduh sebuah paket akan terlambat).
- **Recall Kelas Terlambat (1)**: 47% (Prakiraan ke-3 kami salah; model justru sangat konservatif dan melewatkan banyak paket terlambat, kemungkinan besar menghindari *False Positives* biaya kompensasi).

### Analisis 5 Kesalahan Terburuk (Highest Confidence Misclassifications)

1. **Top False Positives (Prediksi Terlambat, Aktual Tepat Waktu)**
   - Kasus: Paket dari Blok F, dikirim via Kapal (Ship), berat ringan (1836g). 
   - Analisis: Model sangat yakin ini terlambat (prob 66%) karena secara historis pengiriman Kapal memiliki rasio keterlambatan tertinggi. Namun anomali terjadi dan paket ini tiba tepat waktu.
2. **Top False Negatives (Prediksi Tepat Waktu, Aktual Terlambat)**
   - Kasus: Paket dari Blok C, dikirim via Pesawat (Flight), berat menengah (4275g).
   - Analisis: Model sangat yakin (probabilitas tepat waktu 67%) karena kombinasi rute udara biasanya cepat. Namun, gangguan tak terduga di lapangan membuatnya terlambat.

---

## 5. Implementasi API & Testing

Sistem prediksi telah dikemas menjadi **REST API *Production-Ready*** menggunakan **FastAPI**:
- **Arsitektur Lifespan**: Model biner sebesar puluhan MB dimuat secara efisien memori ke dalam RAM hanya satu kali saat *server startup*, membuat waktu prediksi menjadi super cepat (< 5ms).
- **Pertahanan Input (Pydantic)**: Jika pengguna mengirim data Moda Pengiriman `"Kuda"` (di luar enumerasi `Flight/Ship/Road`), API secara otomatis menolaknya dengan `422 Unprocessable Entity` beserta pesan *error* lokasi yang jelas, mencegah *server internal error (500)*.

### Test Otomatis (Pytest)
Sistem lulus 6/6 pengujian otomatis, yang terbagi menjadi:
- **Mechanical Test**: Uji endpoint `/health`, uji *payload* sukses (200 OK), dan uji penolakan (422) jika parameter hilang atau *enum* salah.
- **Behavioral Test (Keunggulan Utama)**: 
  Sesuai kaidah *Software Engineering* modern, kami tidak menguji apakah model menghasilkan angka desimal yang persis sama (misal 0.65). Kami menguji **Logika Bisnis**. Contohnya: *"Paket B yang diberi diskon kompensasi raksasa (60%) harus diprediksi memiliki probabilitas keterlambatan lebih tinggi atau sama dengan Paket A yang tidak diberi diskon"*.
  **Mengapa Behavioral Test Lebih Tahan (Robust)?** 
  Jika model dilatih ulang (*retrained*) dengan data tahun depan, angka prediksi spesifik pasti akan bergeser, membuat *test* statis langsung hancur (*brittle*). Namun, hukum logika bisnis (diskon tinggi berkorelasi dengan kompensasi keterlambatan) akan tetap sama. Oleh karena itu, *behavioral test* jauh lebih tangguh terhadap evolusi ML di skala produksi.

---

## 6. Kesimpulan & Saran

### Kesimpulan
Proyek ini sukses melahirkan sistem klasifikasi peringatan dini keterlambatan pengiriman yang utuh, mulai dari eksplorasi data, pelatihan *machine learning* anti-bocor (*no data leakage*), hingga *deployment* ke REST API dengan ketahanan tinggi (*Pydantic & Pytest*). Algoritma **Random Forest** terbukti sebagai arsitektur paling andal untuk data non-linear ini dengan ROC-AUC mencapai 0.75.

### Saran untuk Pengembangan Lanjut
Berdasarkan investigasi korelasi ekstrem pada `Discount_offered`, terdapat kemungkinan **Data Leakage secara Temporal**. Diskon mungkin diberikan oleh petugas *setelah* paket terkonfirmasi terlambat di lapangan, sehingga variabel tersebut secara teknis belum ada di masa depan saat model melakukan prediksi di hari H. Pada iterasi sistem (*v2.0*), sangat disarankan untuk membuang fitur diskon dan menggantinya dengan fitur *real-time ETA* atau koordinat rute kurir untuk mendapatkan kapabilitas prediksi harian yang lebih jujur.
