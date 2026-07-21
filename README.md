# UAS Machine Learning End-to-End

NIM: 1002240015
Kasus: A — Klasifikasi (Prediksi Keterlambatan Pengiriman Paket)

## Deskripsi Masalah
Perusahaan logistik ingin menandai paket yang berisiko terlambat agar bisa diprioritaskan. Proyek ini bertujuan untuk membangun model machine learning yang dapat memprediksi keterlambatan pengiriman paket (label biner: tepat_waktu / terlambat). Tantangan utamanya adalah kelas target yang tidak seimbang, dan kita perlu memilih threshold berdasarkan pertimbangan bisnis.

## Sumber & Lisensi Data
- **Sumber Data**: [Ecommerce Shipping Data](https://www.kaggle.com/datasets/prachi13/customer-analytics)
- **Lisensi**: CC0: Public Domain
- Dataset berisi sekitar 10.999 baris data pengiriman e-commerce.

## Penjelasan `.gitignore`
Folder `data/` dan `models/` tidak di-commit ke dalam repository agar repositori tidak menjadi bengkak karena file binary besar atau dataset. Penguji dapat memproduksi ulang isinya dengan menjalankan script `load_data.py` (untuk mengunduh/memuat data awal) dan `src/train.py` (untuk menghasilkan kembali artefak `.joblib` di folder `models/`).

## Penjelasan Versi Dependensi
File `requirements-api.txt` menggunakan versi yang di-pin persis untuk menjamin stabilitas environment produksi (serving). Lingkungan serving memerlukan versi terkunci agar tidak terjadi masalah ketidakcocokan dependensi saat API di-deploy (misalnya FastAPI atau Pydantic berbeda versi). Sebaliknya, `requirements.txt` untuk training dapat lebih fleksibel selama model dapat dilatih dengan benar.

## Langkah Menjalankan Proyek dari Nol

1. **Clone Repository**
   ```bash
   git clone https://github.com/rizkyana-id/uas-ml-1002240015.git
   cd uas-ml-1002240015
   ```

2. **Buat dan Aktifkan Virtual Environment**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Untuk Linux/Mac
   # .venv\Scripts\activate   # Untuk Windows
   ```

3. **Install Dependensi Training**
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan Script Load Data**
   Pastikan Anda sudah meletakkan file `shipping.csv` di folder `data/` atau script ini membacanya jika sudah diunduh.
   ```bash
   python src/load_data.py
   ```

5. **Jalankan Exploratory Data Analysis (EDA)**
   ```bash
   python src/eda.py
   ```
   Grafik akan disimpan di folder `reports/`.

6. **Latih dan Evaluasi Model**
   ```bash
   python src/train.py
   python src/evaluate.py
   ```
   Artefak model akan disimpan di `models/`.

7. **Jalankan REST API (Serving)**
   Install dependensi API terlebih dahulu:
   ```bash
   pip install -r requirements-api.txt
   ```
   Jalankan server:
   ```bash
   uvicorn app.main:app --reload
   ```

8. **Contoh Pemanggilan API via cURL**
   - **Request Berhasil**:
     ```bash
     curl -X POST "http://127.0.0.1:8000/predict-keterlambatan" -H "Content-Type: application/json" -d '{"Warehouse_block": "F", "Mode_of_Shipment": "Flight", "Customer_care_calls": 4, "Customer_rating": 3, "Cost_of_the_Product": 177, "Prior_purchases": 3, "Product_importance": "low", "Gender": "F", "Discount_offered": 44, "Weight_in_gms": 1233}'
     ```
     **Respons (200 OK)**:
     ```json
     {"prediction": "terlambat", "probability": 0.85}
     ```

   - **Request Tidak Valid (422)**:
     ```bash
     curl -X POST "http://127.0.0.1:8000/predict-keterlambatan" -H "Content-Type: application/json" -d '{"Warehouse_block": "Z"}'
     ```
     **Respons (422 Unprocessable Entity)**:
     ```json
     {"detail":[{"type":"missing","loc":["body","Mode_of_Shipment"],"msg":"Field required","input":{"Warehouse_block":"Z"}}]}
     ```

9. **Jalankan Test Otomatis**
   ```bash
   python -m pytest tests/ -v
   ```
