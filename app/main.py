import os
import joblib
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd

# Konfigurasi Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Variable global untuk menyimpan model
model_pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Dijalankan saat startup
    global model_pipeline
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model.joblib')
    try:
        model_pipeline = joblib.load(model_path)
        logger.info(f"Model berhasil dimuat dari {model_path}")
    except Exception as e:
        logger.error(f"Gagal memuat model: {str(e)}")
        model_pipeline = None
    yield
    # Dijalankan saat shutdown
    model_pipeline = None
    logger.info("Aplikasi dihentikan, model dikosongkan.")

app = FastAPI(
    title="API Prediksi Keterlambatan Pengiriman",
    description="API untuk memprediksi apakah suatu paket akan terlambat atau tepat waktu.",
    version="1.0.0",
    lifespan=lifespan
)

# Skema Input (Pydantic Validation)
class PredictionRequest(BaseModel):
    Warehouse_block: str = Field(..., pattern="^(A|B|C|D|F)$", description="Blok gudang (A/B/C/D/F)")
    Mode_of_Shipment: str = Field(..., pattern="^(Flight|Ship|Road)$", description="Moda pengiriman")
    Customer_care_calls: int = Field(..., ge=1, le=10, description="Jumlah panggilan ke customer care (1-10)")
    Customer_rating: int = Field(..., ge=1, le=5, description="Rating dari pelanggan (1-5)")
    Cost_of_the_Product: int = Field(..., ge=1, le=1000, description="Harga produk dalam satuan USD")
    Prior_purchases: int = Field(..., ge=1, le=20, description="Jumlah pembelian sebelumnya")
    Product_importance: str = Field(..., pattern="^(low|medium|high)$", description="Tingkat kepentingan produk")
    Gender: str = Field(..., pattern="^(F|M)$", description="Jenis kelamin pelanggan")
    Discount_offered: int = Field(..., ge=0, le=100, description="Diskon yang diberikan dalam persen (0-100)")
    Weight_in_gms: int = Field(..., ge=1, description="Berat barang dalam gram")

# Skema Output
class PredictionResponse(BaseModel):
    prediction: str
    probability: float

@app.get("/")
def read_root():
    return {
        "nama_layanan": "API Prediksi Keterlambatan Paket",
        "versi": "1.0.0",
        "deskripsi": "Gunakan endpoint POST /predict-keterlambatan untuk melakukan prediksi."
    }

@app.get("/health")
def health_check():
    if model_pipeline is not None:
        return {"status": "sehat", "model_termuat": True}
    else:
        # FastAPI secara default return 200 kecuali HTTP Exception di raise, 
        # Kita kembalikan 500/503 jika model tidak ada
        raise HTTPException(status_code=503, detail="Model belum termuat atau gagal dimuat")

@app.post("/predict-keterlambatan", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model belum siap")
    
    try:
        # Ubah input menjadi DataFrame (sesuai format sklearn pipeline)
        input_data = pd.DataFrame([request.model_dump()])
        
        # Lakukan prediksi
        pred_class = model_pipeline.predict(input_data)[0]
        pred_proba = model_pipeline.predict_proba(input_data)[0]
        
        probability = float(pred_proba[1]) # Probabilitas untuk kelas 1 (terlambat)
        label = "terlambat" if pred_class == 1 else "tepat_waktu"
        
        logger.info(f"Prediksi berhasil: {label} (Keyakinan: {probability:.2f}) | Input: {request.model_dump()}")
        
        return PredictionResponse(
            prediction=label,
            probability=probability
        )
    except Exception as e:
        logger.error(f"Error saat prediksi: {str(e)}")
        raise HTTPException(status_code=500, detail="Terjadi kesalahan internal saat prediksi")
