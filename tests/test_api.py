from fastapi.testclient import TestClient
from app.main import app
import pytest

client = TestClient(app)

# Dummy valid payload
valid_payload = {
    "Warehouse_block": "F",
    "Mode_of_Shipment": "Flight",
    "Customer_care_calls": 4,
    "Customer_rating": 3,
    "Cost_of_the_Product": 177,
    "Prior_purchases": 3,
    "Product_importance": "low",
    "Gender": "F",
    "Discount_offered": 10,
    "Weight_in_gms": 1233
}

# --- TEST MEKANIS ---

def test_health_check():
    # Test 1: GET /health mengembalikan 200
    with TestClient(app) as client_with_lifespan:
        response = client_with_lifespan.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "sehat"

def test_predict_valid_input():
    # Test 2: Prediksi dengan input valid mengembalikan 200 & skema benar
    with TestClient(app) as client_with_lifespan:
        response = client_with_lifespan.post("/predict-keterlambatan", json=valid_payload)
        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert isinstance(data["probability"], float)

def test_predict_missing_field():
    # Test 3: Input dengan field hilang mengembalikan 422
    invalid_payload = valid_payload.copy()
    del invalid_payload["Mode_of_Shipment"]
    
    with TestClient(app) as client_with_lifespan:
        response = client_with_lifespan.post("/predict-keterlambatan", json=invalid_payload)
        assert response.status_code == 422

def test_predict_invalid_enum():
    # Test 4: Input dengan nilai enum tak dikenal mengembalikan 422
    invalid_payload = valid_payload.copy()
    invalid_payload["Warehouse_block"] = "Z" # Enum tak dikenal (seharusnya A, B, C, D, F)
    
    with TestClient(app) as client_with_lifespan:
        response = client_with_lifespan.post("/predict-keterlambatan", json=invalid_payload)
        assert response.status_code == 422

# --- BEHAVIORAL TESTS ---

def test_behavioral_high_discount():
    """
    Test Behavioral 1: 
    Paket dengan diskon yang sangat tinggi (>50%) secara historis di dataset ini (dan model yang baik) 
    cenderung diprediksi memiliki probabilitas terlambat (kelas 1) yang lebih tinggi dibandingkan 
    dengan diskon 0%, karena diskon sering diberikan sebagai kompensasi keterlambatan.
    """
    payload_no_discount = valid_payload.copy()
    payload_no_discount["Discount_offered"] = 0
    
    payload_high_discount = valid_payload.copy()
    payload_high_discount["Discount_offered"] = 60
    
    with TestClient(app) as client_with_lifespan:
        resp_no = client_with_lifespan.post("/predict-keterlambatan", json=payload_no_discount).json()
        resp_high = client_with_lifespan.post("/predict-keterlambatan", json=payload_high_discount).json()
        
        # Probabilitas terlambat pada diskon tinggi harusnya >= probabilitas terlambat tanpa diskon
        assert resp_high["probability"] >= resp_no["probability"], \
            "Model tidak logis: diskon kompensasi tinggi seharusnya menaikkan probabilitas terlambat."

def test_behavioral_weight():
    """
    Test Behavioral 2:
    Paket yang sama, namun dengan berat sangat berat (e.g. 7000g) vs sangat ringan (1000g).
    Model harus memperhatikan fitur Weight_in_gms sehingga probabilitas prediksi tidak persis sama 
    hingga 5 angka di belakang koma (menandakan model tidak mengabaikan fitur berat).
    """
    payload_light = valid_payload.copy()
    payload_light["Weight_in_gms"] = 1000
    
    payload_heavy = valid_payload.copy()
    payload_heavy["Weight_in_gms"] = 7000
    
    with TestClient(app) as client_with_lifespan:
        resp_light = client_with_lifespan.post("/predict-keterlambatan", json=payload_light).json()
        resp_heavy = client_with_lifespan.post("/predict-keterlambatan", json=payload_heavy).json()
        
        # Model seharusnya merespons perubahan berat secara logis (probabilitasnya berbeda)
        assert resp_light["probability"] != resp_heavy["probability"], \
            "Model tidak logis: mengabaikan perubahan ekstrem pada fitur berat (Weight_in_gms)."
