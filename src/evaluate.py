import pandas as pd
import numpy as np
import os
import joblib
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ANSI Colors
CYAN = '\033[96m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BOLD = '\033[1m'
RED = '\033[91m'
RESET = '\033[0m'

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    test_data_path = os.path.join(project_dir, 'data', 'test_data.csv')
    model_path = os.path.join(project_dir, 'models', 'model.joblib')
    reports_dir = os.path.join(project_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    print(f"\n{CYAN}{BOLD}=================================================={RESET}")
    print(f"{CYAN}{BOLD}        ⚖️  EVALUASI MODEL (TESTING FINAL){RESET}")
    print(f"{CYAN}{BOLD}=================================================={RESET}")
    
    if not os.path.exists(test_data_path) or not os.path.exists(model_path):
        print(f"{RED}⚠️ Error: Test data atau model tidak ditemukan. Jalankan train.py terlebih dahulu.{RESET}")
        return
        
    print(f"\n{YELLOW}>> Memuat model dan data test (Unseen Data)...{RESET}")
    df_test = pd.read_csv(test_data_path)
    X_test = df_test.drop(columns=['Reached.on.Time_Y.N'])
    y_test = df_test['Reached.on.Time_Y.N']
    
    pipeline = joblib.load(model_path)
    
    print(f"{YELLOW}>> Melakukan prediksi pada Test Set...{RESET}")
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    print(f"\n{GREEN}{BOLD}=== LAPORAN KLASIFIKASI ==={RESET}")
    print(classification_report(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"🎯 {BOLD}ROC AUC Score Akhir{RESET}: {GREEN}{roc_auc:.4f}{RESET}")
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix pada Test Set')
    plt.ylabel('Aktual')
    plt.xlabel('Prediksi')
    plt.savefig(os.path.join(reports_dir, '05_confusion_matrix.png'))
    plt.close()
    print(f"📊 {BOLD}Confusion Matrix{RESET} disimpan ke 'reports/05_confusion_matrix.png'")
    
    print(f"\n{RED}{BOLD}=== ANALISIS KESALAHAN TERBURUK ==={RESET}")
    df_test_results = df_test.copy()
    df_test_results['predicted_prob'] = y_proba
    df_test_results['predicted_class'] = y_pred
    
    fp = df_test_results[(df_test_results['Reached.on.Time_Y.N'] == 0) & (df_test_results['predicted_class'] == 1)]
    fp = fp.sort_values(by='predicted_prob', ascending=False)
    
    fn = df_test_results[(df_test_results['Reached.on.Time_Y.N'] == 1) & (df_test_results['predicted_class'] == 0)]
    fn = fn.sort_values(by='predicted_prob', ascending=True)
    
    print(f"\n{YELLOW}Top 3 False Positives{RESET} (Diprediksi Terlambat, padahal Tepat Waktu):")
    print(fp.head(3)[['Warehouse_block', 'Mode_of_Shipment', 'Cost_of_the_Product', 'Weight_in_gms', 'predicted_prob']])
    
    print(f"\n{YELLOW}Top 2 False Negatives{RESET} (Diprediksi Tepat Waktu, padahal Terlambat):")
    print(fn.head(2)[['Warehouse_block', 'Mode_of_Shipment', 'Cost_of_the_Product', 'Weight_in_gms', 'predicted_prob']])
    
    print(f"\n{GREEN}✅ [SUKSES] Evaluasi Selesai.{RESET}\n")

if __name__ == "__main__":
    main()
