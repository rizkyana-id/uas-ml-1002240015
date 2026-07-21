import pandas as pd
import os

# ANSI Colors
CYAN = '\033[96m'
GREEN = '\033[92m'
YELLOW = '\033[93m'
BOLD = '\033[1m'
RESET = '\033[0m'

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'shipping.csv')
    
    print(f"\n{CYAN}{BOLD}📂 Memuat data dari: {RESET}{data_path} ...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"{YELLOW}⚠️ Error: Dataset tidak ditemukan. Harap unduh terlebih dahulu.{RESET}")
        return
        
    print(f"\n{GREEN}{BOLD}" + "="*50)
    print("📊 INFORMASI DATASET (SHIPPING E-COMMERCE)")
    print("="*50 + f"{RESET}")
    
    print(f"📦 {BOLD}Jumlah baris{RESET} : {df.shape[0]:,}")
    print(f"🗂️  {BOLD}Jumlah kolom{RESET} : {df.shape[1]}")
    
    print(f"\n{CYAN}--- Tipe Data Kolom ---{RESET}")
    print(df.dtypes)
    
    print(f"\n{CYAN}--- Jumlah Nilai Hilang Per Kolom ---{RESET}")
    missing = df.isna().sum()
    print(missing)
    print(f"\n{GREEN}✅ Proses Load Data Selesai.{RESET}\n")

if __name__ == "__main__":
    main()
