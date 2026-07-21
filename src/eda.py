import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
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
    reports_dir = os.path.join(project_dir, 'reports')
    os.makedirs(reports_dir, exist_ok=True)
    
    df = pd.read_csv(data_path)
    
    print(f"\n{CYAN}{BOLD}=================================================={RESET}")
    print(f"{CYAN}{BOLD}          📈 EKSPLORASI DATA (EDA) AKTIF{RESET}")
    print(f"{CYAN}{BOLD}=================================================={RESET}")
    
    print(f"\n{YELLOW}1. Jumlah Nilai Hilang:{RESET}")
    print(df.isna().sum())
    
    print(f"\n{YELLOW}2. Deskripsi Statistik (Cuplikan):{RESET}")
    print(df.describe().round(2).head(5))
    
    print(f"\n{YELLOW}3. Distribusi Target (Keterlambatan):{RESET}")
    dist = df['Reached.on.Time_Y.N'].value_counts(normalize=True) * 100
    print(f"   Terlambat (1)    : {dist[1]:.2f}%")
    print(f"   Tepat Waktu (0)  : {dist[0]:.2f}%")
    
    print(f"\n{YELLOW}4. Jumlah Data Duplikat:{RESET} {df.duplicated().sum()}")
    
    # Visualizations
    plt.figure(figsize=(8, 6))
    ax = sns.countplot(data=df, x='Reached.on.Time_Y.N', hue='Reached.on.Time_Y.N', palette='Set2', legend=False)
    plt.title('Distribusi Target: Keterlambatan Pengiriman\n(0 = Tepat Waktu, 1 = Terlambat)')
    plt.xlabel('Status Pengiriman')
    plt.ylabel('Jumlah Paket')
    total = len(df)
    for p in ax.patches:
        percentage = f'{100 * p.get_height() / total:.1f}%'
        x = p.get_x() + p.get_width() / 2 - 0.05
        y = p.get_height() + 50
        ax.annotate(percentage, (x, y), size=12)
    plt.savefig(os.path.join(reports_dir, '01_target_distribution.png'))
    plt.close()
    
    plt.figure(figsize=(10, 6))
    missing_data = df.isna().sum()
    sns.barplot(x=missing_data.index, y=missing_data.values, hue=missing_data.index, palette='viridis', legend=False)
    plt.title('Jumlah Nilai Hilang per Kolom')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Jumlah Missing Value')
    
    if missing_data.max() == 0:
        plt.ylim(0, 100)
        plt.text(len(missing_data)/2 - 0.5, 50, "Data 100% Bersih\n(0 Missing Values)", 
                 ha='center', va='center', fontsize=20, color='green', alpha=0.5, weight='bold')
                 
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, '02_missing_values.png'))
    plt.close()
    
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=['ID'], errors='ignore')
    corr = numeric_df.corr()
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Heatmap Korelasi Fitur Numerik dengan Target')
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, '03_correlation_heatmap.png'))
    plt.close()

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=df, x='Reached.on.Time_Y.N', y='Discount_offered', hue='Reached.on.Time_Y.N', palette='Set3', legend=False)
    plt.title('Distribusi Diskon Berdasarkan Status Pengiriman')
    plt.xlabel('Status Pengiriman (0=Tepat, 1=Terlambat)')
    plt.ylabel('Diskon yang Ditawarkan')
    plt.savefig(os.path.join(reports_dir, '04_discount_vs_target.png'))
    plt.close()
    
    print(f"\n{GREEN}✅ [SUKSES] Seluruh grafik EDA telah di-generate dan disimpan ke direktori 'reports/'.{RESET}\n")

if __name__ == "__main__":
    main()
