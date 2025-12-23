"""
Veri İndirme ve Yükleme Scripti
Chapter 6 - House Price Dataset
"""

import pandas as pd
import numpy as np
import os
import requests
from pathlib import Path

# Klasör yapısını oluştur
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

def download_house_price_data():
    """
    House Price veri setini indirir.
    Eğer GitHub'dan indirilemezse, örnek veri oluşturur.
    """
    print("="*70)
    print("VERİ SETİ İNDİRME VE HAZIRLAMA")
    print("="*70)
    print("\nVeri seti indiriliyor...")
    
    # GitHub'dan veri indirme denemesi
    github_urls = [
        "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
        "https://raw.githubusercontent.com/PacktPublishing/Hands-On-Big-Data-Modeling/master/Chapter06/housing.csv"
    ]
    
    data_file = DATA_DIR / "housing.csv"
    
    for url in github_urls:
        try:
            print(f"\nİndiriliyor: {url}")
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                with open(data_file, 'wb') as f:
                    f.write(response.content)
                print(f"✓ Veri başarıyla indirildi: {data_file}")
                return data_file
        except Exception as e:
            print(f"✗ İndirme başarısız: {e}")
            continue
    
    # Eğer indirilemezse, örnek veri oluştur
    print("\n⚠ GitHub'dan indirilemedi, örnek veri oluşturuluyor...")
    return create_sample_data()

def create_sample_data():
    """Örnek ev fiyat verisi oluşturur"""
    np.random.seed(42)
    n_samples = 20000
    
    print(f"\nÖrnek veri oluşturuluyor ({n_samples} kayıt)...")
    
    data = {
        'longitude': np.random.uniform(-124.0, -114.0, n_samples),
        'latitude': np.random.uniform(32.5, 42.0, n_samples),
        'housing_median_age': np.random.randint(1, 53, n_samples),
        'total_rooms': np.random.randint(2, 4000, n_samples),
        'total_bedrooms': np.random.randint(1, 1000, n_samples),
        'population': np.random.randint(3, 5000, n_samples),
        'households': np.random.randint(1, 2000, n_samples),
        'median_income': np.random.uniform(0.5, 15.0, n_samples),
        'ocean_proximity': np.random.choice(['NEAR BAY', 'INLAND', 'NEAR OCEAN', 'ISLAND', '<1H OCEAN'], n_samples)
    }
    
    data['median_house_value'] = (
        data['median_income'] * 50000 +
        data['total_rooms'] * 1000 +
        data['housing_median_age'] * 500 -
        data['population'] * 50 +
        np.random.normal(0, 50000, n_samples)
    ).clip(15000, 500000)
    
    df = pd.DataFrame(data)
    data_file = DATA_DIR / "housing.csv"
    df.to_csv(data_file, index=False)
    print(f"✓ Örnek veri oluşturuldu: {data_file}")
    return data_file

def load_and_explore_data(file_path):
    """Veriyi yükler ve temel bilgileri gösterir"""
    print("\n" + "="*70)
    print("VERİ SETİ BİLGİLERİ")
    print("="*70)
    
    df = pd.read_csv(file_path)
    
    print(f"\n📊 Satır sayısı: {len(df):,}")
    print(f"📊 Sütun sayısı: {len(df.columns)}")
    print(f"\n📋 Sütunlar:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col}")
    
    print(f"\n🔍 Eksik değerler:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        for col, count in missing[missing > 0].items():
            print(f"  {col}: {count} eksik değer")
    else:
        print("  ✓ Eksik değer yok")
    
    print(f"\n📈 Veri tipleri:")
    for col, dtype in df.dtypes.items():
        print(f"  {col}: {dtype}")
    
    print(f"\n📊 Temel istatistikler:")
    print(df.describe())
    
    return df

if __name__ == "__main__":
    data_file = download_house_price_data()
    df = load_and_explore_data(data_file)
    
    print("\n" + "="*70)
    print("✓ VERİ HAZIRLAMA TAMAMLANDI!")
    print("="*70)
    print(f"\nVeri dosyası: {data_file}")
    print(f"Toplam kayıt: {len(df):,}")

