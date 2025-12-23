"""
Gradient Boosting Regression - Fiyat Tahmini
Scikit-learn ile Gradient Boosting modeli
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import joblib

def load_data():
    """Veriyi yükle"""
    base_dir = Path(__file__).parent.parent
    data_path = base_dir / "data" / "processed" / "housing_from_kafka.csv"
    
    if not data_path.exists():
        data_path = base_dir / "data" / "raw" / "housing.csv"
    
    if not data_path.exists():
        raise FileNotFoundError("Veri dosyası bulunamadı!")
    
    df = pd.read_csv(data_path)
    print(f"✓ Veri yüklendi: {df.shape}")
    return df

def prepare_features(df):
    """Özellik hazırlama"""
    print("\n" + "="*70)
    print("ÖZELLİK HAZIRLAMA")
    print("="*70)
    
    df = df.copy()
    
    # Eksik değerleri doldur
    numeric_cols = ['longitude', 'latitude', 'housing_median_age', 
                    'total_rooms', 'total_bedrooms', 'population', 
                    'households', 'median_income']
    
    for col in numeric_cols:
        if col in df.columns:
            mean_value = df[col].mean()
            if not np.isnan(mean_value):
                df[col] = df[col].fillna(mean_value)
                print(f"  ✓ {col} eksik değerleri dolduruldu: {mean_value:.2f}")
    
    # Kategorik değişken işleme (ocean_proximity)
    if 'ocean_proximity' in df.columns:
        le = LabelEncoder()
        df['ocean_proximity_encoded'] = le.fit_transform(df['ocean_proximity'])
        print(f"  ✓ ocean_proximity kategorik değişkene çevrildi")
    
    # Yeni özellikler oluştur
    if 'total_rooms' in df.columns and 'households' in df.columns:
        df['rooms_per_household'] = df['total_rooms'] / df['households']
        print(f"  ✓ rooms_per_household özelliği oluşturuldu")
    
    if 'total_bedrooms' in df.columns and 'total_rooms' in df.columns:
        df['bedrooms_per_room'] = df['total_bedrooms'] / df['total_rooms']
        print(f"  ✓ bedrooms_per_room özelliği oluşturuldu")
    
    if 'population' in df.columns and 'households' in df.columns:
        df['population_per_household'] = df['population'] / df['households']
        print(f"  ✓ population_per_household özelliği oluşturuldu")
    
    # Özellik sütunlarını seç
    feature_cols = [col for col in numeric_cols if col in df.columns]
    if 'ocean_proximity_encoded' in df.columns:
        feature_cols.append('ocean_proximity_encoded')
    if 'rooms_per_household' in df.columns:
        feature_cols.append('rooms_per_household')
    if 'bedrooms_per_room' in df.columns:
        feature_cols.append('bedrooms_per_room')
    if 'population_per_household' in df.columns:
        feature_cols.append('population_per_household')
    
    print(f"\n📋 Kullanılacak özellikler ({len(feature_cols)} adet):")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i}. {col}")
    
    X = df[feature_cols]
    y = df['median_house_value']
    
    return X, y, feature_cols

def train_model(X, y):
    """Gradient Boosting modelini eğit"""
    print("\n" + "="*70)
    print("MODEL EĞİTİMİ")
    print("="*70)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\n📊 Veri bölünmesi:")
    print(f"  Eğitim seti: {len(X_train):,} kayıt")
    print(f"  Test seti: {len(X_test):,} kayıt")
    
    # Gradient Boosting Regressor
    print(f"\n🤖 Gradient Boosting modeli eğitiliyor...")
    print(f"  (Bu işlem birkaç dakika sürebilir)")
    
    model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        verbose=1
    )
    
    # Model eğitimi
    model.fit(X_train, y_train)
    print(f"✓ Model eğitimi tamamlandı!")
    
    # Tahminler
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    return model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred

def evaluate_model(y_train, y_test, y_train_pred, y_test_pred):
    """Model performansını değerlendir"""
    print("\n" + "="*70)
    print("MODEL PERFORMANS DEĞERLENDİRMESİ")
    print("="*70)
    
    # Eğitim seti metrikleri
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    
    # Test seti metrikleri
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print(f"\n📊 EĞİTİM SETİ METRİKLERİ:")
    print(f"  RMSE (Root Mean Squared Error): ${train_rmse:,.2f}")
    print(f"  MAE (Mean Absolute Error): ${train_mae:,.2f}")
    print(f"  R² (R-squared): {train_r2:.4f}")
    
    print(f"\n📊 TEST SETİ METRİKLERİ:")
    print(f"  RMSE (Root Mean Squared Error): ${test_rmse:,.2f}")
    print(f"  MAE (Mean Absolute Error): ${test_mae:,.2f}")
    print(f"  R² (R-squared): {test_r2:.4f}")
    
    # Sonuçları kaydet
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "model_performance.txt"
    
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("GRADIENT BOOSTING REGRESSION MODEL PERFORMANSI\n")
        f.write("="*70 + "\n\n")
        f.write("EĞİTİM SETİ METRİKLERİ:\n")
        f.write(f"  RMSE: ${train_rmse:,.2f}\n")
        f.write(f"  MAE: ${train_mae:,.2f}\n")
        f.write(f"  R²: {train_r2:.4f}\n")
        f.write("\nTEST SETİ METRİKLERİ:\n")
        f.write(f"  RMSE: ${test_rmse:,.2f}\n")
        f.write(f"  MAE: ${test_mae:,.2f}\n")
        f.write(f"  R²: {test_r2:.4f}\n")
        f.write("\n" + "="*70 + "\n")
    
    print(f"\n✓ Performans metrikleri kaydedildi: {results_path}")
    
    return {
        'train_rmse': train_rmse,
        'train_mae': train_mae,
        'train_r2': train_r2,
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2
    }

def save_model(model, feature_cols):
    """Modeli kaydet"""
    output_dir = Path(__file__).parent.parent / "results" / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "gradient_boosting_model.pkl"
    
    joblib.dump(model, model_path)
    print(f"✓ Model kaydedildi: {model_path}")
    
    # Özellik listesini de kaydet
    features_path = output_dir / "model_features.txt"
    with open(features_path, 'w', encoding='utf-8') as f:
        for i, col in enumerate(feature_cols, 1):
            f.write(f"{i}. {col}\n")
    print(f"✓ Özellik listesi kaydedildi: {features_path}")

if __name__ == "__main__":
    print("="*70)
    print("GRADIENT BOOSTING REGRESSION - FİYAT TAHMİNİ")
    print("="*70)
    
    # Veriyi yükle
    df = load_data()
    
    # Özellik hazırlama
    X, y, feature_cols = prepare_features(df)
    
    # Model eğitimi
    model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred = train_model(X, y)
    
    # Model değerlendirmesi
    metrics = evaluate_model(y_train, y_test, y_train_pred, y_test_pred)
    
    # Modeli kaydet
    save_model(model, feature_cols)
    
    print("\n" + "="*70)
    print("✓ GRADIENT BOOSTING REGRESSION TAMAMLANDI!")
    print("="*70)
    print("\nSonraki adım: Özellik önem analizi")


