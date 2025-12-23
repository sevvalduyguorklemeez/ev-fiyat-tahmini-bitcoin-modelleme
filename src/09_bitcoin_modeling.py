"""
Bitcoin Data Points Modeling with Python
Bitcoin veri modelleme uygulaması
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import yfinance as yf
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

def download_bitcoin_data(symbol='BTC-USD', period='2y'):
    """
    Bitcoin verisini indir
    
    Args:
        symbol: Bitcoin sembolü (varsayılan: BTC-USD)
        period: Veri periyodu (1y, 2y, 5y, max)
    """
    print("="*70)
    print("BITCOIN VERİ İNDİRME")
    print("="*70)
    print(f"\nBitcoin verisi indiriliyor ({symbol}, {period})...")
    
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period)
        
        if df.empty:
            raise ValueError("Veri indirilemedi!")
        
        # Index'i sıfırla ve tarih sütunu ekle
        df = df.reset_index()
        
        # Sütun isimlerini kontrol et ve düzelt
        if 'Date' not in df.columns:
            if 'date' in df.columns:
                df.rename(columns={'date': 'Date'}, inplace=True)
            elif df.index.name:
                df.index.name = 'Date'
        
        # Sütun isimlerini standartlaştır (büyük harf)
        column_mapping = {
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume'
        }
        
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                df.rename(columns={old_col: new_col}, inplace=True)
        
        print(f"✓ Veri başarıyla indirildi: {len(df)} kayıt")
        print(f"  Tarih aralığı: {df['Date'].min()} - {df['Date'].max()}")
        
        return df
    
    except Exception as e:
        print(f"✗ Veri indirme hatası: {e}")
        print("⚠ Örnek veri oluşturuluyor...")
        return create_sample_bitcoin_data()

def create_sample_bitcoin_data(n_days=730):
    """Örnek Bitcoin verisi oluşturur"""
    print("Örnek Bitcoin verisi oluşturuluyor...")
    
    dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
    
    # Gerçekçi Bitcoin fiyat simülasyonu (random walk)
    np.random.seed(42)
    base_price = 30000
    returns = np.random.normal(0.001, 0.03, n_days)  # Günlük getiri
    prices = [base_price]
    
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    # Volume simülasyonu
    volumes = np.random.lognormal(15, 0.5, n_days)
    
    df = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p * (1 + abs(np.random.normal(0, 0.02))) for p in prices],
        'Low': [p * (1 - abs(np.random.normal(0, 0.02))) for p in prices],
        'Close': [p * (1 + np.random.normal(0, 0.01)) for p in prices],
        'Volume': volumes
    })
    
    # High ve Low'u düzelt
    df['High'] = df[['Open', 'Close', 'High']].max(axis=1)
    df['Low'] = df[['Open', 'Close', 'Low']].min(axis=1)
    
    return df

def feature_engineering(df):
    """Özellik mühendisliği"""
    print("\n" + "="*70)
    print("ÖZELLİK MÜHENDİSLİĞİ")
    print("="*70)
    
    df = df.copy()
    
    # Sütun isimlerini kontrol et
    if 'Close' not in df.columns:
        # Küçük harf kontrolü
        if 'close' in df.columns:
            df.rename(columns={'close': 'Close', 'open': 'Open', 'high': 'High', 'low': 'Low', 'volume': 'Volume'}, inplace=True)
        else:
            raise ValueError("Close sütunu bulunamadı! Mevcut sütunlar: " + str(df.columns.tolist()))
    
    # Teknik indikatörler
    df['Price_Change'] = df['Close'].pct_change()
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Open_Close_Ratio'] = df['Open'] / df['Close']
    
    # Hareketli ortalamalar
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['MA_30'] = df['Close'].rolling(window=30).mean()
    df['MA_90'] = df['Close'].rolling(window=90).mean()
    
    # RSI benzeri (Relative Strength)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Volatilite
    df['Volatility'] = df['Price_Change'].rolling(window=7).std()
    
    # Volume özellikleri
    df['Volume_MA'] = df['Volume'].rolling(window=7).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    
    # Lag features
    for lag in [1, 2, 3, 7]:
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
    
    # Target: Bir sonraki günün kapanış fiyatı
    df['Target'] = df['Close'].shift(-1)
    
    # Eksik değerleri temizle
    df = df.dropna()
    
    print(f"✓ Özellik mühendisliği tamamlandı. Özellik sayısı: {len(df.columns)}")
    
    return df

def prepare_model_data(df):
    """Model için veri hazırlama"""
    # Özellik sütunları
    feature_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'Price_Change', 'High_Low_Ratio', 'Open_Close_Ratio',
        'MA_7', 'MA_30', 'MA_90', 'RSI', 'Volatility',
        'Volume_MA', 'Volume_Ratio',
        'Close_Lag_1', 'Close_Lag_2', 'Close_Lag_3', 'Close_Lag_7'
    ]
    
    # Mevcut sütunları kontrol et
    available_features = [col for col in feature_cols if col in df.columns]
    
    X = df[available_features]
    y = df['Target']
    
    return X, y, available_features

def train_gradient_boosting(X, y):
    """Gradient Boosting modeli eğit"""
    print("\n" + "="*70)
    print("GRADIENT BOOSTING MODEL EĞİTİMİ")
    print("="*70)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"\n📊 Veri bölünmesi:")
    print(f"  Eğitim seti: {len(X_train):,} kayıt")
    print(f"  Test seti: {len(X_test):,} kayıt")
    
    # Model
    print(f"\n🤖 Gradient Boosting modeli eğitiliyor...")
    model = GradientBoostingRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    
    # Eğitim
    model.fit(X_train, y_train)
    print(f"✓ Model eğitimi tamamlandı!")
    
    # Tahminler
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Değerlendirme
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    train_mae = mean_absolute_error(y_train, y_train_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\n" + "="*70)
    print("MODEL PERFORMANS METRİKLERİ")
    print("="*70)
    print(f"\n📊 Eğitim Seti:")
    print(f"  RMSE: ${train_rmse:,.2f}")
    print(f"  MAE: ${train_mae:,.2f}")
    print(f"  R²: {train_r2:.4f}")
    print(f"\n📊 Test Seti:")
    print(f"  RMSE: ${test_rmse:,.2f}")
    print(f"  MAE: ${test_mae:,.2f}")
    print(f"  R²: {test_r2:.4f}")
    print("="*70)
    
    return model, {
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'train_r2': train_r2,
        'test_r2': test_r2
    }, X_test, y_test, y_test_pred, X_train, y_train, y_train_pred

def visualize_results(df, model, X_test, y_test, y_pred, feature_names, X_train, y_train, y_train_pred):
    """Sonuçları görselleştir"""
    print("\n" + "="*70)
    print("GÖRSELLEŞTİRME")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Fiyat zaman serisi
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Gerçek fiyat
    axes[0, 0].plot(df['Date'], df['Close'], label='Gerçek Fiyat', linewidth=1.5, alpha=0.7, color='steelblue')
    axes[0, 0].set_title('Bitcoin Fiyat Zaman Serisi', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Tarih')
    axes[0, 0].set_ylabel('Fiyat ($)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Tahmin vs Gerçek (test seti)
    test_indices = X_test.index
    axes[0, 1].scatter(y_test, y_pred, alpha=0.5, s=20, color='steelblue')
    axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Gerçek Fiyat ($)', fontweight='bold')
    axes[0, 1].set_ylabel('Tahmin Edilen Fiyat ($)', fontweight='bold')
    axes[0, 1].set_title('Tahmin vs Gerçek (Test Seti)', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Hata dağılımı
    errors = y_test - y_pred
    axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[1, 0].set_title('Tahmin Hataları Dağılımı', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Hata ($)', fontweight='bold')
    axes[1, 0].set_ylabel('Frekans', fontweight='bold')
    axes[1, 0].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Özellik önem
    feature_importance = model.feature_importances_
    sorted_idx = np.argsort(feature_importance)[::-1][:10]
    
    axes[1, 1].barh(range(len(sorted_idx)), feature_importance[sorted_idx], color='steelblue', alpha=0.7)
    axes[1, 1].set_yticks(range(len(sorted_idx)))
    axes[1, 1].set_yticklabels([feature_names[i] for i in sorted_idx])
    axes[1, 1].set_xlabel('Özellik Önemi', fontweight='bold')
    axes[1, 1].set_title('En Önemli 10 Özellik', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    output_path = output_dir / "bitcoin_modeling_results.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Görselleştirme kaydedildi: {output_path}")
    plt.close()

def save_results(model, metrics, feature_names):
    """Sonuçları kaydet"""
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "bitcoin_modeling_results.txt"
    
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("BITCOIN VERİ MODELLEME SONUÇLARI\n")
        f.write("="*70 + "\n\n")
        f.write("MODEL: Gradient Boosting Regressor\n\n")
        f.write("PERFORMANS METRİKLERİ:\n")
        f.write(f"  Eğitim RMSE: ${metrics['train_rmse']:,.2f}\n")
        f.write(f"  Test RMSE: ${metrics['test_rmse']:,.2f}\n")
        f.write(f"  Eğitim MAE: ${metrics['train_mae']:,.2f}\n")
        f.write(f"  Test MAE: ${metrics['test_mae']:,.2f}\n")
        f.write(f"  Eğitim R²: {metrics['train_r2']:.4f}\n")
        f.write(f"  Test R²: {metrics['test_r2']:.4f}\n")
        f.write("\n" + "="*70 + "\n")
    
    print(f"✓ Sonuçlar kaydedildi: {results_path}")

if __name__ == "__main__":
    print("="*70)
    print("BITCOIN VERİ MODELLEME")
    print("="*70)
    
    # Veri indir
    df = download_bitcoin_data(period='2y')
    
    # Veriyi kaydet
    data_path = Path(__file__).parent.parent / "data" / "raw" / "bitcoin_data.csv"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)
    print(f"✓ Veri kaydedildi: {data_path}")
    
    # Özellik mühendisliği
    df_features = feature_engineering(df)
    
    # Model verisi hazırlama
    X, y, feature_names = prepare_model_data(df_features)
    
    # Model eğitimi
    model, metrics, X_test, y_test, y_pred, X_train, y_train, y_train_pred = train_gradient_boosting(X, y)
    
    # Görselleştirme
    visualize_results(df_features, model, X_test, y_test, y_pred, feature_names, X_train, y_train, y_train_pred)
    
    # Sonuçları kaydet
    save_results(model, metrics, feature_names)
    
    print("\n" + "="*70)
    print("✓ BITCOIN VERİ MODELLEME TAMAMLANDI!")
    print("="*70)
    print("\nSonuçlar 'results/' klasöründe.")
    print("\n🎉 TÜM ANALİZLER TAMAMLANDI!")
    print("Şimdi rapor yazmaya başlayabiliriz! 📝")

