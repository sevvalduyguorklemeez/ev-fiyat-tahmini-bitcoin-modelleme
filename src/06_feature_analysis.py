"""
Fiyat Etkileyen Faktörler Analizi
Parametre-fiyat ilişkilerini grafiklerle gösterme
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from scipy import stats

plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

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

def calculate_correlations(df):
    """Fiyat ile diğer değişkenler arasındaki korelasyonları hesapla"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != 'median_house_value']
    
    correlations = {}
    for col in numeric_cols:
        if df[col].notna().sum() > 0:
            corr_value = df[col].corr(df['median_house_value'])
            if not np.isnan(corr_value):
                correlations[col] = corr_value
    
    # Mutlak değere göre sırala
    sorted_correlations = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    
    return sorted_correlations, correlations

def plot_correlation_heatmap(df):
    """Korelasyon matrisi heatmap"""
    print("\n" + "="*70)
    print("KORELASYON MATRİSİ OLUŞTURULUYOR")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    corr_matrix = df[numeric_cols].corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        square=True,
        linewidths=1,
        cbar_kws={"shrink": 0.8}
    )
    plt.title('Korelasyon Matrisi - Ev Fiyat Verileri', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    
    output_path = output_dir / "correlation_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Korelasyon matrisi kaydedildi: {output_path}")
    plt.close()

def plot_feature_price_relationships(df, correlations):
    """Her özellik ile fiyat arasındaki ilişkiyi göster"""
    print("\n" + "="*70)
    print("ÖZELLİK-FİYAT İLİŞKİ GRAFİKLERİ OLUŞTURULUYOR")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # En yüksek korelasyona sahip 6 özelliği seç
    top_features = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)[:6]
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, (feature, corr_value) in enumerate(top_features):
        ax = axes[idx]
        
        # Scatter plot
        ax.scatter(
            df[feature],
            df['median_house_value'],
            alpha=0.3,
            s=10,
            color='steelblue'
        )
        
        # Trend çizgisi
        z = np.polyfit(df[feature].dropna(), df.loc[df[feature].notna(), 'median_house_value'], 1)
        p = np.poly1d(z)
        x_line = np.linspace(df[feature].min(), df[feature].max(), 100)
        ax.plot(x_line, p(x_line), "r--", alpha=0.8, linewidth=2, label=f'Trend (r={corr_value:.3f})')
        
        ax.set_xlabel(feature.replace('_', ' ').title(), fontsize=11)
        ax.set_ylabel('Fiyat ($)', fontsize=11)
        ax.set_title(f'{feature.replace("_", " ").title()}\nKorelasyon: {corr_value:.3f}', 
                     fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = output_dir / "feature_price_relationships.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Özellik-fiyat ilişki grafikleri kaydedildi: {output_path}")
    plt.close()

def plot_categorical_analysis(df):
    """Kategorik değişkenlerin fiyat üzerindeki etkisi"""
    if 'ocean_proximity' in df.columns:
        print("\n" + "="*70)
        print("KATEGORİK DEĞİŞKEN ANALİZİ")
        print("="*70)
        
        output_dir = Path(__file__).parent.parent / "results" / "visualizations"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Box plot
        df.boxplot(column='median_house_value', by='ocean_proximity', ax=axes[0])
        axes[0].set_title('Okyanus Yakınlığına Göre Fiyat Dağılımı', fontweight='bold')
        axes[0].set_xlabel('Okyanus Yakınlığı')
        axes[0].set_ylabel('Fiyat ($)')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Bar plot (ortalama fiyatlar)
        avg_prices = df.groupby('ocean_proximity')['median_house_value'].mean().sort_values(ascending=False)
        axes[1].bar(range(len(avg_prices)), avg_prices.values, color='steelblue', alpha=0.7)
        axes[1].set_xticks(range(len(avg_prices)))
        axes[1].set_xticklabels(avg_prices.index, rotation=45, ha='right')
        axes[1].set_title('Okyanus Yakınlığına Göre Ortalama Fiyat', fontweight='bold')
        axes[1].set_ylabel('Ortalama Fiyat ($)')
        axes[1].grid(True, alpha=0.3, axis='y')
        
        # Değerleri üzerine yaz
        for i, v in enumerate(avg_prices.values):
            axes[1].text(i, v, f'${v:,.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        output_path = output_dir / "categorical_analysis.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Kategorik analiz kaydedildi: {output_path}")
        plt.close()

def create_correlation_bar_chart(sorted_correlations):
    """Korelasyon değerlerini bar chart olarak göster"""
    print("\n" + "="*70)
    print("KORELASYON BAR CHART OLUŞTURULUYOR")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    features = [item[0] for item in sorted_correlations]
    corr_values = [item[1] for item in sorted_correlations]
    
    colors = ['green' if v > 0 else 'red' for v in corr_values]
    
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(features)), corr_values, color=colors, alpha=0.7)
    plt.yticks(range(len(features)), [f.replace('_', ' ').title() for f in features])
    plt.xlabel('Korelasyon Katsayısı', fontsize=12, fontweight='bold')
    plt.title('Fiyat ile Özellikler Arasındaki Korelasyonlar', fontsize=14, fontweight='bold', pad=20)
    plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Değerleri üzerine yaz
    for i, (bar, val) in enumerate(zip(bars, corr_values)):
        plt.text(val, i, f' {val:.3f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    
    output_path = output_dir / "correlation_bar_chart.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Korelasyon bar chart kaydedildi: {output_path}")
    plt.close()

def save_correlation_report(sorted_correlations):
    """Korelasyon raporunu kaydet"""
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "correlation_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("FİYAT İLE ÖZELLİKLER ARASINDAKİ KORELASYONLAR\n")
        f.write("="*70 + "\n\n")
        f.write("Sıralama: En etkili olandan en az etkili olana\n\n")
        
        for rank, (feature, corr_value) in enumerate(sorted_correlations, 1):
            direction = "Pozitif" if corr_value > 0 else "Negatif"
            strength = "Güçlü" if abs(corr_value) > 0.5 else "Orta" if abs(corr_value) > 0.3 else "Zayıf"
            
            f.write(f"{rank}. {feature.replace('_', ' ').title()}\n")
            f.write(f"   Korelasyon: {corr_value:.4f} ({direction}, {strength})\n\n")
    
    print(f"✓ Korelasyon raporu kaydedildi: {report_path}")

if __name__ == "__main__":
    print("="*70)
    print("FİYAT ETKİLEYEN FAKTÖRLER ANALİZİ")
    print("="*70)
    
    # Veriyi yükle
    df = load_data()
    
    # Korelasyonları hesapla
    sorted_correlations, correlations = calculate_correlations(df)
    
    print("\n" + "="*70)
    print("FİYAT İLE ÖZELLİKLER ARASINDAKİ KORELASYONLAR")
    print("="*70)
    for rank, (feature, corr_value) in enumerate(sorted_correlations, 1):
        direction = "Pozitif" if corr_value > 0 else "Negatif"
        print(f"{rank:2d}. {feature:30s} : {corr_value:7.4f} ({direction})")
    
    # Görselleştirmeler
    plot_correlation_heatmap(df)
    plot_feature_price_relationships(df, correlations)
    plot_categorical_analysis(df)
    create_correlation_bar_chart(sorted_correlations)
    
    # Rapor kaydet
    save_correlation_report(sorted_correlations)
    
    print("\n" + "="*70)
    print("✓ FAKTÖR ANALİZİ TAMAMLANDI!")
    print("="*70)
    print("\nSonuçlar 'results/visualizations/' ve 'results/correlation_report.txt' dosyalarında.")
    print("Sonraki adım: Gradient Boosting Regression modeli")


