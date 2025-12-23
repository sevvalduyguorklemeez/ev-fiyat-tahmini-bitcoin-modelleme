"""
Görselleştirme - Harita ve Grafikler
Ev konumlarını harita üzerinde fiyatlarıyla görselleştirme
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap, MarkerCluster
import plotly.express as px
from pathlib import Path
import numpy as np

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

def load_data():
    """Veriyi yükle"""
    base_dir = Path(__file__).parent.parent
    
    # Önce processed data'dan, yoksa raw data'dan
    data_path = base_dir / "data" / "processed" / "housing_from_kafka.csv"
    if not data_path.exists():
        data_path = base_dir / "data" / "raw" / "housing.csv"
    
    if not data_path.exists():
        raise FileNotFoundError("Veri dosyası bulunamadı!")
    
    df = pd.read_csv(data_path)
    print(f"✓ Veri yüklendi: {df.shape}")
    return df

def create_map_visualization(df, sample_size=5000):
    """
    Ev konumlarını harita üzerinde fiyatlarıyla görselleştir
    
    Args:
        df: DataFrame
        sample_size: Haritada gösterilecek maksimum nokta sayısı (performans için)
    """
    print("\n" + "="*70)
    print("HARİTA GÖRSELLEŞTİRMESİ OLUŞTURULUYOR")
    print("="*70)
    
    # Örnekleme (çok fazla nokta varsa)
    if len(df) > sample_size:
        df_sample = df.sample(n=sample_size, random_state=42)
        print(f"📊 Performans için {sample_size:,} nokta örnekleniyor...")
    else:
        df_sample = df.copy()
    
    # NaN değerleri temizle
    df_sample = df_sample.dropna(subset=['latitude', 'longitude', 'median_house_value'])
    
    # Harita merkezini belirle
    center_lat = df_sample['latitude'].mean()
    center_lon = df_sample['longitude'].mean()
    
    print(f"📍 Harita merkezi: ({center_lat:.4f}, {center_lon:.4f})")
    
    # Folium haritası oluştur
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=6,
        tiles='OpenStreetMap'
    )
    
    # Marker cluster oluştur
    marker_cluster = MarkerCluster().add_to(m)
    
    print("🗺️  Harita noktaları ekleniyor...")
    # Her ev için marker ekle
    for idx, row in df_sample.iterrows():
        # Fiyata göre renk belirle
        price = row['median_house_value']
        if price < 100000:
            color = 'green'
        elif price < 200000:
            color = 'yellow'
        elif price < 300000:
            color = 'orange'
        else:
            color = 'red'
        
        # Popup içeriği
        popup_text = f"""
        <b>Fiyat:</b> ${price:,.0f}<br>
        <b>Ortalama Gelir:</b> ${row.get('median_income', 'N/A')}<br>
        <b>Oda Sayısı:</b> {row.get('total_rooms', 'N/A'):.0f}<br>
        <b>Yaş:</b> {row.get('housing_median_age', 'N/A'):.0f} yıl
        """
        
        folium.CircleMarker(
            location=[row['latitude'], row['longitude']],
            radius=3,
            popup=folium.Popup(popup_text, max_width=200),
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.6
        ).add_to(marker_cluster)
    
    # Heatmap ekle
    print("🔥 Heatmap ekleniyor...")
    heat_data = [[row['latitude'], row['longitude'], row['median_house_value']] 
                 for idx, row in df_sample.iterrows()]
    HeatMap(heat_data, radius=15, blur=10, max_zoom=1).add_to(m)
    
    # Haritayı kaydet
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "house_price_map.html"
    m.save(str(output_path))
    print(f"✓ Harita kaydedildi: {output_path}")
    
    return m

def create_price_distribution_plots(df):
    """Fiyat dağılımı grafikleri"""
    print("\n" + "="*70)
    print("FİYAT DAĞILIMI GRAFİKLERİ OLUŞTURULUYOR")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Histogram
    axes[0, 0].hist(df['median_house_value'], bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0, 0].set_title('Ev Fiyatları Dağılımı', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Fiyat ($)')
    axes[0, 0].set_ylabel('Frekans')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Box plot
    axes[0, 1].boxplot(df['median_house_value'], vert=True)
    axes[0, 1].set_title('Ev Fiyatları Box Plot', fontsize=14, fontweight='bold')
    axes[0, 1].set_ylabel('Fiyat ($)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Log dönüşümü ile histogram
    log_prices = np.log1p(df['median_house_value'])
    axes[1, 0].hist(log_prices, bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[1, 0].set_title('Log Dönüşümlü Fiyat Dağılımı', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Log(Fiyat)')
    axes[1, 0].set_ylabel('Frekans')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. KDE plot
    axes[1, 1].hist(df['median_house_value'], bins=50, density=True, alpha=0.5, label='Histogram', color='steelblue')
    df['median_house_value'].plot(kind='kde', ax=axes[1, 1], color='red', linewidth=2, label='KDE')
    axes[1, 1].set_title('Fiyat Dağılımı (KDE)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Fiyat ($)')
    axes[1, 1].set_ylabel('Yoğunluk')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = output_dir / "price_distribution.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Grafik kaydedildi: {output_path}")
    plt.close()

def create_location_price_plot(df):
    """Konum-fiyat ilişkisi görselleştirmesi"""
    print("\n" + "="*70)
    print("KONUM-FİYAT İLİŞKİSİ GÖRSELLEŞTİRMESİ")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Scatter plot
    fig = px.scatter(
        df,
        x='longitude',
        y='latitude',
        color='median_house_value',
        size='median_house_value',
        hover_data=['median_income', 'total_rooms', 'housing_median_age'],
        color_continuous_scale='Viridis',
        title='Ev Konumları ve Fiyatları',
        labels={'median_house_value': 'Fiyat ($)'}
    )
    
    output_path = output_dir / "location_price_interactive.html"
    fig.write_html(str(output_path))
    print(f"✓ İnteraktif grafik kaydedildi: {output_path}")

if __name__ == "__main__":
    print("="*70)
    print("GÖRSELLEŞTİRME - HARİTA VE GRAFİKLER")
    print("="*70)
    
    # Veriyi yükle
    df = load_data()
    
    # Harita görselleştirmesi
    create_map_visualization(df)
    
    # Fiyat dağılımı grafikleri
    create_price_distribution_plots(df)
    
    # Konum-fiyat ilişkisi
    create_location_price_plot(df)
    
    print("\n" + "="*70)
    print("✓ TÜM GÖRSELLEŞTİRMELER TAMAMLANDI!")
    print("="*70)
    print(f"\nSonuçlar 'results/visualizations/' klasöründe:")
    print("  - house_price_map.html (İnteraktif harita)")
    print("  - price_distribution.png (Fiyat dağılımı)")
    print("  - location_price_interactive.html (İnteraktif scatter plot)")


