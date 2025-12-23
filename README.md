# Büyük Veri Ödevi - Grup 1
## Ev Fiyat Tahmini ve Bitcoin Veri Modelleme

Bu proje, "Modeling structured data using Python" kitabının 6. bölümündeki veri kümesi kullanılarak ev fiyat tahmini ve analizi yapmaktadır. Ayrıca Bitcoin veri modelleme uygulaması da gerçekleştirilmektedir.

## 🎯 Proje Kapsamı

### Ev Fiyat Analizi
- ✅ Evlerin konumlarını harita üzerinde fiyatlarıyla görselleştirme
- ✅ Ev fiyatlarını etkileyen faktörleri inceleme
- ✅ Parametre-fiyat ilişkilerini grafiklerle gösterme
- ✅ Gradient Boosting Regression ile fiyat tahmini
- ✅ Fiyatı etkileyen parametreleri önem sırasına göre sıralama

### Bitcoin Veri Modelleme
- ✅ Bitcoin fiyat verisi indirme ve işleme
- ✅ Teknik indikatörler (MA, RSI, Volatilite)
- ✅ Gradient Boosting ile fiyat tahmini

## 🛠️ Kullanılan Teknolojiler

- **Apache Kafka**: Gerçek zamanlı veri akışı simülasyonu
- **Apache Spark**: Büyük veri işleme ve makine öğrenimi
- **Apache Hadoop**: Veri depolama (HDFS)
- **Python**: Ana programlama dili
- **Scikit-learn**: Makine öğrenimi
- **Folium/Plotly**: Harita görselleştirme
- **Matplotlib/Seaborn**: Grafik görselleştirme

## 📋 Kurulum

### Gereksinimler
- Python 3.7+
- Docker Desktop
- Git

### Adımlar

1. **Repository'yi klonlayın:**
```bash
git clone https://github.com/sevvalduyguorklemeez/ev-fiyat-tahmini-bitcoin-modelleme.git
cd ev-fiyat-tahmini-bitcoin-modelleme
```

2. **Python paketlerini yükleyin:**
```bash
pip install -r requirements.txt
```

3. **Docker servislerini başlatın:**
```bash
docker-compose up -d
```

## 🚀 Kullanım

### Adım 1: Veri İndirme
```bash
python src/01_data_download.py
```

### Adım 2: Kafka Veri Akışı
```bash
# Terminal 1: Producer
python src/02_kafka_producer.py

# Terminal 2: Consumer
python src/03_kafka_consumer.py
```

### Adım 3: Görselleştirme
```bash
python src/05_visualization.py
```

### Adım 4: Faktör Analizi
```bash
python src/06_feature_analysis.py
```

### Adım 5: Gradient Boosting Modeli
```bash
python src/07_gradient_boosting.py
```

### Adım 6: Özellik Önem Analizi
```bash
python src/08_feature_importance.py
```

### Adım 7: Bitcoin Modelleme
```bash
python src/09_bitcoin_modeling.py
```

## 📊 Sonuçlar

Tüm sonuçlar `results/` klasöründe:
- **Görselleştirmeler**: `results/visualizations/`
- **Model performans metrikleri**: `results/model_performance.txt`
- **Özellik önem raporu**: `results/feature_importance_report.txt`
- **Korelasyon raporu**: `results/correlation_report.txt`

## 📈 Model Performansı

### Ev Fiyat Tahmini
- **Test RMSE**: $48,660.11
- **Test MAE**: $32,803.88
- **Test R²**: 0.8188

### En Önemli Özellikler
1. Median Income (56.68%)
2. Population Per Household (13.00%)
3. Ocean Proximity (7.95%)

## 📁 Proje Yapısı

```
ev-fiyat-tahmini-bitcoin-modelleme/
├── src/                    # Python scriptleri
│   ├── 01_data_download.py
│   ├── 02_kafka_producer.py
│   ├── 03_kafka_consumer.py
│   ├── 05_visualization.py
│   ├── 06_feature_analysis.py
│   ├── 07_gradient_boosting.py
│   ├── 08_feature_importance.py
│   └── 09_bitcoin_modeling.py
├── config/                  # Konfigürasyon dosyaları
├── data/                    # Veri dosyaları
├── results/                 # Analiz sonuçları
│   ├── visualizations/      # Görseller
│   └── models/             # Eğitilmiş modeller
└── docker-compose.yml      # Docker servisleri

```

## 👥 Katkıda Bulunanlar

- Grup 1 Üyeleri

## 📝 Lisans

Bu proje eğitim amaçlıdır.

## 🔗 Kaynaklar

- Hands-On Machine Learning - Aurélien Géron
- Apache Kafka Documentation
- Apache Spark Documentation

