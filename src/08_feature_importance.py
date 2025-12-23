"""
Özellik Önem Analizi
Fiyatı etkileyen parametreleri en etkili olandan en az etkili olana doğru sıralama
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib

plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

def load_model():
    """Eğitilmiş modeli yükle"""
    base_dir = Path(__file__).parent.parent
    model_path = base_dir / "results" / "models" / "gradient_boosting_model.pkl"
    
    if not model_path.exists():
        raise FileNotFoundError("Model dosyası bulunamadı! Önce '07_gradient_boosting.py' scriptini çalıştırın.")
    
    model = joblib.load(model_path)
    print(f"✓ Model yüklendi: {model_path}")
    return model

def load_features():
    """Kullanılan özellikleri yükle"""
    base_dir = Path(__file__).parent.parent
    features_path = base_dir / "results" / "models" / "model_features.txt"
    
    if not features_path.exists():
        raise FileNotFoundError("Özellik listesi bulunamadı!")
    
    with open(features_path, 'r', encoding='utf-8') as f:
        features = [line.strip().split('. ')[1] for line in f if '. ' in line]
    
    print(f"✓ Özellik listesi yüklendi: {len(features)} özellik")
    return features

def extract_feature_importance(model, feature_names):
    """Modelden özellik önem değerlerini çıkar"""
    print("\n" + "="*70)
    print("ÖZELLİK ÖNEM DEĞERLERİ ÇIKARILIYOR")
    print("="*70)
    
    importances = model.feature_importances_
    
    # Özellik isimleri ve önem değerlerini eşleştir
    feature_importance_dict = {}
    for idx, feature_name in enumerate(feature_names):
        importance_value = importances[idx]
        feature_importance_dict[feature_name] = float(importance_value)
    
    # Önem değerine göre sırala
    sorted_importance = sorted(
        feature_importance_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    return sorted_importance, feature_importance_dict

def visualize_feature_importance(sorted_importance):
    """Özellik önem görselleştirmesi"""
    print("\n" + "="*70)
    print("ÖZELLİK ÖNEM GÖRSELLEŞTİRMESİ")
    print("="*70)
    
    output_dir = Path(__file__).parent.parent / "results" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    features = [item[0].replace('_', ' ').title() for item in sorted_importance]
    importances = [item[1] for item in sorted_importance]
    
    # Bar chart
    plt.figure(figsize=(12, 8))
    bars = plt.barh(range(len(features)), importances, color='steelblue', alpha=0.7)
    plt.yticks(range(len(features)), features)
    plt.xlabel('Özellik Önem Değeri', fontsize=12, fontweight='bold')
    plt.title('Fiyatı Etkileyen Özelliklerin Önem Sıralaması\n(Gradient Boosting Regression)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Değerleri üzerine yaz
    for i, (bar, val) in enumerate(zip(bars, importances)):
        plt.text(val, i, f' {val:.4f}', va='center', fontweight='bold')
    
    plt.tight_layout()
    
    output_path = output_dir / "feature_importance.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Özellik önem grafiği kaydedildi: {output_path}")
    plt.close()
    
    # Pie chart (top 10)
    top_n = min(10, len(sorted_importance))
    top_features = sorted_importance[:top_n]
    
    plt.figure(figsize=(10, 8))
    labels = [item[0].replace('_', ' ').title() for item in top_features]
    sizes = [item[1] for item in top_features]
    
    plt.pie(sizes, labels=labels, autopct='%1.2f%%', startangle=90)
    plt.title(f'En Önemli {top_n} Özelliğin Dağılımı', fontsize=14, fontweight='bold', pad=20)
    plt.axis('equal')
    
    output_path_pie = output_dir / "feature_importance_pie.png"
    plt.savefig(output_path_pie, dpi=300, bbox_inches='tight')
    print(f"✓ Özellik önem pie chart kaydedildi: {output_path_pie}")
    plt.close()

def save_feature_importance_report(sorted_importance):
    """Özellik önem raporunu kaydet"""
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "feature_importance_report.txt"
    
    total_importance = sum([item[1] for item in sorted_importance])
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("FİYATI ETKİLEYEN PARAMETRELERİN ÖNEM SIRALAMASI\n")
        f.write("(Gradient Boosting Regression - Feature Importance)\n")
        f.write("="*70 + "\n\n")
        f.write("Sıralama: En etkili olandan en az etkili olana\n\n")
        
        for rank, (feature, importance) in enumerate(sorted_importance, 1):
            percentage = (importance / total_importance) * 100
            f.write(f"{rank:2d}. {feature.replace('_', ' ').title():40s}")
            f.write(f"Önem: {importance:8.6f} ({percentage:5.2f}%)\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("AÇIKLAMA:\n")
        f.write("- Önem değeri ne kadar yüksekse, o özellik fiyat tahmininde o kadar etkilidir.\n")
        f.write("- Toplam önem değerleri 1.0'a eşittir.\n")
        f.write("- Yüzde değerleri, her özelliğin toplam önem içindeki payını gösterir.\n")
    
    print(f"✓ Özellik önem raporu kaydedildi: {report_path}")

def save_to_csv(sorted_importance):
    """Özellik önem değerlerini CSV olarak kaydet"""
    output_dir = Path(__file__).parent.parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_importance = sum([item[1] for item in sorted_importance])
    
    df_importance = pd.DataFrame(sorted_importance, columns=['Feature', 'Importance'])
    df_importance['Rank'] = range(1, len(df_importance) + 1)
    df_importance['Percentage'] = (df_importance['Importance'] / total_importance) * 100
    df_importance = df_importance[['Rank', 'Feature', 'Importance', 'Percentage']]
    
    csv_path = output_dir / "feature_importance.csv"
    df_importance.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"✓ Özellik önem CSV kaydedildi: {csv_path}")

if __name__ == "__main__":
    print("="*70)
    print("ÖZELLİK ÖNEM ANALİZİ")
    print("="*70)
    
    # Model ve özellikleri yükle
    model = load_model()
    feature_names = load_features()
    
    # Özellik önem değerlerini çıkar
    sorted_importance, importance_dict = extract_feature_importance(model, feature_names)
    
    # Sonuçları göster
    print("\n" + "="*70)
    print("FİYATI ETKİLEYEN PARAMETRELERİN ÖNEM SIRALAMASI")
    print("="*70)
    total_importance = sum(importance_dict.values())
    for rank, (feature, importance) in enumerate(sorted_importance, 1):
        percentage = (importance / total_importance) * 100
        print(f"{rank:2d}. {feature:40s} Önem: {importance:8.6f} ({percentage:5.2f}%)")
    print("="*70)
    
    # Görselleştirme
    visualize_feature_importance(sorted_importance)
    
    # Rapor kaydet
    save_feature_importance_report(sorted_importance)
    save_to_csv(sorted_importance)
    
    print("\n" + "="*70)
    print("✓ ÖZELLİK ÖNEM ANALİZİ TAMAMLANDI!")
    print("="*70)
    print("\nSonuçlar 'results/' klasöründe:")
    print("  - feature_importance.png (Bar chart)")
    print("  - feature_importance_pie.png (Pie chart)")
    print("  - feature_importance_report.txt (Detaylı rapor)")
    print("  - feature_importance.csv (CSV formatında)")
    print("\nSonraki adım: Bitcoin veri modelleme")


