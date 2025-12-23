"""
Kafka Consumer - Kafka'dan Veri Okuma ve Kaydetme
"""

import json
import pandas as pd
from kafka import KafkaConsumer
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.kafka_config import KAFKA_CONFIG

def create_consumer():
    """Kafka consumer oluşturur"""
    return KafkaConsumer(
        KAFKA_CONFIG['topic_name'],
        bootstrap_servers=KAFKA_CONFIG['bootstrap_servers'],
        auto_offset_reset='earliest',
        enable_auto_commit=True,
        group_id=KAFKA_CONFIG['consumer_group_id'],
        value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        key_deserializer=lambda k: k.decode('utf-8') if k else None,
        consumer_timeout_ms=30000
    )

def consume_and_save_data(consumer, output_file):
    """Kafka'dan veri okur ve dosyaya kaydeder"""
    records = []
    count = 0
    
    print("\n📥 Kafka'dan veri okunuyor...")
    
    try:
        for message in consumer:
            records.append(message.value)
            count += 1
            if count % 1000 == 0:
                print(f"  📊 Okunan kayıt: {count:,}")
    except Exception as e:
        print(f"⚠ Okuma hatası: {e}")
    
    consumer.close()
    
    if records:
        df = pd.DataFrame(records)
        output_path = Path(__file__).parent.parent / "data" / "processed" / output_file
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        print(f"\n✓ {len(df):,} kayıt başarıyla kaydedildi: {output_path.name}")
        return df
    else:
        print("⚠ Hiç kayıt okunamadı!")
        return None

if __name__ == "__main__":
    print("="*70)
    print("KAFKA CONSUMER - VERİ OKUMA")
    print("="*70)
    
    print("\n🔌 Kafka Consumer başlatılıyor...")
    try:
        consumer = create_consumer()
        print(f"✓ Consumer başarıyla oluşturuldu.")
    except Exception as e:
        print(f"✗ Kafka bağlantı hatası: {e}")
        print("💡 Önce '02_kafka_producer.py' scriptini çalıştırın.")
        sys.exit(1)
    
    df = consume_and_save_data(consumer, "housing_from_kafka.csv")
    
    if df is not None:
        print("\n" + "="*70)
        print("✓ KAFKA CONSUMER TAMAMLANDI!")
        print("="*70)

