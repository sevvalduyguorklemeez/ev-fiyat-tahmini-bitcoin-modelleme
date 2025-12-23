"""
Kafka Producer - Ev Fiyat Verilerini Kafka'ya Gönderme
"""

import pandas as pd
import json
import time
from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config.kafka_config import KAFKA_CONFIG, TOPIC_CONFIG

def create_topic_if_not_exists():
    """Kafka topic'i oluşturur"""
    try:
        admin_client = KafkaAdminClient(bootstrap_servers=KAFKA_CONFIG['bootstrap_servers'])
        topic = NewTopic(name=KAFKA_CONFIG['topic_name'], num_partitions=TOPIC_CONFIG['num_partitions'], replication_factor=TOPIC_CONFIG['replication_factor'])
        admin_client.create_topics([topic])
        print(f"✓ Topic '{KAFKA_CONFIG['topic_name']}' oluşturuldu.")
    except Exception as e:
        if "TopicExistsError" in str(type(e)) or "already exists" in str(e).lower():
            print(f"ℹ Topic '{KAFKA_CONFIG['topic_name']}' zaten mevcut.")
        else:
            print(f"⚠ Topic oluşturma hatası: {e}")

def create_producer():
    """Kafka producer oluşturur"""
    return KafkaProducer(
        bootstrap_servers=KAFKA_CONFIG['bootstrap_servers'],
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        key_serializer=lambda k: str(k).encode('utf-8') if k else None
    )

def send_data_to_kafka(producer, df, batch_size=100, delay=0.1):
    """Veri setini Kafka'ya gönderir"""
    total_records = len(df)
    sent_records = 0
    
    print(f"\n📤 Toplam {total_records:,} kayıt Kafka'ya gönderiliyor...")
    
    for idx, row in df.iterrows():
        record = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        producer.send(KAFKA_CONFIG['topic_name'], key=str(idx), value=record)
        sent_records += 1
        
        if sent_records % batch_size == 0:
            progress = (sent_records / total_records) * 100
            print(f"  📊 İlerleme: {sent_records:,}/{total_records:,} ({progress:.1f}%)")
            time.sleep(delay)
    
    producer.flush()
    print(f"\n✓ Tüm {sent_records:,} kayıt başarıyla gönderildi!")

if __name__ == "__main__":
    print("="*70)
    print("KAFKA PRODUCER - VERİ GÖNDERME")
    print("="*70)
    
    data_file = Path(__file__).parent.parent / "data" / "raw" / "housing.csv"
    if not data_file.exists():
        print(f"✗ Hata: Veri dosyası bulunamadı: {data_file}")
        print("Önce '01_data_download.py' scriptini çalıştırın.")
        sys.exit(1)
    
    print(f"\n📂 Veri yükleniyor: {data_file.name}")
    df = pd.read_csv(data_file)
    print(f"✓ Yüklenen kayıt sayısı: {len(df):,}")
    
    print(f"\n🔧 Kafka topic kontrol ediliyor...")
    create_topic_if_not_exists()
    
    print(f"\n🔌 Kafka producer oluşturuluyor...")
    try:
        producer = create_producer()
        print(f"✓ Producer başarıyla oluşturuldu.")
    except Exception as e:
        print(f"✗ Kafka bağlantı hatası: {e}")
        print("💡 Docker container'larının çalıştığından emin olun: docker ps")
        sys.exit(1)
    
    print(f"\n🚀 Veriler Kafka'ya gönderiliyor...")
    send_data_to_kafka(producer, df, batch_size=500, delay=0.01)
    
    producer.close()
    print(f"\n" + "="*70)
    print("✓ KAFKA PRODUCER TAMAMLANDI!")
    print("="*70)

