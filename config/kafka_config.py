"""
Kafka Konfigürasyon Dosyası
"""

KAFKA_CONFIG = {
    'bootstrap_servers': 'localhost:9092',
    'topic_name': 'house-price-data',
    'consumer_group_id': 'house-price-consumer-group'
}

TOPIC_CONFIG = {
    'num_partitions': 3,
    'replication_factor': 1
}

