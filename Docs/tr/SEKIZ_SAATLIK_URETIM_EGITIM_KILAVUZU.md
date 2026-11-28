# Sekiz Saatlik Üretim Ön Eğitim Kılavuzu (Faz 24)

## 1. Kapsam ve Yürütme İlkeleri

Bu kılavuz, Apple Silicon M5 üzerinde geliştirici tarafından yönetilecek 8 saatlik üretim temel model ön eğitim oturumunun doğrulanmış çalıştırma prosedürünü detaylandırır.

Proje yönergeleri uyarınca bu oturum otomatik turlarda **otomatik olarak çalıştırılmaz**; bunun yerine tüm argümanlar, tohumlama prosedürleri, çökmeye dayanıklı atomik yazımlar, sinyal yakalayıcılar ve canlı izleme boru hatları gerçek ön uçuş ve kurtarma testleriyle doğrulanmıştır.

## 2. Doğrulanmış Üretim Komutu

```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 4e-4 \
  --chunk-size 64 \
  --checkpoint-interval-mins 15 \
  --checkpoint-dir Checkpoints/phase24_sustained_production \
  --initial-checkpoint Checkpoints/phase24_checkpoint \
  --resume
```

## 3. Canlı Telemetri Akışı İzleme

Eğitime müdahale etmeden ayrı bir terminalden canlı metrikleri takip etmek için:

```bash
tail -f Checkpoints/phase24_sustained_production/production_training.log
```

Telemetri satırları sürekli olarak `production_training.log` dosyasına eklendiğinden, `tail -f` komutu atomik üstveri yenilemelerinden etkilenmeden kesintisiz akışı sürdürür.

## 4. M5 Üzerinde Beklenen 8 Saatlik Başarım Zarfı

```
+----------------------------------------------------------------------------------------------------+
|                         ÖNGÖRÜLEN 8 SAATLİK SÜRDÜRÜLEBİLİR ÖN EĞİTİM ZARFI                         |
+------------------------------------+-----------------------+---------------------------------------+
| Metrik / Kaynak                    | Beklenen Değer        | Mühendislik Dayanağı                  |
+------------------------------------+-----------------------+---------------------------------------+
| Donanım Hedefi                     | Apple Silicon M5      | 10 CPU / 10 GPU çekirdeği, 24 GiB     |
| Etkin Duvar Saati Hızı             | 480 - 520 B/s         | 15 dakikalık ölçülen ampirik ön uçuş  |
| Öngörülen Toplam Denetimli Bayt    | ~13,8 - 15,0 MB       | Mevcut derlemin tamamının aşılması    |
| Öngörülen Optimizasyon Adımı       | ~215.000 - 235.000    | 64 baytlık TBPTT adım güncellemeleri  |
| Öngörülen Nihai Doğrulama Kaybı    | 2,10 - 2,40 nat       | Trigram taban çizgisinin daha da aşımı|
| Öngörülen Doğrulama BPB            | 3,03 - 3,46 bit/bayt  | Belirgin dilsel tutarlılık            |
| Bellek Ayak İzi                    | ~270 MB (Sabit)       | 7.000+ adımda sıfır bellek sızıntısı  |
+------------------------------------+-----------------------+---------------------------------------+
```

## 5. Güvenli Kesinti ve Devamlılık

Süreç `SIGINT` (`Ctrl+C`) ve `SIGTERM` sinyallerini yakalar. Kesinti sinyali alındığında mevcut ağırlıkları atomik olarak kaydeder (`phase24_metadata.json`, `phase24_weights.bin`) ve güvenle kapanır. Aynı komutun yeniden çalıştırılması, eğitimin kaldığı adımdan ve derlem konumundan derhal devam etmesini sağlar.
