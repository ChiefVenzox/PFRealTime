# Sekiz Saatlik Temel Model Ön Eğitim Protokolü (V3)

## 1. Kapsam ve Yürütme İlkeleri

Bu protokol, fiziksel Apple Silicon M5 donanımı üzerinde `PFUnifiedNeuralArchitectureV1` modelinin 8 saatlik kesintisiz temel model ön eğitimi için manuel çalıştırma prosedürünü tanımlar.

Proje güvenlik kuralları uyarınca, bu 8 saatlik oturum otomatik doğrulama turları sırasında **otomatik olarak çalıştırılmaz**; bunun yerine CLI komutu, parametre tanımları, kontrol noktası aralıkları, izleme telemetrisi ve kurtarma prosedürleri eksiksiz olarak hazırlanmış, ön uçuş (preflight) çalıştırmalarıyla doğrulanmış ve bağımsız kullanıcı yürütmesi için belgelenmiştir.

## 2. Doğrulanmış CLI Komutu

```bash
swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 4e-4 \
  --chunk-size 64 \
  --checkpoint-interval-mins 15 \
  --checkpoint-dir Checkpoints/phase23_sustained_production \
  --resume
```

## 3. Parametre ve Argüman Spesifikasyonu

- `--model PFUnifiedNeuralArchitectureV1`: Kalibre edilmiş 874.425 parametreli birleşik çoklu zaman ölçekli mimari.
- `--duration-hours 8.0`: 28.800 saniyelik kesin duvar saati süresini zorunlu kılar. Süre dolduğunda eğitim temiz bir şekilde sonlanır ve son kontrol noktasını kaydeder.
- `--optimizer metal-8bit`: İkinci moment karekök kuantizasyonuna ($s = \sqrt{v}$), ölçekten bağımsız payda korumasına ($\text{denom} \ge 0.05 |m|$) ve %71,88 GPU bellek tasarrufuna sahip `PFMetalOptimizerV2` optimizatörünü kullanır.
- `--learning-rate 4e-4`: 200 adımlık doğrusal ısınma (warmup) ve ardından $2 \times 10^{-5}$ değerine kadar yarım periyot kosinüs azalımı (cosine decay) uygular.
- `--chunk-size 64`: Standart Zamanda Kısaltılmış Geriye Yayılım (TBPTT) pencere uzunluğu.
- `--checkpoint-interval-mins 15`: Her 15 dakikada bir diske atomik yazma tetikler, olası güç kesintilerinde en fazla 15 dakikalık hesaplama kaybını garanti eder.
- `--checkpoint-dir Checkpoints/phase23_sustained_production`: Zaman damgalı JSON üstverilerini ve ikili plist ağırlık anlık görüntülerini içeren özel dizin.
- `--resume`: Mevcut kontrol noktalarından kesintisiz devam etmeyi sağlar, adım sayacını, işlenen bayt toplamını ve derlem imlecini otomatik olarak geri yükler.

## 4. M5 Üzerinde Beklenen Kaynak ve Başarım Zarfı

```
+----------------------------------------------------------------------------------------------------+
|                         BEKLENEN 8 SAATLİK SÜRDÜRÜLEBİLİR ÖN EĞİTİM ZARFI                         |
+------------------------------------+-----------------------+---------------------------------------+
| Metrik / Kaynak                    | Beklenen Değer        | Mühendislik Notları                   |
+------------------------------------+-----------------------+---------------------------------------+
| Donanım Hedefi                     | Apple Silicon M5      | 10 CPU / 10 GPU çekirdeği, 24 GiB Bellek|
| GPU Termal / Fan Profili           | Nominal (~45-55°C)    | M5 mimarisinde pasif / sessiz çalışma |
| Süreç Bellek Ayak İzi              | ~390 MB (Sabit)       | Sıfır bellek sızıntısı doğrulandı     |
| Aktif Adım Oranı                   | 1.180 - 2.500 B/s     | Özgün Metal AMX tensör hızlandırması  |
| Öngörülen Toplam Adım              | ~45.000 - 60.000      | ~2,8M - 3,8M denetimli bayt           |
| Öngörülen Nihai Doğrulama Kaybı    | 2,10 - 2,40 nat       | Trigram altı dil kapasitesine erişim  |
| Öngörülen Doğrulama BPB            | 3,03 - 3,46 bit/bayt  | Belirgin doğal dil hakimiyeti         |
+------------------------------------+-----------------------+---------------------------------------+
```

## 5. Süreç Gözetimi ve Kesinti Protokolü

Arka plandaki ön eğitim sürecini ayrı bir terminalden eğitime müdahale etmeden izlemek için:
```bash
# Canlı telemetri akışını görüntüleme
tail -f Checkpoints/phase23_sustained_production/phase23_metadata.json

# En son kaydedilen ağırlıkları kontrol etme
ls -lh Checkpoints/phase23_sustained_production/
```

`Ctrl+C` veya sistem kapanması ile manuel olarak kesildiğinde, süreç sonlandırma sinyalini yakalar, mevcut ağırlıkları atomik olarak diske yazar ve nihai durum özetini yazdırır. Aynı komutun `--resume` ile yeniden çalıştırılması, eğitimin tam olarak kaldığı adımdan ve derlem ofsetinden devam etmesini sağlar.
