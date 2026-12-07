# Faz 26 — Donanım Duyarlı Kaynak Analizi (MacBook Pro M5, 24 GB)

## 1. Çok Katmanlı Bellek ve Isıl İzleme
`PFHardwareResourceMonitor`, her telemetri adımında dört ayrı donanım metriğini kaydeder:
1. **`processRSS_MB`**: Çekirdek yerleşik süreç belleği (`mach_task_basic_info`).
2. **`mlxActiveMemory_MB`**: Aktif MLX Metal GPU tensörleri (`MLX.Memory.activeMemory`).
3. **`mlxCacheMemory_MB`**: Yeniden kullanılabilir Metal önbellek havuzu (`3.072 MB` aşıldığında her `40` adımda `Memory.clearCache()` ile temizlenir).
4. **`mlxPeakMemory_MB` & `thermalState`**: Zirve Metal tahsisi ve `ProcessInfo.thermalState`.

## 2. İş Yüklerine Göre Ölçülen Kaynak Tüketimi

| İş Yükü | `processRSS_MB` | `mlxActiveMemory_MB` | `mlxCacheMemory_MB` | `mlxPeakMemory_MB` | Isıl Durum |
|---|---:|---:|---:|---:|---|
| `pfcli chat` Etkileşimli Çıkarım (`10,13M`) | `1.109,0 MB` | `38,7 MB` | `~64 MB` | `< 120 MB` | `nominal` |
| Bağımsız `pfcli train-sustained` (`B=4, T=256`) | `1.824,5–2.089,1 MB` | `60,0–99,2 MB` | `1.369,4 MB` | `965,1–981,7 MB` | `nominal` |
| Izgara Kalibrasyonu (`B=2, T=1024`) | `1.933,0 MB` | `~440 MB` | `~980 MB` | `1.432,0 MB` | `nominal` |
| Izgara Kalibrasyonu (`B=4, T=512`) | `1.938,0 MB` | `~440 MB` | `~990 MB` | `1.433,0 MB` | `nominal` |
| Izgara Kalibrasyonu (`B=8, T=1024`) | `1.946,0 MB` | `~445 MB` | `~2.100 MB` | `2.907,0 MB` | `nominal` |
| Izgara Kalibrasyonu (`B=16, T=1024` Uç Nokta) | `169,0–1.951,0 MB` | `~450 MB` | `~3.800 MB` | `5.056,4 MB` | `nominal` |
| Tam 8 Aşamalı `pfcli phase26` Paketi | `3.507,6–3.563,5 MB` | `442,3–442,4 MB` | `2.127,3–2.127,6 MB` | `5.056,4 MB` | `nominal` |

## 3. 8 Saatlik Sürekli Eğitim İçin Sonuç
- `[B, T, 128, 256]` matris ara tensörünün DRAM'de açılmasını ortadan kaldıran birleşik Metal çekirdeği adım başına `0,5–2,0 GB` bellek trafiği tasarrufu sağlamıştır.
- Bağımsız `pfcli train-sustained` süreci **`1,82–2,09 GB` RSS** ve **`< 1,5 GB` MLX zirve** bellekte kararlı kalmakta; `24 GB` M5 sistemde `> 18 GB` güvenli bellek payı ve `nominal` ısıl durum korunmaktadır.

Sınıflandırma: **Doğrulandı**.
