# Yüksek Hassasiyetli Sinirsel Optimizasyon Araştırması (`Bölüm 17`)

**Uygulama:** `PFHighPrecisionOptimizerSuite.swift` (`Sources/PFTraining/PFHighPrecisionOptimizerSuite.swift`)  
**10M Ölçeği İçin Seçilen Üretim Eniyileyicisi:** **`PFFP32MetalAdamW` (`2_fp32_metal_adamw`)**

---

## 1. Faz 27'deki 8-Bit AdamW Duraksamasının Matematiksel Kök Nedeni

`PFMetalOptimizerV2.swift` (`satır 119–141`) incelemesi iki kesin mekanizmayı ortaya koymuştur:
1. **`scaleM >= 1e-8` Alt Sınır Kenetlemesi**: $|m_i| < 5 \times 10^{-9}$ olan tüm birinci moment bileşenlerini sıfıra yuvarlar.
2. **Geri Bildirimsiz 64 Elemanlı Ortak Blok Dinamik Aralığı**: Blok maksimumunun $\frac{1}{254} \approx \%0.3937$'sinden küçük olan tüm koordinatları her adımda sıfırlayarak seyrek soru-cevap mini-yığınları arasında biriken momentumu yok eder.

---

## 2. M5 Metal GPU Üzerinde Altı Yönlü Eniyileyici Kıyaslaması

| Eniyileyici | Durum Belleği (`10.13M`) | Bayt / Param | `3.5e-8` Momentum Korunumu | `FP32` Kosinüs Benzerliği | 10M Val NLL | 10M Eğitim Hızı (`B/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_legacy_8bit_b64_floor1e8` | `20.53 MB` | `2.13` | **`%0.00`** | `0.57927` | `1.7329` | `8,095.6` |
| **`2_fp32_metal_adamw` (Seçilen)** | **`77.29 MB`** | **`8.00`** | **`%100.00`** | **`1.00000`** | **`1.7328`** | **`10,517.2`** |
| `3_mixed_fp16_dynamic_scale` | `38.65 MB` | `4.00` | **`%100.00`** | **`0.99934`** | `1.7329` | `8,876.3` |
| `4_selective_fp32_sensitive_8bit_stages` | `28.87 MB` | `2.99` | **`%100.00`** | `0.19087` | `1.7333` | `8,954.2` |
| `5_error_feedback_8bit_b32` | `41.06 MB` | `4.25` | `%50.79` (kümülatif `%100`) | `0.20595` | `1.7376` | `8,038.2` |
| `6_adaptive_block16_floor1e14` | `24.15 MB` | `2.50` | **`%76.19`** | `0.17762` | `1.7329` | `8,298.8` |

`24 GiB` birleşik bellekte yalnızca **`77.29 MB` (`%0.31`)** yer kaplayan **`PFFP32MetalAdamW`**, niceleme/geri-niceleme çekirdek yükünü ortadan kaldırarak eski 8-bit eniyileyiciden **`+%29.9` daha hızlı (`10,517.2 B/s` vs `8,095.6 B/s`)** çalışmakta ve küçük gradyanları `%100.0` korumaktadır. İlerideki `>= 250M–1B` ölçekleri için `PFMixedPrecisionMetalAdamW` (`4.00 B/param`, `0.99934` kosinüs sadakati) en güçlü sıkıştırılmış seçenektir.
