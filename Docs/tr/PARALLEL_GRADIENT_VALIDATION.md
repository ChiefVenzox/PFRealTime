# Faz 26 — Paralel Geri Yayılım ve Tam Eşlenik (Adjoint) VJP Doğrulaması

## 1. Metal İçinde Türetilen Analitik VJP Çekirdekleri
`PFMetalAssociativeScan.swift` içindeki tüm ileri yönlü Metal çekirdekleri analitik `CustomFunction` VJP türevleriyle eşleştirilmiştir:

1. **Ters Zamanlı Paralel Önek Tarama VJP (`pf_affine_single_block_scan_bwd`)**:
   $\lambda_t = g_t + (m_{t+1} a_{t+1}) \lambda_{t+1}$ eşlenik bağıntısını ters zamanda $O(\log T)$ paralel derinlikte paylaşımlı bellekte çözer.
2. **Atomiksiz İki Geçişli Matris Bellek VJP (`pf_matrix_memory_v6_bwd_bk` & `pf_matrix_memory_v6_bwd_bv`)**:
   `[B, 128, 256]` matris belleğin geri yayılımını `(B * K)` ve `(B * V)` iş gruplarında `simd_sum` indirgemeleriyle yürütür; sıfır atomik çakışma ve sıfır `[B, T, 128, 256]` DRAM tahsisiyle bit düzeyinde deterministik gradyan üretir.
3. **Tam `RMSNorm` Jakobiyen Bant VJP (`pf_rms_band_exact_bwd`)**:
   $\nabla_{\text{un}_t} \mathcal{L} = r_t ( g_{s_t} - s_t \cdot \frac{1}{D}\sum_d g_{s_t,d} s_{t,d} )$ özdeşliğini her zaman adımında tam olarak uygular.

## 2. Ölçülen Gradyan ve Parametre Güncelleme Eşdeğerliği

| Doğrulama Testi | Maks Mutlak Gradyan Hatası | Bağıl L2 Gradyan Hatası | Gradyan Kosinüs Benzerliği | Sonlu Fark Hatası |
|---|---:|---:|---:|---:|
| Kısa Afin Tarama (`T=32, B=2`) | `9,31e-10` | `8,90e-8` | `1,0000000` | `1,42e-4` ($h=10^{-3}$) |
| Standart + `<DOC_RESET>` (`T=128, B=4`) | `4,66e-10` | `9,92e-8` | `1,0000001` | — |
| Çok Bloklu Tarama (`T=640, B=2`) | `4,66e-10` | `8,86e-8` | `1,0000000` | — |
| Uzun Dizi Taraması (`T=1024, B=2`) | `1,86e-9` | `1,15e-7` | `1,0000001` | — |
| Sıfıra Yakın Tutma ($a \approx 10^{-4}$) | `4,66e-10` | `2,47e-8` | `1,0000001` | — |
| Bire Yakın Tutma ($a \approx 0.9997$) | `5,96e-7` | `4,12e-7` | `0,99999994` | — |
| **Tam `PFUnifiedNeuralArchitectureV2-10M` (`10.130.329` param)** | — | **`7,37e-4` (`%0,074`)** | **`0,99999976`** | **1-Adım Optimizatör Maks Ağırlık Farkı: `3,94e-4`** |

Üretim koşusundaki `2.779` adımın tamamında sıfır sayısal anomali (`numericalAnomalies = 0`) gözlenmiştir. Sınıflandırma: **Doğrulandı**.
