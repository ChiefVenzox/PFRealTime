# Faz 26 — Yerel Metal Birleşmeli Paralel Önek Tarama ve Özyinelemeli Çekirdek Mimarisi

## 1. `PFAdaptiveMemoryV6` Matematiksel Birleşmelilik (Associativity) Denetimi
Modeli yaklaşıklaştırmak yerine `PFAdaptiveMemoryV6` bileşenlerinin her biri matematiksel olarak denetlenmiştir:

| Bileşen | Birleşmeli mi? | Tam Matematiksel Formülasyon ve Yürütme Stratejisi |
|---|---|---|
| Afin Kapılı Özyineleme $s_t = a_t \odot s_{t-1} + b_t$ | **Evet** | $(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1,\; b_2 + a_2 \odot b_1)$ — Hillis-Steele paylaşımlı bellek paralel taraması (`pf_affine_single_block_scan_fwd`) ve çok bloklu hiyerarşik birleştirme (`scanAffineInclusive`) |
| Belge Sınırı Sıfırlama (`<DOC_RESET> = 258`) | **Evet** | $a_{\text{eff}}(t) = m_t \cdot a_t$ özdeşliğiyle tam olarak soğurulur ($m_t = 0$ geçmiş durumu sıfırlar) |
| İlişkisel Matris Bellek $M_t \in \mathbb{R}^{128 \times 256}$ | **Evet** | Kapılar yalnızca $x_t$'ye bağlıdır; `[B, T, 128, 256]` ara tensörünü DRAM'de oluşturmadan birleşik `pf_matrix_memory_v6_fwd` çekirdeğinde yürütülür |
| 5 Bağlaşık RMS-Normlu Vektör Bandı (`Fast..Ultra`) | **Hayır** | Adım-içi `RMSNorm` doğrusal olmayan skaler bölme içerdiğinden matematiksel olarak birleşmeli değildir; yaklaşım hatası yapmamak için 5 iş-grubu yerleşik `simd_sum` Metal çekirdeği (`pf_rms_band_exact_fwd`) ve 4 toplu GEMM ile %100 tam olarak hesaplanır |
| Bağlam Modülasyonlu Hiyerarşi (Aşama 1–3) | **Evet** | Zamansal bağımlılık yoktur; tüm `[B, T, D]` konumlarında paralel Metal GEMM olarak çalışır |

## 2. İleri Yönlü Sayısal Eşdeğerlik ve Hızlanma Ölçümleri

| Test Koşulu | Yığın x Uzunluk x Boyut | Maks İleri Fark | Maks Durum Farkı | Durum |
|---|---|---:|---:|---|
| Kısa Dizi | `2 x 32 x 32` | `2,38e-7` | `1,19e-7` | Başarılı |
| Standart + `<DOC_RESET>` | `4 x 128 x 64` | `4,77e-7` | `2,38e-7` | Başarılı |
| Çok Bloklu Hiyerarşik Tarama | `2 x 640 x 32` | `2,38e-7` | `1,19e-7` | Başarılı |
| Uzun Dizi Taraması | `2 x 1024 x 32` | `7,15e-7` | `2,38e-7` | Başarılı |
| Sıfıra Yakın Tutma ($a \approx 10^{-4}$) | `2 x 64 x 16` | `5,96e-8` | `5,96e-8` | Başarılı |
| Bire Yakın Tutma ($a \approx 0.9997$) | `2 x 64 x 16` | `3,81e-6` | `3,81e-6` | Başarılı |
| **Tam Eğitilmiş `PFUnifiedNeuralArchitectureV2-10M`** | `4 x 128` (`10,13M` param) | **`1,45e-4` bağıl L2** (`Kayıp: 6,3976 vs 6,3982`) | **`1,49e-3`** | **Başarılı (`5,52x` Release hızlanma)** |

Güvenilir ardışık geri dönüş yolu (`useAcceleratedMetalKernels = false`) korunmuştur. Sınıflandırma: **Doğrulandı**.
