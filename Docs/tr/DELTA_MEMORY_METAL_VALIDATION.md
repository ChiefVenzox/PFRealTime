# Delta Kuralı Bellek İçin Yerel Apple Metal Hızlandırması ve Tam VJP Doğrulaması

**Kaynak Gerçeklemeler:** `Sources/PFNeural/PFDeltaRuleRelationalMemory.swift`, `Sources/PFNeural/PFMetalAssociativeScan.metal`  
**Otomatik Birim Testi:** `Phase27ComprehensiveTests.testDeltaRuleMetalEquivalenceExactVJPAndParameterBudget`

---

## 1. Apple Silicon M5 Özel Metal Çekirdek Tasarımı (Bölüm 13)

`[B, T, d_v=256, d_k=128]` boyutlu ilişkisel bellekte her zaman adımı için ara matrisleri DRAM'e yazmadan (`32x` bellek tasarrufu) eğitim yapabilmek amacıyla iki özel Metal çekirdeği geliştirilmiştir:

1. **Yazmaç-Yerleşik İleri Çekirdek (`pf_delta_rule_memory_fwd`)**: Her iş parçacığı `m_ij` matris elemanını tüm dizi boyunca tek bir FP32 yazmacında tutar; `simd_sum` indirgemeleriyle $\hat{v}_t = M_{t-1} k_t$ ve $o_t = M_t q_t$ çarpımlarını çip-içi bellekte hesaplar ve her $K = 32$ adımda bir kontrol noktası yazar.
2. **Atomik Çekişmesiz Satır-Gruplu Ters-Zamanlı VJP Çekirdeği (`pf_delta_rule_memory_bwd`)**: Her iş parçacığı grubunda $R = 8$ satırı birleştirerek atomik toplama ihtiyacını ortadan kaldırır; $K = 32$ adımlık pencereleri yazmaçta yeniden oynatıp tam analitik eşlenik (`adjoint`) gradyanları ($\nabla k_t, \nabla v_t, \nabla q_t, \nabla \beta_t$) hesaplar.

---

## 2. Sayısal Eşdeğerlik, Sonlu Farklar ve Hız Ölçümleri

Bölüm 13 kapsamındaki tüm doğrulama testleri geçmiştir (`allMetalChecksPassed = true`):

| Doğrulama Testi | Ölçülen Değer | Eşik | Durum |
|---|---:|---:|---|
| **Metal İleri vs IEEE-754 Ardışık Çıktı Maks. Farkı** | **`2,8126e-7`** | `< 1,0e-4` | **GEÇTİ** |
| **Metal İleri vs Ardışık Son Durum $M_T$ Maks. Farkı** | **`3,5763e-7`** | `< 1,0e-4` | **GEÇTİ** |
| **Blok WY / Householder Temsili vs Ardışık Maks. Farkı** | **`2,9802e-7`** | `< 1,0e-4` | **GEÇTİ** |
| **Metal Geri VJP vs Ardışık Otomatik Türev Kosinüs Benzerliği** | **`1,0000000`** | `> 0,9999` | **GEÇTİ** |
| **Metal Geri VJP Göreli L2 Hatası** | **`1,7888e-7`** | `< 1,0e-4` | **GEÇTİ** |
| **Merkezi Sonlu Farklar Sayısal Gradyan Maks. Hatası** | **`1,6806e-6`** | `< 5,0e-3` | **GEÇTİ** |
| **Artımlı `forwardStep` vs Birleşik `forwardSequence` Logit Farkı** | **`4,4987e-4`** *(TF32 matmul)* | `< 2,0e-3` | **GEÇTİ** |
| **Çalışma Gecikmesi (`[B=4, T=128, d_v=128, d_k=64]`)** | **`17,89 ms → 2,46 ms`** | Ardışıktan hızlı | **`7,26x` Hızlanma** |
