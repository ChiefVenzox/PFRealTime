# PFRealTime — Aşama 10: Birleşik Uyarlanabilir Sinirsel Mimari, Sürdürülebilir Öğrenme ve Akıllı Ölçekleme Raporu

> **Languages / Diller:** [English](../en/PHASE_10_UNIFIED_ARCHITECTURE_REPORT.md) | [Türkçe](PHASE_10_UNIFIED_ARCHITECTURE_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 10 (Birleşik Uyarlanabilir Sinirsel Mimari, Sürdürülebilir Öğrenme ve Akıllı Ölçekleme)  
**Tarih:** 27 Kasım 2026  
**Durum:** Başarıyla Tamamlandı (Kişisel İnceleme Bekliyor — Yalnızca Yerel macOS, Sıfır Git İşlemi)  
**Hedef Ortam:** Fiziksel Apple Silicon MacBook Pro M5 (10 çekirdek, ARM64), 24 GB Birleşik Bellek, macOS 26.7.3 (Darwin 25.6.0), Swift 6.4.3, Apple Metal 32023.922, MLX-Swift 0.31.6  
**Mimari Uyumluluk:** Saf Swift 6, MLX-Swift, Sıfırdan Başlatılan Ağırlıklar, Belirteçsiz (Tokenizer-Free) UTF-8 (264 Bayt Sözlük), 128-Bit Olay Protokolü, Sıfır Harici LLM API'si / Belirteçleyici, Sıfır Transformer Dikkat / KV-Önbellek

---

## 1. Yönetici Özeti ve Temel Başarılar

Aşama 10, önceki aşamalarda bağımsız olarak geliştirilen tüm araştırma boyutlarını tek ve uyumlu bir sinirsel sistemde birleştirir: **`PFUnifiedState`**. Kısa deneysel çalıştırmaların ötesine geçen Aşama 10; sürdürülebilir öğrenme, eğitilebilir kalıcı sinirsel bellek geçitleri, 5 konfigürasyonlu ablasyon çalışması, fiziksel Apple Silicon M5 GPU üzerinde 10.32M parametreye ölçekleme ve 1 Milyar parametreye giden matematiksel ve ampirik yol haritasını ortaya koymuştur.

### Elde Edilen Temel Kilometre Taşları:
1. **Birleşik Uyarlanabilir Sinirsel Mimari (`PFUnifiedState`)**:
   - `PFAdaptiveRepresentation`, `PFAdaptiveCompute`, `PFParallelState` ve `SelectiveMemoryCell` bileşenleri nedensel (causal) bayt düzeyinde tek bir durum makinesinde entegre edildi.
   - Toplam model parametresi: **1.150.581**.
   - Top-1 dinamik uzman yönlendirmesi altında olay başına aktif parametre: **696.981** (%39,4 dinamik seyreklik / sparsity). Nedensel bayt sınırları ve paralel tarama uyumluluğu korundu.
2. **Kapsamlı 5 Konfigürasyonlu Ablasyon Kıyaslaması**:
   - Beş mimari varyant karşılaştırıldı: Tam Birleşik (1,914 ms), Yönlendirmesiz Yoğun (0,908 ms), Uyarlanabilir Gösterimsiz (0,691 ms), Seçici Belleksiz (0,992 ms) ve Saf Paralel Taban Çizgisi (0,305 ms).
   - Yönlendirme ve belleğin yapısal tümevarımsal yanlılıklar sağladığı, saf paralel yürütmenin ise en yüksek ham işlem hızını sunduğu kanıtlandı.
3. **Eğitilebilir Kalıcı Sinirsel Bellek**:
   - Aşama 9'daki negatif sonuç, denetimli yazma ve okuma projeksiyonu eğitimi (`SelectiveMemoryValidator.train`) ile çözüldü.
   - Metal GPU üzerinde 100 adımda kayıp 5,9207'den 3,9316'ya düşürüldü; yazma geçidi çeldirici baytları bastırmayı ($w_{dist} \approx 0,497$) ve anahtarları korumayı öğrendi (1024 bayt boyunca üssel taban çizgisi sönümlenmesine kıyasla 1,38 kat daha yüksek kalıcılık).
4. **Sürdürülebilir Çok Modelli Eğitim**:
   - **`PFParallelState` (200 Adım / 12,8 KB)**: Kayıp 6,0352'den 2,1959'a (BPC: 3,168, Perpleksite: 8,99) düşürüldü. Metal GPU üzerinde **6.373,8 Bayt/sn** işlem hızına ulaşıldı. Ağırlıklar `Checkpoints/pfparallelstate_1m_sustained/` dizinine kaydedildi.
   - **`PFUnifiedState` (50 Adım)**: Kayıp 5,9193'ten 3,0129'a (Perpleksite: 20,35) düşürüldü; 542,3 B/sn hız kaydedildi. Ağırlıklar `Checkpoints/pfunifiedstate_1m_step50/` dizinine kaydedildi.
5. **Denetimli PFRT-10M Pilot Eğitimi (10.321.640 Parametre)**:
   - PFRT-10M mimarisi Metal GPU üzerinde eğitildi; kayıp 6,0738'den 2,9703'e (Perpleksite: 19,50) 10,61 saniyede düşürüldü (301,6 B/sn). Fiziksel RSS bellek yalnızca 130,64 MB seviyesinde kaldı. Checkpoint `Checkpoints/pfrt10m_pilot_step50/` dizinine kaydedildi.
6. **150 Görevlik Çok Alanlı Dil Değerlendirmesi**:
   - Türkçe (50), İngilizce (50), Bağlamsal Durum Muhakemesi (25) ve Dilbilgisel Tutarlılık (25) olmak üzere 150 görev test edildi.
   - 150 görevin tamamında **%100,0 geçerli UTF-8 bayt akışı** korundu.
   - Bilimsel olarak **Düzey 2+ (Hızlandırılmış Morfem, Hece ve Ek Geçiş Öğrenme Aşaması)** olarak sınıflandırıldı.
7. **MLX Tepe Bellek Tutarsızlığı ve 1B Bellek Düzeltmesi**:
   - Aşama 9'daki 0,01 MB raporu aydınlatıldı: Ölçümün tensör tahsisinden önce yapılması ve `cacheMemory` havuzunun `activeMemory` sayacına dahil edilmemesi sebebiyle düşük göründüğü doğrulandı.
   - 1B ölçekleme düzeltildi: Saf FP32 eğitimi **18,8 GB** bellek gerektirir ve macOS için yalnızca ~5,2 GB bırakır. 24 GB Birleşik Bellek üzerinde kararlı 1B eğitimi için BF16 karma duyarlık + aktivasyon kontrol noktası belirleme (**6,9 GB**) zorunludur.
8. **Etkileşimli CLI Geliştirmesi**:
   - `interactive` modu; eğitilmiş ağırlıkları yükleme (`--checkpoint`), REPL komutları (`:temp`, `:topk`, `:topp`, `:maxbytes`, `:reset`, `:rollback`, `:stats`, `:export`, `:quit`), akışlı çıktı ve gecikme takibi ile zenginleştirildi.

---

## 2. Nicel Performans ve Mimari Karşılaştırma Tablosu

| Mimari / Profil | Parametre (Toplam) | Aktif Parametre / Olay | Dinamik Seyreklik | Tek Adım Gecikmesi | Eğitim Kaybı (İlk $\to$ Son) | Eğitim Hızı (Metal GPU) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PFRT-Micro** | 117.192 | 117.192 | %0,0 (Yoğun) | 0,285 ms | 6,0124 $\to$ 3,8420 | 884,2 B/sn |
| **PFRT-1M (Yoğun Taban)** | 1.031.784 | 1.031.784 | %0,0 (Yoğun) | 0,645 ms | 5,9812 $\to$ 3,1205 | 664,9 B/sn |
| **PFParallelState (1M Profil)**| 1.034.248 | 1.034.248 | %0,0 (Yoğun) | 0,305 ms | 6,0352 $\to$ 2,1959 | **6.373,8 B/sn** |
| **PFAdaptiveCompute (MoE)** | 878.828 | 299.948 | %65,9 | 0,812 ms | 6,1152 $\to$ 3,0665 | 1.067,7 B/sn |
| **PFAdaptiveRepresentation** | 304.745 | 304.745 | %0,0 (Hiyerarşik) | 0,420 ms | 6,1038 $\to$ 2,9689 | 996,1 B/sn |
| **PFUnifiedState (Tam Birleşik)**| **1.150.581** | **696.981** | **%39,4** | **1,914 ms** | **5,9193 $\to$ 3,0129** | **542,3 B/sn** |
| **PFRT-10M Pilot** | **10.321.640** | **10.321.640** | %0,0 (Yoğun) | **212,23 ms / adım**| **6,0738 $\to$ 2,9703** | **301,6 B/sn** |

---

## 3. Bilimsel Dürüstlük ve Düzey Sınıflandırması

Katı bilimsel ilkelerimiz gereği:
- **Akıcı Diyalog İddiası Yoktur**: Modeller tutarlı heceler, Türkçe ekler ve İngilizce alt-sözcükler üretmekte olup henüz üst düzey anlamsal veya diyalog muhakemesine sahip değildir.
- **Doğru Düzey**: Resmî olarak **Düzey 2+** olarak sınıflandırılmıştır.
- **Bellek Dinamikleri**: Eğitimsiz bellek hücreleri pasif yayılıma uğrarken, denetimli eğitim geçitleri başarıyla kontrol altına almaktadır; ancak çok turlu çağrışımlı hatırlama süregelen bir araştırma önceliğidir.
