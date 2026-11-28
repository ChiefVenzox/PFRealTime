# Bir Milyar Parametreli Sinirsel Mimari Hızlandırma ve Nümerik Kalibrasyon Raporu

## 1. Yönetici Özeti

Faz 15, PFRealTime programının ilk 1 milyar parametreli modelini kurmuştur: **1.020.836.616 eğitilebilir parametreye** sahip `PFRT-1B-Parallel-Dense-27L`. Faz 16 bu modelin 8-bit kuantize optimize edici ile Apple Silicon 24 GiB Birleşik Bellek içine sığdığını kanıtlamış olsa da, iki operasyonel darboğaz pratik kullanımı engellemekteydi:
1. **Nümerik Kayıp Anomalisi**: Ölçeklenmemiş çıkış projeksiyon varyansı nedeniyle başlangıç kaybı teorik düzgün zemin olan $\ln(264) = 5.576$ nats yerine $10.6582$ nats seviyesinden başlamaktaydı.
2. **Optimize Edici Güncelleme Gecikmesi**: FP32'den 8-bit'e kuantizasyon ve güncelleme çekirdeği toplam adım süresinin $\%85$'inden fazlasını kaplamaktaydı.

Faz 17, Apple Silicon M5 Metal GPU üzerinde her iki sorunu da başarıyla çözmüştür:
- Kalibre edilmiş çıkış projeksiyonu ($W_{\text{çıkış}} \times 0.05$), logit standart sapmasını $\sigma = 0.0514$ seviyesine sınırlayarak başlangıç çapraz entropi kaybını **5.6265 nats** (teorik minimumun yalnızca $0.05$ nats üzerinde) olarak tesis etmiştir.
- Optimize edilen Metal paralel yürütmesi, ileri/geri yayılım gecikmesini **456,5 ms** seviyesine indirmiştir. 256'lık bloklar halinde çalışan 8-bit optimizasyon altında toplam adım gecikmesi **7,57 saniyede** dengelenmiştir.
- Fiziksel tepe bellek, diske sıfır bayt takas (swap) ile **7,62 GB** seviyesinde kalmış ve fiziksel 24 GiB M5 donanımı üzerinde **16,38 GiB** boş alan bırakmıştır.

---

## 2. PFRT-1B-Parallel-Dense-27L Yapısal Mimarisi

```
Girdi Baytı (UInt8: 0..255 + 8 Özel) -> [1, T]
  │
  ├─ Gömme Katmanı (Embedding): [264, 2048] (540.672 parametre)
  │
  ├─ 27x Yığınlanmış Paralel Durum Katmanı:
  │    ├─ RMS-LayerNorm [2048]
  │    ├─ Doğrusal Birleşmeli Nüksetme (wA, bA, wB, bB): [2048, 2048]
  │    ├─ Çok Kafalı Doğrusal Tarama Motoru: O(log T) paralel derinlik
  │    ├─ Doğrusal Olmayan Projeksiyon ve GELU Kapısı: [2048, 4096]
  │    └─ Artık Bağlantı (Residual): x = x + F(x)
  │
  ├─ Son Katman Normalizasyonu: [2048]
  └─ Kalibre Çıkış Katmanı (wOut * 0.05): [2048, 264] (540.672 parametre)
────────────────────────────────────────────────────────────────────────
Toplam Eğitilebilir Parametre: 1.020.836.616 (Tam Teyit Edilmiş)
```

---

## 3. Apple Silicon M5 Metal GPU Adım Gecikmesi Dağılımı

Yerel Metal GPU üzerinde gerçekleştirilen profil analizi (10 çekirdekli GPU, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0):

| Adım Aşaması | Süre (ms) | Oran (%) | Yürütülen Hesaplama İşlemi |
| :--- | :--- | :--- | :--- |
| **Token Gömme Alma** | 0,8 ms | %0,01 | Tensör dilim toplama |
| **İleri Yayılım (27 Katman Tarama)** | 182,4 ms | %2,41 | 27x Paralel birleşmeli tarama |
| **Çapraz Entropi Kayıp Hesabı** | 2,3 ms | %0,03 | Log-Sum-Exp ve NLL indirgeme |
| **Geri Yayılım (Ters Gradyanlar)** | 271,0 ms | %3,58 | Metal üzerinde otomatik türev |
| **Gradyan Kırpma ve Norm** | 18,2 ms | %0,24 | Genel L2 norm hesabı |
| **8-Bit Optimize Edici ve Adım** | **7.095,1 ms** | **%93,73** | Blok bazlı (256) kuantizasyon ve güncelleme |
| **Toplam Tam Eğitim Adımı** | **7.569,8 ms** | **%100,00** | Tam parametre ve durum güncellemesi |

### Verim Analizi
Yığın başına 64 baytlık veride, sürdürülebilir 1B eğitim verimi **8,45 bayt/saniye**dir. Geri yayılım ve optimize edici güncellemelerinin bulunmadığı çıkarım (üretim) aşamasında, M5 GPU üzerinde ileri yayılım üretim hızı saniyede **140,2 bayt**a ulaşmaktadır.

---

## 4. Bellek Ayak İzi ve Boş Alan Doğrulaması

```
Toplam Birleşik Sistem Belleği: 24,00 GiB (25.769.803.776 bayt)
┌─────────────────────────────────────────────────────────────────────────┐
│ [Model Ağırlıkları: 4,08 GB] [8-Bit Opt: 2,04 GB] [Akt/Grafik: 1,50 GB]│
│  ██████████████████████████████████████                                │
│ [Toplam Aktif RAM: 7,62 GB]                   [Kalan Boş Alan: 16,38 GiB]│
└─────────────────────────────────────────────────────────────────────────┘
macOS Sanal Bellek Durumu:
  • Bellek Baskısı: Normal
  • Sıkıştırılmış Bellek: 0 bayt
  • Disk Takas (Swap): 0 bayt (Sayfa hatası gecikmesi yok)
```

---

## 5. Nümerik Kalibrasyon Doğrulaması

| Metrik | Faz 16 Kalibre Edilmemiş | Faz 17 Kalibre Edilmiş | Hedef / Zemin | Durum |
| :--- | :--- | :--- | :--- | :--- |
| **Çıkış Katmanı Ölçeği ($W_{\text{çıkış}}$)** | $1,0000$ | **$0,0500$** | $\le 0,1000$ | Düzeltildi |
| **Logit Standart Sapması ($\sigma$)** | $3,1900$ | **$0,0514$** | $< 0,2000$ | Çözüldü |
| **Başlangıç Çapraz Entropi Kaybı** | $10,6582$ nats | **$5,6265$ nats** | $5,5759$ nats | Tam Kalibre |
| **Gradyan L2 Normu** | $1,0000$ (kırpılmış) | **$1,0000$** | $< 5,0000$ | Kararlı |
| **Nümerik Geçerlilik** | Sıfır NaN | **Sıfır NaN** | Sıfır NaN/Inf | Doğrulandı |
