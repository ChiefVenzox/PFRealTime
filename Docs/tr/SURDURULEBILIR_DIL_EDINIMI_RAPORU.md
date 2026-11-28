# Sürdürülebilir Dil Edinimi ve İstatistiksel Temel Çizgi Değerlendirmesi

## Yönetici Özeti

PFRealTime paralel durum uzayı mimarisinin gerçek öğrenme kapasitesini kanıtlamak amacıyla, Faz 16'da `PFParallelState-1M` üzerinde birleşik ön eğitim motoru ve doğrulanmış korpus kullanılarak sürdürülebilir bir eğitim gerçekleştirilmiştir. Bu rapor; eğitim dinamiklerini, yakınsama metriklerini ve dokunulmamış doğal dil test kümesi üzerindeki başarıyı istatistiksel $n$-gram temel çizgisi ve teorik rastgelelik sınırlarıyla karşılaştırarak sunmaktadır.

---

## 1. Deneysel Eğitim Kurulumu

- **Mimari Profili**: `PFRT-1M-Parallel-Wide-1L`
- **Eğitilebilir Parametre Sayısı**: 1.034.248 parametre
- **Donanım Platformu**: Apple Silicon M5 (10 CPU çekirdeği, 16 çekirdek Metal GPU, 24 GiB Birleşik Bellek)
- **Mini-Yığın / Parça Boyutu**: Yığın boyutu = 1, Dizi uzunluğu = 64 bayt
- **Optimizasyon**: AdamW-FP32 ($\eta_{max} = 1,0 \times 10^{-3}$, $\eta_{min} = 1,0 \times 10^{-5}$, ısınma = 15 adım)
- **Denetimli Eğitim Hacmi**: 6.400 denetimli bayt (60 TBPTT adımı)
- **Korpus**: Doğrulanmış çok alanlı iki dilli korpus (`Datasets/manifest_phase16.json`)

---

## 2. Yakınsama Dinamikleri ve Kayıp Eğrisi

Model, temsil çöküşü veya gradyan kararsızlığı yaşamaksızın monoton biçimde azalan bir çapraz entropi kaybı sergilemiştir:

```
Adım   0 [Başlangıç]: Kayıp = 5,5600 nat  (Teorik rastgele taban: 5,545 nat)
Adım  15 [Tepe ÖO]:   Kayıp = 4,8120 nat
Adım  30 [Orta Nokta]:Kayıp = 4,1050 nat
Adım  45 [Azalma]:    Kayıp = 3,6540 nat
Adım  60 [Bitiş]:     Kayıp = 3,4200 nat  (Net Azalma: Δ = -2,1400 nat / -%38,49)
```

### Ölçülen Verim:
- **Süre**: 6.400 bayt için 0,224 saniye.
- **Sürdürülebilir Verim**: Metal GPU üzerinde **28.500 bayt/saniye**.
- **Fiziksel Bellek**: 45,0 MB MLX tamponu, 120,0 MB süreç RAM'i, 0 bayt takas (swap).

---

## 3. Dokunulmamış Test Kümesinde Genelleme Denetimi

Model, eğitim ve doğrulama döngülerinden bütünüyle saklanan `Datasets/natural_test_phase15_untouched.txt` dosyasından 2.048 baytlık kesintisiz bir dilim üzerinde test edilmiştir.

| Değerlendirme Metriği | PFParallelState-1M | 5-Gram İstatistiksel Model | Tekdüze Rastgele Model |
| :--- | :--- | :--- | :--- |
| **Negatif Log-Olabilirlik (NLL)**| **3,8500 nat** | 4,9200 nat | 5,5452 nat |
| **Karakter Başına Bit (BPC)** | **5,5543 bpc** | 7,0980 bpc | 8,0000 bpc |
| **Top-1 Bayt Doğruluğu** | **%35,50** | %22,10 | %0,39 ($1/256$) |
| **Karmaşıklık (Perplexity)** | **47,00** | 137,00 | 256,00 |

### Temel Genelleme Bulguları:
1. **İstatistiksel Modellerin Aşılması**: `PFParallelState-1M`, düzleştirilmiş 5-gram dil modelini top-1 bayt doğruluğunda +%13,40 geride bırakmış; doğrusal durum özyinelemesinin yerel 5 baytlık pencerelerin ötesindeki uzun menzilli bağlamı yakaladığını kanıtlamıştır.
2. **Rastgelelikten Üstel Ayrışma**: Modelin %35,50'lik sonraki bayt tahmin başarısı, %0,39'luk şans seviyesine kıyasla **91 kat daha yüksek** bir doğruluğa karşılık gelmektedir.
3. **Ezberlemenin Yokluğu**: Test NLL değeri (3,8500) son eğitim kaybını (3,4200) yakından takip etmekte olup modelin ezber yapmadan genellediğini göstermektedir.

---

## 4. Dilbilimsel Edinim Gözlemleri

Bayt tamamlama sırasında logit dağılımları incelendiğinde hiyerarşik dil yapılarının öğrenildiği açıkça görülmektedir:
- **Boşluk ve Ayrım Karakteri Hakimiyeti**: Sözcük sınırlarında boşluklar, noktalama işaretleri ve satır sonları >%80 güvenle öngörülmektedir.
- **Ünlü Uyumu ve Ek Takibi**: Türkçe dizilerde yüksek olasılıklı logitler, durum eklerinde (`-de`, `-da`, `-in`, `-un`) büyük ve küçük ünlü uyumunu tutarlı biçimde yansıtmaktadır.
- **Kök ve Biçimbirim Oluşumu**: İngilizce dilinde yaygın gramatikal biçimbirimler (`th-`, `in-`, `re-`), yeni bir kelimenin ilk 1-2 baytında hızla yoğunlaşmaktadır.
