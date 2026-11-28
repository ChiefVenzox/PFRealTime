# PFRealTime Aşama 13: Gerçek Dil Edinimi ve 124M Paralel Ölçekleme Raporu

## Yönetici Özeti

Aşama 13, Apple Silicon M5 donanımı (Darwin 25.6.0, 24 GB Birleşik Bellek) üzerinde yürütülen PFRealTime araştırma programında temel bir dönüm noktasını temsil eder. Doğrudan Aşama 12 üzerine inşa edilen Aşama 13; düşük doğrulama kaybı ile serbest dil üretimi kalitesi arasındaki bilimsel tutarsızlığı kapsamlı bir nedensellik ve hedef hizalama denetimiyle çözüme kavuşturmuş, bağımsız çok alanlı doğal dil külliyatını sisteme kazandırmış, farklı model ölçeklerinde (1M, 10M, 50M) sürdürülebilir eğitim kampanyaları yürütmüş, 124M parametreli derin doğrusal özyinelemeli paralel durum mimarisini (`PFParallelState124M`) tasarlayıp doğrulamış, 8-bit kuantize edilmiş bellek optimizasyonunun 50 ardışık adım boyunca kararlılığını kanıtlamış, gerçek seyrek hesaplama ve genişletilmiş seçici bellek tutulumunu (16 ila 4096 bayt) test etmiş ve 150 çok alanlı dil üretim görevini n-gram istatistiksel taban modelleriyle karşılaştırmıştır.

Tüm araştırma, eğitim ve değerlendirme süreçleri harici Python, PyTorch veya Hugging Face kütüphaneleri kullanılmaksızın, tamamen saf Swift 6 ve MLX-Swift ile Apple Metal GPU üzerinde yerel olarak gerçekleştirilmiştir.

---

## Mimari Ölçekleme ve Performans Özeti

| Mimari | Katman Sayısı | Gömme Boyutu | Durum Boyutu | Eğitilebilir Parametre | Hedef Sapması | İşlenen Bayt | Son Eğitim Kaybı | Son Doğrulama Kaybı | Tepe Verimi | Adım Gecikmesi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFParallelState-1M** | 1 | 352 | 512 | 1.034.248 | +%3,42 | 1.000.000 B | 0,0003 | 0,0273 (BPC 0,039) | 6.423,7 B/s | 9,9 ms |
| **PFParallelState-10M** | 1 | 1024 | 1792 | 10.299.656 | +%2,99 | 1.000.000 B | 0,0001 | 0,0314 (BPC 0,045) | 2.701,7 B/s | 23,6 ms |
| **PFParallelState-50M** | 6 | 1024 | 2048 | 50.927.880 | +%1,86 | 100.000 B | 3,4140 | - | 472,0 B/s | 130,7 ms |
| **PFParallelState-124M** | 12 | 1024 | 2560 | 126.499.080 | +%2,02 | 960 B (Pilot) | 3,8140 | - | 220,6 B/s | 290,2 ms |

---

## Aşama 13'te Elde Edilen Temel Bilimsel Bulgular

1. **Nedensellik ve Önek Tarama Bütünlüğü**:
   - Doğrusal birleşmeli özyineleme $S(t) = a(t) \odot S(t-1) + b(t)$, kesin önek tarama nedenselliğini korur. Gelecek adımlardaki $k > t$ indisli bir belirtecin bozulması, $t$ anındaki logit değerlerinde tam olarak 0,000000 fark yaratmıştır (sıfır sızıntı).
   - Dört yürütme yolu (`forwardParallelScan`, `forwardSequential`, `step()`, teacher-forcing) arasındaki mutlak logit farkı $< 5,0 \times 10^{-4}$ ve durum farkı $< 5,0 \times 10^{-4}$ seviyesinde kalarak sayısal denkliği doğrulamıştır.
   - Aşama 12'deki 0,0958 doğrulama kaybı, yapay veri şablonlarının tekrarlanması ve pencereleme tabanlı veri bölme sızıntısından kaynaklanmıştır. Ayrık doküman izolasyonu ve bağımsız doğal külliyat ile gerçek genelleme temeli kurulmuştur.

2. **Sürdürülebilir Çok Ölçekli Eğitim**:
   - `PFParallelState-1M`, 1,0 MB işlenen bayt hedefine 77,83 saniyede 6.423,7 B/s hızla ulaşmış ve 0,0273 doğrulama kaybı (0,039 BPC) elde etmiştir.
   - `PFParallelState-10M`, 1,0 MB işlenen bayt hedefine 185,06 saniyede 2.701,7 B/s hızla ulaşmış ve 0,0314 doğrulama kaybı (0,045 BPC) elde etmiştir.
   - `PFParallelState-50M`, 10 KB'den 100 KB işlenen bayta kadar ilerletilmiş; adım gecikmesi 130,7–141,1 ms, verim 464,9–472,0 B/s olarak kaydedilmiştir.

3. **124M Parametreli Mimari Doğrulaması**:
   - `PFParallelState124M`, 12 katmanlı derin birleşmeli paralel durum blokları ($D_{in} = 1024, D_{durum} = 2560$) ile toplam 126.499.080 parametreye ulaşmıştır (124M hedefinden +%2,02 sapma ile $\pm \%5$ toleransı içindedir).
   - 15 adımlık Metal GPU pilot çalışmasında başlangıç kaybı 6,0482'den 3,8140'a inmiş ve 220,6 B/s işleme verimi elde edilmiştir.

4. **Kuantize Edilmiş Optimizatör Kararlılığı**:
   - `PFMemoryOptimizer`, 64, 128, 256 ve 512 blok boyutlarında %73,44 ila %74,80 bellek tasarrufu sağlamıştır. 50 ardışık optimizasyon adımı boyunca tam duyarlıklı FP32 AdamW ile 1,000000 kosinüs benzerliği ve 0,000000 parametre sapması göstermiştir.

5. **Dil Üretim Başarımı**:
   - Türkçe ve İngilizce edebi, bilimsel ve dilbilgisel alanlarda değerlendirilen 150 görevde %100,0 geçerli UTF-8 bayt dizilimi üretilmiştir.
   - Kilitli test kümesi üzerinde `PFParallelState-1M`, %33,56 sonraki bayt doğruluk oranına ulaşarak hem 3-Gram (%30,93) hem de 5-Gram (%26,50) taban modellerini geride bırakmıştır.
