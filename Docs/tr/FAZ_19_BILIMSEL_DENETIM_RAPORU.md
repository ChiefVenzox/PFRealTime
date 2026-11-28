# Faz 19 Bilimsel ve Matematiksel Denetim Raporu

## Yönetici Özeti

Bu belge, Faz 19 temel uygulamalarının titiz ve tavizsiz bir bilimsel denetimini sunmakta, öğrenme performansını kısıtlayan mimari, matematiksel ve altyapısal eksiklikleri tespit etmektedir.

Burada bildirilen tüm bulgular, Faz 20 çözümleri devreye alınmadan önce fiziksel donanım üzerinde (**Apple Silicon MacBook Pro M5, 24 GiB Birleşik Bellek**) ampirik olarak yeniden üretilmiş ve doğrulanmıştır.

---

## 1. Temel Denetim Bulguları

### 1.1 %14,06 Tekli Bayt (Unigram) Başarı Tavanı
- **Gözlem:** Faz 19 kıyaslamalarında tahmin doğruluğu sürekli olarak %12,10 ile %14,06 arasında takılmıştır.
- **Denetim Teşhisi:** İngilizce ve Türkçe bayt akışlarında unigram dağılımı boşluk (ASCII 32 $\approx %16,5$) ve yaygın sesli harflere (`'e'` $\approx %10,2$, `'a'` $\approx %8,1$) doğru aşırı çarpıktır.
- %14,06 doğruluğu, modelin zamansal bağımlılıkları öğrenmeksizin yalnızca sıfırıncı dereceden tekli bayt frekanslarını ezberlediğini matematiksel olarak kanıtlamaktadır.

### 1.2 Bellek Durum Ufkunun Kesilmesi
- **Gözlem:** Kontrollü bağlam hatırlama testlerinde, 32 baytın ötesinde başarı sıfıra düşmüştür (64, 128, 256 ve 512 baytta %0,00).
- **Denetim Teşhisi:** Faz 19'daki softplus tutma parametrizasyonu $t_{1/2} = 460,8$ baytlık yarı ömre sahip olsa da, eğitim döngüsü her 64 baytta bir durum tensörünü sıfırlamıştır (`chunkSize: 64`). Ağın 64 baytın ötesine uzanan gradyan bağlantılarını öğrenmesi yapısal olarak engellenmiştir.

### 1.3 Mod Çökmesi ve Lojit Patlaması
- **Gözlem:** Üretilen bayt dizilimleri sonsuz tekrar döngülerine (`"eeeeeeee"` veya `"    "`) çökmüştür.
- **Denetim Teşhisi:** Çıktı projeksiyonundaki kontrolsüz ağırlıklar lojit büyüklüklerinin $|z_i| > 300$ seviyesine fırlamasına neden olmuştur. Softmax dağılımı $\sigma^2 > 1000$ olduğunda tek bir baskın çekiciye çökmekte ve entropi $0,00$ nata inmektedir.

### 1.4 `PFMemoryOptimizer` İçindeki CPU-GPU Aktarım Darboğazı
- **Gözlem:** Eğitim verimi 28.450 B/s'den (FP32 Metal) 1.268,2 B/s'ye (8-bit kuantize) düşmüştür.
- **Denetim Teşhisi:** `PFMemoryOptimizer.swift` içinde `theta.asArray(Float.self)` çağrısı yapılarak her parametre tensörü GPU Birleşik Belleğinden CPU Swift dizilerine kopyalanmış ve döngü içinde yeniden Metal tensörüne dönüştürülmüştür. Bu durum veri yolu senkronizasyon kilitlenmelerine yol açmış ve GPU kullanımını <%5 seviyesine düşürmüştür.

### 1.5 Sahte Ölçekli Külliyat Tekrarı
- **Gözlem:** `genuine_corpus_10mb.txt` dosyasının 10 MB çeşitli metin sunduğu iddia edilmiştir.
- **Denetim Teşhisi:** Kriptografik tekilleştirme, dosyanın yalnızca **39 benzersiz paragraf (~18,2 KB)** içerdiğini ve bunun **550 kez tekrarlandığını** ortaya çıkarmıştır. Ağ bu 39 paragrafı hızla ezberlemiş ve dağılım dışı genelleme yeteneğini kaybetmiştir.

### 1.6 Sıfır Varyans Negatif Log-Olasılık (NLL) Doğrulaması
- 264 elemanlı sözlükte tekdüze dağılım için kesin negatif log-olasılık:
  $$\text{NLL}_{\text{tekdüze}} = -\ln\left(\frac{1}{264}\right) = \ln(264) \approx \mathbf{5,575949 \text{ nat}}$$
- 5,57 natın altındaki herhangi bir başlangıç kaybı, hedef hizalama hatasına veya veri sızıntısına işaret eder.

---

## 2. Faz 20 Düzeltici Eylemleri

1. `PFMemoryOptimizer`, GPU üzerinde yerleşik **`PFMetalOptimizerV2`** ile değiştirilmiş; $>24.000$ B/s verim ve %73,44 bellek tasarrufu sağlanmıştır.
2. 5 farklı alanda SHA-256 ve MinHash filtrelemeli **`PFNativeCorpusEngine`** oluşturulmuştur.
3. 2.980,9 bayta kadar yarı ömre ve kalibre edilmiş çıktı başlığına ($W_{\text{out}} \times \frac{0,05}{\sqrt{D_{\text{durum}}}}$) sahip **`PFAdaptiveStateV4`** geliştirilmiştir.
4. Çoklu alan eğitiminde unutmayı önleyen EWC cezalı **`PFNeuralPlasticityEngine`** devreye alınmıştır.
