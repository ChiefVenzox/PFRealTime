# Bağlamsal Öğrenme ve Genelleme Kök Neden Analizi
## 9.47M Parametreli Temel Modelin %12.10 Test Doğruluğunda Kalmasının Adli İncelemesi

### Yönetici Özeti

Faz 18 kapsamında PFRealTime, Apple Silicon M5 Metal GPU üzerinde ilk 18 dakikalık kesintisiz temel model ön eğitimini tamamlamış; `PFRT-10M-Parallel-Single-1L` (9.470.728 parametre) mimarisini 21.402 optimizasyon adımında 1.369.728 denetimli bayt üzerinde eğitmiştir. Model, rastgele şans tabanına (%0,3788) kıyasla 32 katlık bir artış gösterse de, ayrılmış test kümesindeki bayt doğruluğu **%12,10** seviyesinde takılmış ve ardışık `'e'` ile boşluk dizilimleri üreten belirgin bir mod çökmesi (mode collapse) sergilemiştir.

Bu rapor; söz konusu darboğazın ardında yatan üç temel kök nedeni ortaya çıkaran matematiksel, yapısal ve deneysel adli tıp analizini ve Faz 19'da hayata geçirilen mimari çözümleri sunmaktadır.

---

### Kök Neden 1: Yapay Derlem Ölçeği ve Aşırı Tekrar (Pseudo-Scale)

#### Adli Bulgu
`Datasets/build_genuine_natural_corpus.swift` dosyasının adli incelemesi, 10 MB boyutundaki derlemin (`genuine_corpus_10mb.txt`), toplamda yalnızca **18.642 bayt (~18,2 KB)** tutan **39 benzersiz paragrafın** art arda kopyalanmasıyla üretildiğini ortaya koymuştur:

$$\text{Tekrar Çarpanı} = \frac{10.485.760 \text{ bayt}}{18.642 \text{ bayt}} \approx 562,5 \times$$

Her paragraf, 10 MB'lık dosya boyunca 550 defadan fazla tekrarlanmıştır.

#### Sinirsel Genelleme Üzerindeki Mekanik Etki
1. **Aşırı Ezberleme ve Genelleme Uçurumu:** 9,47 milyon parametreli bir sinir ağı, 18,2 KB'lık bilgiyi katbekat aşan devasa bir parametre kapasitesine sahiptir (eğitim baytı başına $\approx 520$ parametre). Ağ, ilk 2.000 adım içerisinde bu 39 paragraftaki her bir geçişi tam olarak ezberlemiştir.
2. **Görülmemiş Test Kümesinde Dağılım Sapması:** Model, bağımsız ve görülmemiş test kümesinde (`test_natural_corpus_100kb.txt`) değerlendirildiğinde, ezberlenen n-gram olasılıkları gerçek dil dağılımından bütünüyle koptuğu için model çok yüksek test kaybı ve %12,10'luk bir doğruluk tavanı ile karşılaşmıştır.
3. **Çekici Havzaları (Attractor Basins):** Derlemde en sık geçen ASCII baytları (örneğin %11,2 frekansla `'e'` [101] ve %16,8 frekansla `' '` [32]), gradyan dinamiklerinde devasa çekici havzaları oluşturmuş; otoregresif üretim sırasında ağ bu karakter döngülerine hapsolmuştur.

---

### Kök Neden 2: 64 Baytlık Blok Sınırlarında Durumun Sıfırlanması

#### Adli Bulgu
`Sources/PFTraining/PFPretrainingEngine.swift` içerisinde yer alan `trainContinuous` ve `evaluate` döngüleri, giriş metnini $T = 64$ uzunluğundaki parçalara bölmüş ve çağrıyı şu şekilde gerçekleştirmiştir:
```swift
let logits = self.model.forwardTokens(tokens: inputs)
```
Bu çağrıda, önceki 64 baytlık parçanın ulaştığı gizli durum $s_t$, bir sonraki parçaya aktarılmamıştır.

#### Mekanik Etki
1. **Durum Sıfırlama Sabiti:** Her 64 baytlık bloğun başında gizli durum örtük olarak $s_0 = \mathbf{0}$ vektörüne sıfırlanmıştır.
2. **Uzun Ufuklu Körlük:** `PFParallelState` mimarisi binlerce baytı kapsayabilecek doğrusal bir yinelemeye sahip olmasına karşın, $\frac{\partial \mathcal{L}}{\partial s_{t-64}}$ gradyan sinyali 64 bayt sınırında kesilmiştir. Ağ, 64 baytı aşan bağımlılıkları matematiksel olarak hiçbir zaman görememiş ve öğrenememiştir.
3. **Bağlamsal Bellek Yıkımı:** Doğal dilde tümce yapısı, özne-yüklem uyumu ve tematik devamlılık yüzlerce veya binlerce bayta yayılır. Her 64 baytta bir durumun sıfırlanması, ağın her cümlede bağlamı sıfırdan kurmaya çalışmasına neden olmuştur.

---

### Kök Neden 3: Kalibre Edilmemiş Lojit Ölçekleri ve 8-Bit Optimizatör Kararsızlığı

#### Adli Bulgu
`PFMemoryOptimizer` (8-bit blok kuantize optimizatör) ile yürütülen eğitimde, adım kaybı zaman zaman 5,8 nats değerinden yüz binlerce nats seviyesine fırlamış, ardından tekrar düşmüştür.

#### Mekanik Etki
1. **Lojit Normunun Kontrolsüz Büyümesi:** `PFParallelState` mimarisinde $W_{\text{proj}}$ ve $W_{\text{out}}$ projeksiyon katmanları spektral normlama veya çıkış kısıtlaması içermediğinden, lojit genlikleri $|z_i| > 300$ seviyelerine fırlamıştır.
2. **Doğru Olmayan Hedeflerde Kayıp Patlaması:** Kesin negatif log-olabilirlik (NLL):
   $$\text{NLL}(z, y) = \text{logsumexp}(z) - z[y] \approx \max_i(z_i) - z[y]$$
   Hedef bayt dışındaki bir bayt $z_j = +250$ alırken gerçek hedef $z_y = -50$ aldığında tek bir baytın kaybı $300$ nats olmakta, dizi ortalamasında kayıp binlerce natsa ulaşmaktadır.
3. **8-Bit Blok Ölçeklerinin Bozulması:** Gradyan sıçramalarında $s_M = \max(|m|)/127$ ve $s_V = \max(v)/255$ blok ölçekleri aşırı büyüyerek, aynı 256 elemanlı bloktaki diğer tüm parametrelerin dekuantizasyon çözünürlüğünü tahrip etmiştir.

---

### Faz 19 İyileştirme Mimarisi

Faz 19, bu üç kök nedeni ortadan kaldırmak için şu mimari adımları atmıştır:

1. **Kesintisiz Durum Zincirleme (State Chaining):**
   Eğitim ve değerlendirme sırasında ardışık bloklar arasında durum geçişi `forwardTokens(tokens:initialState:)` ile sağlanmış, binlerce baytlık kesintisiz bağlam oluşturulmuştur.

2. **4 Bantlı Çoklu Zaman Ölçekli Bellek (`PFAdaptiveStateV3`):**
   Yinelemeli durum 4 özel bant halinde ayrıştırılmıştır:
   - **Hızlı Bant ($D=128, t_{1/2} \approx 0,35$ B):** Karakter ikilileri ve yerel fonotaktik geçişler.
   - **Orta Bant ($D=128, t_{1/2} \approx 1,46$ B):** Morfem ve sözcük içi hece birleşimi.
   - **Yavaş Bant ($D=128, t_{1/2} \approx 8,54$ B):** Cümlecik sözdizimi ve seçici yazma kapısı (Selective Write Gate).
   - **Ultra-Yavaş Bant ($D=128, t_{1/2} \approx 460,8$ B):** Paragraf söylemi, konu belleği ve seçici yazma kapısı.

3. **Bant Başına RMSNorm ve Kalibre Edilmiş Çıkış Projeksiyonu:**
   Her durum bandı füzyon öncesi bağımsız RMSNorm ile dengelenmiş, çıkış katmanı ağırlıkları $\frac{1}{\sqrt{D_{\text{total}}}} \times 0,05$ katsayısıyla kalibre edilerek lojit varyansı $\sigma^2 \le 0,15$ aralığına kilitlenmiştir.
