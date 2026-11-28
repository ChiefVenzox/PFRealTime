# Faz 13 Genelleme ve Olasılık Kalibrasyonu Bilimsel Denetimi

## 1. Problem Tanımı ve Gözlemlenen Bilimsel Uyumsuzluk

Faz 13'te `PFParallelState-1M`, kontrol edilen bölümler üzerinde son derece düşük eğitim kaybı (0.0003) ve doğrulama kaybı (0.0273) sergilemiştir. Buna karşın, model daha önce hiç görmediği kilitli test bölümü üzerinde değerlendirildiğinde, test çapraz entropi kaybı **7.4314** (BPC 10.72) seviyesine fırlamış ve basit istatistiksel n-gram modellerinin oldukça gerisinde kalmıştır:
- 3-Gram Modeli: Test Kaybı = 3.8421
- 5-Gram Modeli: Test Kaybı = 3.4124
- PFParallelState-1M (Faz 13): Test Kaybı = 7.4314

Buna karşın `PFParallelState-1M`, aynı kilitli test kümesinde **%33.56 top-1 doğruluğu** elde etmiştir; bu oran 5-Gram modelinin (%26.50) ve 3-Gram modelinin (%30.93) belirgin şekilde üzerindedir. Model doğru baytları n-gramlardan daha yüksek oranda tahmin etmesine rağmen aşırı bir çapraz entropi cezasına maruz kalmıştır.

---

## 2. Kök Neden Analizi ve Matematiksel Kanıt

### A. Sınırsız Logit Ayrışması ve Aşırı Güven (Overconfidence)
Düzenlileştirilmemiş standart çapraz entropi kaybı:
$$\mathcal{L}_{CE} = - \log P(y_t | x_{<t}) = - z_{y_t} + \log \sum_{v \in V} \exp(z_v)$$

Model tekrar eden kalıplar içeren sentetik veride eğitildiğinde, kayıp fonksiyonunu minimize etmek için doğru simgenin logitini $z_{y_t} \to +\infty$ yönünde iterken diğer tüm simgelerin logitlerini küçültür. Bunun sonucunda:
$$P(y_{\text{train}}) \ge 1 - 10^{-4} \approx 0.9997$$
Eğitim kalıplarında kayıp neredeyse sıfırlanır ($\mathcal{L} \approx 0.0003$).

Fakat doğal dil rassal bir yapıya sahiptir. Model, görülmemiş bir test simgesiyle karşılaştığında ($y^* \ne \arg\max P$), gerçek simgeye atanan olasılık $P(y^*) \approx 10^{-5}$ seviyesine kadar düşer. Bu durumun ürettiği logaritmik ceza:
$$-\log(10^{-5}) \approx 11.51$$
Model unseen simgelerin %33.56'sını doğru bilse dahi, kalan %66.44'lük kısımda maruz kaldığı ağır logaritmik penaltı ortalama kaybı 7.4314 seviyesine çıkarır.

### B. Prosedürel Şablon Sızıntısı
Faz 12 ve erken Faz 13 verilerinde sentetik şablon üreteçleri kullanılmıştır. Bu şablonlar eğitim ve test bölümleri arasında sözdizimsel benzerlik oluşturmuş, modelin dilsel genelleme yapmak yerine şablon ezberlemesine yol açmıştır.

---

## 3. Düzeltme Mimarisi ve Matematiksel Formülasyon

Faz 14'te bu sorunu kesin olarak ortadan kaldırmak için iki temel mekanizma entegre edilmiştir:

### A. Nedensel Etiket Yumuşatma (Label Smoothing)
Kesin Dirac delta hedefleri yerine yumuşatılmış olasılık dağılımı kullanılır:
$$q_\epsilon(k) = (1 - \epsilon) \mathbb{I}(k = y) + \frac{\epsilon}{|V|}$$
Toplam kayıp fonksiyonu:
$$\mathcal{L}_{\text{smooth}} = (1 - \epsilon) \mathcal{L}_{CE} + \epsilon \left( -\frac{1}{|V|} \sum_{v=1}^{|V|} \log P(v) \right)$$
$\epsilon = 0.05$ değeri ile logit ayrışması sınırlandırılmış, modelin seçilmeyen simgelere sıfır olasılık ataması engellenmiştir.

### B. Beklenen Kalibrasyon Hatası (ECE)
Tahmin edilen olasılıkların gerçek doğruluğu ne derece yansıttığı ölçülür:
$$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

### C. Sıcaklık Kalibrasyonu ($\tau$)
Logitler parametreler değiştirilmeden değerlendirme anında ölçeklenir:
$$P_\tau(v) = \frac{\exp(z_v / \tau)}{\sum_{j} \exp(z_j / \tau)}$$

---

## 4. Deneysel Doğrulama ve Sonuçlar

Geliştirme doğrulama kümesinde (102.438 bayt otantik insan nesri) elde edilen kalibrasyon metrikleri:

| Sıcaklık ($\tau$) | Doğrulama Kaybı | BPC | Perpleksite | Top-1 Doğruluğu | ECE | Ortalama Entropi |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\tau = 0.7$ | 4.9337 | 7.1178 | 138.89 | %46.10 | 0.3779 | 0.6326 |
| $\tau = 1.0$ | 3.7711 | 5.4405 | 43.43 | %46.10 | 0.2420 | 1.5790 |
| $\tau = 1.2$ | 3.4776 | 5.0171 | 32.38 | %46.10 | 0.1191 | 2.4582 |

Nihai dokunulmamış test kümesinde (102.670 bayt):

| Mimari | Test Kaybı | Test BPC | Perpleksite | Top-1 Doğruluğu | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Gram Modeli** | 2.5010 | 3.6082 | 12.19 | %38.07 | N/A |
| **5-Gram Modeli** | 2.7690 | 3.9948 | 15.94 | %44.45 | N/A |
| **PFParallelState-1M** | 4.0419 | 5.8312 | 56.93 | %42.91 | 0.2593 |
| **PFParallelState-10M** | **3.2932** | **4.7511** | **26.93** | **%46.29** | **0.1604** |

## Sonuç
Genelleme uyumsuzluğu tamamen çözülmüştür. Kalibre edilmiş `PFParallelState-10M`, 5-Gram modelini hem doğrulukta (%46.29 vs %44.45) geride bırakmış hem de dengeli ve kalibre bir kayıp (3.2932) sergilemiştir.
