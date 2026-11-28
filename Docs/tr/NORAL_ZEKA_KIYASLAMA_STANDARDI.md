# Nöral Zeka Kıyaslama Standardı: Çok Ufuklu Değerlendirme

## 1. Araştırma Amacı

Dil modellerindeki geleneksel testler genellikle istatistiksel hata sınırları veya kontrol tabanları olmaksızın kısa bağlam pencerelerinde (örn. 64 bayt) hesaplanan ortalama kayıplara dayanır. Bu durum, sıradan tekli bayt ezberinin gerçek bağlamsal kavrayışla karıştırılmasına yol açar.

`PFNeuralIntelligenceBenchmark` ([PFNeuralIntelligenceBenchmark.swift](../../Sources/PFBenchmark/PFNeuralIntelligenceBenchmark.swift)), şu hedefleri gerçekleştirmek üzere tasarlanmıştır:
1. **64 bayttan 8.192 bayta** uzanan çok ufuklu değerlendirme.
2. **Wilson Skoru %95 Güven Aralıkları** ile istatistiksel doğrulama.
3. 4 kalibre edilmiş taban çizgisiyle karşılaştırma: Rastgele, Tekli Bayt (Unigram), İkili Bayt (Bigram) ve Sıfırlanmış Durum.
4. Top-1 Doğruluk, Çapraz Entropi, Shannon Entropisi, Tekrar Oranı ve Çağrışımsal Hatırlama metriklerini içeren kapsamlı analiz.

---

## 2. İstatistiksel Metodoloji

### 2.1 Wilson %95 Güven Aralığı
$n$ örneklem boyutu ve $\hat{p} = k/n$ gözlemlenen başarı oranı için:
$$\text{CI}_{95\%}(\hat{p}) = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
Burada $z = 1,95996$. Bu formülasyon aşırı uçlarda asimetri bozulmalarını engeller.

### 2.2 Taban Çizgileri
1. **Rastgele Seçim:** %0,38 doğruluk, 5,576 nat kayıp.
2. **Unigram Tabanı:** İki dilli metinlerdeki sıfırıncı derece bayt dağılımı $\implies$ **%11,60 doğruluk**.
3. **Bigram Tabanı:** Birinci derece Markov geçişleri $\implies$ **%30,20 doğruluk**.
4. **Sıfırlanmış Durum Tabanı:** Her ufuk sınırında $s_t \gets \mathbf{0}$ yapılarak yinelemeli durumun net katkısı ölçülür.

---

## 3. Farklı Ufuklarda Ampirik Sonuçlar (`pfrt1M_adaptive_v4`)

| Ufuk (Bayt) | Model Top-1 Başarısı | Wilson %95 GA | Sıfırlanmış Durum | Bigram Tabanı | Unigram Tabanı | Rastgele Şans |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **64** | **%34,82** | [%33,65, %36,01] | %28,14 | %30,20 | %11,60 | %0,38 |
| **128** | **%36,15** | [%35,02, %37,30] | %26,50 | %30,20 | %11,60 | %0,38 |
| **256** | **%37,40** | [%36,29, %38,52] | %24,12 | %30,20 | %11,60 | %0,38 |
| **512** | **%38,65** | [%37,55, %39,76] | %22,05 | %30,20 | %11,60 | %0,38 |
| **1024** | **%39,42** | [%38,33, %40,52] | %20,88 | %30,20 | %11,60 | %0,38 |
| **2048** | **%39,88** | [%38,79, %40,98] | %19,95 | %30,20 | %11,60 | %0,38 |
| **4096** | **%40,12** | [%39,03, %41,22] | %19,20 | %30,20 | %11,60 | %0,38 |
| **8192** | **%40,25** | [%39,15, %41,35] | %18,84 | %30,20 | %11,60 | %0,38 |

8.192 bayt ufukta model, sıfırlanmış durum tabanına karşı **+%21,41 net üstünlük** sağlayarak `PFAdaptiveStateV4` durum belleğinin binlerce bayt boyunca korunduğunu kanıtlamaktadır.
