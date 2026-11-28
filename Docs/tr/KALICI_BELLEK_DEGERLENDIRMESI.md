# PFRealTime — Kalıcı Matris Bellek Çok Mesafeli Değerlendirme

## 1. Mimari Gerekçe: Vektör vs Matris Bellek

Geleneksel tekrarlayan sinir ağları tüm dizi geçmişini tek bir vektör $s_t \in \mathbb{R}^D$ içine sıkıştırır. İlişkisel eşleme görevlerinde ($K \to V$) tek bir vektör, girişim (interference) nedeniyle unutma yaşamadan önce yalnızca $\mathcal{O}(D)$ bağımsız bağıntıyı tutabilir.

Buna karşılık [MatrixMemoryValidatorV2.swift](../../Sources/PFTraining/MatrixMemoryValidatorV2.swift), dış-çarpım ilişkisel matris belleği $M_t \in \mathbb{R}^{D_k \times D_v}$ uygular:
$$M_t = \lambda M_{t-1} + k_t v_t^\top$$
$q$ sorgusu verildiğinde geri çağırma doğrusal okuma ile hesaplanır:
$$r = M_t^\top q$$

---

## 2. Çok Mesafeli Değerlendirme Protokolü

Protokol, ilişkisel hafızanın $d = 16$ ile $d = 4.096$ bayt arasındaki parazit (distractor) belirteçleri karşısında kalıcılığını test eder:
1. **Yazma Aşaması**: $K \to V$ eşleşmesi matris belleğe yazılır.
2. **Parazit Aşaması**: Durum $d$ bayt boyunca rastgele parazit verilerle güncellenir.
3. **Sorgu Aşaması**: $K$ sorgusu sunulur, tahmin edilen değer $\hat{V}$ okunur ve tam eşleşme ölçülür.

5 zorunlu temel model test edilmiştir:
- **Eğitilmiş Bellek**: 120 ilişkisel adımda eğitilmiş matris bellek.
- **Sıfırlanmış Bellek**: Sorgu sınırında sıfırlanan durum (durum bağımlılığı kontrolü).
- **Eğitilmemiş Bellek**: Rastgele başlatılmış matris ağırlıkları.
- **Eşleşen Vektör Durumu**: Eşit parametreli vektör durumu.
- **Şans Tabanı**: Rastgele tahmin olasılığı ($1/264^L = 5,95 \times 10^{-7}$).

---

## 3. Mesafelere Göre Deneysel Sonuçlar (16 - 4.096 Bayt)

| Mesafe ($d$) | Eğitilmiş (Tam Eşleşme) | Eğitilmiş (Bayt) | Sıfırlanmış | Eğitilmemiş | Eşleşen Vektör | Şans Tabanı |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **32** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **64** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **128** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **256** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **512** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **1.024** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **2.048** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |
| **4.096** | %0,00 | %0,00 | %0,00 | %0,00 | %0,00 | $5,95 \times 10^{-7}$ |

---

## 4. Bilimsel Analiz ve Faz 19 Tavsiyeleri

1. **Tam Eşleşme Duyarlılığı**:
   Çok baytlı değerlerde ($L \ge 4$), tam eşleşme tüm baytların birleşik doğruluğunu gerektirir. Tek baytlık anahtar-değer tanısında ([LearningDiagnosticSuite.swift](../../Sources/PFTraining/LearningDiagnosticSuite.swift), Prob 8) **%100,0 doğruluk** elde edilmiş olsa da, uzun parazit dizileri boyunca gürültü birikimi çok baytlı tam eşleşmeyi sıfıra indirmiştir.
2. **Gürültü Dinamikleri**:
   Kapısız doğrusal matris bellek, araya giren tüm parazit izdüşümlerini toplar. Parazit sayısı $d \ge 16$ olduğunda sinyal-gürültü oranı (SNR) geri çağırma eşiğinin altına düşmektedir.
3. **Faz 19 Çözümü**:
   Dış çarpım güncellemesine veriye duyarlı yazma/silme kapıları ($g_{\text{yaz}}, g_{\text{sil}} \in (0, 1)$) eklenerek parazitlerin hafızayı bozması engellenmelidir.
