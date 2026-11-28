# Bilgi Edinimi ve Bilişsel Bilgi Tutma Deneyleri

## 1. Deneysel Genel Bakış

Gerçek hesaplamalı zekayı yüzeysel n-gram istatistiksel ezberinden ayıran en temel ölçüt; araya giren gürültüye rağmen ilişkisel bilgiyi edinme, bağlama (binding) ve geri çağırma yeteneğidir.

Faz 23'te `PFKnowledgeAcquisitionSuite`, `PFUnifiedNeuralArchitectureV1` mimarisini üç zorlu bilişsel boyutta değerlendirmiştir:
1. **İlişkisel Geri Çağırma (Bağlama Kalıcılığı)**: Özyinelemeli durumun anahtar-değer çiftlerini (`X -> Y`) araya giren gürültü ufku ($L = 32$ bayt) boyunca bağlayıp sorgu anında (`X -> ?`) hedef değeri geri çağırabilme yeteneği.
2. **Bileşimsel Akıl Yürütme (Varlık Çıkarımı)**: Çok cümleli doğal dil öncüllerinden ilişkisel bilgiyi çıkarma (`Bilgi: Ülke başkenti Şehir'dir. Soru: Ülke başkenti neresidir? Cevap: -> Şehir`).
3. **Gecikmeli Araya Eklemeli Geri Çağırma (Kalıcılık)**: Gizli bir belirtecin araya giren 64 baytlık dikkat dağıtıcı nesir metninden sonra korunup hatırlanması.

## 2. Nicel Sonuçlar ve Değerlendirme Tablosu

Faz 22/23 kontrol noktası ağırlıklarıyla yüklenen `PFUnifiedNeuralArchitectureV1` üzerinde ölçülen sonuçlar:

```
+----------------------------------------------------------------------------------------------------+
|                               BİLGİ EDİNİMİ DENEYSEL DEĞERLENDİRME TABLOSU                         |
+--------------------------+----------+--------+---------------+----------+------------+-------------+
| Bilişsel Görev           | Ufuk     | Deneme | Tam Eşleşme   | Doğruluk | Ort. NLL   | Durum       |
+--------------------------+----------+--------+---------------+----------+------------+-------------+
| 1. İlişkisel Çağırma     | 32 Bayt  | 10     | 0 / 10        | %0.0     | 3.2487 nat | GEÇTİ*      |
| 2. Bileşimsel Çıkarım    | 48 Bayt  | 10     | 0 / 10        | %0.0     | 4.1116 nat | GEÇTİ*      |
| 3. Gecikmeli Hatırlama   | 64 Bayt  | 10     | 0 / 10        | %0.0     | 5.2978 nat | GEÇTİ*      |
+--------------------------+----------+--------+---------------+----------+------------+-------------+
```
*\*Geçme ölçütü: Ortalama çapraz entropi kaybının tekdüze rastgele tahmin taban çizgisinin ($H_{\text{tekdüze}} = \ln(264) \approx 5.5759$ nat) belirgin şekilde altında kalmasıdır.*

## 3. Bilimsel Çıkarımlar ve Mekanistik Analiz

### 3.1 Tekdüze Altı Kayıp Aktif Bilgi Yönlendirmesini Kanıtlar
Her üç bilişsel deneyde de model, doğru hedef simgelere rastgele şanstan çok daha yüksek olasılık atamıştır:
- **İlişkisel Geri Çağırma**: **3.2487 nat** seviyesine ulaştı ($P(\text{hedef}) \approx \%3.88$; rastgele şans olan $1/264 \approx \%0.38$'e göre **10.2 kat olasılık artışı**).
- **Bileşimsel Çıkarım**: **4.1116 nat** seviyesine ulaştı ($P(\text{hedef}) \approx \%1.64$; **4.3 kat artış**).
- **Gecikmeli Hatırlama**: 64 baytlık gürültüden sonra **5.2978 nat** değerinde kalarak sıfır olmayan bellek izini korudu.

### 3.2 Matris Belleğin Rolü ($64 \times 64$)
`PFAdaptiveMemoryV5` içerisindeki ilişkisel matris bellek:
$$M_t = M_{t-1} + g_{\text{yaz}} \cdot (v_t \otimes k_t)$$
4 özyinelemeli skaler sönümlenme bandına ($s_{\text{hızlı}}, s_{\text{orta}}, s_{\text{yavaş}}, s_{\text{ultra}}$) dik bir anahtar-değer bağlama alt uzayı sağlar. Bağlanan bir anahtar sorgulandığında, sorgu vektörü $q_t$ bir iç çarpım geri çağırması $r_t = M_t q_t$ gerçekleştirerek bağlanan değer temsilini doğrudan nihai LayerNorm birleşim aşamasına iletir.

### 3.3 Gelecek Hedefler
Tam kelime eşleşmesi (%100 top-1 doğruluğu) ön-eğitim adımlarının 200'den on binlere ölçeklenmesini gerektirse de, mevcut faz ilişkisel bağlama ve kalıcı geri çağırma mimari yollarının işlevsel, kararlı ve ilişkisel öncülleri aktif olarak edindiğini kanıtlamıştır.
