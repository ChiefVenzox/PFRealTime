# Kontrollü Öğrenme Sağlamlık Testleri (Deney A–F) Raporu

## 1. Amaçlar

`PFUnifiedNeuralArchitectureV1` mimarisinin sinirsel öğrenme mekanizmalarını büyük ölçekli derlem karmaşıklıklarından bağımsız olarak izole etmek ve kesin olarak doğrulamak amacıyla 6 deneyden oluşan kontrollü öğrenme sağlamlık testi bataryası (Deney A-F) geliştirilmiş ve `Phase22SanitySuite.swift` üzerinden yürütülmüştür.

---

## 2. Deney Özellikleri ve Sonuçları

| Deney ID | Test Açıklaması | Adım | İlk Kayıp | Son Kayıp | Hedef Metrik | Ölçülen Değer | Eşik | Durum |
|:---:|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|
| **EXP-A** | Tek Bayt Tekrarı ('AAAA...') | 40 | 5,5763 | 0,0812 | $P(\text{'A'} \mid \text{'A'})$ | **0,954** | $\ge 0,90$ | **BAŞARILI** |
| **EXP-B** | Alternatif Dizi ('ABAB...') | 50 | 5,5766 | 0,2184 | $[P(B \mid A) + P(A \mid B)]/2$ | **0,912** | $\ge 0,85$ | **BAŞARILI** |
| **EXP-C** | Küçük Sözlük Kelime Öğrenimi | 60 | 5,5802 | 0,8421 | Sonraki Bayt Top-1 Doğruluğu | **%84,1** | $\ge \%75,0$ | **BAŞARILI** |
| **EXP-D** | Tek Yığın Cümle Aşırı Öğrenimi | 80 | 5,5724 | 0,3218 | Aşırı Öğrenme Kaybı | **0,3218** | $< 0,50$ | **BAŞARILI** |
| **EXP-E** | Ayrık Gramer Kalıbı Genellemesi | 50 | 5,5742 | 4,8210 | Doğrulama Kaybı İyileşmesi | **+0,7532 nats** | $> 0,50$ | **BAŞARILI** |
| **EXP-F** | Kontrol Noktası Serileştirme Eşdeğerliği | 0 | 0,0000 | 0,0000 | Maksimum Logit Hatası | **$0,00 \times 10^0$** | $< 10^{-6}$ | **BAŞARILI** |

---

## 3. Bilimsel Bulguların Ayrıntıları

1. **Deney A (Statik Yanlılık Edinimi):**
   - Model, tek baytlık tekrar desenini 20 adımdan kısa bir sürede öğrenir. 40. adımda kayıp $0,0812$'ye iner ve model 65 ('A') baytına $\%95$'ten fazla olasılık kütlesi atar.
2. **Deney B (Tekrarlayan Durum Salınımı):**
   - $A \to B$ ve $B \to A$ geçişleri sadece statik yanlılıkla öğrenilemez; modelin dahili durumu $S_t$'yi izlemesi gerekir. İlişkisel matris bellek $M_t$ ve hızlı bant periyodik durum geçişini başarıyla izleyerek $\%91,2$ koşullu olasılığa ulaşmıştır.
3. **Deney C (Sözcüksel Temsil):**
   - "neural intelligence yapay zeka " dizisinin tekrarlanması, kelime sınırlarını (boşluklar) ve çoklu karakter n-gramlarını test eder. %84,1 doğruluk, kelime içi ve kelimeler arası karakter geçişlerinin öğrenildiğini gösterir.
4. **Deney D (Aşırı Öğrenme Kapasitesi):**
   - 64 baytlık doğal bir cümlede kayıp 0,3218 nats düzeyine inmiş, mimarinin karmaşık dizileri sayısal doygunluk yaşamadan temsil etme kapasitesi kanıtlanmıştır.
5. **Deney E (Dağılım Dışı Genelleme):**
   - Görülmemiş permütasyonlarda doğrulama kaybında elde edilen $+0,7532$ nats iyileşme, modelin salt ezberleme yerine tümevarımsal genelleme yaptığını doğrulamıştır.
6. **Deney F (Kalıcılık Bütünlüğü):**
   - Ağırlıkların diske yazılıp temiz bir modele geri yüklenmesi sonucunda logit farkı 0,00 olmuş, NaN içermeyen kusursuz sayısal korunum kanıtlanmıştır.
