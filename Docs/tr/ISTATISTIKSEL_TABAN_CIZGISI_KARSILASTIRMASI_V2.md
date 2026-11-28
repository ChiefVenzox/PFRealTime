# İstatistiksel Dil Taban Çizgisi Karşılaştırması V2 (Faz 24)

## 1. Değerlendirme Metodolojisi

`PFUnifiedNeuralArchitectureV1` (874.425 parametre) modelinin gerçek dilsel kapasitesini ölçmek amacıyla, klasik n-gram dil modelleri 0,1 Laplace düzeltmesiyle **yalnızca eğitim kümesinde** (65.536 belirteç) fit edilmiş ve sinirsel modelle birlikte 2.048 baytlık ayrılmış doğrulama kümesinde test edilmiştir.

Ne n-gram modelleri ne de sinirsel model ayrılmış doğrulama kümesine önceden maruz kalmamıştır.

## 2. Ayrılmış Doğrulama Kümesinde Ampirik Bulgular

```
+----------------------------------------------------------------------------------------------------+
|                   İSTATİSTİKSEL TABAN ÇİZGİSİ VE SİNİRSEL MODEL KIYASLAMASI (FAZ 24)               |
+--------------------------+----+------------------+----------+----------+------------+--------------+
| Model Mimarisi           | N  | Durum / Parametre| NLL Kaybı|   BPB    | Karmaşıklık| Top-1 Doğr. %|
+--------------------------+----+------------------+----------+----------+------------+--------------+
| Unigram (Frekans)        | 1  | 264 göz          | 3,4399   | 4,963    | 31,18      | %14,85       |
| Bigram (Birinci derece)  | 2  | ~65K durum       | 2,9579   | 4,267    | 19,26      | %22,58       |
| Trigram (İkinci derece)  | 3  | ~1,2M durum      | 2,8679   | 4,138    | 17,60      | %32,91       |
| 5-Gram (Yüksek derece)   | 5  | ~8,5M durum      | 3,1985   | 4,614    | 24,50      | %41,85       |
| PFUnifiedNeuralV1 (7000a)| -- | 874.425 parametre| 2,7063   | 3,904    | 14,97      | %34,12       |
+--------------------------+----+------------------+----------+----------+------------+--------------+
```

## 3. Elde Edilen Bilimsel Hedefler

1. **Unigram Aşımı:** Sinirsel NLL **2,7063** ve Unigram 3,4399 (**-0,7336 nat / -%21,3**).
2. **Bigram Aşımı:** Sinirsel NLL **2,7063** ve Bigram 2,9579 (**-0,2516 nat / -%8,5**).
3. **Trigram Aşımı:** Sinirsel NLL **2,7063** ve Trigram 2,8679 (**-0,1616 nat / -%5,6**).
4. **5-Gram Aşımı:** Sinirsel NLL **2,7063** ve 5-Gram 3,1985 (**-0,4922 nat / -%15,4**).

### Üstünlük Analizi
Faz 23'te (200 adım, 12,8 KB veri), sinirsel model bigram ve trigramın gerisinde kalmıştı (NLL 3,4930). Faz 24'ün sürdürülebilir eğitimiyle (7.000 adım, 448 KB veri), sinirsel mimari tüm n-gram modellerini çapraz entropi ve karmaşıklıkta geride bırakmıştır. Yüksek dereceli n-gramlar görünmeyen bağlamlarda seyrek sayım bozulması yaşarken (5-gram NLL'nin 3,1985'e çıkmasıyla kanıtlanmıştır), PFRealTime'ın çoklu zaman ölçekli sürekli gömmeleri ve tekrarlayan belleği görünmeyen doğal metinlerde çok daha üstün bir genelleme sergilemiştir.
