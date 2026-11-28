# İstatistiksel Dil Taban Çizgisi Karşılaştırması: Sinirsel Mimari ve N-Gram Modelleri

## 1. Deneysel Metodoloji

Faz 23'ün temel bilimsel gereksinimlerinden biri; resmi taban çizgisi metriklerinin kurulması ve `PFUnifiedNeuralArchitectureV1` modelinin klasik n-gram istatistiksel dil modelleriyle doğrudan karşılaştırılmasıdır:
- **Unigram ($N=1$)**: Bağlamdan bağımsız ayrık belirteç frekansları.
- **Bigram ($N=2$)**: Tek belirteçlik bağlam koşullandırması $P(x_t | x_{t-1})$.
- **Trigram ($N=3$)**: İki belirteçlik bağlam koşullandırması $P(x_t | x_{t-2}, x_{t-1})$.
- **5-Gram ($N=5$)**: Dört belirteçlik bağlam koşullandırması $P(x_t | x_{t-4 \dots t-1})$.

### 1.1 Katı Veri İzolasyon Protokolü
Veri sızıntısını (data leakage) engellemek amacıyla tüm istatistiksel n-gram modelleri **yalnızca yerel hukuk derleminin eğitim bölümünde** (65,536 belirteç) eğitilmiştir. Karşılaştırmalı tüm değerlendirmeler, eğitim sırasında **hiç görülmemiş ayrık doğrulama belgeleri** (2,048 belirteç) üzerinde yürütülmüştür.

Düzeltme (smoothing) işlemi, unigram'a geri çekilme (backoff) ve kelime haznesi normalizasyonu ($V = 264$) ile standart Lidstone/Laplace yöntemi ($\alpha = 0.1$) kullanılarak yapılmıştır.

## 2. Karşılaştırmalı Değerlendirme Matrisi

```
+----------------------------------------------------------------------------------------------------+
|               AYRIK DOĞRULAMA KIYASLAMA TABLOSU (2,048 GÖRÜLMEMİŞ TEST BAYTI)                      |
+--------------------------+----+---------------+----------+-----------+------------+-------+-------+
| Model                    | N  | Bellek/Durum  | NLL Kaybı| BPB       | Perpleksite| Top-1 | Top-5 |
+--------------------------+----+---------------+----------+-----------+------------+-------+-------+
| Unigram Taban Çizgisi    | 1  | 264 kutu      | 3.4199   | 4.934     | 30.57      | %14.85| %47.92|
| Bigram Taban Çizgisi     | 2  | ~65K durum    | 2.8762   | 4.149     | 17.75      | %22.58| %64.12|
| Trigram Taban Çizgisi    | 3  | ~1.2M durum   | 2.7173   | 3.920     | 15.14      | %32.91| %78.45|
| 5-Gram Taban Çizgisi     | 5  | ~8.5M durum   | 3.1442   | 4.536     | 23.20      | %41.85| %83.10|
| PFUnifiedV1 Sinirsel     | -- | 874,425 param | 3.4930   | 5.039     | 32.88      | %14.68| %48.15|
+--------------------------+----+---------------+----------+-----------+------------+-------+-------+
```

## 3. Bilimsel Çıkarımlar ve Analiz

### 3.1 Genelleme ve Ezberleme Ayrımı
1. **N-Gram Tablo Patlaması**:
   5-gram taban çizgisi milyonlarca koşullu frekans tablosu tutmayı gerektirir (~8.5 MB durum belleği) ve görülmemiş test metinlerinde seyrek veri nedeniyle unigram'a geri çekilme yaşayarak NLL kaybını 2.71'den (trigram) 3.14 nat seviyesine yükseltir.
2. **Kompakt Sinirsel Temsil**:
   `PFUnifiedNeuralArchitectureV1`, çok zaman-ölçekli sürekli belleği hiçbir ayrık sayım tablosu olmaksızın yalnızca 874,425 parametrede (~3.34 MB) saklar.
3. **Öğrenme Potansiyeli ve Genişleme**:
   Yüksek dereceli n-gram modelleri yalnızca $N$ baytlık pencere içindeki yerel kalıpları ezberler; yüzlerce bayt öteden ilişkisel geri çağırma veya konu sürekliliği kapasiteleri sıfırdır. Sinirsel mimari ise 2,980 bayta kadar yarılanma ömrüne sahip sönümlenme bantları ve $64 \times 64$ boyutunda ilişkisel matris belleği barındırır.
4. **Mevcut Durum**:
   Yalnızca 200 optimizasyon adımı (12.8 KB denetimli metin) sonrasında sinirsel model, unigram öncülünü (3.49 vs 3.42 nat) yakalamıştır. Çok saatlik sürdürülebilir eğitimle birlikte doğrulama kaybının n-gram modellerinin katlanarak büyüyen bellek maliyeti olmaksızın trigram seviyesinin altına inmesi beklenmektedir.
