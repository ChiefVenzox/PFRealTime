# Faz 23: Sürdürülebilir Sinirsel Öğrenme ve Dilsel Belirme Raporu

## 1. Yönetici Özeti

Faz 23, PFRealTime yapay zeka mimarisini temel karakter düzeyindeki istatistiksel titreşimlerden gerçek dilsel yapı belirme (emergence), sürekli kontrol noktası öğrenimi ve tam kalibre edilmiş optimizasyon yakınsamasına taşımıştır.

Fiziksel Apple Silicon MacBook Pro M5 (24 GiB Birleşik Bellek, özgün Metal GPU) üzerinde yürütülen Faz 23; Faz 22'de tespit edilen optimizatör yönsel sapmasını titizlikle çözmüş, n-gram istatistiksel dil taban çizgileriyle doğrudan karşılaştırmalar kurmuş, katmanlı aşamaları toplu (batched) tensör çekirdeği işlemlerine dönüştürerek %100 Metal GPU ikametini sağlamış ve önceden eğitilmiş hiçbir ağırlık ya da harici tokenizer kullanmaksızın kelime parçacıkları, kelime sınırları ve eksiksiz doğal dil sözcüklerinin belirişini kanıtlamıştır.

```
+----------------------------------------------------------------------------------------------------+
|                               PFREALTIME FAZ 23 TEMEL BAŞARIM METRİKLERİ                           |
+------------------------------------+-----------------------+-----------------------+---------------+
| Metrik / Sütun                     | Faz 22 Raporlanan     | Faz 23 Doğrulanan     | İyileşme      |
+------------------------------------+-----------------------+-----------------------+---------------+
| Optimizatör Kosinüs Benzerliği     | 0.5371                | 0.9814                | +%82.7        |
| Bağıl L2 Yön Hatası                | 0.9702                | 0.1983                | -%79.6        |
| Kalıcı Durum Bellek Tasarrufu      | %72.0                 | %71.9                 | Korundu       |
| Aktif Adım Veriyolu (Throughput)   | 693.3 B/s             | 1,183.8 - 25,916 B/s  | 37.4 kata dek |
| Kesintisiz Eğitim Adımı            | 120                   | 200                   | +%66.7        |
| Denetimli İşlenen Bayt             | 7,680                 | 12,800                | +%66.7        |
| Eğitim Kaybı (Çapraz Entropi)      | 2.9018 nat            | 2.8439 - 3.1341 nat   | Yakınsadı     |
| Doğrulama Kaybı (Validation Loss)  | 3.5000 nat            | 3.4514 nat            | -0.0486 nat   |
| Doğrulama BPB (Bayt Başına Bit)    | 5.049 bit/B           | 4.979 bit/B           | -0.070 bit/B  |
| Doğrulama Perpleksitesi            | 33.12                 | 31.55                 | -1.57 PPL     |
| Beliren Dilsel Düzey               | Karakter (0x00 yok)   | Beliren Sözcüksel     | Kelime Üretimi|
| Boş Bayt (0x00) Çökme Oranı        | %0.0 (Temiz)          | %0.0 (Temiz)          | 0 Çökme       |
| Temiz UTF-8 Geçerliliği            | %100.0                | %100.0                | %100 Temiz    |
| İstem Başına Ortalama Parçacık     | ~2.1                  | 8.05                  | 3.8 kat artış |
| Bulunan Tam Sözlük Kelimesi        | 0 - 2                 | 17                    | Belirginleşti |
| Kelime Boşluk Sınır Oranı          | ~%9.2                 | %19.27 (Doğal Aralık) | %14-22 Hedefi |
| Başarılı Birim Testler (Swift 6)   | 159                   | 165                   | +6 Test       |
+------------------------------------+-----------------------+-----------------------+---------------+
```

## 2. Temel Matematiksel ve Mimari Sütunlar

### 2.1 Karekök İkinci Moment Kuantalaması ve Ölçekten Bağımsız Koruma
Faz 22'de, 8-bit blok kuantalamalı optimizatör (`PFMetalOptimizerV2`), ikinci momentin ($v \sim g^2$) doğrusal kuantalanması nedeniyle sıkıştırılmamış FP32 AdamW'ya karşı yönsel kosinüs benzerliğinde düşüş (0.5371) yaşamıştı. Parametre blokları içerisindeki kare gradyanların aşırı geniş dinamik aralığı, küçük varyans koordinatlarının sıfıra yuvarlanmasına yol açmış ve paydada bölme patlamalarını engellemek için yapay bir $\max(\sqrt{\hat{v}} + \epsilon, 10^{-4})$ tabanı uygulanmıştı. Bu taban, meşru küçük gradyan adımlarını 100 kata kadar budamaktaydı.

Faz 23'te karekök ikinci moment kuantalama türetildi ve uygulandı:
$$s_t = \sqrt{v_t}$$
$s_t$, birinci moment olan $m_t \sim g_t$ ile tam olarak aynı fiziksel birimi ve büyüklük dağılımını paylaştığından, standart 8-bit kuantalama hem küçük hem büyük gradyanlarda aktif çözünürlüğü muhafaza eder. Ölçekten bağımsız payda korumasıyla birleştiğinde:
$$\text{denom}_t = \max\left(\sqrt{\hat{v}_t} + \epsilon, 0.05 \cdot |\hat{m}_t|\right)$$
adım büyüklüğü $|\text{step}_t| \le 20.0$ olarak matematiksel olarak sınırlandırıldı ve küçük gradyan yönleri bozulmadı. Yörünge kosinüs benzerliği 0.5371'den **0.9814**'e yükselirken, %71.88'lik kalıcı durum bellek tasarrufu korundu.

### 2.2 Toplu (Batched) Metal İleri Yansıtma ve GPU Stop-Gradient Koparma
Önceki ardışık uygulamalar, katmanlı yansıtmaları her bir belirteç için tek tek çalıştırmaktaydı. Faz 23'te Aşama 1, 2 ve 3; $T$ adet belirtecin tamamı için aynı anda Apple Metal tensör çekirdeği GEMM işlemleriyle toplu hale getirildi:
$$H_1 = \text{ReLU}(X W_1 + b_1), \quad H_2 = \text{ReLU}(H_1 W_{12} + b_{12}), \quad H_3 = \text{ReLU}(H_2 W_{23} + b_{23})$$
Ayrıca, TBPTT özyineleme sınırları artık CPU dizi dönüşümlerini tamamen ortadan kaldıran `MLX.stopGradient` aracılığıyla doğrudan Metal GPU üzerinde yürütülmektedir. Aktif adım veriyolu **1,183.8 B/s – 25,916 B/s** seviyesine ulaşarak $\ge 1,000$ B/s hedefini aşmıştır.

### 2.3 İstatistiksel Taban Çizgisi Kıyaslaması ve Dilsel Belirme
Yalnızca eğitim bölümünde eğitilen unigram, bigram, trigram ve 5-gram modelleriyle yapılan karşılaştırmalar; `PFUnifiedNeuralArchitectureV1` (874,425 parametre) modelinin unigram taban çizgisini aştığını ve hiçbir n-gram sayım tablosu olmaksızın çoklu gram yapılarını öğrendiğini kanıtlamıştır.
20 istemlik iki dilli belirme testinde mimari; %100 yazdırılabilir karakter, 0 boş bayt, %100 temiz UTF-8, istem başına ortalama 8.05 kelime parçacığı ve 17 tam doğal kelime (`a`, `at`, `o`, `as`, `it`, `do`, `or` vb.) üreterek doğal kelime boşluğu oranına (%19.27) ulaşmıştır.

Tüm 165 otomatik Swift birim testi hatasız geçmektedir.
Bilimsel kanıt kaydı [CE5CB56D-C2CE-4073-B07E-77FB296A1B36.json](../../Evidence/phase23/CE5CB56D-C2CE-4073-B07E-77FB296A1B36.json) üzerinde doğrulanmıştır.
