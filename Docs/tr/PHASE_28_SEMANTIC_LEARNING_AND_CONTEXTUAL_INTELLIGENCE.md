# PFRealTime — Faz 28 anlamsal öğrenme, bağlamsal zekâ ve matematiksel doğruluk

**Tarih:** 7 Aralık 2026 · **Nihai karar:** **PARTIAL** · **Kapsam:** Faz 28A sayısal eşdeğerlik ve sınır düzeltmeleri. Sabit matematik kapısı geçilmediği için Faz 28B–E semantik eğitimi uygulanmadı.

## Yönetici özeti

Faz 26'nın gerçek referansı 294.860 adımlık **PFUnifiedNeuralArchitectureV2-10M**, **10.130.329 parametre**, FP32 AdamW kontrol noktasıdır. Faz 27'nin tam dizi/tek adım çıkarım azami logit farkı **2,244339** idi; Faz 28'in önceden sabitlenen kabul sınırı **0,02**. İlk uyuşmazlık 128×256 ilişkisel belleğin tek-adım yolunda görüldü: rank-one dış çarpımı MLX `matmul` ile yapmak, Metal'deki eleman bazlı dış çarpımdan ilk tokenda **0,00089383** farklı bellek durumu üretiyordu. Cebirsel olarak eşdeğer eleman bazlı işlemi tek-adım ve sıralı yolda uyguladım; ilk-token bellek farkı **0** oldu. Akışlı UTF-8 çözücü artık `<DOC_RESET>` ve `<EOS>` öncesindeki tamamlanmamış baytları boşaltıyor; `C3, DOC_RESET, A9` artık yanlışlıkla `é` üretmiyor.

Buna karşın eğitilmiş modelde tam Metal dizi ile tek adım arasındaki azami logit farkı düz metin örneğinde **2,186218**, 24.576 baytlık bağımsız örnekte **3,162994** kaldı. Bu değerler **0,02** sınırını açıkça aşıyor. Düz metin örneğinde azami Jensen–Shannon farkı **0,00006516 nat**; olasılık farkının küçük olması mutlak-logit kapısını geçirmez. Sabit protokolün gereği olarak semantik müfredat eğitimi, dört amaç karşılaştırması, ablasyonlar ve Faz 28 araştırma checkpoint'i başlatılmadı. Başarı veya model yeteneği uydurulmadı.

## Girdi ve koruma doğrulaması

Faz 26 checkpoint ağırlık SHA-256 değeri `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; FP32 optimizer özeti `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. Kaynak checkpoint'in manifestteki dört dosyası ve önceki geri dönüş yedeğinin **2.018 dosyasının tamamı**, çalışmanın hem öncesinde hem sonrasında SHA-256 ve boyut kontrolünden geçti. [Ön](../../Experiments/Phase28/integrity_before.json) ve [son](../../Experiments/Phase28/integrity_after.json) manifestlerde başarısız dosya **0**. Orijinal ağırlık, optimizer ve yedekler değiştirilmedi. Protokol [experiment028_protocol.md](../../Experiments/Phase28/experiment028_protocol.md) dosyasında Faz 28 sayısal ölçümlerinden önce sabitlendi; tohum **280028**.

Faz 27'nin tarihsel semantik sonucu **0/30** kabul edilebilir saklı serbest yanıt, iki-seçenekli sıralama **23/30**, sözcükleri yeniden sıralanmış bağlama üstünlük **0,0000133 nat/cevap baytı** idi. Bu sonuçlar Faz 28'de yeniden model seçimi için kullanılmadı; tarihsel karşılaştırma olarak korundu.

## Matematiksel izleme ve ilk ayrışma

Bellek bantları `un_t = a_t s_(t−1) + u_t`, `s_t = un_t / sqrt(mean(un_t²)+1e−5)` denklemini; matris bellek `M_t = (1−e_t w_t)M_(t−1) + w_t k_t v_tᵀ` denklemini uygular. Native Swift `Double` referansı ile 256 boyut/4 adımlı Metal RMS bant farkı azami **4,61e−7** oldu. 128×256 matris, üç adım ve ortada reset içeren referansta son matris farkı **2,92e−10**, sorgu sonucu farkı **2,77e−9**. Bunlar kontrollü girdilerde çekirdek matematiğini doğrular; büyük eğitilmiş modelin farklı yürütme yollarını eşitlemez.

Faz 28 [ham konum izi](../../Experiments/Phase28/inference_trace_after_outer_fix.json), her tokenda gömülü izdüşüm, beş bant durumu, ilişkisel matris durumu/çıktısı, bellek çıktısı, tam Metal/sıralı/tek-adım logitleri, JSD ve argmax ölçer. Dış çarpım düzeltmesinden sonra ilk konumda Metal–adım matris farkı **0**, logit farkı **3,05e−5**. Bir sonraki konumda, tüm izdüşümleri tek bir GEMM'de birleştiren dizi yolu ile ayrı GEMM kullanan adım yolu arasında izdüşüm farkı **0,006397**'ye çıkar; Metal–sıralı yolun `phrase` durumu farkı **0,002859**. Bu, şekle ve toplama sırasına bağlı sayısal farkın büyütülmesini gösterir. Her bileşenin son maksimuma katkısı tam ayrıştırılmadığı için kesin tek neden ilan edilmedi. Farklı sembolik yineleme denklemleri saptanmadı.

| Önceden sabit test | Faz 27 / düzeltme öncesi | Düzeltme sonrası | Sonuç |
| --- | ---: | ---: | --- |
| Düz metin tam/tek-adım azami logit | 2,244339 | 2,186218 | **FAIL**, sınır 0,02 |
| Başta reset | 0,598389 | 0,603516 | **FAIL** |
| Ortada reset | 0,272461 | 0,279877 | **FAIL** |
| Diyalog | 0,598389 | 0,603516 | **FAIL** |
| Düz metin JSD | 0,00006909 nat | 0,00006516 nat | Ayrı raporlandı |
| Düz metin argmax farkı | 1 konum | 1 konum, pozisyon 25 | Her iki üst-iki boşluğu 0,02 altında: yakın eşitlik |
| İlk-token matris durumu farkı | 0,00089383 | 0 | Dar düzeltme doğrulandı |

Yakın eşitlik koşulunun argmax farkına izin vermesi, mutlak logit eşiğindeki başarısızlığı değiştirmez. Logitler kırpılmadı, yapay olarak hizalanmadı; eşik sonradan gevşetilmedi.

## Çözücü, hedef ve gradyan kontrolleri

`StreamingByteDecoder.feed(token:)` reset/EOS geldiğinde yarım UTF-8 durumunu U+FFFD olarak sonlandırıyor. Geçerli Türkçe/İngilizce baytların normal turu korunuyor. Yeni iki sınır testiyle beraber **9/9** PFByteEngine testi ve rank-one Metal bellek/reset ile Double RMS kontrolünü içeren **2/2** nöral matematik testi geçti. Ham test kayıtları [çözücü](../../Experiments/Phase28/decoder_regression_tests.log) ve [matematik](../../Experiments/Phase28/math_regression_tests.log) dosyalarında.

Hızlandırılmış eğitim dizisi, kayıp ve hedef kodu değişmedi. Faz 27'de aynı yolun elle kaydırılmış hedef NLL farkı **2,09e−7**, maskeli NLL farkı **4,11e−8**, gelecek tokenin önceki logitlere etkisi **0**, sonlu-fark gradyan göreli hatası **2,24e−5** idi. Faz 28 düzeltmesi yalnızca tek-adım/sıralı rank-one dış çarpımı ve akışlı metin çözücüsünü etkiledi. Bu önceki kontroller yeni bağımsız eğitim geçişi olarak sunulmuyor.

## BPB ve checkpoint uyumluluğu

Aynı 24.576 baytlık bağımsız test akışındaki **23.934 hedef**, iki yürütme yolu altında ayrı ayrı yeniden puanlandı. Tam Metal dizi **2,06108665 BPB / 4,173005 perplexity**; düzeltilmiş tek-adım yolu **2,06127261 BPB / 4,173543 perplexity**. Fark **+0,00018596 BPB**. Tam Metal değeri Faz 26'nın **2,06108663** tarihsel sonucuna hesap yuvarlaması içinde eşittir; tam test-belge tarihsel BPB'si **1,828310** olarak ayrı tutuldu. Tam belgelerin düzeltilmiş tek-adım BPB'si ölçülmedi; eşik başarısızken milyonlarca tokenlik yeni çıkarım çalıştırılmadı. Küçük ortalama BPB farkı, **3,162994** azami örnek logit farkını ortadan kaldırmaz.

Parametre düzeni **10.130.329** olarak aynı kaldı. Hızlandırılmış eğitim işlevinin sembolik denklemleri ve checkpoint yükleme biçimi değişmedi; tek-adım yolunda float32 yuvarlama değişti. Orijinal FP32 optimizer durumu göç ettirilmedi veya eğitime devam etmek için kullanılmadı. [Uyumluluk raporu](../../Experiments/Phase28/checkpoint_compatibility.md) bu sınırlamayı açıklıyor. [Checkpoint dizininde](../../Checkpoints/phase28_semantic_learning/README.md) yalnız durum dosyası var, model ağırlığı yok.

## Kapılar ve Faz 28B–E yürütme kararı

| Kapı | Sonuç | Kanıt / engel |
| --- | --- | --- |
| 28A / A matematiksel doğruluk | **FAIL** | 2,186218 > 0,02; UTF-8 sınırı ve rank-one bellek düzeltildi ama tam eşdeğerlik yok |
| B veri bütünlüğü | **DEĞERLENDİRİLMEDİ** | Semantik veri üretimine geçiş kapalı |
| C temel semantik edinim | **DEĞERLENDİRİLMEDİ** | Eğitim başlatılmadı |
| D görülmemiş birleşim genellemesi | **DEĞERLENDİRİLMEDİ** | Kilitli Faz 28 test kümesi oluşturulmadı/kullanılmadı |
| E uyarlama sonrası dil modellemesi | **DEĞERLENDİRİLMEDİ** | Uyarlanmış aday yok; yalnız öncesi BPB iki yolda ölçüldü |
| F parametre/hesap verimi | **DEĞERLENDİRİLMEDİ** | Adaptasyon yok; parametre sayısı değişmedi |
| G korunan varlık bütünlüğü | **PASS** | Ön/son SHA-256; 2.018 yedek başarısızlığı 0 |

Protokolün 100/400 adımlık eğitim sınırları yalnız Gate A sonrası içindi; **0** semantik eğitim adımı gerçekleştirildi. Bu nedenle dört öğrenme amacının etkinliği, semantik ablasyonlar, kısa cevap üretimi veya bağlam kullanımında Faz 28 iyileşmesi hakkında sonuç yok. Eski Faz 27 0/30 bulgusu güncel model başarısı diye yeniden sunulmadı.

## İstenen on soruya doğrudan yanıt

| Soru | Kanıta dayalı yanıt |
| --- | --- |
| 1. Matematiksel çıkarım farkı çözüldü mü? | **Hayır.** İlk rank-one farkı çözüldü; toplam 2,186218 > 0,02. |
| 2. Bağlamdan bilgi çekebiliyor mu? | Faz 28'de doğrulanmadı. Faz 27 karşı-dengeli testleri şans düzeyindeydi. |
| 3. Olgular değişince doğru yanıt veriyor mu? | Faz 28'de değerlendirilmedi; Faz 27 karşıt bağlam 7/28 sıralama dönüşü verdi. |
| 4. Görülmemiş varlık birleşimleri? | Faz 28'de değerlendirilmedi. |
| 5. Tutarlı kısa cevaplar? | Faz 28'de gösterilmedi; Faz 27 saklı serbest üretim 0/30. |
| 6. Bileşimsel genelleme? | Faz 28'de gösterilmedi. |
| 7. En etkin öğrenme amacı? | Belirlenmedi; amaç kollarına eğitim yapılmadı. |
| 8. Hangi mimari mekanizma katkı sağladı? | Rank-one bellek yazımının sayısal eşdeğerliği iyileşti; semantik katkı ölçülmedi. |
| 9. Özgün dil modellemesi korundu mu? | Hızlandırılmış temel yolda 2,06108665 örnek BPB korundu; uyarlama yapılmadı. |
| 10. İyileşme için ne kadar hesap kullanıldı? | Semantik eğitim **0 adım**. İki-yol örnek BPB denetimi **22,51 saniye** sürdü; tek başına çıkarım hız testi değildir. |

**Nihai karar: PARTIAL.** Doğrulanmış dar düzeltmeler var, fakat temel eşdeğerlik kapısı geçmedi. Bir sonraki çalışma, ortak ve hassasiyeti kararlı izdüşüm/bağlantı yolunu ayrı bir prototipte sınayıp aynı sabit eşik ve hız ölçümleriyle değerlendirmeli; eğitim işlevi değişirse checkpoint uyumluluğu yeniden kanıtlanmalı. Faz 29 başlatılmadı. [Başarısızlık kaydı](../../Experiments/Phase28/failure_register.md), [yeniden üretim](../../Experiments/Phase28/reproducibility.md) ve [karşılaştırma matrisi](../../Experiments/Phase28/before_after_comparison.csv) kanıtı tamamlar.
