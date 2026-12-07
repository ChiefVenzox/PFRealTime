# PFRealTime — Faz 28A-R1: Sayısal kararlılık ve semantik öğrenme denetimi

**Tarih:** 7 Aralık 2026 · **Karar:** **PARTIAL** · **Donanım:** Apple M5, 24 GiB birleşik bellek · **Yazılım:** Swift 6.4.3, MLX-Swift, Metal

## Yönetici özeti

Faz 26'nın **294.860 adımlık**, **10.130.329 parametreli** V2-10M checkpoint'i değişmeden kullanıldı. Önceki 2,186218 ham logit uyuşmazlığının baskın nedeni, MLX Metal'de float32 tensörler için varsayılan olarak etkin olan TF32 sayısal matmul yoludur. R1 yürütücüsü `MLX_ENABLE_TF32=0` ayarını ilk matmuldan önce yapıyor. Bu tek kontrollü değişiklikle dört sabit probun azami tam dizi/tek adım farkı **0,000977**, bağımsız 24.576 baytlık test örneğinin azamisi **0,002289** oldu; **0,02** kapısı **A1 PASS**. Ayrı kanonik yolun araştırma denetimi de **A2 PASS**; semantik eğitimde A1'i geçen hızlandırılmış Metal yolu kullanıldı.

Sayısal doğruluk semantik başarıya dönüşmedi. Şablonları ayrılmış TR/EN tekrar deneyinde dört amaç kolu ayrı checkpoint'lerden **100'er adım** eğitildi; genişleme koşulu oluşmadı. Geliştirme verisiyle önceden seçilen maskeli yanıt kolu, kilitli testte Türkçe **8/40**, İngilizce **9/40** temel serbest yanıt ve sırasıyla **0/20**, **1/20** karşı-olgusal çift başarısı gösterdi. Bağımsız BPB **2,484339** ile **2,10** sınırını aştı. Doğrudan Ali'nin kedisi mavi/sarı deneyi dört bağlamın tamamında yanlış renk üretti. Semantik kabul **FAIL**; hiçbir model üretime yükseltilmedi ve Faz 29 başlatılmadı.

## Korunan referans ve dondurulmuş koşullar

Orijinal ağırlık SHA-256: `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; optimizer SHA-256: `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. [Ön](../../Experiments/Phase28AR1/integrity_before.json) ve [son](../../Experiments/Phase28AR1/integrity_after.json) manifestleri checkpoint'i, kaynak checkpoint'i ve **2.018 yedek dosyanın tamamını** doğruladı; hata **0**. Orijinal optimizer durumu, veri kümeleri ve yedekler yazılmadı. Git işlemi yapılmadı.

[Sayısal protokol](../../Experiments/Phase28AR1/protocol.md) deneylerden önce **0,02 ham mutlak logit** sınırını ve dört probu sabitledi. Farklar merkezlenerek, kırpılarak veya yeniden hizalanarak gizlenmedi. Sonraki veri tasarımı düzeltmesi [ayrı tekrar protokolünde](../../Experiments/Phase28AR1/semantic_replication_protocol.md) ve pilot arşivinde açıklandı; eşikler ve eğitim bütçesi değiştirilmedi.

## 28A-R1.01: izdüşüm ve gerçek neden

MLX kaynak kodunda `enable_tf32()` için varsayılan değer **1**; Metal matmul seçiminde NAX float32 yolu bu ayara bağlı. Tensorların `dtype` değeri her iki durumda da **float32**. Native Swift `Double` nokta çarpımı, saklı Float32 girdi ve ağırlıkların bağımsız referansı olarak kullanıldı. Eğitilmiş `r_ultra` izdüşümünün 26. konumunda birleşik dizi hesabının referansa azami hatası TF32 açıkken **0,00564431**, kapalıyken **0,000004218**; ayrı tek-token hesabında **0,000000924**. Eş-parametreli rastgele modelde aynı birleşik hata TF32 açıkken yalnız **0,00008504** idi. Eğitilmiş ağırlıkların daha büyük büyüklüğü ve sonraki doğrusal olmayan katmanlar küçük ilk farkı kuvvetlendirdi. Tam iz, `dtype`, şekil, stride, ağırlık/girdi büyüklüğü, maksimum/ortalama/p95/RMS ve bağıl hata içerir: [TF32 açık](../../Experiments/Phase28AR1/projection_reference_tf32_on.json), [TF32 kapalı](../../Experiments/Phase28AR1/projection_reference.json).

| Tek değişkenli aday | Dört probda en büyük ham logit farkı | 0,02 kapısı |
| --- | ---: | --- |
| Özgün birleşik izdüşüm, TF32 açık | 2,186218 | FAIL |
| Ayrı dizi izdüşümleri, TF32 açık | 1,592087 | FAIL |
| Ayrı token izdüşümleri, TF32 açık | 1,592087 | FAIL |
| Özgün birleşik izdüşüm, TF32 kapalı | **0,000977** | **PASS** |

Bu, biçimsel yineleme denkleminde bir değişiklik gerektirmedi. MLX'in NAX yolunun iç çarpım/akümülasyon ayrıntıları ayrıca enstrümante edilmedi; deneyin kanıtladığı neden **backend seçiminin sayısal etkisi**dir. Araştırma izdüşüm anahtarı varsayılan olarak özgün birleşik yöntemdedir. [Hata yayılımı raporu](../../Experiments/Phase28AR1/mathematical_error_propagation.md) ayrıntıları verir.

## 28A-R1.02: hata büyütme izi

Düz metin probunda en büyük farkın görüldüğü **8. konumda** TF32 açıkken `r_ultra` izdüşüm farkı **0,009565**, bellek çıktısı **0,021358**, ikinci bağlam modülasyonu **0,217787**, son normalizasyon **0,138009**, gerçek logit farkı **2,186218**. TF32 kapalıyken aynı büyüklükler sırasıyla **0,00000763**, **0,00001907**, **0,00012302**, **0,00007771**, **0,00097656**. İkinci bağlamdaki yerel artış, bellek çıktısı farkının yaklaşık **10,2 katı**; son fark seçilmiş izdüşüm farkının yaklaşık **229 katı**. Bunlar birden çok aynı anda değişen işlem içerdiğinden tek başına nedensel Jacobian katsayısı değildir.

Her konumda beş yinelemeli bant, 128×256 matris bellek, sorgu/geri çağırma, bağlam katmanları, hiyerarşik aşamalar, aktivasyonlar, son normalizasyon, çıktı projeksiyonu, JSD, argmax ve üst-iki boşluğu [TF32 açık ham izde](../../Experiments/Phase28AR1/trace_fused_tf32_on.json) ve [hassas ham izde](../../Experiments/Phase28AR1/trace_fused.json) tutuldu. Elle aynı tek-token aşama hesabıyla gerçek tam-dizi çıktısı arasındaki kalıntı 8. konumda TF32 açıkken **0,074890**, kapalıyken **0,000366**; son katman GEMM şekli de etkili. Rastgele kontrolün tam/tek-adım farkı TF32 açık **7,80e-5**, kapalı **1,32e-7**.

## 28A-R1.03–04: A1 ve kanonik A2

**A1 PASS.** Hassas FP32 Metal ayarında dört probun azami farkları düz metin **0,000977**, başta reset **0,000214**, ortada reset **0,000397**, diyalog **0,000244**; açıklanamayan argmax farkı ve sonlu olmayan logit **0**. Bağımsız örnekte **23.934** hedefte tam/tek-adım farkı **0,002289**. Tam Metal **2,06127255 BPB**, tek adım **2,06127261 BPB**; her ikisi **2,10** altında. TF32 açık tarihsel tam dizi örnek BPB'si **2,06108665**; bu ayrı sayısal yolun ölçümüdür. [A1 ölçümü](../../Experiments/Phase28AR1/gate_a1_fused.json), [örnek ölçümü](../../Experiments/Phase28AR1/sample_bpb_fused.json).

Hızlandırılmış kayıp denetiminde elle kaydırılmış hedef NLL hatası **3,10e-7**, maskeli NLL hatası **3,13e-7**, gelecek-token sızıntısı **0**, çıkış ağırlığı sonlu-fark gradyan bağıl hatası **1,12e-5**. Native Swift Double referansında dört adımlı RMS bant azami farkı **4,61e-7**; ortada resetli matris bellek son durum farkı **2,92e-10**, geri çağırma farkı **2,77e-9**. [Hedef/gradyan ham denetimi](../../Experiments/Phase28AR1/optimized_objective_audit.json). UTF-8 reset/EOS testleri **9/9**, matematiksel regresyon testleri **2/2** geçti.

**A2 PASS (ayrı araştırma yolu).** Aynı checkpoint ve sembolik yinelemeyi token-token uygulayan kanonik yol, dört akışın her konumunda bağımsız nedensel önek ile bütün dizi arasında **0** ham fark; iki parçalı yürütme farkı **0** ve gelecek sızıntısı **0** verdi. Maskeli kayıp hatası **1,06e-7**, sonlu-fark gradyan hatası **4,27e-6**; Double yineleme sınırları geçti. 66-token giriş ve 64-bayt üretim **0,116 saniye**, tepe RSS **1,186 GB**; ön-uyarlama adım yolu BPB **2,061273**. [Kanonik denetim](../../Experiments/Phase28AR1/canonical_audit.json), [hız](../../Experiments/Phase28AR1/canonical_speed.json). Bu A1'in yerine geçen kanıt değil; semantik eğitim A1'i geçen optimize yolda yapıldı. Kanonik yol performans iyileştirmesi olarak dağıtılmadı.

Küçük 95-token probun birleşik tam/tek-adım denetimi TF32 açık **0,107 s**, kapalı **0,416 s**; 24.576 baytlık tam+adım örnek denetimi önceki TF32 açık çalışmada **22,51 s**, hassas çalışmada **19,92 s**. Farklı önbellek ve iş yükü etkileri nedeniyle bunlar üretim hızlanması kanıtı değildir. A1 denetiminde tepe RSS yaklaşık **1,187 GB**. Metal hızlandırması korunmuştur.

## 28B: iki dilli veri ve pilot kusuru

İlk pilotta tam bağlamlar ve varlık adları ayrık olsa da cümle şablonları kümeler arasında tekrar ediyordu. Pilotun [ham veri/yanıtları](../../Experiments/Phase28AR1/pilot_shared_templates/semantic_dataset.json) ve dört araştırma checkpoint'i ayrı arşivlendi; bu kusur gizlenmedi. Aynı kapıları koruyan tekrar deneyinde 10 kategori için eğitim, geliştirme ve kilitli test farklı cümle aileleri kullanıyor: varlık-özellik bağı, çoklu varlık, ilişki, olumsuzluk, çelişki, düzeltme, bileşim, sayı, çok turlu bağlam, bilinmeyen yanıt. Her dilde eğitim **120 temel + 40 çift**, geliştirme **20 temel + 10 çift**, kilitli test **40 temel + 20 çift**. Tam bağlam ve normalize edilmiş cümle şablonu çakışması **0**, çift biçim hatası **0**. Dört renk cevabı kilitli testte dil başına **18'er** kez yer alır; yalnız tek bir renk ezberlemek yüksek başarı sağlayamaz. [Veri](../../Experiments/Phase28AR1/semantic_dataset.json) ve [manifest](../../Experiments/Phase28AR1/semantic_manifest.json) SHA-256 `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21` ile donduruldu.

## 28C: dört öğrenme amacı ve geliştirme sonucu

Her kol aynı Faz 26 ağırlıklarından, **yeni** FP32 AdamW ile başladı: öğrenme hızı **1e-4**, clip **1**, **100 adım**. `L_LM` tüm kaydırılmış sonraki baytların ortalama negatif log olasılığıdır. `L_A` yalnız yanıt baytları ve satır sonu üzerinde ortalama NLL'dir; bağlamdan gelen gradyan kesilmez. Karşı-olgusal kayıp her iki değişen bağlam için `softplus(0,2 − [NLL_yanlış − NLL_doğru])` terimlerinin ortalamasıdır. Karma kayıp `0,30 L_LM + 0,40 L_A + 0,30 L_karşı-olgusal`. Tüm yanıtlar en çok 64 UTF-8 baytlık tek açgözlü üretimle puanlandı; aday sıralaması ayrı tutuldu.

| Kol | Geliştirme temel doğru TR/EN (20'şer) | Çiftler iki doğru TR/EN (10'ar) | Bağımsız BPB | Eğitim süresi |
| --- | --- | --- | ---: | ---: |
| Standart LM | 4 / 3 | 0 / 0 | 2,513955 | 4,35 s |
| Maskeli yanıt | **4 / 5** | 0 / **1** | 2,484339 | 4,16 s |
| Karşı-olgusal | 0 / 0 | 0 / 0 | **2,097306** | 4,90 s |
| Karma | 4 / 4 | 0 / 0 | 2,389807 | 8,80 s |

Başlangıç geliştirme serbest yanıtı iki dilde de **0/20** idi. En iyi çift kazanımı toplam **1/20 = 5 yüzde puan**; önceden sabit **10 puan** genişleme koşulunu karşılamadı. **400 adım çalıştırılmadı.** Maskeli kol çift ve serbest yanıtta geliştirmede en iyi olduğu için yalnız **tanısal** kilitli test için seçildi; BPB sınırını aştığından kabul edilmiş aday değildir. [Seçim kaydı](../../Experiments/Phase28AR1/semantic_selection.json), dört [eğitim günlüğü](../../Experiments/Phase28AR1/training_masked.json), diğer kol günlükleri ve tüm geliştirme yanıtları `Experiments/Phase28AR1/` altındadır.

İş yükleri eşit değildir: standart ve maskeli **300**, karşı-olgusal **400**, karma **800** ileri grafik çağrısı; sırasıyla **34.634**, **34.634**, **45.954**, **92.245** tekrarlar dahil girdi tokeni ve **34.634**, **1.887**, **2.544**, **16.088** kayba giren hedef konumu. Her kolda 100 geri yayılım/optimizer adımı vardır. Bu farklar amaçları eşit hesapla doğrudan karşılaştırmayı sınırlar. [Ayrıntılı maliyet](../../Experiments/Phase28AR1/semantic_cost_accounting.json). Her kolda gradyanlar sonlu kaldı; tepe RSS yaklaşık **1,20 GB**. Dört checkpoint `Checkpoints/phase28ar1_semantic_research/` altında ayrıdır.

## Kilitli test ve kritik karşı-olgusal deneme

Kilitli test, seçimden sonra yalnız maskeli kolda bir kez çalıştı. Güven aralıkları Wilson %95'tir; her ham üretim, doğru/alternatif NLL ve başarısız örnek [kilitli sonuç](../../Experiments/Phase28AR1/locked_test_masked.json) dosyasındadır.

| Ölçü | Türkçe | İngilizce | Kabul |
| --- | ---: | ---: | ---: |
| Temel serbest yanıt | **8/40 = %20** (GA %10,5–34,8) | **9/40 = %22,5** (GA %12,3–37,5) | ≥%75 |
| Doğru yanıtı sıralama | **21/40 = %52,5** (GA %37,5–67,1) | **22/40 = %55** (GA %39,8–69,3) | ≥%75 |
| Karşı-olgusal iki yanıt doğru | **0/20 = %0** (GA %0–16,1) | **1/20 = %5** (GA %0,9–23,6) | ≥%70 |
| Bağlam üstünlüğü, bağlamsıza göre | 0,086402 nat/bayt | 0,054197 nat/bayt | >0,02 |
| Bağlam üstünlüğü, sözcükleri ters sıraya göre | **0,001523** | **−0,006562** | >0,02 |

Kilitli varlık adları ve birleşimleri eğitimde yoktur; görülmemiş birleşimlerdeki serbest üretim bu nedenle %20/%22,5 düzeyindedir, **%60** eşiğinin altında. Bağlamsız üstünlük tek başına bağlamı doğru kullandığını göstermez; yeniden sıralanmış bağlam kontrolü ve karşı-olgusal iki-doğru koşulu başarısızdır. Türkçe yanıtlarda model çoğu bağlam için “yeşil” üretir. [Ali'nin kedisi mavi/sarı kritik testinde](../../Experiments/Phase28AR1/critical_pair_masked.json) Türkçe iki duruma da “yeşil”, İngilizce iki duruma da “green” verdi; **0/4** serbest yanıt doğru. Aday olasılığı bazı durumlarda değişse bile bunu bağlamı kullanan üretim saymadık.

## Checkpoint/optimizer uyumluluğu ve nihai karar

TF32 ayarı yalnız yürütme hassasiyetini/sırasını değiştirir; ağırlık düzeni ve matematiksel model korunur, fakat eğitim grafiğinin sayısal gradyanları bit düzeyinde aynı değildir. Orijinal FP32 optimizer yüklenebildi, ancak iç adım sayısı **248.260** iken checkpoint genel adımı **294.860**. Aynı başlangıç ağırlığı ve gradyanla tek adımda eski/yeni optimizer seçeneklerinin azami ağırlık farkı **0,00037665** ölçüldü. Bu nedenle eski optimizer otomatik sürdürülmedi; tüm semantik kollar yeni optimizer durumu kullandı. [Uyumluluk raporu](../../Experiments/Phase28AR1/checkpoint_compatibility.md) ayrıntılıdır.

**Sonuç: A1 PASS, A2 araştırma PASS, semantik kabul FAIL, bütünlük PASS; genel PARTIAL.** Hassas Metal yürütme, ölçülen sayısal eşdeğerliği sağlıyor; mevcut 100 adımlık uyarlamalar bağımsız bağlam kullanımı ve dil modeli korumasını birlikte sağlamıyor. Araştırma modeli dağıtılmadı; `pfcli` genel üretim giriş noktası otomatik değiştirilmedi. [Kapı özeti](../../Experiments/Phase28AR1/final_gate_summary.json), [başarısızlık kaydı](../../Experiments/Phase28AR1/failure_register.md) ve [yeniden üretim komutları](../../Experiments/Phase28AR1/reproducibility.md) tüm sınırları ve ham veriyi açıklar. Faz 29 başlatılmadı.
