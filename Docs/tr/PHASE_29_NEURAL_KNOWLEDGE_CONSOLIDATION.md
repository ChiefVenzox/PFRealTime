# PFRealTime Faz 29 — Sinirsel Bilgi Pekiştirme, Bağlamsal Zekâ ve Yapısal Çalışma Zamanı Entegrasyonu

**Tarih:** 10 Aralık 2026
**Referans commit:** `f92271593cc48ac6697dea2ded6254d9a15d11be`
**Resmî karar:** **BLOCKED**. Faz 29A hazırlık çalışması sayısal doğrulama ve altyapı kazanımları sağladı; Faz 28A-R1 anlamsal giriş koşulu hâlâ karşılanmadı. Resmî Faz 29 başlamadı. Önceki checkpoint'ler, veri bölmeleri ve kabul eşikleri değiştirilmedi.

## 1. Denetim ve deney sınırı

macOS 14 üzerinde çalışan Swift 6 / MLX-Swift paketi 264 simgeli bayt sözlüğünü, yerel Metal yürütmesini, beş bantlı yinelemeli belleği ve ayrı V2 (10.130.329 parametre) ile V3 Delta (10.130.713 parametre) soylarını koruyor. `Checkpoints`, `Storage/Checkpoints` ve `backups` köklerinde 716 checkpoint meta veri dosyası bulundu. Beş referans checkpoint dosya grubunun hash değerleri iş öncesinde kayıtlarıyla, iş sonrasında da ilk ölçümle eşleşti; `integrity_after.json` içindeki `allReferenceFilesUnchanged=true`. Yeni A–D checkpoint'leri yalnızca `Checkpoints/phase29_research/` altında.

Eski V2 kilitli anlamsal sonuçları temel üretimde TR 8/40, EN 9/40; her iki karşıolgusal cevabın doğru olduğu çiftlerde TR 0/20, EN 1/20 olarak kalıyor. V3 depo soru-cevap verisi ayrı bir deney soyudur. Tarihsel veri kümesi 69 SwiftCryptEngine ve 28 SwiftState kaydından oluşuyor; bölme 64/25/8. Sekiz kilitli kayıt bu çalışmada kullanılmadı. Yeni sürümlü, kaynağa bağlı 12 kayıtlık kümenin bölmesi 8/2/2; tam depo sürümü, kaynak konumu, simge, MIT atfı, kaynak ve kayıt özetleri içeriyor. Yeni kümenin kendi bölmeleri arasında kaynak dosyası ve simge ailesi ayrık. Bu kümede model eğitimi veya sınaması **yapılmadı**; sürümler arası anlamsal sızıntı henüz bütünüyle incelenmedi.

## 2. Olasılık iyileşirken cevap neden üretilmiyor?

Doğru cevap baytları `y_1…y_n` ve istem `c` için öğretmen zorlamalı kayıp `NLL(c,y) = −(1/n) Σ_i log pθ(y_i | c,y_<i)` olarak ölçülür. Serbest üretim ise tahmin edilen her baytı yeniden yinelemeli duruma verir. Daha düşük NLL, ilk baytın doğru seçildiğini veya hatalı bir bayttan sonra toparlanıldığını göstermez.

Depo soru-cevap eğitim öneki `<DOC_RESET><SYSTEM_CONTEXT>LANG=EN…<USER_TURN>…<ASSISTANT_TURN>` biçimindedir; hedefler cevap baytları ve EOS'tur. Çıkarım aynı öneki kullanır. Bu yol `<GENERATE>` eklemez. Tarihsel 97 kaydın tümü eğitim satırına sığar. V3'te istem sonundaki tam dizi ile artımlı yürütme arasındaki en büyük ham logit farkı 0,000153'tür; ölçülen noktada büyük bir sayısal uyumsuzluk bulgusu yoktur.

| V3 depo checkpoint'i | Adım | Doğru cevap NLL | Serbest tam doğru | İlk bayt yanlış | EOS ile bitiş |
| --- | ---: | ---: | ---: | ---: | ---: |
| İlk | 176.882 | 1,876573 | 0/25 | 23/25 | 0/25 |
| Tercih edilen | 179.082 | 1,507047 | 0/25 | 20/25 | 11/25 |
| Odaklanmış | 180.744 | 1,252227 | 0/25 | 19/25 | 22/25 |

0/25 serbest tam doğruluk için Wilson %95 aralığı yaklaşık %0–13,3'tür. Her istemin ham kaydı beklenen ve üretilen UTF-8 baytlarını, ilk hatayı, doğru bayt sırasını, entropiyi, EOS olasılığını, NLL'yi, durum ve Delta normlarını, kapı istatistiklerini ve tek baytlık sapma izlerini içerir. Hataların çoğu ilk cevap baytında başlar; sonraki hataların birikmesi tek başına açıklama olamaz. UTF-8 çözme de ana neden görünmüyor. Zayıf cevap seçimi ve yetersiz anlamsal koşullama verilerle uyumlu, fakat tek bir neden kanıtlanmadı.

Tercih edilen checkpoint'te Delta okuma yolunu kapatmak NLL'yi 1,507047'den 1,511990'a (+0,004943), istem durumunu kaldırmak 1,970956'ya (+0,463909) çıkarıyor. Her iki kontrolde serbest tam doğruluk yine 0/25. İstem durumu olasılık için önemli; bu soru kümesinde tek başına Delta okumasının katkısı küçük. Bu bulgu Delta belleğin genel olarak gereksiz olduğunu göstermez.

## 3. Kontrollü V2 hazırlık hedefi

Sınırlı tarama, SHA-256 değeri `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21` olan sabit Faz 28A-R1 anlamsal verisini kullanır. `L_answer = NLL(c,y)` yalnızca cevap hedeflerine uygulanır. Aynı cevap ve en az değişmiş yanlış bağlam `c−` için `L_context = softplus(0,2 + NLL(c,y) − NLL(c−,y))`; doğru bağlamda daha düşük kaybı destekler. `L_robustness`, modelin ürettiği bir hatalı baytın ardından açık `<REVISION>` işareti ve baştan doğru cevap üzerindeki kayıptır; hatalı önekten çelişkili devamı öğretmez. `L_replay` iki dilli genel dil kaybı olarak tasarlandı. Aday toplam hedef `L_total = L_answer + λ_context L_context + λ_robustness L_robustness + λ_retention L_replay`. İlk taramada `λ_retention=0`; tekrar ve tutma etkisi sınanmadı.

Tüm kollar aynı V2 294.860 adım ağırlıklarından, yeni FP32 Metal AdamW iyileştiricisiyle başlar. Tohum 290151, öğrenme hızı 1e−4, gradyan norm kırpması 1; her biri 100 adımda toplam 1.865 gözetimli cevap baytı işler. A yalnız cevap kaybı, B buna 0,3 sağlamlık, C 0,3 bağlam, D her ikisini ekler. Dört hedef için sonlu fark gradyan sınaması geçti; en büyük göreli hata 2,81e−5. Toplam 400 eğitim adımının tamamında kayıp ve gradyan normları sonluydu. Genişleme kararı yalnız geliştirme kümesine göre verildi; uyarlama sonrası kilitli anlamsal test çalıştırılmadı.

| Kol | TR temel | EN temel | İkisi doğru çift | Eğitim süresi | En yüksek RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Başlangıç | 0/20 | 0/20 | 0/20 | — | — |
| A: cevap | 5/20 | 3/20 | 0/20 | 11,95 sn | 2,72 GB |
| B: cevap + sağlamlık | 5/20 | 6/20 | 0/20 | 12,32 sn | 2,85 GB |
| C: cevap + bağlam | 5/20 | 3/20 | 0/20 | 12,96 sn | 2,81 GB |
| D: sınanan birleşim | 5/20 | 6/20 | 0/20 | 13,71 sn | 2,80 GB |

En iyi temel sonuç 11/40'tır (Wilson %95 aralığı %16,1–42,8); her kolun iki doğru çift sonucu 0/20'dir (üst sınır %16,1). Önceden sabitlenen genişleme koşulu, geliştirmede en az 2/20 çift ve 10 yüzde puan kazanç gerektirir. Hiçbir kol karşılamadı; 400 adımlık çalışma yapılmadı. Geliştirme üretiminde `<REVISION>` işareti gözlenmedi. Benzersiz gözetimli bayt sayısı ile toplam ileri hesap grafiği ayrıca ölçülmedi; eşit toplam cevap baytı eşit hesap yükü anlamına gelmez.

## 4. Nedensel bellek tanılaması

Yalıtılmış V3 sentetik deneyi, İngilizce ve Türkçe mavi/yeşil karşıolgusal olguların ardından 16, 64, 128, 256, 512 veya 1.024 ASCII çeldirici bayt koydu. Doğru, bağlamsız ve kelime sırası değiştirilmiş olguları; ayrıca Delta kapalı ve sıfır durum kontrollerini karşılaştırdı. 24 tekil cevaptan sıfırı doğru üretildi; hiçbir uzaklıkta iki doğru çift yoktu. İngilizce doğru-bağlam ile bağlamsız NLL üstünlüğü 16 baytta +0,0322'den 1.024 baytta +0,0025'e indi. Türkçe değerler +0,0999 ile −0,0100 arasında değişti ve 1.024 baytta −0,0012 oldu. Kelime sırası değiştirilmiş kontrole göre üstünlük çoğunlukla sıfıra yakın veya negatifti. Bu deney kararlı ilişkisel hatırlamayı, ilişki tersine çevirmeyi, çoklu varlık parazitine dayanıklılığı veya görülmemiş birleşimlere genellemeyi doğrulamaz.

## 5. Sayısal doğruluk ve çalışma zamanı

Faz 28A-R1 sayısal yolu, TF32 kapalı ve tarihsel çıktılardan ayrı bir dizinde yeniden çalıştırıldı. A1 geçti: en büyük ham tam/artımlı logit farkı 0,00097656 (sınır 0,02); kanonik önek ve gelecek sızıntısı hatası sıfır (nedensellik sınırı 0,0001); kaydırılmış ve maskeli NLL hataları yaklaşık 3,1e−7; hedef gradyan göreli hatası 1,12e−5 (sınır 0,05). Eşleşen bağımsız örnekte 23.934 hedef, tam BPB 2,061273, artımlı BPB 2,061273 ve en büyük örnek logit farkı 0,002289 ölçüldü. Eski maskeli kolun ayrı BPB değeri 2,484339 olarak başarısızdır; yeni kollar için eşleşen genel dil BPB'si ölçülmedi.

`PFControlPlane` artık hazırlık, çalışma, değerlendirme, checkpoint alma, doğrulama, tamamlama, durdurma ve hata durumlarını; deterministik geçişleri, tek yönlü adım denetimini, deney ve checkpoint kimliklerini, kalıcı durum kaydını, sürdürme uygunluğunu ve yapılandırılmış hataları içeriyor. Sinirsel tensörler SwiftState'e taşınmadı. Sınırlı araştırma eğiticisi SIGINT/SIGTERM sinyallerini adım sınırında yakalayıp kısmi checkpoint kaydeder; gerçekten kesilmiş bir Metal eğitim çalışması ayrıca sınanmadı. 100.000 geçişlik yalnız kontrol katmanı deneyi 0,752242 saniye sürdü (geçiş başına 7,522415 µs); bu uçtan uca sinirsel çıkarım maliyeti değildir. Nazik durdurma/sürdürme, bozulma ve zorunlu araştırma dosyaları senaryoları dâhil dokuz kontrol testi geçti.

Uyumlu sabit SwiftCryptEngine SHA-256 kaynağı akışlı doğrulamayla genişletildi. Sürümlü bütünlük manifesti ağırlıkları, meta veriyi, şekilleri, varsa iyileştirici/yinelemeli durum/zamanlayıcıyı, veri manifestini ve deney ayarlarını hash'ler. Yan dosyası olmayan tarihsel checkpoint'ler yüklenebilir. Dört yeni A–D checkpoint'inin altı dosyalı manifestleri doğrulandı. SHA-256 köken veya özgünlük kanıtı değildir. Gözlenen en yeni upstream SwiftCryptEngine commit'i `6347227…`, yeni API kullanılabilirliği nedeniyle macOS 14 üzerinde derlenemedi; uyumlu sabit kaynak yerine konmadı.

## 6. Kabul ve parametre verimliliği

A ve B kapıları; kontrol ve tam test kapıları K–M geçti. Tarihsel anlamsal C–G kapıları başarısız. Bağımsız V2 örneği geçse de yeni kolların eşleşen BPB'si ölçülmediği için H doğrulanmadı. Tarihsel V3/V2 genel dil regresyonu I'yi, depo serbest üretimi J'yi karşılamıyor. Hiçbir eşik gevşetilmedi. Kök paketin release derlemesi ve 192 testi, kontrol paketinin release derlemesi ve dokuz testi geçti. Faz 29 araştırma çalıştırılabilir dosyası da release olarak derlendi.

V2 kolunda 10,130329 milyon eğitilebilir parametre var. Küçük, sabit geliştirme kümesindeki en iyi temel verim 11/10,130329 = milyon parametre başına 1,086 doğru temel cevaptır; karşıolgusal verim sıfırdır. V3 depo doğrulamasındaki serbest üretim verimi 25 soruda sıfırdır. Çözülmüş karşıolgusal görev olmadığı için böyle bir görev başına eğitim baytı ve süre tanımsız. Kol eğitiminde saniyede 136–156 toplam gözetimli cevap baytı ve 2,72–2,85 GB en yüksek RSS ölçüldü; bunlar genel sinirsel token hızı ve toplam sistem bellek basıncı değildir. Kol başına ağırlık yaklaşık 131,7 MB, iyileştirici durumu yaklaşık 81,0 MB. V3'ün 256×128 Float32 Delta matrisi tek başına durum başına 128 KiB; tam yinelemeli durum maliyeti ve çıkarım hızı ayrıca ölçülmedi.

## 7. Sonuç ve kanıt

Bağımsız üretim açığı devam ediyor. Daha iyi cevap olasılığı, temel geliştirme kazanımları, çalışan kontrol katmanı ve sayısal doğrulamalar ölçülebilir ilerlemelerdir; hiçbiri öğrenilen bilginin bağlam içinde güvenilir kullanımını göstermiyor. Resmî Faz 29 **BLOCKED**. Sonraki sınırlı araştırma, kilitli kurala göre geliştirmede iki doğru çift üretimini artırmalı ve kilitli değerlendirme ya da üretime terfiden önce genel dil tutmasını ayrıca ölçmelidir.

Makinece okunabilir kanıtlar `Experiments/Phase29/` altındadır: `generation_forensics_*.json`, `memory_ablation*.json`, `contextual_memory_probe.json`, `training_*.json`, `numerical_correctness.json`, `acceptance_matrix.json`, `integrity_after.json`, `failure_register.md` ve `reproducibility.md`. Ham `.log` dosyaları ve 812 MB araştırma checkpoint ikilileri, deponun yok sayma kuralları uyarınca yerel olarak saklanır.
