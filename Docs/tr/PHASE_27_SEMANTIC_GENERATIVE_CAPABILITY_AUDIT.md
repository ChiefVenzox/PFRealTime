# PFRealTime — Faz 27 anlamsal ve üretken yetenek denetimi

**Tarih:** 7 Aralık 2026 · **Karar:** **PARTIAL** · **Kapsam:** Faz 26'nın tamamlanmış kontrol noktasının tanısal incelemesi. Üretim modeli değiştirilmedi; Faz 28 başlatılmadı.

## Yönetici özeti

Faz 26'nın bağımsız örnek test BPB sonucu **2,115358 → 2,061087**, tüm test belgeleri sonucu **1,913521 → 1,828310** olarak aynen yeniden üretildi. Buna rağmen yeni, iki dilli 30 saklı durumun **hiçbirinde** serbest üretim kabul edilebilir kısa cevabı vermedi. Doğru cevabı iki seçenek arasında sıralama **23/30**; Faz 26 başlangıç kontrol noktası **24/30**, rastgele model **17/30**. Dolayısıyla bu denetimde Faz 26'nın semantik sıralamayı iyileştirdiği gösterilemedi. Doğru bağlam yerine sözcükleri ters çevrilmiş bağlam verildiğinde ortalama doğru cevap NLL farkı yalnızca **0,0000133 nat/cevap baytı**; karşı olgusal 28 durumun yalnızca **7'sinde** cevap sıralaması değişti.

En önemli doğruluk engeli, tam dizi/Metal ve adım adım çıkarım arasında önceden ilan edilen **0,02 azami mutlak logit** sınırının aşılmasıdır: ölçülen fark **2,24434** ve 27 konumun birinde argmax değişimi vardır. Olasılık dağılımı farkı bu örnekte küçüktür (azami Jensen–Shannon ayrımı **0,0000691 nat**); bu sapma tek başına kötü sohbetin nedeni olarak gösterilemez. Hedef kaydırması, maske ve nedensellik testleri geçti. Bu nedenle matematik kapısı C başarısız, nihai tanısal karar **PARTIAL**. Kötü üretim bulgusu gizlenmedi ve model yeteneği başarısı olarak yorumlanmadı.

## Referans ve bütünlük

İstekteki **V1 / 874.425 parametre** bilgisi gerçek kontrol noktasıyla uyuşmuyor. Metadata ve 67 çözülen ağırlık tensörü **PFUnifiedNeuralArchitectureV2-10M / 10.130.329 parametre** gösteriyor. Nihai adım **294.860**, kaydedilmiş eğitim süresi **28.800,026 saniye**, FP32 AdamW en büyük normalize adımı **20**. Ağırlık SHA-256: `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; optimizer SHA-256: `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. Ağırlık, moment ve varyansta sonlu olmayan değer yok; optimizer biçim uyuşmazlığı yok. Kaynak kontrol noktasının ve 2.018 yedek dosyanın kayıtlı özetleri değişmedi.

Derlem kayıtları: eğitim **8.759 belge / 47.768.880 B**, doğrulama **758 / 4.538.750 B**, test **763 / 4.171.964 B**. Bölümler arasında tam içerik SHA-256 ve özgün belge kimliği kesişimi **0**. Bu kontrol yakın kopya veya anlamsal kirlenmenin yokluğunu kanıtlamaz. Derlem manifest özeti `46179f769002b2a995305c1af710934409d58b556f3b59e8b8d86e64caab996b`; kayıt özeti `552d1f5628fae0cf40c73105a0af1315379483430fa568b3e8f08ae1bff099e2`.

## Yöntem ve önceden belirlenen kurallar

Deney protokolü [experiment027_protocol.md](../../Experiments/Phase27/experiment027_protocol.md) dosyasında ölçümlerden önce sabitlendi. Sabit tohumlar: denetim **270027**, çözümleme **270029**, sınırlı mikro eğitim **270031**. Ortam Apple M5, 10 CPU çekirdeği, 24 GB birleşik bellek; Swift 6, MLX-Swift ve uygun yerlerde Metal. Üretim kontrol noktaları ve veri salt okunur kullanıldı. Dört kısa yapay örnekle **40 adım**, öğrenme hızı **1e-4**, norm kırpması **1** sınırında ayrı kopya eğitildi. Model ağırlığı üretim dizinine yazılmadı.

Semantik kapı, 15 kategori × 2 dil × geliştirme/saklı durum olmak üzere **60** önceden yazılmış örnek kullanır. Yetenek kanıtı için saklı serbest üretim kabul edilebilirliği **>%50**, hem bağlamsız hem karıştırılmış bağlam üzerinde doğru cevap avantajı **>0,02 nat** gerekir. Bu eşikler karşılanmadı. Tanısal ölçümün tamamlanması ile modelin yetenek göstermesi ayrı kararlardır.

## Deneyler 27.01–27.04: temel ve matematik

**27.01 — Temel tekrar.** Aynı Swift değerlendiricisiyle 24.576 B bağımsız örnek üzerinde 23.934 hedef, tüm test belgelerinde 4.172.663 hedef puanlandı. Kaynak/son örnek BPB **2,115358/2,061087**; kaynak/son geniş BPB **1,913521/1,828310**. Dört sonucun kayıtlı rapordan mutlak farkı **0** (ön sınır 0,0002). Son geniş test NLL **1,267288**, perplexity **3,55121**. Doğrulama NLL **1,412091**, metadata farkı **0** (ön sınır 0,001). Dil tanı alt örnekleri: EN BPB **2,042993** (15.868 hedef), TR **2,032267** (15.870); bu iki küçük alt örnek, tüm belgelerin dil bazında ölçümü değildir. Örnek ve geniş test birbiriyle karıştırılmadı.

**27.02 — Bayt kodlayıcı.** Geçerli UTF-8, Türkçe/İngilizce, boşluk, sayı ve nadir sözcük örneklerinde kayıpsız tur; 256 ham baytta **0 çakışma**, geçerli metinde **0 kayıp**. Tüm eğitim baytlarında entropi **4,9868 bit/bayt**; örnek başına **1,053 bayt/Unicode skaler**, boşlukla ayrılmış sözcük başına **7,192 bayt**. Geçersiz UTF-8 ham bayt kimliğini token düzeyinde korur; metin çözücü U+FFFD üretir. **Sınır kusuru:** `C3, <DOC_RESET>, A9` birleşerek `é` çıkar; çözücü reset sırasında yarım UTF-8 durumunu boşaltmıyor. Bu, geçerli veri için genel tokenizer kaybı değildir ve gözlenen ana semantik başarısızlığı açıklamaya yetmez.

**27.03 — Eğitim hedefi.** Elle hesaplanan kaydırılmış NLL ile gerçek kayıp mutlak farkı **2,09e-7**; maskeli fark **4,11e-8**. Maskelenmiş son hedefi değiştirmek kaybı, gelecek tokeni değiştirmek geçmiş logitleri **0** değiştirdi. Son çıktı bias gradyanı sonlu fark göreli hatası **2,24e-5** (ön sınır 0,05). Karıştırılmış hedef NLL **6,0467** ve özgün NLL **4,7720**. Nedensel mekanizma attention maskesi değil, tekrarlayan durum/scan. Öğretmen zorlamalı kaydırma `inputs=tokens[0..<T-1]`, `targets=tokens[1..<T]` doğru.

**27.04 — Çıkarım.** Önbelleğe alınmış/tam tekrar farkı **0**. EOS, greedy, sıcaklık, top-k/top-p, aşırı logit stabilitesi ve aynı tohumla örnekleme kontrolleri geçti. Tam dizi ile artımlı yol azami mutlak logit farkı düz metinde **2,24434**, orta resetli dizide **0,27246**. Metal–sıralı scan farkı **1,45247**, sıralı scan–adım farkı **0,79187**; rastgele modelde aynı fark yaklaşık **7,7e-5**. Bu, yalnızca örnekleme ayarı sorunu değildir. Kesin kaynak bellek çekirdeği/scan altında henüz izole edilmedi; eğitilmiş ağırlıkların sayısal farkı büyütmesi olasıdır. Diyalogda azami dağılım farkı yaklaşık **1,05e-5 nat**, dolayısıyla semantik yetersizliğin tek nedeni olarak atfedilmedi.

## Deneyler 27.05–27.08: temsil ve semantik

**27.05 — Yayılım.** 64 baytlık sabit girdide eğitilmiş modelde sıfıra yakın etkinleşme oranları 1/2/3. aşamada **%97,68 / %87,01 / %85,17**; aynı girişte rastgele model **%50,34 / %47,00 / %49,61**. Son normalize temsil varyansı **0,1246**, logit varyansı **495,46**, mutlak logitlerin **%79,89'u >5**. Merkezlenmiş 64 konumlu gizil temsil katılım oranı yaklaşık **17,03/63**. Bunlar etkin yol yoğunluğu ve kalibrasyon araştırmasını destekler; tek prompttan küresel temsil çökmesi kanıtı çıkarılmaz.

**27.06 — İki dilli semantik ölçüm.** 15 kategorinin her birinde TR/EN geliştirme ve saklı örnek vardır; ham prompt, beklenti, distractor ve üretimler [JSON](../../Experiments/Phase27/experiment027_semantic_benchmark.json) içindedir. Geliştirme ve saklı serbest üretim **0/30** kabul edilebilir. Saklı doğru cevap sıralaması son **23/30**, Faz 26 kaynak **24/30**, rastgele **17/30**. İki seçenekli sıralama, serbest üretim başarısı yerine geçmez; her kategori sadece iki saklı örnek içerdiğinden kategori oranları belirsizdir. Cevaplar bayt başına ortalama NLL ile sıralandı; uzunluk ve sözcük öncülleri etkileyebilir.

**27.07 — Ezber / genelleme.** Saklı bağlamların **0/30'u** ve soruların **1/30'u** eğitim baytlarında birebir bulundu; bu tarama kavramsal yeniliği kanıtlamaz. Doğru bağlamın bağlamsız girişe üstünlüğü **+0,03749 nat/cevap baytı** fakat sözcükleri ters çevrilmiş bağlama üstünlüğü **+0,0000133**. Yanıtı karşıt seçenekle değiştirebildiğimiz **28** bağlamdan sadece **7'sinde** sıralama karşıt yanıta döndü. Ayrı 12 sabit soruluk kontrol, doğru soru yerine karıştırılmış baytlar kullanıldığında NLL artışını yalnızca **0,00678 nat** ölçtü; parafraz ortalamada iyileşti (**−0,03573 nat**). Bu sonuçlar güçlü bağlamsal anlam kullanımını desteklemiyor.

**27.08 — Etkin bağlam.** İngilizce/Türkçe, iki karşı dengeli doğru renk ataması, distractor var/yok ve 8–1.024 bayt mesafe ile **64** yapay koşul ölçüldü. Her mesafede doğru cevap sıralaması **4/8 = %50**; bağlamsız kontrole göre ortalama doğru cevap avantajı 8 baytta **−0,0371**, 1.024 baytta **−0,7170 nat/cevap baytı**. Önceden belirlenen %75 sıralama +0,02 nat eşiğini geçen uzaklık **yok**. Konfigüre eğitim parçası 1.024 bayt; çıkarımda açık sert kesme yok. Bu ölçüm doğal dil hafızasının tek sayı kapasitesi olarak yorumlanmamalıdır; en kısa deney mesafesinde de başarısız olduğu için uzaklığa bağlı kopuş noktası saptanamadı.

## Deneyler 27.09–27.11: öğrenebilirlik, kapasite ve BPB

**27.09 — Sınırlı mikro eğitim.** Nihai checkpoint'in ayrı kopyası dört kısa yanıt örneğinde 40 FP32 AdamW adımıyla eğitim NLL'sini **3,29139 → 0,19142** (**%94,18** azalma; ön eşik %20) düşürdü. Sonlu olmayan değer yok. Saklı varlık örneği **2,5124 → 2,2116**, saklı bileşim **3,9941 → 4,2973** (kötüleşti). Bu, yerel ezberleme/öğrenebilirliği gösterir; bileşimsel genelleme kanıtı değildir. Ayrı ağırlıklar üretim checkpoint'ine kaydedilmedi.

**27.10 — Parametre kullanımı.** 10.130.329 parametrenin %30,12'si aşamalarda, %29,18'i bellekte, %26,96'sı bağlam modülasyonunda, %7,40'ı son çıktıda, %1,33'ü embedding'de. **507.408 erken çıkış parametresi (%5,01)** üretim kaybında tek partide **sıfır gradyan** aldı: yardımcı kayıp kapalı, ölçülen çıkarım `allowEarlyExit=false`. Bu kayıtlı parametreler bu yolda kullanılmıyor. Son çıkış matrisi katılım oranı kaynak **4,95**, nihai **5,10**, rastgele **241,26**; cebirsel rank değildir ve Faz 26'nın bu oranı düşürdüğünü göstermez. Bir partilik gradyan ölçümü tüm eğitim boyunca kullanım oranını kanıtlamaz.

**27.11 — BPB ayrışımı.** Aynı 23.934 hedefli bağımsız örnekte toplam **−0,05427 BPB**. ASCII harfler **−0,07517**, ASCII dışı UTF-8 baytları **−0,07975**, sayılar **−0,16441** (278 hedef), noktalama **−0,01844** iyileşti; boşluk **+0,02388**, seyrek baytlar **+1,26045** (103 hedef), kontrol tokenleri **+2,78033** (42 hedef) kötüleşti. Önceki 256 baytta görülen ama son 32'de görülmeyen hedefler **−0,12748** iyileşti; bu tekrarlanan bayt örüntüsü göstergesidir, semantik uzun menzil kanıtı değildir. Bilimsel alt alan **−0,15112**, diyalog **−0,12749**, matematik **+0,01264**. Örnek alt alanları çakışabilir; alt alan toplamları genel ortalamaya toplanmamalıdır. BPB kazanımı semantik ölçümde artışla eşleşmedi (24/30 → 23/30), fakat küçük örnek nedensellik veya kesin gerileme kanıtlamaz.

## 27.12 — Kök neden sınıflandırması

Tam [kök neden matrisi](../../Experiments/Phase27/experiment027_root_cause_matrix.csv) her bulgunun matematiksel mekanizmasını, yeniden üretimini, önemini, güven düzeyini, hesap maliyetini ve düzeltme riskini kaydeder.

| Bulgular | Karar | Kanıtın sınırı |
| --- | --- | --- |
| Serbest üretim ve doğru bağlamı kullanma zayıf | **SUPPORTED** | 0/30; karıştırılmış avantaj ≈0; karşıt bağlam 7/28; nedensel mimari mekanizması kesinleşmedi |
| Tam/artımlı çıkarım sayısal farkı | **CONFIRMED** | 2,24434 logit ve 1 argmax; dağılım farkı küçük, kaynak satır henüz izole değil |
| Erken çıkış parametrelerinin üretim yolunda kullanılmaması | **CONFIRMED** | %5,01, sıfır tek-parti gradyanı ve kod yolu |
| Aşama seyrekliği ve dar çıktı spektrumu | **SUPPORTED** | Tek prompt ve katılım oranı vekili; genel temsil çökmesi doğrulanmadı |
| Diyalog gözetimi/veri dengesizliği | **SUPPORTED** | Önceki derlem adli denetimi: 9,51 MB diyaloğun yalnız 87 KB'si TR; mevcut denetim bağımsız yeniden derlem kalite taraması yapmadı |
| Geçerli UTF-8 bilgi kaybı, yanlış hedef kayması, gelecek sızıntısı | **REJECTED** | Doğrudan sentetik doğruluk kontrolleri geçti |
| Parametre sayısının birincil sınır olması; FP32 optimizer kararsızlığı | **INCONCLUSIVE** | Kontrollü ölçek/optimizer karşılaştırması bu fazda yok |
| BPB'nin anlamsal başarı sayılması | **CONFIRMED yorum hatası** | BPB iyileşirken üretim 0/30; farklı büyüklükler ölçülür |

Önceki [diyalog derlemi adli denetimi](DIALOGUE_PIPELINE_FORENSIC_AUDIT.md) eğitim verisi ve rol işaretleri için bağımsız, önceki faz bulgularını sağlar. Bu rapor, o bulguları yeni Faz 27 ölçümü gibi göstermiyor.

## Kabul kapıları ve karar

| Kapı | Sonuç | Gerekçe |
| --- | --- | --- |
| A Bütünlük | **PASS** | Nihai/kaynak/yedek özetleri; sonlu 67 tensör ve optimizer durumu |
| B Temel tekrar | **PASS** | Dört BPB tam eşleşti; doğrulama NLL farkı 0 |
| C Matematik | **FAIL** | Hedef/maske/gradyan geçti; tam/artımlı 2,24434 > 0,02 |
| D Semantik ölçüm | **PASS (ölçüm)** | 15 kategori × iki dil × iki bölüm ve kontroller tamamlandı; yetenek eşiği karşılanmadı |
| E Kök neden kanıtı | **PASS** | 13 sınıflandırma; doğrulanamayan nedenler ayrıca işaretlendi |
| F Yeniden üretilebilirlik | **PASS** | Kaynak, ham JSON, CSV, protokol, iki dil Markdown/PDF ve komutlar mevcut |

**Nihai karar: PARTIAL.** Tanı çalışması büyük ölçüde tamamlandı; önceden sabitlenen çıkarım eşdeğerliği testi geçmedi. Bu karar, Faz 26 test BPB başarısını veya Faz 27'de semantik yetenek kazanımını birbirine karıştırmaz.

## Önerilen Faz 28 araştırma sırası — uygulama yapılmadı

1. **Matematik/çıkarım eşdeğerliği:** Aynı kısa dizide bellek durumunun ara tensörlerini Metal scan, sıralı scan ve adım yolu boyunca karşılaştırıp ilk sapmayı bulun. Olasılık ve argmax etkisini sabit eşiklerle raporlayın. Üretim mimarisini değiştirmeden sayısal tolerans ve olası çekirdek düzeltmesini ayrı prototipte doğrulayın.
2. **Koşullu veri ve değerlendirme:** Kaynak kimliği korunmuş, TR/EN dengeli, kısa ve açık yanıtlı küçük eğitim/doğrulama/test kümeleri; bağlam tersleme, karşıt bilgi ve bağımsız serbest üretim metrikleri. Önceki veri denetiminin gösterdiği 87 KB TR diyalog ve uzun yanıt dağılımını doğrudan hedefleyin.
3. **Bilgi yönlendirmesi/parametre verimi:** ReLU aşama etkinliği, son çıkış spektrumu, bellek sorguları ve %5,01 kullanılmayan erken çıkış bütçesi üzerinde izole, eşit hesaplı ablasyonlar. İyileşmeyi sadece NLL ile değil, bağlam karıştırma ve saklı üretimle sınayın.
4. **Ölçek kararı:** Yalnızca yukarıdaki kontrollü testlerden sonra parametre artırımı/optimizer değişikliği tartışılsın. Dört örneği ezberleyebilmesi kapasite ihtiyacını kanıtlamıyor.

## Kanıt ve yeniden üretim

[Deney özeti](../../Experiments/Phase27/experiment027_summary.md) · [Ölçümler](../../Experiments/Phase27/experiment027_metrics.csv) · [Başarısızlıklar](../../Experiments/Phase27/experiment027_failures.md) · [Yeniden üretim](../../Experiments/Phase27/experiment027_reproducibility.md) · [Ham birleşik sonuç](../../Experiments/Phase27/experiment027_results.json). Sayısal değerler, kayıtlı ham JSON dosyalarından alınmıştır. PDF kopyası `output/pdf/` altındadır.
