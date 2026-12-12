# PFRealTime Phase 29A-R2: Sinirsel Bağlama Kapasitesi ve Nedensel Darboğaz

**11 Aralık 2026 · Önceki açık referans `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` · Resmî karar: BLOCKED**

## Kapsam ve sabit kontroller

R2, yerel R1 uygulamasını temel aldı. Protokol, bütçeler, tohumlar, geliştirme kümesindeki 2/20 genişletme eşiği, tarihsel değerlendirme bölümleri ve sayısal sınırlar eğitimden önce sabitlendi. Bütün model çalışmaları, TF32 kapalıyken Apple M5 üzerinde Swift 6, MLX-Swift ve yerel Metal ile yürütüldü. V2 10.130.329, V3 10.130.713 parametrede kaldı. 264 simgeli bayt sözlüğü ve iki kontrol noktası biçimi korundu. Haricî önceden eğitilmiş ağırlık, Transformer, Python eğitimi, dış erişimle cevap bulma, ölçüte özel kestirme, Git işlemi veya resmî Phase 29 terfisi yapılmadı. Ham kanıt ve komutlar `Experiments/Phase29AR2/` içindedir.

R1 denetimi, B kolunun tek başarılı çiftinin `en-development-2-1` (kırmızı/mavi), D kolununkinin `en-development-0-1` (sarı/yeşil) olduğunu doğruladı. Bu, karar hedefinin tekrarlanabilir başarısı sayılmaz. R1 V2 özellik farkını başlangıçta kodlarken soru sınırında kaybetti. V3 matris farkını tuttu; buna rağmen durum değiştirme ve okuma kazancı deneyleri serbest üretimde doğru cevap sağlamadı. Mevcut V3 belleği zaten normalize anahtar/sorgu, kalıntı Delta güncellemesi ve öğrenilen kapılı okuma kullanıyor. Eşdeğer bir yolu tekrar eklemek gerekçesiz olurdu. Ayrıntılar `r1_evidence_audit.md` ve `mathematical_derivation.md` içindedir.

## En küçük bağlama kapasitesi

Yalıtılmış, yalnızca cevap kısmından kayıp alan müfredatta her çelişkili çiftin iki bağlamında aynı soru soruldu; cevap sıklıkları dengelendi. Rastgele/önceden eğitilmiş V2 ve V3 başlangıçları 2, 8, 32 ve 128 çiftte sınandı. En küçük düzeyde önceden belirlenmiş üçer tohum kullanıldı. Dört başlangıcın tamamı, 2.000 adımlık tavan içinde **128/128 eğitim çiftini** serbest üretimde iki bağlamıyla doğru verdi; 2 çiftlik düzeyde kayıtlı her tohum 2/2 sonucuna ulaştı. İlk ayırt edici bayt ve tam cevap sıralaması da 128 çiftlik son aşamada 128/128 oldu. 24 çalışmalık tarama 939 saniyede bitti. Bu, tekrar gösterilen küçük bir çelişkili bağlama görevini öğrenme kapasitesini kanıtlar; yeni bağlamlara aktarımı kanıtlamaz.

## Nedensel tanı ve aktarım

Rastgele V2 ve V3 modelleri iki çiftte 400 adım eğitilip bağımsız serbest üretimle sınandı. Aşağıdaki sayılar iki çiftten her iki bağlamı doğru üretilenlerin sayısıdır.

| Deneme | V2 | V3 |
| --- | ---: | ---: |
| Eğitim çiftleri | 2 | 2 |
| Görülmemiş varlıklar | 2 | 2 |
| Özellik değiştirme | 0 | 0 |
| İlişki tersine çevirme | 2 | 2 |
| Birden fazla varlık | 1 | 1 |
| Çelişkili düzeltme | 0 | 0 |
| 16 bayt gecikme | 2 | 2 |
| 64 bayt gecikme | 0 | 1 |
| 128–1024 bayt gecikme | 0 | 0 |

Durum ölçümlü son V3 çalışmasında çok varlıklı sonuç 1/2, aynı bütçeli ilk çalışmada 2/2 idi. Ayrı bir 100 adımlık takipte beklenen `green` yerine `greeen` üretildi ve sonuç 1/2 oldu. Bu kayıtlar korunmuştur. 400 adımlık iki çift modelinde, çıkarım boyunca ilişkisel matris durumunu sıfırlamak iki mimaride de 2/2 sonucunu korudu; zamansal durumu sıfırlamak 0/2'ye düşürdü. Küçük görevde öğrenilen çözüm zamansal duruma dayanıyor; bu, ilişkisel belleğin genel olarak gereksiz olduğunu göstermez.

<!-- PDF_PAGE_BREAK -->

Cevap sınırında eğitimli V3'ün matris durumu 1024 bayt sonrasında bile çelişkili bağlamları ayırıyordu (ortalama göreli uzaklık 0,0958); hızlı zamansal durum farkı sıfıra yaklaşırken serbest üretim 0/2 idi. V2 matris farkı gecikme yokken bile sıfıra yakındı. Birincil araştırma kararı **E durumu**: küçük eğitim kümesinde bağlama öğreniliyor ama bağımsız bağlamlara aktarım başarısız. Gecikmeli tutma ikincil **B durumu** belirtisi. Bulgular tek bir üretim darboğazını kesin olarak ayırmadığı için yeni bir Delta bellek/okuma yolu eklenmedi. Sonraki araştırma, daha geniş saklı görevlerde zamansal tutmayı, matris kullanımını ve çıktı seçimini ayrı sınamalıdır.

## Kontrollü geliştirme kolları

12 çalışmanın hepsi aynı V2 kaynak kontrol noktasından başladı, 100 eniyileyici adım kullandı ve aynı ana örnek çoklu kümesini gördü. A özgün hedefi korudu; B ilk ayırt edici bayt hedefini ekledi; C aynı örnekleri kolaydan zora bloklarda yeniden sıraladı; D, C ile B'yi birleştirdi. Hiçbir kolda genel dil tekrarı yoktu. B/D çalışma başına 500, A/C 300 ileri dizi çağrısı yaptı; hepsinde 100 geri yayılım grafiği vardı. Bu hesaplama farkı eşit bütçe gibi sunulmadı.

| Kol | 291201 / 291202 / 291203 tohumlarında iki bağlamı doğru çift /20 | 400 adıma uygun mu? |
| --- | --- | --- |
| A | 0 / 0 / 0 | Hayır |
| B | 1 / 1 / 0 | Hayır |
| C | 0 / 0 / 0 | Hayır |
| D | 1 / 0 / 0 | Hayır |

B'nin başarılı iki tohumu farklı çiftleri çözdü (`en-development-2-1`, `en-development-4-0`); D'nin 291201 tohumu `en-development-0-1` çiftini çözdü. Hiçbir kol 2/20 eşiğine erişmediği için 400 adıma genişletilmedi. Daha düşük NLL veya tekil doğru çift, bağlamsal zekâ kanıtı değildir.

## Genel dil koruma ve depo soru cevapları

Temel model ve her kolun 291201 kontrol noktası, aynı tarihsel Phase 26 doğrulama/test bölümlerinde İngilizce ve Türkçe ayrı ölçümlerle değerlendirildi. R2 tanısal test örneği 24.576 bayttır. Temel test BPB **2,0613**; A/B/C/D için **2,4909 / 2,4298 / 2,4471 / 2,4669** oldu. Doğrulama NLL **1,5139** düzeyinden sırasıyla **1,8131 / 1,7759 / 1,7928 / 1,8111** düzeylerine çıktı. Her kolun İngilizce ve Türkçe test NLL değeri kötüleşti. Eğitimde görülen depo sorularında serbest üretim hem temelde hem ölçülen kollarda 0/8 idi. Saklı simge doğrulaması 0/25 olsa da görülmemiş simgeler ezberlenmiş bilgi olarak modele verilmemişti. Kilitli sekiz depo test kaydı ayar için kullanılmadı. Bu eşlenik R2 tanıları, tarihsel H/I kapısı değerlendiricilerinin yerine geçmez.

## Sayısal denetim, bütünlük ve durum

Yedi sonlu fark gradyan denetimi 0,05 göreli hata sınırını geçti; en yüksek hata 0,0460 idi. Yerel Metal ile bağımsız Swift referansı arasında en büyük ham logit farkı 0,0000611, tam dizi ile artımlı işleme arasında 0,0003662 oldu; ikisi de tarihsel 0,02 sınırının altında. Gelecek önek sızıntısı sıfırdı. Sıfırlama izolasyonu farkı 0,000152588 (Swift referansı 0,000183105): 0,02 altında, daha sıkı 0,0001 karşılaştırmasının üstünde. İki sonuç da saklandı. R2'de mimari ve kontrol noktası biçimi değiştirilmedi.

Önce/sonra akışlı bütünlük denetiminde önceki **294 kontrol noktası özeti** ve beş referans dosyası aynı kaldı. Son taramada, yeni yalıtılmış 12 araştırma kolu kontrol noktası dahil 306 ağırlık özeti doğrulandı. Kapasite taramasında en yüksek RSS yaklaşık 5,2 GB, Metal ayrımı yaklaşık 1,3 GB idi; 22 GB tavanının altında. Kapasite çalışmasının sistem bellek baskısı ayrıştırıcısı macOS alan adını kaçırdı; ayrı yerel örnekler ve kaynak düzeltmesi `reproducibility.md` içinde açıklanıyor.

Tam kök ve PFControlPlane release derlemeleri ile test takımları geçti. Tarihsel C–J kapıları başarısız veya doğrulanmamış durumda; kontrollü kolların hiçbiri geliştirme eşiğini karşılamadı. **Resmî Phase 29 durumu BLOCKED.** Kesin durum ve sınırlamalar için `acceptance_matrix.json`, `final_gate_summary.json`, `failure_register.md` ve ham günlüklere bakın.
