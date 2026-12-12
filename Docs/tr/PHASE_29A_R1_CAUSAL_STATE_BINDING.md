# PFRealTime Faz 29A-R1: Nedensel Durum Bağlama ve Yanıt Seçimi

**11 Aralık 2026 · Referans commit `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` · Karar: BLOCKED**

## Kapsam ve kontroller

Bu sınırlı araştırma, çelişkili bağlamların neden neredeyse aynı yanıtı ürettiğini inceledi. V2 (10.130.329 parametre, adım 294860) ve V3 Delta (10.130.713 parametre, tercih edilen adım 179082) ayrı soylar olarak korundu. Model işlemleri TF32 kapalıyken yerel Swift, MLX-Swift ve Metal üzerinde çalıştı. 264 simgeli sözlük, mevcut eniyileyiciler, SwiftState kontrol düzlemi ve tarihsel sayısal eşikler korundu. Kilitli depo testi yanıtları, Git değişikliği veya push, parametre artırımı, erişim yedeği veya üretime alma kullanılmadı.

Protokol eğitimden önce donduruldu. Yeni `pfphase29ar1` yürütülebiliri durum ölçümü, müdahale, gradyan doğrulaması, sentetik kapasite, depo değerlendirmesi, dört eğitim kolu ve sabit örnekli dil tutma ölçümünü çalıştırır. Ham çıktılar ve tekrar komutları `Experiments/Phase29AR1` dizinindedir.

## Nedensel durum ve okuma yolu

İngilizce blue/green, Türkçe mavi/yeşil ve ortak önekli red/rose karşıt çiftleri altı nedensel sınırda ve 0–1024 bayt uzaklıkta ölçüldü. Bağımsız aşama yeniden kurulumunda bildirilen en büyük fark sıfırdı. Göreli uzaklık `||A-B|| / max(||A||+||B||, epsilon)` olarak hesaplandı; her bileşen için kosinüs uzaklığı, varyans, kapı değerleri ve merkezlenmiş kararlı sıra da kaydedildi.

| Soy | Özellikten sonra ort. matris uzaklığı | Sorudan sonra | Sorudan sonra ort. logit uzaklığı | Yorum |
| --- | ---: | ---: | ---: | --- |
| V2 | 0,599 | 0,000 | 0,00884 | Farklı bilgi belleğe giriyor; soru sınırında ölçülen bellek bileşenlerinde ayırt edilemiyor. |
| V3 | 0,227 | 0,0741 | 0,00305 | Matris bilgisi kalıyor, fakat anahtar/sorgu ve son yanıt dağılımı çok daha az ayrışıyor. |

V3 yanıt sınırında altı bağlam için matrisin kararlı sırası yaklaşık 1,50, çıktı logitlerinin 1,05 idi. Bu küçük değerler yalnızca örneklenen değişimi betimler; anlamsal kavrama kanıtı değildir. Aynı durumla değiştirme temel sonucu tam olarak yineledi. Tüm durumu değiştirme, sınanan çiftlerde yanıt olasılığı farkının yönünü çevirdi; ancak soru sınırından sonra **0 doğru kısıtsız üretim** verdi. Yalnız matris değişimi olasılığı az etkiledi ve doğru üretim sağlamadı. Anahtar ve sorgu geçici izdüşümlerdir; kalıcı durum olarak bağımsız değiştirilemezler. Etkinlikleri ölçüldü, onları besleyen durum değiştirildi. Mevcut V3 okuma yolu katsayısı 0, 0,5 ve 1 ile tarandığında her düzeyde iki bağlamı birlikte doğru üreten çift sayısı sıfırdı. Ağırlık veya parametre sayısı değişmedi. Bulgular V2 için zayıf tutma, V3 için zayıf okuma/çıktı seçimi olasılığını destekliyor; tek bir kök nedeni kanıtlamıyor.

## Amaç ve gradyan denetimi

İlk bayt amacı, ortak UTF-8 önekinden sonraki doğru ve alternatif baytı kararlı softplus marjıyla karşılaştırır. Tam yanıt amacı, satır sonu bitişi dahil **toplam** log olasılıkları karşılaştırır; uzunluk etkisini göstermek için ortalamaya bölünmüş puanlar ayrıca raporlandı. Serbest üretime beklenen yanıt öneki verilmedi.

Gömme, zamansal tutma, ilişkisel yazma/okuma, bağlam modülasyonu, hiyerarşik aşamalar ve son çıktı katmanlarını kapsayan yedi sonlu fark denetiminin tamamı korunan 0,05 göreli hata eşiğini geçti (en büyük 0,03747). Denetlenen her grupta sıfırdan farklı güncelleme vardı. Normal yanıt ve yardımcı amaç gradyanlarının kosinüsü -0,298 (bağlam modülasyonu) ile +0,349 (ilişkisel okuma) arasında değişti; yönler karışık ve çoğu yerde çatışmalıydı. Bu, tek başına kusurlu bir bileşen belirlemez.

## Kapasite ve eş bütçeli eğitim kolları

Dondurulmuş sentetik yanıt maskeli taramada 2 ve 8 çift için 48, 32 çift için 128 adım çalıştırıldı; rastgele ve ön eğitimli V2 başlangıçları kullanıldı. Her çiftin iki karşıt varyantında soru aynıydı. Rastgele başlangıçlar sıfır uzaklıkta iki bağlamı birlikte doğru üretemedi. Ön eğitimli V2 sırasıyla 0/2, 0/8 ve 2/32 yaptı. Hiçbir koşul küçük kümeyi güvenilir biçimde ezberlediğini göstermedi; 16–1024 bayt sonuçları `minimal_capacity.json` içindedir. Bu kısa deney mimarinin öğrenemeyeceğini kanıtlamaz.

Gerçek verideki dört kol aynı V2 kontrol noktasından, 291011 tohumu ile, 100 AdamW adımı, 0,0001 öğrenme hızı, 1 gradyan kırpma sınırı ve aynı 1.865 ana yanıt hedefiyle başladı. Genel dil tekrarının katsayısı tüm kollarda sıfırdı. Karar ve çift amaçlarının katsayısı 0,3, marjı 0,2 nat idi.

| Kol | Ek amaç | Birlikte doğru /20 | Aynı çıktı /20 | İlk baytta birlikte doğru /20 | Toplam çift puanında doğru /20 | İleri çağrı | Örnek BPB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Yalnız yanıt | 0 | 19 | 2 | 2 | 300 | 2,6404 |
| B | Karar | 1 | 16 | 2 | 2 | 500 | 2,5696 |
| C | Tam yanıt çifti | 0 | 20 | 2 | 2 | 500 | 2,5993 |
| D | İkisi birden | 1 | 18 | 3 | 3 | 700 | 2,5875 |

Değişmez V2 başlangıcında birlikte doğru, ilk baytta birlikte doğru ve toplam çift puanında doğru sayıları 0/20 idi. Hiçbir kol tarihsel +10 yüzde puan geliştirme koşuluna, yani en az 2/20'ye ulaşmadı. Bu yüzden 400 adıma uzatma yapılmadı. Ana hedef sayısı eşit olsa da hesap yükü eşit değildi: B/D 200 karar hedefi, C/D 1.272 negatif bağlam hedefi ekledi. Sabit 4096 baytlık genel dil örneğinde V2 başlangıç BPB'si 2,0493 idi; eğitilmiş bütün kollarda bu tanısal örnekte gerileme görüldü. Bu ölçüm tarihsel 24.576 baytlık Kapı H'nin yerini almaz. V3 tercih edilen kontrol noktasının farklı soydan gelen örnek BPB'si 2,0866 idi; tarihsel eşleştirilmiş Kapı I başarısızlığının yerine geçmez.

## Depo bilgisi ve veri sızıntısı

Yeni kayıtlar değerlendirilmeden önce eski 97 ve ek 12 kayıt karşılaştırıldı. Sekiz kaynak dosyası örtüşmesi bulundu; birebir soru, yanıt, simge ailesi ve soru kalıbı örtüşmesi sıfırdı. Bu, daha geniş anlamsal örtüşmeyi dışlamaz ve ek küme eğitimde kullanılmadı. Sınırlı V3 örneğinde eğitimde görülmüş bilginin hatırlanması 0/8, görülmüş bilginin farklı soruluşu 0/8, kaynak metni istem içinde verilmiş sorular 0/2 kesin ve önceden tanımlı kabul edilebilir yanıttı. Bilgi verilmeden sorulan görülmemiş API soruları ezberleme puanına katılmadı. Tarihsel görülmemiş simge doğrulamasında serbest üretim 0/25 olarak kaldı; sekiz kilitli test kaydına dokunulmadı.

## Bütünlük, testler ve kapı kararı

Akışlı SHA-256, deney sonrasında erişilebilen 294 kontrol noktası paketini, bunların 286 tarihsel olanını taradı. İncelenen bütün ağırlık özetleri üst verileriyle eşleşti. Deney öncesi taranan 282 girdi ve beş tarihsel referans paketi bayt düzeyinde aynı kaldı. Doğrulanabilir ağırlık çifti olmayan üst veri dizinleri ayrıca kaydedildi. Her R1 kolunun kontrol noktası yeni araştırma dizinine yazıldı ve PFControlPlane tarafından bağımsız manifest ile doğrulandı.

Tam kök ve PFControlPlane yayın derlemeleri ile iki tam test takımı da geçti. Eski bir korpus kopya testi ilk çalışmada, örneği ayrı bir yakın kopya filtresine takıldığı için başarısız oldu; yerine sabit ve benzersiz bir örnek kondu. İkinci bir mevcut sayısal testin sonucu rastgele model başlangıcına göre çok az oynuyordu; 0,0005 eşiği korunarak tohumu sabitlendi. Odaklı kontroller geçti ve tam kök takımı yeniden çalıştırıldı. Sonuçlar günlüklerde ve `acceptance_matrix.json` içindedir.

Tarihsel C–J kapıları başarısız veya doğrulanmamış durumda. Resmî Faz 29 kararı **BLOCKED**. Sonraki araştırma, yeni bir parametre sayısı değiştirmeyen mekanizma düşünmeden önce V2'deki silinmeyi ve V3'teki okuma aktarımını bağımsız sayısal ve gradyan denetimiyle ayrıştırmalıdır. Mevcut kanıt üretim değişikliğine izin vermez.
