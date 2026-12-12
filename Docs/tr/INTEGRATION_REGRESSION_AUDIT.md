# PFRealTime — Entegrasyon Regresyon Denetimi

Resmî Phase 29 durumu: **BLOCKED**. Phase 29A-R5 başlatılmadı. Denetim yalnızca araştırma yürütülebilirleri, doğrulanmış checkpoint kopyaları ve salt okunur tarihsel kaynak arşivleriyle yapıldı. Üretim sinir ağı kaynakları, optimizer uygulamaları, mevcut checkpoint’ler ve R1–R4 kanıtları değiştirilmedi.

## Karar

| Kapsam | Karar |
|---|---|
| SwiftState | NO REGRESSION DETECTED |
| SwiftCryptEngine | NO REGRESSION DETECTED |
| PFControlPlane etkileşimi | NO REGRESSION DETECTED |
| Tarihsel depo QA nedenselliği | INCONCLUSIVE |
| Tam checkpoint geri yüklemesi | FAIL |
| Katı sayısal sıfırlama | FAIL |
| Kök test kararlılığı | FAIL |
| Genel denetim | BLOCKED |

Ölçülen güncel kaynak yürütümünde entegrasyona özgü bir sinir ağı çıkarım regresyonu bulunmadı. Önceden var olan 332 checkpoint özeti ve R1–R4 kanıtları korundu. Katı farklı uzunluk sıfırlama testi, eksik tam durum geri yüklemesi, tarihsel yürütülebilir karşılaştırma ve kararsız kök test nedeniyle denetimin genel kararı **BLOCKED**. Bu bulgular iki dış kütüphaneden birinin kusurlu olduğunu göstermiyor.

## Bağımlılıklar ve tarihsel kaynak

Kök sinir ağı paketi MLX-Swift 0.31.6 kullanıyor; SwiftState veya SwiftCryptEngine içe aktarmıyor. Ayrı `Integrations/PFControlPlane` paketinde SwiftState yaşam döngüsünü, vendored SwiftCryptEngine checkpoint SHA-256 doğrulamasını yürütüyor. Entegrasyon öncesi ile depo-QA commit’i arasında yalnızca üç CLI/eğitim verisi dosyası değişti. Depo-QA ile entegrasyon arasında V3 yükleme koruması ve kontrol düzlemi eklendi; V3 ileri/geri yayılım kaynağı değişmedi. Güncel kök sinir ağı kaynağı entegrasyon arşiviyle aynı.

Tarihsel arşivler alındı. Eski kaynak için ayrı geçici derleme SwiftPM’nin örtük Git bağımlılık klonlamasını başlatınca, “Git işlemi yok” kısıtı için derleme ve alt süreci durduruldu. Repo dalı veya commit durumu değiştirilmedi. Aynı checkpoint ile tarihsel yürütülebilir karşılaştırma bu nedenle **INCONCLUSIVE**. Farklı ağırlıklarla eğitilmiş tarihsel checkpoint’ler yazılım regresyonu çifti sayılamaz.

## Dört kol ve nötr süreç kontrolü

Üç sabit tohum (290501, 290502, 290503), önceden kaydedilmiş 100 örneklik bant, batch 1, 64 token, aynı hedef maskesi, aynı FP32 V3 başlangıç checkpoint’i ve optimizer durumu, 1e-4 öğrenme oranı, 1 gradyan kırpması ve kapalı TF32 kullanıldı. A doğrudan, W bağımlılıksız süreç sarmalayıcısıyla, B canlı SwiftState ile, C yalnız SwiftCryptEngine doğrulamasıyla, D mevcut PFControlPlane ile ayrı süreçlerde çalıştı. Bütün kollarda sinir ağı ve Metal işlemleri aynıydı. Bandın ilk tokenı 256 numaralı `pad` tokenıdır; gerçek belge sıfırlama tokenı 258’dir. Durum her örnekte `isDocumentStart=true` ile sıfırlandı. İlk betikteki “reset” değişken adı hatalıydı.

Üç tohum ve tüm promptlarda A/W/B/C/D’nin ham tam ve artımlı logitleri, durum karşılaştırmaları ve üretilen baytları **birebir aynıydı**. Kollar arası en büyük ham logit farkı 0. Tek bir kolun tam/artımlı farkı en çok 0.000305; değişmeyen 0.02 sınırının altında. Aynı uzunluktaki gelecek önek sızıntısı 0’dı.

Eğitim 70 aynı tensor ve aynı optimizer momentlerinden başladı. Örnek kimlikleri, maskeler ve optimizer adımları eşleşti. İlk fark 1. adımda embedding gradyanı özetinde görüldü; kayıp aynıydı. Aynı A kolunun bağımsız tekrarlarında da gradyan ve parametre farkları oluştu. 100. adımda en büyük kollar arası kayıp farkı 0.008505, ölçülen A tekrarı farkı 0.008505. Üç tohumda kütüphaneye özgü tutarlı bir sapma yok. Tam gradyan dizileri saklanmadığından tensor başına sayısal gradyan hata sınırı ölçülemedi; grup L2 farkları ve özetler `gradient_equivalence.json` içinde.

## Checkpoint, SHA-256 ve kesinti

Geçerli V3 kopyasında 70/70 tensor (10,130,713 parametre) tam eşleşti; tensor başına maksimum ve ortalama fark 0. Optimizer moment baytları eşleşti. Bozuk ağırlık kopyası parametre mutasyonu olmadan reddedildi. Kaynak metadata adımı 176882, optimizer adımı 130282: bu fark entegrasyon öncesinden geliyor. V3 yükleyicisi recurrent durumu geri yüklemiyor; kaynakta scheduler dosyası yok. Atılabilir kopyalarda eksik shape girdisi bir parametreyi rastgele bırakabildi, eksik optimizer momenti ise başarılı olarak kabul edildi. Bu eksikliklerin dış kütüphanelerden kaynaklandığı gösterilmedi.

SHA-256 için 19 sınır/dosya olayı Apple CryptoKit, vendored tek seferlik ve akış SHA-256, uygun yerde macOS `shasum` ile eşleşti. Doğrulama dosyaları değiştirmedi. Eski V3 şeması bozuk ağırlığı reddederken optimizer ve recurrent içeriğini yalnız dosya varlığıyla denetliyor; yeni schema-29 manifesti optimizer bozulmasını reddediyor.

Canlı B eğitimine 8. adımda SIGINT, D eğitimine 9. adımda SIGTERM gönderildi. İkisi araştırma checkpoint’i kaydetti, `stopped` durumuna geçti ve ayrı süreçte 100. adıma devam etti. 50+50 deneyi beş süreç kolu ve üç tohumda yürütüldü. Araştırma yürütücüsü ağırlık, optimizer ve bant konumunu geri yükledi; Metal eğitimindeki değişkenlik nedeniyle kesintisiz ve devam eden çıkışlar bit düzeyinde aynı değildi. Üretim V3 devam yolu recurrent durum ve veri scheduler’ını geri yüklemediği için tam durum kararı **FAIL**.

## Veri müdahalesi ve dil performansı

Sabit A yürütümü ve aynı V3 başlangıcıyla, 100 adımlık yüzde 50 depo-QA tanı bandı genel dil test BPB’sini yalnız genel dil eğitimine göre üç tohumda ortalama 0.032545 artırdı. Eşleşmiş depo dışı QA bandı da 0.018158 artırdı; depoya özgü ek fark 0.014387. Depo-QA doğrulama NLL’si 0.316159 iyileşti. Ortalama test BPB: genel dil 2.284541, depo QA 2.317086, depo dışı QA 2.302699. İngilizce/Türkçe ölçümler ve bağımsız üretim çıktıları veri artefaktında.

Bu **tanısal veri dağılımı etkisidir**. Bant soru ve yanıtları 29 bayta kesiyor; yüzde 50 oranı tarihsel eğitim programını temsil etmiyor. Bu deney tarihsel R3 dil kaybını depo QA’ya atfetmeye yetmez; tarihsel nedensellik **INCONCLUSIVE**. Eski ve yeni eğitim checkpoint’lerinin ağırlık ve adımları da farklıdır.

## Sayısal sıfırlama ve test kararlılığı

Entegrasyon öncesi V3 ağırlıklarında farklı uzunluk sıfırlama farkı 0.000092; depo-QA sonrası ağırlıklarda Metal için 0.000153, sıralı referans için 0.000183. Son ikisi değişmeyen 0.0001 sınırını aşıyor. Aynı uzunluk farklı önceki içerik, bölünmüş sıfırlama ve bağımsız adım/durum farkları sıfır. Tutulan örnekler arası durum sızıntısı görülmedi; kesin sayısal kök neden açık. 0.02 tam/artımlı toleransı bu katı testi geçersiz kılmak için kullanılmadı.

Yeni tam kök takım koşuları: 3, başarısız: 0. Odaklı derinlik eşdeğerliği koşuları: 12, başarısız: 0. R4’te tam takım bir kez geçip bir kez 0.0001 sınırına karşı 0.00020861626 farkla kalmış, ardından odaklı koşu geçmişti. Test tohumlanmadığı ve eski hata çözülmediği için kararlılık **FAIL**.

## Son komutlar

| Komut etiketi | Çıkış kodu |
|---|---:|
| `root_build` | 0 |
| `root_full_test_1` | 0 |
| `root_full_test_2` | 0 |
| `root_full_test_3` | 0 |
| `depth_equivalence_1` | 0 |
| `depth_equivalence_2` | 0 |
| `depth_equivalence_3` | 0 |
| `depth_equivalence_4` | 0 |
| `depth_equivalence_5` | 0 |
| `depth_equivalence_6` | 0 |
| `depth_equivalence_7` | 0 |
| `depth_equivalence_8` | 0 |
| `depth_equivalence_9` | 0 |
| `depth_equivalence_10` | 0 |
| `depth_equivalence_11` | 0 |
| `depth_equivalence_12` | 0 |
| `control_build` | 0 |
| `control_test` | 0 |

## Koruma ve sınırlar

332 eski checkpoint özeti eşleşti; R1–R4 kanıtları değişmedi. Tepe RSS, Metal bellek, süre, eğitim maruziyeti ve hız `performance_overhead.json` içinde. Sistem bellek basıncı her koşuda değil, denetim sırasında bir kez örneklendi. Eşzamanlı SwiftState bildirim stresi, tam sayısal gradyan tensor farkları ve eşleşmiş tarihsel yürütülebilir değerlendirme ölçülmedi. Herhangi bir onarım veya R5 kararı öncesinde `failure_register.md` ve `reproducibility.md` incelenmelidir.
