# PFRealTime Faz 29A-R4: Ayrılmış Sinirsel İlişkisel Eşleme

**Yalnızca araştırma mimarisi · Resmî Faz 29 kararı: BLOCKED**

## Soru, kanıt denetimi ve tasarım

R4, küçük ve sürekli bir sinirsel eşleme yolunun genel dil omurgasını güncellemeden ilişki öğrenip öğrenemediğini sınadı. R3 denetimi, seçilen tam-model C kolunun bağımsız IID çiftlerinde 26/200, tutulmuş birleşimlerde 9/200, seçici güncellemede 0/200 çözdüğünü; eşleştirilmiş genel dil test BPB'sinin 2,06127'den 3,08002'ye kötüleştiğini doğruladı. R3 gömüleri, bellek izdüşümlerini ve çıkış ağırlıklarını değiştirmiş, genel dil tekrarı kullanmamıştı; gerilemenin tek bir nedeni ayrıştırılmamıştı. Özgün V3 farklı uzunluklu birleşik sıfırlama farkı da ayrı katı sınırın üzerindeydi. Kesin iyileştirici, maruziyet, tohum ve müdahale kanıtları `r3_evidence_audit.md` dosyasındadır.

`PFRelationalBindingEngineV1` **ayrı bir araştırma bileşenidir**, üretim V4 değildir. UTF-8 baytlarından yinelenen bir temsil, ortak normalize yazma/sorgu adresi, değer, yazma ve okuma kapıları öğrenir. Düzeltici bellek güncellemesi için mevcut `PFDeltaRuleMetalEngine` çağrılır; Delta kuralı **yeni bir buluş olarak sunulmaz**. Eşleştirilmiş yinelenen kontrol aynı 39.626 eğitilebilir parametreyi kullanır, ancak ilişki matrisinden okumaz. Eğitilmemiş bir araştırma sarmalayıcısı V2'nin 10.130.329 parametresini dondurur ve logitlerini sınırlı sinirsel kapı ile sıfırdan başlatılan çıkış katsayısı üzerinden birleştirir. Sarmalayıcının 39.890 ek eğitilebilir parametresi V2'nin yaklaşık %0,394'üdür; %1 sınırı 101.303'tür. Başlangıç logitleri V2 ile birebir aynıdır ve sıfır çıkış katsayısına sıfır olmayan gradyan ulaşır. Önceden belirlenen bağımsız aktarım koşulu sağlanmadığı için birleşik çıkış eğitilmedi.

Birim uzunluklu yazma anahtarı için `M' = M + β(v − Mk)kᵀ` kuralı `M'k = (1−β)Mk + βv` verir; ilgisiz `q` sorgusundaki değişim `β(v−Mk)(kᵀq)` olur. Koruma, düşük adres örtüşmesi ve sınırlı artık büyüklüğü gerektirir. Oracle anahtarlı Metal deneyi bağımsız Swift referansıyla birebir eşleşti, dik ilişkiyi korudu ve seçici değiştirmeyi yaptı. Bu, matematiksel işlemi doğrular; öğrenilmiş adresleri doğrulamaz. V2 belleği kapılı dış çarpım/yok etme kullanır; V3'te ayrı öğrenilmiş anahtar/sorgu izdüşümleriyle normalize düzeltici Delta belleği zaten vardır. R4'ün araştırma farkı ortak adresleme, olay uygunluğu ve omurgayı ayırmadır.

## Dondurulmuş veri ve sınırlı deney

İlk bağımsız düzey `Ari/cat=a; spare=b; Q:Ari/cat? A:` gibi kısa bayt ifadeleri kullandı. Sekiz eğitim adı, dört tek baytlık değer, İngilizce/Türkçe işaretleri, iki kısa olgu sırası ve çift içinde ortak, yanıtla ilgisiz vaka etiketleri vardı. Her karşıolgusal çiftte soru ve bayt çoklu kümesi aynı, doğru yanıt farklıydı. Ayrı bir referans çözücü 400 eğitim ve 200 çiftlik geliştirme bölmelerini denetledi; sinirsel çıkarıma girmedi. Eğitim/geliştirme birebir metin çakışması sıfırdı. Eğitim ve IID, farklı vaka etiketlerine rağmen **yalnızca 16 anlamsal görevi** paylaştı; tutulmuş birleşimlerin anlamsal çakışması sıfırdı. Eğitim yanıt sıklığı her değer için tam 200 idi. Çoğunluk, yalnız soru, sözcük torbası ve yalnız varlık temel çizgileri çift doğruluğunda sıfırdı; son söylenen değer kuralı IID'de 93/200, tutulmuş birleşimlerde 102/200 çözdü. Bu kısa sözdizimi doğal dil anlama kanıtı değil, ilk aşama mekanizma sınamasıdır. Ayrı doğal ifade denetimi yalnızca sonradan eklenen tanı olarak etiketlendi ve seçime katılmadı.

291401 tohumu, öğrenilmiş bellek yolunu ve eş parametreli yinelenen kontrolü 100, 400, 1000 ve en çok 2000 adımda eğitti. İki kol 2000 adımda aynı çiftleri, 1e-3 FP32 AdamW ayarlarını, 8.000 gözetimli yanıt hedefini ve 172.000 ana ileri geçiş belirteç konumunu kullandı. Bellek kolu 30,8 saniye, kontrol 12,0 saniye eğitildi; parametre ve maruziyet eşleşti, hesaplama maliyeti eşleşmedi. Yeni vaka etiketleri 2000 adımda 4.000 farklı tam girdi çeşidi sağladı, fakat yalnız 16 farklı anlamsal görev vardı. Genel dil tekrarı sıfırdı. Dondurulmuş IID ilerleme kuralı 1000 ve 2000 adıma izin verdi. 400 adımda birleşim sonucu 0/32 olduğu için diğer iki tohumu başlatma eşiği karşılanmadı; üç tohumlu tekrar, üst müfredat düzeyi ve birleşik A/B/C/D eğitimi uygun değildi.

| Kol ve adım | Eğitim /16 | IID /32 | Tutulmuş birleşim /32 |
| --- | ---: | ---: | ---: |
| Bellek 100 / 400 / 1000 / 2000 | 1 / 10 / 16 / 16 | 5 / 25 / 32 / 32 | 2 / 0 / 0 / 0 |
| Yinelenen 100 / 400 / 1000 / 2000 | 0 / 7 / 16 / 16 | 0 / 23 / 32 / 32 | 0 / 0 / 0 / 0 |

2000 adımda kategori başına 200 bağımsız karşıolgusal çiftte kısıtsız açgözlü üretim sonuçları:

| Kategori, iki yanıt da doğru /200 | Bellek | Eş parametreli kontrol |
| --- | ---: | ---: |
| Görülmüş görev eğitim örneklemi | 200 | 200 |
| Yeni metinli IID, aynı anlamsal görevler | 200 | 200 |
| Tutulmuş varlık–değer birleşimi | 0 | 0 |
| Görülmemiş varlık | 6 | 25 |
| Tutulmuş kısa şablon | 21 | 6 |
| Seçici güncelleme | 0 | 5 |

IID 200/200 için Wilson %95 alt sınırı yaklaşık %98,1; 0/200 birleşim ve seçici güncelleme için üst sınır yaklaşık %1,9'dur. Bu keskin ayrım, küçük görülmüş görev kümesindeki kusursuz IID sonucuna rağmen yeniden kullanılabilir işlem iddiasını engeller. İngilizce/Türkçe sayıları, tekil yanıt doğruluğu, aynı çıktılar, çift düzeyinde ham üretimler, Wilson aralıkları ve varlık kümeli belirsizlik `standalone_binding_results.json` ile ham ölçüm dosyalarındadır. İki kol da önceden belirlenen %70 birleşim veya seçici güncelleme hedefine erişmedi. Eş kontrol de IID'de 200/200 yaptığı için ek ilişkisel yapının üstünlüğü gösterilmedi.

**Sonradan eklenmiş tanısal** ölçümde her dilde iki yeni doğal ifade şablonuyla 200 eşleştirilmiş çift kullanıldı. Referans ve sözcük eşleşmesi denetimleri geçti; bellek kolu **0/200**, yinelenen kontrol **4/200** çözdü. Örnekler model seçimine katılmadı. Sonuç aktarım başarısızlığını destekler, fakat dondurulmuş ana eşik kapsamında değildir.

## Sinirsel durum, sayısal denetim ve dil koruması

Eğitilmiş bağımsız bellek kolunda matris okumasını, yazmaları veya okumaları kapatmak IID çift doğruluğunu her koşulda **200/200'den 0/200'e** indirdi. Böylece o kolun dar çözümünde bellek nedensel olarak kullanılıyor. Yinelenen kontrol aynı IID sonucuna matris belleği olmadan ulaşıyor; ikisi de yeni birleşimlere aktarmıyor. Yüz durum örneğinde aynı varlık yazma/sorgu adreslerinin ortalama iç çarpımı 0,805, ilgisiz varlık/sorgu iç çarpımı 0,776 idi; fark yalnız 0,030. Farklı ilişki iç çarpımı 0,253 idi. Öğrenilmiş yazma kapısı tüm baytlarda ortalama 0,749, sorularda bile 0,764 kaldı. Olgu anındaki ortalama yazma artığı normu 3,48; son matris normu 16,09 idi. Bu sonuçlar zayıf varlık ayrımı ve sık yazmayı gösterir; tek neden veya matris doygunluğu kanıtı değildir. Oracle anahtarlarla operatör seçici değiştirebilirken öğrenilmiş seçici güncelleme **0/200** kaldı.

Tüm yeni parametre tensörlerine sıfır olmayan gradyan ulaştı; örneklenen en büyük sonlu fark göreli hatası **0,04047** olup 0,05 sınırının altındaydı. Yeni modülde tam/adımlı en büyük ham logit farkı **1,79×10⁻⁷**, gelecek öneki farkı sıfır, bağımsız sıfırlama logit/durum farkları sıfırdı. Rastgele modülün farklı uzunluklu denetimi de eşleşti. **Özgün eğitilmiş V3** birleşik farklı uzunluk sonucu hâlâ **0,000152588 > 0,0001**. R4 bu katı karşılaştırmayı tarihsel 0,02 ham logit sınırıyla geçer saymadı.

Dondurulmuş V2 kaynağının tarihsel tanısal test BPB'si **2,06127** idi. Sıfırdan başlatılan sarmalayıcı başlangıçta kaynakla logit düzeyinde birebir aynıydı; ancak **eğitilmiş birleşik çıkış BPB'si, İngilizce/Türkçe NLL veya sıradan dilde kapı etkinliği ölçülmedi**. Omurga ağırlıklarını dondurmak, artık yol öğrenildikten sonra dilin korunduğunu tek başına kanıtlamaz. BPB ≤2,10 hedefi bu yüzden sınanmadı ve hiçbir R4 kontrol noktası üretime alınmadı. Kaydedilen bağımsız eğitim tepe RSS'i 22 GiB sınırının çok altında kaldı; ayrı sistem örneklemesi %80 boş bellek gösterdi. Kesin kaynak, iyileştirici durumu, maruziyet ve çıkarım hızı sayıları `training_cost.json` içindedir.

Son tarama **R4 öncesi 324 kontrol noktası özetinin tamamını** değişmeden doğruladı; buna R3 öncesi 306 ve R2 öncesi 294 özet de dahildir. Ayrı tutulan sekiz R4 paketiyle toplam 332 özet denetlendi, uyumsuzluk yoktu. Beş tarihsel başvuru paketi ve 323 R1–R3 araştırma/rapor dosyası korundu. İlk bellek 100 adım kontrol noktasında kayıt sonrası manifest onarımı gerekti; ağırlıkları hiç üzerine yazılmadı ve özgün eğitim tepe RSS'i açıkça bilinmiyor. PFControlPlane/SwiftCryptEngine kontrol noktalarını doğruladı, ancak bu bağımsız eğitimlerde canlı SwiftState yaşam döngüsü yönetimi kullanılmadı; süreç gereksinimi karşılanmadı. İki tam sürüm derlemesi ve PFControlPlane testleri geçti. İlk tam kök `swift test` geçti; sonraki tam tekrarda eski, tohumu sabitlenmemiş derinlik eşdeğerliği testi değişmemiş 0,0001 sınırına karşı 0,0002086 farkla başarısız oldu, ancak aynı testin odaklı tekrarı geçti. Kök test kapısı bu yüzden başarısız/kararsız işaretlendi; `test_variability.json` dosyasına bakınız. Git işlemi veya üretim mimarisi seçimi yapılmadı.

## Sekiz karar

1. **Matematiksel seçici güncelleme?** Evet; mevcut Delta operatörü normalize oracle anahtarlarda seçici değiştirdi ve dik ilgisiz bilgiyi korudu.
2. **Ham baytlardan yeniden kullanılabilir adresler?** Gösterilmedi: yeni birleşimler 0/200 ve varlık adresleri zayıf ayrışıyor.
3. **Ezberin ötesinde genelleme?** Hayır: IID 200/200 yalnız 16 anlamsal görevi tekrar etti; tutulmuş birleşim ve seçici güncelleme 0/200 kaldı.
4. **Eş büyüklükteki uyarlayıcıdan iyi mi?** Desteklenen genel üstünlük yok: ikisi de IID 200/200, birleşim 0/200; başka aktarım kategorileri karışık ve birleşik karşılaştırma uygun değildi.
5. **Donmuş omurgayla yeni ilişki yeteneği?** Donmuş artık sarmalayıcısı yapısal olarak geçerli ve başlangıçta eşdeğer; başarılı birleşik öğrenme sınanmadı.
6. **Birleşik çıkışta genel dil korundu mu?** Eğitim sonrası bilinmiyor; ölçülen 2,06127 BPB yalnız değişmemiş kaynağa ait.
7. **İlişkisel bellek nedensel katkı veriyor mu?** Bellek kolunun görülmüş görev IID çözümünde evet (müdahaleyle 200→0); bileşim yeteneğinde gösterilmedi.
8. **Kalan katı sıfırlama farkı çözüldü mü?** Yeni modül geçti; önceki eğitilmiş V3 farklı uzunluklu katı karşılaştırması başarısız kalıyor.

Ölçülen somut engeller dar anlamsal kapsam, zayıf varlık adresi ayrımı ve seçici olmayan yazmadır. Hiçbirinin tek neden olduğu kanıtlanmadı. Sentetik hedefler ve tarihsel Faz 29 giriş kapıları karşılanmadı. **Resmî karar: BLOCKED.**
