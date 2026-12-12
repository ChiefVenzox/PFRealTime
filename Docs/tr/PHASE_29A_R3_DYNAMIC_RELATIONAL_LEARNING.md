# PFRealTime Faz 29A-R3: Dinamik İlişkisel Öğrenme

**11–12 Aralık 2026 · Resmî Faz 29 kararı: BLOCKED**

## Kapsam ve deney kontrolleri

R3, mevcut 10,13 milyon parametreli V2 sinir ağının değişen İngilizce ve Türkçe bağlamlardan yeniden kullanılabilir bir ilişki öğrenip öğrenemediğini sınadı. Mimari, 264 simgeli sözlük, iyileştirici uygulaması ve kaynak kontrol noktası sabit kaldı. V3 tekrarı, V2 karşılaştırması yararlı kanıt üretirse yapılacaktı; önceden belirlenmiş V2 uzatma koşulu sağlanmadı. Transformer, dış ağırlık, erişim tabanlı yanıt, sembolik çıkarım tablosu, Python ile eğitim, Git işlemi, üretime alma veya kilitli testle model seçimi kullanılmadı. Yerel Swift/Metal ürünü `pfphase29ar3`; dondurulmuş protokol ve ham kanıtlar `Experiments/Phase29AR3/` içindedir.

R2 denetimi, 128/128 sonucunun 256 sabit bağlam çeşidi üzerinde 2.000 güncellemeden sonra alınan **yalnızca eğitim kümesine ait** serbest üretim sonucu olduğunu gösterdi. Yanıt konumu başına yaklaşık 7,8 tekrar vardı. İki örnekli R2 aktarım başarısızlıkları, genellemenin imkânsızlığını kanıtlamıyordu. On iki gerçek veri kolunun tamamı tarihsel 2/20 genişletme eşiğinin altında kalmıştı. Ayrıntılar `r2_evidence_audit.md` dosyasındadır.

## Üreteç, bölmeler ve kestirme kontrolleri

`PFDynamicRelationalEpisodeEngine` altı görev ailesi üretti: temel eşleme, nitelik değiştirme, çoklu varlık girişimi, seçici güncelleme, ilişki yönünü tersine çevirme ve açık düzeltme. Her karşıolgusal çiftin **sorusu ve sözcük çoklu kümesi aynı**, doğru yanıtı farklıydı. İngilizce ve Türkçe dengelendi. Eğitim, IID, eğitimde tutulmuş varlık–nitelik birleşimleri, görülmemiş varlıklar, tutulmuş dil şablonları, düzeltme aktarımı ve kilitli test tohum grupları; birebir metin, anlamsal görev, birleşim, şablon ve çift çakışması için denetlendi. Geliştirme ve kilitli test metinlerinin eğitimle birebir çakışması sıfırdı. Kilitli test model seçiminde çalıştırılmadı. Çiftin iki çeşidinde aynı olan, yanıtla ilgisiz vaka etiketi birebir metinleri ayırdığı için anlamsal çeşitlilik ayrıca raporlandı.

Çoğunluk yanıtı, yalnızca soru, yalnızca varlık ve sözcük torbası temel çizgileri her dilde **0/600 çifti** doğru çözdü. “Son geçen nitelik” kuralı İngilizcede 295/600, Türkçede 309/600 çift çözdü; her dilde nitelik değiştirme ve açık düzeltmede **100/100**, seçici güncelleme ve ilişki tersine çevirmede **0/100** yaptı. Rastgele başlatılmış V2 her dilde 0/12 idi. Bu nedenle değiştirme ve açık düzeltme sonuçları güçlü konum kestirmesiyle birlikte yorumlanmalıdır.

## Eşleştirilmiş eğitim ve bağımsız üretim

Önceden belirlenen üç tohumda (291301–291303) A (sabit örnekler, maskeli yanıt NLL), B (dinamik örnekler, aynı NLL) ve C (dinamik örnekler, ayrıca ilk ayırt edici bayt hedefi) eğitildi. **18 çalışmanın tamamı** 100 ve 400 güncellemeye ulaştı. Dondurulmuş 1000 adım kuralı, iki tohumda en az 16/32 IID çifti ve dinamik kol lehine dört çift farkı gerektiriyordu; hiçbir dinamik kol başaramadı. Her tohumda ana yanıt hedefleri ve dizi uzunluğu karmaları eşleştirildi. 400 adımda A'nın 48, B/C'nin 380 farklı anlamsal görevi vardı. 291302 tohumunda her çalışma 120.058 ana ileri geçiş belirteç konumu işledi. C ayrıca 117.118 yardımcı konum ve 800 ek ileri çağrı kullandı; hesaplama bütçesi A/B ile aynı değildi. Genel dil tekrarı hiçbir kolda yoktu.

400 adımlık 32 çiftlik IID taramasında tohum sırasıyla A **2/2/2**, B **1/2/2**, C **0/5/2** çift çözdü. Bileşim taramasında A **1/0/0**, B **0/1/0**, C **0/1/0** idi. C'nin 291302 tohumu, önceden belirlenen geliştirme taramasına göre ayrıntılı tanı ölçümüne seçildi; bu seçim çıkarımı sınırlar. Bu tohumun planlanmış 400 eğitim çiftinin tamamında kısıtsız serbest üretim A için **65/400**, B için **20/400**, C için **46/400** çift doğru verdi. İlk 16 çiftlik eğitim taraması bütünü temsil etmediği için burada tam küme kullanıldı.

Bağımsız ayrıntılı ölçümde dil ve kategori başına **100 karşıolgusal çift**, kol başına 1.600 çift kullanıldı. Aşağıdaki sayılar İngilizce ve Türkçe toplamında 200 çiftten ikisinin de doğru olduğu durumlardır. Beklenen yanıt öneki veya adayla sınırlı çözümleme kullanılmadı.

| Geliştirme kategorisi | Sabit A | Dinamik B | Dinamik + hedef C |
| --- | ---: | ---: | ---: |
| IID | 11 | 17 | 26 |
| Tutulmuş birleşim | 1 | 6 | 9 |
| Görülmemiş varlık | 0 | 2 | 9 |
| Tutulmuş dil şablonu | 2 | 2 | 1 |
| Nitelik değiştirme | 32 | 28 | 65 |
| Seçici düzeltme/güncelleme | 3 | 1 | 0 |
| Açık düzeltme | 15 | 23 | 39 |
| İlişki tersine çevirme | 0 | 0 | 0 |

C için IID **%13,0** (Wilson %95: %9,0–18,4), bileşim **%4,5** (%2,4–8,3), değiştirme **%32,5** (%26,4–39,3), seçici güncelleme **%0** (%0–1,9) oldu. Dondurulmuş hedefler sırasıyla %80, %70, %70 ve %70 idi. Dil ayrımı, tekil yanıt doğruluğu, aynı çıktılar, ilk bayt ve tam yanıt sıralaması, geçerlilik, çift düzeyinde ham üretimler, Wilson aralıkları ve aile kümeli belirsizlik JSON kanıtlarında yer alır. C'nin seçilmiş tohumdaki IID artışı iki tohumlu yeterlilik koşulunda tekrarlanmadı; ileri geçiş işi A/B'nin yaklaşık iki katıydı.

## Durum, mesafe, genel dil ve sayısal bütünlük

Her kol için 16 IID çifti iç durumuyla incelendi. C normal çalışmada **4/16** çift çözdü; zamansal bant veya matris belleği sıfırlanınca **0/16** oldu. Eşleştirilmiş tam durum değişimi de **0/16** verdi. A ve B normalde 1/16 idi. C'de ortalama göreli matris durum ayrımı varlık sonrası 0,001, nitelik sonrası 0,680 ve bağlam sonrası 0,209 idi. Yanıt sınırında sıfırdı; aynı yerde ortalama en yüksek ham logit farkı 2,606 idi. Müdahaleler, C'nin birkaç doğru üretiminin işleme sırasındaki sinirsel duruma bağlı olduğunu gösterir; **yeniden kullanılabilir ilişkisel güncellemeyi göstermez**. V3 seçilmediğinden Delta okuma/yazma müdahaleleri uygulanamazdı. Altı aile için sıfır mesafe ölçüldü; kısa bağlamdaki %80 ön koşulu sağlanmadığından 16–1024 baytlık çeldiriciler çalıştırılmadı.

Eşleştirilmiş Faz 26 tanısal test BPB'si değişmemiş kaynakta **2,0613**, A'da **3,3379**, B'de **3,1282**, C'de **3,0800** idi. İngilizce ve Türkçe doğrulama/test NLL değerleri de tüm eğitimli kollarda kötüleşti. Görülmüş eğitim sorularında serbest üretim 0/8, görülmemiş simge doğrulamasında 0/25 kaldı; sonuncusu, verilmemiş simgelerin ezberlenmesini ölçmek için uygun değildir. Kilitli depo testi kullanılmadı. Bu tanılar tarihsel Gate H/I ölçücülerinin yerine geçmez.

Sıfırlama denetimi R2'nin bildirdiği **0,000152588** farklı uzunluklu birleşik Metal farkını (katı sınır **0,0001**) ayrıştırdı. Rastgele/eğitilmiş V2 ve V3'te bağımsız adımlı, bölünmüş ve aynı uzunluklu yollarda önceki belgeye bağlı logit ve durum farkı **sıfır** çıktı. Eğitilmiş V3'ün farklı uzunluklu karşılaştırması Metal'de yine 0,000152588, bağımsız başvuruda 0,000183105 fark verdi. Gömüler, yinelenen durum çıktıları ve ilk iki çıkış aşaması birebir eşleşti; ilk fark yoğun katman 3'te belirdi ve son katmanda büyüdü. Bulgular önceki belgenin korunduğunu göstermiyor; karşılaştırma biçimi/kayan nokta etkisini işaret ediyor. Özgün farklı uzunluklu katı karşılaştırma hâlâ **başarısız**; daha gevşek tarihsel 0,02 ham logit sınırıyla geçer sayılmadı.

Önce/sonra bütünlük taraması, R2 öncesinde doğrulanmış 294 özeti de içeren **306 önceki kontrol noktası ağırlık özetinin tamamının** değişmediğini doğruladı. Ayrı tutulan 18 R3 kontrol noktasıyla toplam 324 ağırlık özeti denetlendi; uyumsuzluk yoktu. Beş başvuru paketi ve ek 183 R1/R2 dosyası korundu. Eğitim, 22 GiB RSS sınırının altında kaldı. Kök proje ve PFControlPlane tam release derlemeleri ile test paketleri geçti. Kesin komutlar, bellek/iş maliyetleri ve günlükler `reproducibility.md` ile `training_cost.json` içindedir.

## Altı araştırma yanıtı ve karar

1. **Yeniden kullanılabilir ilişkisel işlem öğrenildi mi?** Gösterilmedi: seçilmiş C'de bağımsız bileşim 9/200, seçici güncelleme ve ilişki tersine çevirme 0/200 idi.
2. **Dinamik maruziyet sabit ezberden daha iyi genelledi mi?** C, seçilmiş tohumda IID'yi A'nın 11/200 sonucundan 26/200'e çıkardı; B 17/200 yaptı. İki tohumlu eşik karşılanmadı, C daha fazla hesaplama kullandı ve tam eğitim kümesinde A daha başarılıydı. Genel üstünlük kanıtlanmadı.
3. **Başka ilişkileri bozmadan seçici güncelleme?** Hayır; C seçici güncellemede 0/200 çözdü.
4. **Gelişme kestirme yerine sinirsel belleğe nedensel olarak bağlı mı?** Küçük müdahale örneklemi dört C başarısının belleğe duyarlı olduğunu gösterdi. Değiştirme/düzeltmedeki güçlü “son nitelik” kestirmesi ve aktarım başarısızlığı, daha geniş anlamsal nedensellik sonucunu engeller.
5. **Genel dil korundu mu?** Hayır; C'nin test BPB'si tekrarsız eğitimden sonra 2,0613'ten 3,0800'e kötüleşti.
6. **Katı sıfırlama farkı çözüldü mü?** Kaynak, farklı uzunluklu birleşik karşılaştırma ve yoğun çıkış katmanındaki sayısal birikim olarak yerelleştirildi. Bağımsız sıfırlama yalıtımı geçti; özgün katı farklı uzunluk karşılaştırması hâlâ başarısız.

Sentetik hedefler ve tarihsel hazır olma koşulları karşılanmadı. Gerçek veri genişletmesi, V3 tekrarı veya resmî Faz 29 terfisi yapılmadı. **Resmî karar: BLOCKED.**
