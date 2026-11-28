# PFRealTime: Swift ile Sıfırdan Geliştirilen Deneysel, Transformer-Dışı Durumsal Sinirsel Mimari

**Teknik Araştırma Raporu — Faz 1–25 (`v0.1.0-alpha` Araştırma Önizlemesi)**
**Yazar**: Hakan Batuhan Kaba (`ChiefVenzox`) — Bağımsız Araştırma
**Tarih**: Kasım 2026 | **Depo**: https://github.com/ChiefVenzox/PFRealTime
**Diller**: [English](PFRealTime_Technical_Research_Report_EN.md) | Türkçe

> **Bilimsel Durum Bildirimi**: Bu belge bağımsız bir açık kaynak teknik araştırma raporudur; hakemli bir akademik yayın değildir. PFRealTime şu anda deneysel, bayt düzeyinde çalışan bir sinirsel dil modelleme çerçevesidir; genel yapay zekâ, güvenilir komut takibi, olgusal soru yanıtlama veya sembolik akıl yürütme yeteneğine **sahip değildir**.

---

## Özet

Bu rapor, `24 GiB` Birleşik Belleğe sahip Apple Silicon M5 donanımı üzerinde yerel Apple Metal GPU hızlandırması (`MLX-Swift`) kullanılarak Swift 6 ile sıfırdan geliştirilen deneysel, Transformer-dışı **PFRealTime** sinirsel mimarisinin Faz 25 (`v0.1.0-alpha`) itibarıyla matematiksel formülasyonunu, sistem mühendisliğini ve ampirik sonuçlarını sunar. Belirteçleyici (tokenizer) kullanmadan doğrudan `264` sembollü UTF-8 bayt ve kontrol dağarcığı üzerinde adım başına sabit $O(1)$ çıkarım belleğiyle çalışan PFRealTime; çoklu zaman ölçekli sigmoid kapılı özyinelemeli bellek bantlarını (`0,41` ile `2.980` bayt yarı ömür), hata düzeltmeli dış çarpım ilişkisel matris belleğini, bağlam modülasyonlu hiyerarşik hesaplama katmanlarını ve GPU yerleşik 8-bit blok kuantize optimizasyonu (`PFMetalOptimizerV2`, `%71,88` optimizatör durumu bellek tasarrufu) birleştirir.

Faz 25 kapsamında `874.425` parametreli adım-`44.100` modelinin (`PFUnifiedNeuralArchitectureV1`) adli incelemesi; aşırı Perl/`roff` biçimlendirme uzmanlaşmasının ve zayıf Türkçe üretimin arkasındaki beş temel kök nedeni ortaya çıkarmıştır: son istem baytının iki kez beslenmesi hatası (`Ortalama JSD = 0,0891` nat), CLI'da tek baytlık UTF-8 çözme nedeniyle Türkçe karakterlerin yutulması, `%99,89` İngilizce `roff` ağırlıklı eğitim derlemi, bağlamdan kopuk ileri beslemeli katmanlar ve ana iş parçacığı `SIGINT` kilitlenmesi. `210.292` biçimlendirme makrosunun temizlendiği `3.114.547` özgün baytlık dengeli iki dilli derlemin (`%49,52` İngilizce / `%50,48` Türkçe) oluşturulması, 17 kapı izdüşümünün tek bir toplu Metal GEMM çarpımında birleştirilmesi (`625 B/s`'den `10.045,8 B/s`'ye **`16,07x` hızlanma**) ve `874.425` parametrenin alt-uzay izometrik blok çoğaltma ile `PFUnifiedNeuralArchitectureV2-10M` (`10.130.329` parametre) mimarisine genişletilmesi sonucunda $t=0$ doğrulama kaybı korunmuş (`2,219913 -> 2,219920`, `Ortalama JSD = 3,12e-7` nat) ve 300 uyarlama adımı sonunda ayrılmış iki dilli test kümesinde **`2,0864` Test NLL (`3,010` bayt başına bit, `%77,34` İlk-5 doğruluk)** ile 20 istemde `0` `roff` kalıntısı elde edilmiştir. Buna karşın, sıfır-örnekli bağlamsal akıl yürütme testindeki **`0/32` (`%0,0`)** tam eşleşme sonucu ve anlamsal alan doğrusal sondasındaki şans düzeyine yakın başarım (`%52,63`), anlamsal kavrayış ve akıl yürütmenin henüz çözülmemiş açık araştırma problemleri olduğunu doğrulamaktadır.

---

## 1. Araştırma Hedefleri ve Temel Felsefe

Geleneksel dil modelleri alt-kelime sözlüklerine ($32\text{K}–256\text{K}$) ve dizi uzunluğuyla karesel büyüyen öz-dikkat mekanizmalarına ($O(N^2)$ hesaplama, $O(N)$ KV önbellek) dayanır. PFRealTime alternatif bir temel ilkeyi araştırır:

**Sabit boyutlu durumsal bir akış mimarisinde parametre başına düşen faydalı öğrenme kapasitesini, zamansal bilgi tutumunu, sürekli uyarlanabilirliği ve hesaplama verimliliğini en üst düzeye çıkarmak.**

---

## 2. Tarihsel Gelişim (Faz 1–25)

- **Faz 1–8**: 128-bit ikili olay protokolü (`PFCore`), `264` sembollü kayıpsız bayt kodlayıcı ve akışlı UTF-8 sonlu durum makinesi (`PFByteEngine`), kapılı özyinelemeli durum geçişleri ve paralel önek taraması (`PFNeural`), kesik zamansal geri yayılım (`PFTraining`) ve durum geri alma (`PFRuntime`).
- **Faz 9–20**: Dinamik seyrek yönlendirme, ilişkisel matris bellek, varyans sınırlı çıkış kalibrasyonu ($\ln 264 \approx 5,576$ nat), GPU yerleşik 8-bit `PFMetalOptimizerV2`, EWC sinaptik konsolidasyonu ve 27 katmanlı paralel `PFRT-1B-Parallel-Dense-27L` (`1.020.836.616` parametre, `24 GiB` M5 üzerinde `~11,09 GB` zirve RSS) çalışma zamanı bellek doğrulaması.
- **Faz 21–24**: `PFUnifiedNeuralArchitectureV1` (`874.425` parametre), `0x00` boş bayt taşmasını ortadan kaldıran $\exp(-\text{softplus}(z)) \equiv \sigma(-z)$ cebirsel özdeşliği, karekök ikinci moment kuantizasyonu ($s = \sqrt{v}$, $\cos(\Delta W) = 0,9814$) ve `44.100` adımlık (`2,82 MB`) kesintisiz eğitim.
- **Faz 25**: İstem sınırı ve UTF-8 CLI hatalarının giderilmesi, temiz `50/50` İngilizce-Türkçe derlem inşası, `16,07x` Metal GPU hızlandırması, 4 kategorili atomik kontrol noktası kalıcılığı, kilitlenmeyen `SIGINT`/`SIGTERM` güvenli kapatma ve `874K -> 10,13M` bilgi koruyucu genişletme.

---

## 3. Matematiksel Temeller ve Birleşik Mimari (`V2-10M`)

1. **5 Bantlı Çoklu Zaman Ölçekli Bellek (`PFAdaptiveMemoryV6`)**: Her bant $k \in \{\text{fast}, \text{mid}, \text{phrase}, \text{slow}, \text{ultra}\}$ ($B_d = 256$), `<DOC_RESET>` (`258`) GPU maskesi $m_t = \mathbb{I}[c_t \neq 258]$ ve $\alpha_{k,t} = \sigma(-(x_t W_{R,k} + b_{R,k} + \tilde{u}_{k,t}))$ tutma kapısı ile güncellenir; yarı ömürler `0,41 B` (Fast), `1,46 B` (Mid), `24,0 B` (Sözdizimsel İfade Bandı — `V2-10M` yeniliği), `8,79 B+` (Slow) ve `2.980 B` (Ultra-Slow) aralığını kapsar.
2. **Hata Düzeltmeli İlişkisel Matris Bellek ($M_t \in \mathbb{R}^{128 \times 256}$)**: Seçici silme kapısı $1 - w_t e_t$ ve dış çarpım yazımı $w_t (k_t v_t^\top)$ ile Frobenius norm patlamasını önler; $r_t = q_t^\top M_t$ ile içerik tabanlı okuma sağlar.
3. **Bağlam Modülasyonlu Hiyerarşik Katmanlar (`768 -> 1152 -> 1536`)**: Bellek çıktısı $h_{\text{mem},t} \in \mathbb{R}^{1280}$, öğrenilebilir kapılar ($g^{(1)}, g^{(2)}, g^{(3)}$) aracılığıyla her üç hiyerarşik katmanı aktif olarak koşullandırır.

---

## 4. Bilgi Koruyucu Genişletme, Hızlandırma ve Kıyaslama Sonuçları

- **Metal GPU Hızlandırması**: 17 doğrusal izdüşümün tek bir toplu GEMM'de birleştirilmesi ve GPU yerleşik gradyan kırpma ile `874K` eğitim hızı `625 B/s`'den **`10.045,8 B/s`** efektif duvar saati hızına (`11.193,6 B/s` aktif GPU; `425,78 MB` zirve RSS) yükselmiştir. `10,13M` model ise `1.934,6 B/s` efektif (`3.356,0 B/s` aktif GPU; `1,72–1,85 GB` zirve RSS) hızda çalışmaktadır.
- **$t=0$ Bilgi Koruyucu Genişletme (`874.425 -> 10.130.329`)**: Alt-uzay izometrik $4\times$ blok çoğaltma ve sıfır toplamlı $\pm\Delta$ simetri kırma ile kaynak doğrulama kaybı `2,219913` iken genişletilmiş model $t=0$'da **`2,219920`** (`Ortalama JSD = 3,12e-7` nat, bağıl lojit hatası `%0,0119`) üretmiştir (naif sıfır dolgulu genişletme: `27,8798`; rastgele başlatma: `5,5722`).
- **Dil Modelleme Başarımı**: Sadece `300` genişletme sonrası adımda (`152.400` bayt) `V2-10M`, ayrılmış test kümesinde **`2,0864` Test NLL (`3,010` BPB, `8,06` karmaşıklık, `%31,64` İlk-1, `%77,34` İlk-5)** değerine ulaşmıştır.
- **Durum Kalıcılığı ve Güvenli Kapatma**: 12 adımlık soğuk yeniden başlatma testinde kesintisiz koşu ile ağırlık farkı `MaxWeightDiff = 2,55e-5` olmuş; canlı `SIGINT` ve `SIGTERM` testleri `graceful_shutdown/` paketini kaydederek `0` koduyla sonlanmıştır.

---

## 5. Başarısız Deneyler ve Bilimsel Sınırlar

1. **Bağlamsal Akıl Yürütme (`0/32` Tam Eşleşme)**: İlişkisel hatırlama, çoklu anahtar-değer bağlama, `64B+` çeldirici sonrası geri çağırma, sembolik/morfolojik kurallar ve tek basamaklı aritmetik görevlerinin tamamında tam eşleşme doğruluğu `%0,0` olmuştur.
2. **Anlamsal Alan Sondası**: Bayt kategorisi (`%100`), Türkçe ünlü uyumu (`%100`), cümle sınırı (`%98,68`) ve kelime sınırı (`%86,84`) doğrusal sondaları başarılı olurken, Doğal ve Teknik anlamsal alan ayrımı `%44,08–%52,63` ile şans düzeyinde kalmıştır.
3. **Çok Ufuklu ($t+2$) Yardımcı Kayıp**: `3,7619` doğrulama NLL değeriyle standart tek adımlı taban çizgisine (`3,7653`) anlamlı katkı sağlamamış ve devre dışı bırakılmıştır.
4. **Derlem Boyutu ve Kod Değiştirme**: Özgün derlem henüz `2,97 MB` (`8.177` özgün diyalog baytı) büyüklüğündedir; üretimler `roff` bozulmalarından tamamen arınmış olsa da (`84 -> 0`), anlamlı çok cümleli yanıtlar henüz oluşmamış ve Türkçe istemlerin yarısında İngilizce-Türkçe kod geçişleri gözlenmiştir.

---

## 6. Faz 26 Araştırma Hedefleri

Faz 26 kapsamında: (1) açık lisanslı İngilizce/Türkçe düz metin ve çok turlu diyalog derleminin `50 MB–250 MB+` ölçeğine büyütülmesi; (2) genişletilmiş `PFUnifiedNeuralArchitectureV2-10M` üzerinde çok saatlik (`8+ saat`) kesintisiz ön eğitim yürütülmesi; (3) yanıt maskeli (`responseLossMask`) diyalog pekiştirme aşaması; ve (4) `50M–1,02B` birleşik ölçeklendirmeye giden yolda özel Metal paralel önek tarama çekirdeklerinin araştırılması hedeflenmektedir.
