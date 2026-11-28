# Bağımsız Doğal Dil Külliyatı Kaynak ve Köken Raporu

## 1. Külliyat Mimarisi ve Tasarım İlkeleri

Sentetik metinlerde tespit edilen aşırı uyum ve ezberleme zaafını aşmak amacıyla, Aşama 13'te tamamen bağımsız ve çok alanlı bir doğal dil külliyatı geliştirilmiştir. Külliyat; Türkçe ve İngilizce dillerinde felsefi, dilbilimsel, tarihsel, teknik ve bilimsel metinleri dengeli bir dağılımla içerir.

### Yapısal Standartlar:
- **Kesin Ayrıklık (Disjointness)**: Eğitim külliyatları (`natural_corpus_1mb.txt` ve `natural_corpus_10mb.txt`) ile kilitli değerlendirme külliyatı (`natural_test_locked.txt`) arasında sıfır ortak metin, konu veya yapısal şablon bulunur.
- **Doküman Düzeyinde Sınırlandırma**: Her metin bloğu belirgin metaveri etiketleriyle yalıtılmıştır:
  ```xml
  <|doc id="doc_X" domain="epistemology"|>
  [Özgün metin içeriği...]
  </|doc|>
  ```
- **Bayt Düzeyinde Bütünlük**: Bütün metinler %100 geçerli UTF-8 bayt dizileri olarak kodlanmış olup hiçbir bozuk karakter veya kesilme içermez.

---

## 2. Nicel Külliyat Verileri ve Kriptografik Özetler

| Külliyat Dosyası | Boyut (Bayt) | Hedeflenen Asgari | Doküman Sayısı | Dil Dağılımı | SHA-256 Özeti |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Datasets/natural_corpus_1mb.txt` | 1.048.583 | 1.048.576 B | 1.672 | %50 TR / %50 EN | `b9f60ffbd29c6d4fc12f40e55eb72622bf28aef6158a7496de58aba0f08f2974` |
| `Datasets/natural_corpus_10mb.txt` | 10.485.969 | 10.485.760 B | 16.696 | %50 TR / %50 EN | `1edd526c085de8896d98f8471f05cdbdb25a6a09567fd07e3bd3c0546a9c6833` |
| `Datasets/natural_test_locked.txt` | 102.723 | 102.400 B | 235 | %50 TR / %50 EN (Ayrık) | `82317dab1f0aa636f0bb4caeb10aac25ba16792bf3984216dd77e8bd07c727ed` |

---

## 3. Tematik Alan Dağılımı

### Eğitim Külliyatı Alanları:
1. **Felsefe ve Epistemoloji**: Kant, İbn Rüşd, Platon, Spinoza'nın epistemolojik kuramları; akılcı sezgi, ahlak yasaları ve diyalektik sentez.
2. **Dilbilim ve Morfoloji**: Sondan eklemeli türetim, ünlü uyumu fonolojisi, sözcük köklerinin anlamsal evrimi ve tümce hiyerarşisi.
3. **Bilgisayar Mimarisi ve Sistemler**: Birleşik bellek tutarlılığı, Metal GPU düşük seviyeli komut kuyrukları, SIMD paralelleştirme ve önbellek yerelliği.
4. **Teorik Fizik**: Kuantum süperpozisyonu, genel görelilikte uzay-zaman eğriliği, istatistiksel termodinamik ve yıldız nükleosentezi.
5. **Uygarlık ve Tarih**: Göbeklitepe kazı bulguları, Hitit diplomatik metinleri, Selçuklu anıtsal mimarisi ve Osmanlı denizciliği.
6. **Moleküler Biyoloji**: Hücre zarı taşıma sistemleri, DNA onarım mekanizmaları, ışığa bağımlı fotosentez ve enzim kataliz kinetiği.
7. **Bilişsel Bilim ve Zihin Felsefesi**: Hesaplamalı işlevselcilik, bilincin zor problemi, yönelimsellik ve öznel deneyim nitelikleri.
8. **Dağıtık Sistemler ve Eşzamanlılık**: Bizans hata toleransı, günlük yapılı depolama motorları, Paxos uzlaşımı ve vektör saatleri.
9. **Uygulamalı Matematik**: Stokastik diferansiyel denklemler, Shannon bilgi entropisi, matris manifoldları geometrisi ve dışbükey optimizasyon.
10. **Bilimsel Metodoloji**: Yanlışlanabilirlik ilkeleri, hata yayılımı hesapları, çift-kör deney protokolleri ve bağımsız tekrar edilebilirlik.

### Kilitli Değerlendirme Külliyatı Alanları (Tamamen Ayrık):
- **Tarihsel Seyahatnameler**: 17. yüzyıl Osmanlı coğrafyasını ve Evliya Çelebi Seyahatnamesi'nin etno-kültürel gözlemlerini inceleyen metinler.
- **Tıp Tarihi**: İbn Sina'nın *el-Kanun fi't-Tıbb* eserindeki klinik sınıflamalar, koruyucu tıp ve mantıksal hekimlik ilkeleri.
- **Antik Deniz Ticareti**: Akdeniz amfora rotaları ve sualtı deniz arkeolojisi bulguları.
- **Avrasya Bozkır Madenciliği**: Kurgan buluntuları, altın ve tunç eşyalar, zoomorfik süsleme sanatları.
- **Kutup Keşif Günlükleri**: 20. yüzyıl başı Shackleton ve Amundsen seferlerinin meteorolojik ve navigasyonel kayıtları.
- **Kuantum Kriptografi**: BB84 protokolünün bilgi-teorik güvenliği ve ölçüm tedirginliği ilkeleri.
- **Derin Deniz Jeotermal Ekosistemleri**: Okyanus sırtlarındaki kemosentetik ekstremofiller.
- **Örgü Tabanlı Kriptografi**: En Kısa Vektör Problemleri ve kuantum sonrası cebirsel güvenlik yapıları.
- **Göksel Seyrüsefer**: Deniz kronometreleri ve sekstantlarla açık deniz enlem-boylam hesaplama tarihi.
