# Faz 26 — Derlem Zekâsı ve Kalite Kontrol Boru Hattı

## 1. Deterministik Temizleme ve Matematiksel Süzme
`PFCorpusQualityController` (`Sources/PFTraining/PFLargeScaleCorpusAcquisitionEngine.swift`), ham belgeleri `Datasets/corpus_phase26/raw/` altında korurken deterministik ön işleme ve çok ölçütlü kalite puanlaması uygular:
- `roff` / `troff` / `pod2man` kaçış dizileri (`\fB`, `\fP`, `\(bu`, `.TH`, `.IX`), HTML etiketleri, MediaWiki `{{...}}` şablonları, kategori/dosya bağlantıları ve kaynakça altbilgileri temizlenir.
- Tekrarlayan Markdown ayırıcı dizileri (`[-=_#*]{4,}`) ve ardışık kopya satırlar ayıklanır; matematiksel ifadeler, kod yapıları ve Türkçe UTF-8 morfolojisi (`ğ, ü, ş, ı, ö, ç, İ`) eksiksiz korunur.

## 2. Matematiksel Kalite Ölçütleri
1. **Bayt ve Karakter Shannon Entropisi**: $H_{\text{bayt}} \in [3,10;\; 6,40]$ bit/bayt.
2. **Kelime 4-Gram ve 8-Gram Tekrar Oranı**: Aşırı tekrarlı metinleri (`rep8 > 0,55` veya `rep4 > 0,72`) reddeder.
3. **Yerel `COMPRESSION_ZLIB` Sıkıştırma Oranı**: `[0,10; 0,92]` aralığı dışındaki bozuk/gürültülü dizileri eler.
4. **Tekilleştirme**: Tam `SHA-256` özeti ve 8-baytlık parçalar üzerinde **8 bağımsız tohumlu 64-bit MinHash LSH** imzası (`k = 8`) kullanarak ortak kelimelerden kaynaklanan yanlış çakışmaları önler, gerçek yakın kopyaları reddeder.

## 3. Ölçülen Kalite Kontrol Sonuçları (`quality_report_phase26.json`)

| Ölçüt | Ölçülen Değer |
|---|---:|
| İncelenen toplam aday belge | `10.411` |
| Kabul edilen özgün temiz belge | `10.280` |
| Temizlenen `roff` / HTML / Wiki / Markdown makro sayısı | `3.275` |
| Reddedilen: çok kısa (`< 160` bayt) | `64` |
| Reddedilen: MinHash LSH yakın kopya | `56` |
| Reddedilen: biçimlendirme / bozuk kelime sınırı | `7` |
| Reddedilen: bozuk UTF-8 | `2` |
| Reddedilen: anormal entropi / sıkıştırma | `2` |
| Ortalama bayt Shannon entropisi | `4,6708 bit/bayt` |
| Ortalama karakter Shannon entropisi | `4,6147 bit/karakter` |
| Ortalama `zlib` sıkıştırma oranı | `0,4870` |
| Ortalama bileşik kalite puanı | `0,9635` |

Zorunlu `24` istemin tamamında `roff`/HTML biçimlendirme kirliliği **`0` (`%0,0`)** olarak ölçülmüştür. Sınıflandırma: **Doğrulandı**.
