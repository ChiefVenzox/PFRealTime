# Yerel Derlem Yeniden İnşası ve Gürültü Temizliği

[`PFNativeCorpusReconstructor.swift`](../../Sources/PFTraining/PFNativeCorpusReconstructor.swift) orijinal [`Datasets/corpus_store/`](../../Datasets/corpus_store/) dizinini koruyarak temizlenmiş iki dilli derlemi [`Datasets/corpus_phase25/`](../../Datasets/corpus_phase25/manifest_phase25.json) altında oluşturmuştur:

- **Denetlenen Ham Veri**: `20.120.677` bayt (`20,12 MB`).
- **Temizlenen Biçimlendirme Artıkları**: **`210.292` adet** `roff` (`\f(CW\*(C`, `\(bu`, `.IX`), HTML ve şablon gürültüsü temizlendi; `32` tam kopya (SHA-256) ve `253` yakın kopya (6-shingle MinHash) reddedildi.
- **Özgün Temiz Derlem Boyutu**: **`3.114.547` bayt (`2,97 MB`)**, **`269` özgün belge** (`%80` eğitim / `%10` doğrulama / `%10` test, sıfır veri sızıntısı).
- **Dil Dengesi**: **İngilizce `%49,52`** (`1.542.235` B) \| **Türkçe `%50,48`** (`1.572.312` B).
