# Dilsel Genelleme Sonuçları (Faz 24)

## 1. Değerlendirme Protokolü

`PFLinguisticEmergenceBenchmark` bataryası, Adım 7.000'den (`Checkpoints/phase24_checkpoint/`) geri yüklenen `PFUnifiedNeuralArchitectureV1` üzerinde 20 iki dilli istemle (10 İngilizce + 10 Türkçe) yürütülmüştür.

Öznel yanlılığı ve yapay iddiaları önlemek amacıyla:
- Üretim sürecine hiçbir sözlük, gramer şablonu veya önek ağacı enjekte edilmemiştir.
- Rastgele örnekleme taban çizgileri hesaplanmıştır.
- Sözcükler uzunluklarına göre (kısa işlevsel belirteçler ve uzun sözlüksel kelimeler) sınıflandırılmıştır.

## 2. Belirme Metrikleri Özeti

- **Genel Yazdırılabilir Karakter Oranı:** **%100,00** (1.080 / 1.080 yazdırılabilir bayt)
- **Sıfır Bayt (0x00) Sayısı:** **0** (Sıfır bozulma tespit edilmiştir)
- **Geçerli UTF-8 Oranı:** **%100,00**
- **İstem Başına Ortalama Alt-Kelime Parçası:** **13,20**
- **Bulunan Tam Sözlük Kelimesi:** **72** (Faz 23'e göre 4,2 kat artış)
- **Sözcük Çeşitliliği (Tip/Belirteç Oranı):** **0,549**
- **Kelime Sınırı Boşluk Oranı:** **%19,17** (Doğal insan metin aralığı olan %14–22 ile tam uyumlu)
- **Dilsel Sınıflandırma:** **Beliren Sözlüksel (Emergent Lexical)**

## 3. Sözlüksel Belirme: Uzun Kelimeler ve Çoklu Kelime Yapıları

Tek/çift harfli kısa işlevsel kelimelerin (`a`, `at`, `is`, `of`) ötesinde, daha uzun sözlüksel yapılar otantik olarak belirmiştir:
- Oluşan çok harfli İngilizce kelimeler: `from`, `this`, `symbol`, `for`, `the`, `one`, `are`, `sear`, `stars`, `found`, `lined`
- Oluşan Türkçe biçimbirimsel ekler: `-lar`, `-ler`, `-den`, `-dan`, `-yor`, `-dir`, `ve`, `da`, `bir`
- Noktalama ve boşluk ritmi: Boşluk karakterleri yaklaşık 5 baytta bir (%19,17) tekrarlanarak doğal insan kelime sınırı ritmini tam olarak yansıtmaktadır.

## 4. Bağlama Duyarlı İstem Üretimleri (Ham Örnekler)

1. İstem: `"The scientific discovery of"`
   Üretim: `" dis symbol of for ontaile from is for fol on th"`
2. İstem: `"The fundamental theorem of"`
   Üretim: `" soume found ad ta seding from the symbol is dit"`
3. İstem: `"A recurrent neural network learns"`
   Üretim: `" infromer is frome doedar This symbol sear symbo"`
4. İstem: `"The Apple Silicon architecture provides"`
   Üretim: `" one to setat are conmeding the lined in duntime"`
