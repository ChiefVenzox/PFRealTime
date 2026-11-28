# Doğal Korpus Kökeni, Kalite Filtreleme ve Veri Bölümleme Bütünlüğü

## Yönetici Özeti

Nöral temel modeller, genelleme ve temsil yeteneklerini doğrudan ön eğitimde kullanılan korpusun kalitesinden ve kökeninden alırlar. Faz 16 kapsamında PFRealTime, belge köken takibi, çok aşamalı tekilleştirme, temiz hedef ayrımı ve deterministik kriptografik bölümleme gerçekleştiren Swift-yerel bir korpus boru hattı (`Sources/PFTraining/CorpusPipeline.swift`) kurmuştur. Bu rapor, korpus manifestosunu (`Datasets/manifest_phase16.json`) ve Faz 16 ön eğitimini yöneten veri hijyeni standartlarını açıklamaktadır.

---

## 1. Köken Şeması ve İçe Aktarma Protokolü

Ön eğitim korpusuna dahil edilen her metin parçası, eksiksiz üstveri içeren bir `ProvenanceCorpusDocument` yapısıyla temsil edilir:

```swift
public struct ProvenanceCorpusDocument: Codable {
    public let id: UUID
    public let sourceTitle: String
    public let sourceURL: String
    public let language: String     // örn. "tr" veya "en"
    public let domain: String       // örn. "science", "physics", "mathematics"
    public let contentText: String
    public let sha256Fingerprint: String
}
```

Her bayt dizisinin değişmez bir kaynak bağlantısına ve alan kategorisine bağlanması sayesinde, sentetik kirlilikler engellenir ve yasal-bilimsel izlenebilirlik temin edilir.

---

## 2. Çok Aşamalı Kalite Filtreleme Boru Hattı

Ham metin akışları, ön eğitim havuzuna alınmadan önce üç otomatik denetim aşamasından geçer:

```
[Ham Metin Belge Akışı]
          |
          v
+-----------------------------------------------------------+
| Aşama 1: Yapısal ve Kodlama Doğrulaması                   |
|   - Katı UTF-8 bayt geçerliliği                           |
|   - Bayt uzunluğu sınırları (32 <= Uzunluk <= 10.000.000)  |
|   - Denetim karakterlerinin temizlenmesi                  |
+-----------------------------------------------------------+
          |
          v
+-----------------------------------------------------------+
| Aşama 2: Kriptografik Birebir Tekilleştirme               |
|   - Gövde metni üzerinden SHA-256 hesaplama               |
|   - Birebir kopyaların anında elenmesi                    |
+-----------------------------------------------------------+
          |
          v
+-----------------------------------------------------------+
| Aşama 3: Kayan Pencere Yakın Kopya Denetimi               |
|   - 5-gram token dilimleme                                |
|   - Jaccard benzerlik analizi: J(A, B) >= 0,85            |
|   - Yüksek örtüşmeli yinelenen metinlerin elenmesi        |
+-----------------------------------------------------------+
          |
          v
[Temiz Doğrulanmış Ön Eğitim Korpusu]
```

---

## 3. Temiz Hedef Ayrımı (Target Separation)

Geleneksel dil modelleme çalışmalarında sık rastlanan bir kusur, üstveri etiketlerinin (örneğin `<doc id="123">`, `Kaynak: Wikipedia` veya markdown başlıkları) kayıp fonksiyonundaki tahmin hedeflerine sızmasıdır.

`CorpusPipeline` mimarisinde üstveriler sadece denetim ve parçalama amacıyla kullanılır. Dışa aktarılan saf eğitim baytları bütünüyle doğal dildeki cümlelerden oluşur. `Phase16PretrainingTests.swift` ile doğrulandığı üzere, **hiçbir üstveri belirteci eğitim hedeflerine bulaşmaz**.

---

## 4. Kriptografik Bölümleme ve Manifesto Denetimi

Ayıklanan korpus, bayt indeksleri bazında üç kesişmeyen alt kümeye deterministik biçimde bölünür:
- **Eğitim Kümesi (%90)**: Stokastik gradyan inişi ve TBPTT optimizasyonunda kullanılır.
- **Doğrulama Kümesi (%5)**: Eğitim sırasında aşırı öğrenmeyi izlemek ve öğrenme oranını ayarlamak için kullanılır.
- **Test Kümesi (%5)**: Dokunulmaz olarak saklanır ve sadece ana kilometre taşlarında kıyaslama için okunur.

### Manifesto Özellikleri (`Datasets/manifest_phase16.json`):
- **Manifesto Kimliği**: `FB8C2E19-577F-4FE6-AD11-0055727ED93C`
- **Toplam Korpus Boyutu**: 1.048.732 bayt (~1,00 MB)
- **Veri Kümesi SHA-256**: `2f8c47d912613ba2287fd1722eb496c1ad03a5c3339757af1c209e0a4bc16bee`
- **Benzersiz Bayt Dağılımı**: 91 / 256 sözlük elemanı
- **Eğitim Aralığı**: `0 ..< 943858` bayt (943.858 bayt)
- **Doğrulama Aralığı**: `943858 ..< 996295` bayt (52.437 bayt)
- **Test Aralığı**: `996295 ..< 1048732` bayt (52.437 bayt)
- **Doğrulanan Bağlantı**: [Datasets/manifest_phase16.json](../../Datasets/manifest_phase16.json)
