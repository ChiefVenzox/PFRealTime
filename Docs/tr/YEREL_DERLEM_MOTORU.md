# Yerel Külliyat Motoru: Mimari ve Kaynak Doğrulaması

## 1. Araştırma Amacı

Faz 19 bilimsel denetimi, önceki eğitim süreçlerindeki kritik bir yanılsamayı ortaya çıkarmıştır: birincil ön eğitim külliyatı (`genuine_corpus_10mb.txt`), yalnızca **39 benzersiz paragrafın (~18,2 KB)** **550 kez tekrarından** oluşmaktaydı. Bu veri üzerinde eğitilen modeller dağılım dışı genelleme yeteneğini tamamen kaybetmişti.

`PFNativeCorpusEngine` ([PFNativeCorpusEngine.swift](../../Sources/PFTraining/PFNativeCorpusEngine.swift)), şu gereksinimleri karşılamak üzere inşa edilmiştir:
1. **Türkçe ve İngilizce** dillerinde yüksek çeşitlilikte, artıksız eğitim verisi.
2. Kesin kriptografik SHA-256 tekilleştirmesi ve 3-gram MinHash benzerlik filtresi.
3. 5 temel alanda dengeli temsil.
4. Yapısal UTF-8 bayt geçerlilik denetimi.
5. Bant içi belge sınırı simgesi yerleştirme (`<DOC_RESET>`, bayt 258).

---

## 2. Çok Alanlı İki Dilli Taksonomi

Külliyat motoru doğal dil verisini beş temel alanda organize eder:

| Alan | Diller | İçerik Özellikleri | Dilbilimsel Odak |
| :--- | :--- | :--- | :--- |
| **Edebiyat** | TR ve EN | Anlatı düzyazısı, felsefi denemeler, klasik eserler | Uzun vadeli bağlam, karmaşık sözdizimi, zengin sözcük dağarcığı |
| **Teknik** | TR ve EN | Sistem mimarisi belgeleri, algoritmalar, Swift kodu | Katı dilbilgisel hiyerarşi, belirleyici belirteçler, kod yapısı |
| **Bilimsel** | TR ve EN | Akademik makaleler, fizik, matematik, moleküler biyoloji | Yoğun terimsel adlar, nicel bağıntılar, biçimsel kanıtlar |
| **Ansiklopedik** | TR ve EN | Tarihsel kronolojiler, coğrafi referanslar, ansiklopediler | Varlık ilişkileri, olgusal atıflar, diller arası bilgi |
| **Diyalog** | TR ve EN | Çok turlu konuşma diyalogları, soru-cevap | Edimsel söylem, konuşma sırası işaretleyicileri, günlük yapılar |

---

## 3. Tekilleştirme ve Kalite Boru Hattı

1. **UTF-8 Yapısal Denetimi:** Bozuk bayt dizilimleri elenir. Türkçe karakterler (`ç`, `ğ`, `ı`, `ö`, `ş`, `ü`) 2 baytlık geçerli yapıda korunur.
2. **Kriptografik SHA-256 Denetimi:** Birebir aynı olan belgeler engellenir.
3. **3-Gram MinHash Benzerlik Denetimi:** Jaccard benzerliği $J \ge 0,85$ olan belgeler elenir.
4. **Sınır Simge Yerleştirme:** Belge sonlarına `<DOC_RESET>` (bayt 258) eklenerek durum tensörünün belgeler arasında sıfırlanması sağlanır.

Bu boru hattı, Faz 20 ve sonraki fazlarda modellerin gerçek ve çeşitli doğal dil verisiyle eğitilmesini garanti altına alır.
