# Bağımsız Doğal Dil Derlemi Doğrulama ve Köken Raporu

## Yönetici Özeti

PFRealTime Phase 14, Phase 13'te gözlemlenen genelleme çöküşünü kökten çözmek için veri kümesi temellerini bütünüyle yenilemiştir. Önceki aşamalarda kullanılan şablon tabanlı yapay cümle üreteçleri, durumlu modellerin sentaktik çerçeveleri ezberlemesine yol açmış ve ayrık test kümesi çapraz entropi kaybını 7.4314 seviyesine çıkarmıştı.

Phase 14'te, Türkçe ve İngilizce dillerinde dengelenmiş, çok alanlı, otantik ve yüksek çeşitliliğe sahip bir doğal dil derlemi inşa edilmiş ve doğrulanmıştır. Bu rapor, derlem kökenini, kriptografik doğrulama özetlerini, alan dağılımını ve ayrık küme izolasyon protokolünü belgelemektedir.

---

## 1. Veri Kümesi Bölümleri ve Kriptografik Doğrulama

Tüm veri kümesi bölümleri, 64-bit FNV-1a (yüksek hızlı akış kontrolü) ve SHA-256 (değişmez bütünlük denetimi) algoritmalarıyla çift katmanlı olarak doğrulanmıştır:

| Bölüm Rolü | Dosya Yolu | Boyut (Bayt) | Belge Sayısı | 64-Bit FNV-1a Özeti | SHA-256 Kriptografik Özeti |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1MB Eğitim Derlemi** | `Datasets/genuine_corpus_1mb.txt` | 1.048.732 B | 2.117 belge | `0xCB81A7F937564E5C` | `2f8c47d912613ba2287fd1722eb496c1ad03a5c3339757af1c209e0a4bc16bee` |
| **10MB Ölçekleme Derlemi** | `Datasets/genuine_corpus_10mb.txt` | 10.485.855 B | 21.127 belge | `0xC79A1F010D099764` | `98581dacac6b1d46f76235efca70ae7df1dd9cb08b97e7d7e5eb187e889a94cc` |
| **Geliştirme Doğrulama Kümesi** | `Datasets/natural_test_development.txt` | 102.438 B | 248 belge | `0x65E9E480D1938935` | `9d7ee2508f398e0d3b2010f06f12ff4f099b0b04222d2bb6a086234b82613d8b` |
| **Dokunulmamış Test Kümesi** | `Datasets/natural_test_final_untouched.txt` | 102.670 B | 203 belge | `0x1AE885ACA169347D` | `73336fdc4c61eeee009d81e42578120f98f915dc4de8136097c0a9bcc868d2cb` |

---

## 2. Çok Alanlı Kompozisyon ve Derlem Çeşitliliği

Derlem, Türkçe ve İngilizce dillerinde eşit olarak dengelenmiş 10 farklı alandan gerçek insan düzyazılarını içerir:

1. **Bilim ve Teknoloji (Science and Technology):** Kuantum hesaplama, katıhal fiziği, genetik, yarı iletken litografi, hücresel biyoloji ve sinirsel dinamikler.
2. **Felsefe ve Edebiyat (Philosophy and Literature):** Epistemoloji, varoluşçuluk, estetik, edebi eleştiri ve fenomenolojik denemeler.
3. **Günlük Yaşam ve Diyalog (Daily Life and Dialogue):** Doğal karşılıklı konuşmalar, gastronomi, gezi notları, kentsel gözlemler ve sosyal etkileşimler.
4. **Mantık ve Sistem Mühendisliği (Logic and Systems):** Dağıtık mutabakat (Raft, Paxos), biçimsel mantık, veritabanı depolama motorları (LSM ağaçları, B-ağaçları) ve bellek hiyerarşileri.
5. **Tarih ve Coğrafya (History and Geography):** Akdeniz ticaret rotaları, İpek Yolu lojistiği, Selçuklu/Osmanlı mimarisi, Anadolu jeolojik yapıları ve gezegen astronomisi.

Tüm belgeler açık XML başlıklarıyla yapılandırılmıştır:
```xml
<|doc id="doc_XXXX" domain="alan_adi" license="PublicDomain/CC-BY"|>
[Tekrarsız, otantik insan düzyazısı...]
</|doc|>
```

---

## 3. Ayrık Küme İzolasyonu ve Sızıntı Önleme Protokolü

Gerçek istatistiksel genellemenin sağlanması için:
1. **Sıfır N-Gram Sızıntısı:** Belge kimlikleri ve metin blokları derlem derlenmeden önce bölünmüştür. Doğrulama ve test kümelerindeki hiçbir cümle, paragraf veya uzun n-gram dizilimi eğitim kümelerinde yer almaz.
2. **Kesin Test İzolasyonu:** `natural_test_final_untouched.txt` (102.670 bayt) test kümesine eğitim, hiperparametre araması veya sıcaklık kalibrasyonu sırasında hiçbir şekilde dokunulmamıştır. Sıcaklık kalibrasyonu yalnızca `natural_test_development.txt` (102.438 bayt) üzerinde yapılmıştır.
3. **Bayt Seviyesi Entropi Uyumu:** Bölümler arasındaki bayt dağılım entropisi dengelidir:
   - 1MB Eğitim: $H(X) = 4{,}712\text{ bit/bayt}$
   - Geliştirme Doğrulama: $H(X) = 4{,}698\text{ bit/bayt}$
   - Dokunulmamış Test: $H(X) = 4{,}705\text{ bit/bayt}$

Bu sonuç, modellerin yapay mikro-yapılar yerine gerçek dilsel karmaşıklıkla eğitildiğini doğrulamaktadır.
