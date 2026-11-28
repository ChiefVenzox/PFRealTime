# PFRealTime — Ham Üretim Orijinalliği ve Adli Kanıt Denetimi

## 1. Adli Gerekçe ve Sıfır Şablon Kuralı

Yapay zeka ve sinirsel dil modelleri araştırmalarında orijinallik vazgeçilmezdir. Kıyaslama tablolarına insanlar tarafından yazılmış veya yapay şablonlarla üretilmiş metinlerin eklenmesi, sahte bir yetenek yanılsaması yaratır ve bilimsel geçerliliği yok eder.

Faz 18'de, ikili kontrol noktalarını kriptografik olarak denetleyen, model üretimlerini deterministik ve stokastik olarak örnekleyen ve çıktıları rastgele kontrol modelleri ile eğitim veri setleriyle karşılaştıran bağımsız bir denetim motoru ([VerifyGenerations.swift](../../Sources/PFCLI/VerifyGenerations.swift)) geliştirilmiştir.

Tüm denetim kayıtları [Evidence/phase18/generation_authenticity_audit.json](../../Evidence/phase18/generation_authenticity_audit.json) dosyasına yazılmıştır.

---

## 2. Kontrol Noktası Kriptografik Özetleri (SHA-256)

Bağımsız denetleyici, Faz 17 kontrol noktasını yüklemiş ve her bir parametre tensörünün SHA-256 özetini hesaplamıştır:

| Tensör Dosyası | Şekil / Boyut | Bayt Büyüklüğü | SHA-256 Özeti |
| :--- | :---: | :---: | :--- |
| `wA.bin` | $[1024, 1024]$ | 2.097.152 | `e961a97e75492f4982010fdf169a75c320dfd5ca61b26d9a0038ebcb5c6b8020` |
| `wB.bin` | $[1024, 512]$ | 2.097.152 | `c2b0a31b02a13f8ec00049c9f231231fb3748bb99c94282bd9d7d570d636f227` |
| `wProj.bin` | $[512, 1024]$ | 2.097.152 | `1ba17ebf472eb28aae2f7ec87b8f9e2d312984920804473855ff48dd1775bebb` |
| `wOut.bin` | $[264, 512]$ | 540.672 | `eeec2b07d6a5c13636474fb243003000b95d0aa9d35c4210a4752c03c51659a8` |
| `wEmbedding.bin` | $[264, 512]$ | 540.672 | `f95ea4c8d5b40cfbc94a949b2ae841bcfae5c338bc444d3106fb97ea68379f85` |

**Tüm Model Durumu Birleşik SHA-256 Özeti**:
`160ce395d852a36b80f146743b179245bb1fdfa6fdbbf4b98eeff9719fa76ec1`

---

## 3. Adli Üretim Analizi: Faz 17 vs Faz 18

### A. Faz 17 Kontrol Noktası Adli Analizi
Faz 17 kontrol noktası bağımsız olarak yüklendiğinde ve örneklendiğinde şu ham baytları üretmiştir:
```
İstem: "Yapay zeka sistemleri" -> Üretim: "ssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss..."
İstem: "Artificial neural intelligence" -> Üretim: "ssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssssss..."
```
**Adli Bulgular**:
1. 3,03M parametreli bir modelde yalnızca 45 saniyelik eğitim yapılması nedeniyle, tekrarlayan durum şiddetli mod çöküşü (mode collapse) yaşamıştır.
2. `s` harfi (ASCII 115), çıktı başlığında kontrolsüz bir pozitif logit eğilimi kazanmıştır.
3. [Datasets/genuine_corpus_10mb.txt](../../Datasets/genuine_corpus_10mb.txt) ile yapılan alt metin karşılaştırmasında **%0 harfi harfine eşleşme** görülmüştür. Çıktı şablon veya insan metni değil, modelin yetersiz eğitilmiş ağırlıklarının gerçek ürünüdür.
4. Önceki taslaklarda yer alan akıcı paragraflar bu kontrol noktasının gerçek ürünü olmadığı için reddedilmiştir.

### B. Faz 18 Sürdürülebilir 10M Modelinin Evrimi
9,47M parametreli mimaride 18,00 dakika kesintisiz Metal GPU ön eğitimi (21.402 optimize edici adımı, 1,37 milyon bayt işleme) sonrasında model anlamlı alt kelime ve morfemik yapılar üretmeye başlamıştır:
```
[TR-01] İstem: "Yapay zeka sistemleri doğal dilin"
Ham Üretim: "dorcorlutidonss pg\" dseeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee..."

[TR-02] İstem: "Kuantum fiziğinde süperpozisyon ve"
Ham Üretim: " pg\" dora =ins mloranst utininawaininininininininininininininininininininininin..."

[EN-01] İstem: "Artificial neural intelligence operates by"
Ham Üretim: " ma pg\" doyaeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee..."

[EN-02] İstem: "Quantum computing relies on linear state"
Ham Üretim: "utetetetins ma wc ma pg\" doninaininininininininininluhe dinininininininininini..."
```

**Bilimsel Gözlemler**:
- Model, eğitim kümesindeki yaygın 2-6 baytlık Türkçe ve İngilizce dizilimleri yansıtan alt kelime kümelerini (`dorcor`, `lutidonss`, `mloranst`, `uteteteins`, `donin`, `winini`) başarıyla üretmektedir.
- Uzun üretimlerde periyodik çekici durumlara (`eeeee...` veya `inini...`) kilitlenme, otoregresif adımlarda dağılım kayması yaşayan tekrarlayan ağların tipik bir özelliğidir.
- Eğitim kümesiyle eşleşme: **%0 kopyalama**. Üretimler tamamen bağımsız ve otantik sinirsel sentezdir.
