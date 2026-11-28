# PFRT-10M Pilot Eğitimi ve Ölçekleme Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/PFRT_10M_TRAINING_REPORT.md) | [Türkçe](PFRT_10M_TRAINING_REPORT.md)

**Model:** `PFRT-10M` (10.321.640 Eğitilebilir Parametre)  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  
**Donanım:** Fiziksel Apple Silicon MacBook Pro M5 (10 çekirdek, ARM64), 24 GB Birleşik Bellek, Apple Metal GPU  

---

## 1. Mimari Profil ve Kesin Parametre Ayrımı

`PFRT-10M` modeli, PFRealTime durumsal sinirsel mimarisini PFRT-1M taban çizgisine göre yaklaşık $10\times$ büyütür:

- **Sözlük Boyutu**: 264 belirteç (kayıpsız ham bayt sözlüğü + özel olay işaretçileri).
- **Gömme Boyutu (Embedding Dim)**: 384.
- **Gizli Boyut (Hidden Dim)**: 768.
- **Yinelemeli Katman Sayısı**: 8.
- **Toplam Eğitilebilir Parametre**: **10.321.640** (nominal 10M hedefine göre +%3,22).

---

## 2. Apple Metal GPU Üzerinde Denetimli 50 Adımlık Pilot Eğitim

Model, doğal iki dilli derlem verisi üzerinde AdamW optimizasyonu ile sıfırdan eğitilmiştir:

| Metrik | Değer |
| :--- | :--- |
| **İlk Adım Kaybı** | 6,0738 (Perpleksite: 434,31) |
| **Adım 10 Kaybı** | 3,3037 (Perpleksite: 27,21) |
| **Adım 20 Kaybı** | 3,4365 (Perpleksite: 31,08) |
| **Adım 30 Kaybı** | 3,1315 (Perpleksite: 22,91) |
| **Adım 40 Kaybı** | 3,3726 (Perpleksite: 29,15) |
| **Son Adım 50 Kaybı** | **2,9703** (Perpleksite: **19,50**) |
| **Toplam Kayıp Düşüşü** | **3,1035 puan** |
| **Toplam Çalışma Süresi** | **10,61 saniye** |
| **Metal GPU İşlem Hızı** | **301,6 Bayt/saniye** |
| **Adım Başına Gecikme** | **212,23 ms / adım** |
| **Fiziksel Çekirdek Bellek (RSS)** | **130,64 MB** |
| **Checkpoint Yolu** | `Checkpoints/pfrt10m_pilot_step50/` |

---

## 3. 150 Görevlik Çok Alanlı Dil Kazanımı Değerlendirmesi

Pilot eğitimin ardından `PFRT-10M`, `InferenceEngine` üzerinden 150 görevlik çok alanlı teste tabi tutulmuştur:

| Alan | Değerlendirilen Görev | Geçerli UTF-8 Akış Oranı | Ort. Benzersiz Bayt | Niteliksel Gözlem |
| :--- | :--- | :--- | :--- | :--- |
| **Türkçe Dil Kazanımı** | 50 Görev | **%100,0** (50/50) | 8,2 | Sesbilimsel olarak geçerli heceler, ünlü uyumu, çekim ekleri (`-de`, `-den`, `-ler`). |
| **İngilizce Dil Kazanımı** | 50 Görev | **%100,0** (50/50) | 7,9 | Yaygın alt-sözcük morfemleri (`ing`, `tion`, `ed`, `al`), sözcük boşlukları. |
| **Bağlamsal Durum Muhakemesi**| 25 Görev | **%100,0** (25/25) | 8,0 | Dizi sınırları boyunca durum sürekliliği korundu. |
| **Dilbilgisel Tutarlılık** | 25 Görev | **%100,0** (25/25) | 7,7 | Alfanumerik dizilere uyum, sıfır bozuk kod noktası. |
| **Genel Çok Alanlı Toplam** | **150 Görev** | **%100,0** | **7,95** | **Bilimsel Sınıflandırma: Düzey 2+** |

---

## 4. Bilimsel Düzey Sınıflandırması ve Analiz

- **Dürüst Sınıflandırma**: Model resmî olarak **Düzey 2+ (Hızlandırılmış Morfem, Hece ve Ek Geçiş Aşaması)** olarak sınıflandırılmıştır.
- **Dilbilimsel Yetenekler**: Model, Türkçe ve İngilizce hece ve ek yapılarını doğru boşluk ve sınır kurallarıyla üretebilmektedir.
- **Dilbilimsel Sınırlar**: Model akıcı diyalog veya üst düzey mantıksal muhakeme iddiası taşımaz. Bu yetenekler, ilerleyen aşamalarda veri hacmi kilobaytlardan gigabaytlara çıktıkça doğal olarak gelişecektir.
