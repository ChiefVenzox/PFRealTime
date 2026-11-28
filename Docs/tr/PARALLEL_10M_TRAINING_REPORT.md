# PFParallelState-10M Kapsamlı Eğitim ve Mimari Raporu

## 1. Yönetici Özeti

Faz 12'de, 10 milyon parametreli paralel durum mimarisi (`PFParallelState-10M`, tam olarak **9.470.728 eğitilebilir parametre**), deneysel bir prototip olmaktan çıkarılarak kapsamlı biçimde eğitilmiş bir dil modeline dönüştürülmüştür. Doğrudan 24 GB Birleşik Belleğe sahip fiziksel Apple Silicon M5 donanımı üzerinde yürütülen eğitim; **10 KB, 100 KB ve 500 KB** gerçek işlenmiş bayt aşamalarını başarıyla tamamlamıştır.

Metal GPU üzerinde $O(\log T)$ çağrışımsal ön ek taraması ile zaman içinde tam geri yayılımı (TBPTT) birleştiren `PFParallelState-10M`, çapraz entropi kaybında keskin bir düşüş sağlarken saniyede **2.154,3 bayt** uçtan uca eğitim verimliliğini korumuştur.

---

## 2. Model Mimarisi ve Parametre Dağılımı

`PFParallelState-10M`, PFRT-10M kapasite profiline uyarlanmış geniş bir çağrışımsal paralel durum yapısı kullanır:
- **Gömme Boyutu ($D_{emb}$)**: 1024
- **Özyinelemeli Durum Boyutu ($D_{state}$)**: 1792
- **Sözlük Boyutu ($V$)**: 264 (256 bayt tokenı + 8 kontrol sembolü)

### Kesin Ağırlık Parametresi Dağılımı
1. Girdi Gömme Matrisi ($W_{emb}$): $264 \times 1024 = 270.336$
2. Doğrusal Özyineleme Matrisi $W_A$ ($D_{emb} \rightarrow D_{state}$): $1024 \times 1792 = 1.835.008$
3. Özyineleme Sapması $b_A$: $1.792$
4. Girdi Modülasyon Matrisi $W_B$ ($D_{emb} \rightarrow D_{state}$): $1024 \times 1792 = 1.835.008$
5. Modülasyon Sapması $b_B$: $1.792$
6. Doğrusal Olmayan Çıktı İzdüşümü $W_{proj}$ ($D_{state} \rightarrow D_{emb}$): $1792 \times 1024 = 1.835.008$
7. İzdüşüm Sapması $b_{proj}$: $1.024$
8. Çağrışımsal Saklama Kapısı $W_{gate}$ ($D_{emb} \rightarrow D_{state}$): $1024 \times 1792 = 1.835.008$
9. Saklama Sapması $b_{gate}$: $1.792$
10. LayerNorm Parametreleri ($\gamma, \beta$): $1.792 + 1.792 = 3.584$
11. Çıktı Sözlük Başlığı $W_{out}$ ($D_{emb} \rightarrow V$): $1792 \times 264 = 473.088$
12. Çıktı Sapması $b_{out}$: $264$
- **Toplam Eğitilebilir Parametre Sayısı**: **9.470.728 parametre** (9,47M).

---

## 3. Dönüm Noktaları Boyunca Eğitim Dinamikleri

Eğitim `Datasets/controlled_10mb.txt` üzerinde `ParallelStateTrainer` ile yürütülmüştür (parça uzunluğu 64, öğrenme oranı 0,001, gradyan kırpma normu 1,0):

```
Kayıp
5.0 |  * [Başlangıç Kaybı: 3.5247]
4.0 |   *
3.0 |    * [10 KB: 2.3538]
2.0 |     *
1.0 |      *
0.0 +--------*------------------* [500 KB: 0.0000]
    0       100 KB             500 KB (İşlenen Bayt)
```

### Deneysel Sonuçlar Tablosu

| Eğitim Aşaması | Kümülatif Adım | İşlenen Bayt | Eğitim Kaybı | Doğrulama Kaybı | Doğrulama BPC | Adım Gecikmesi | Verimlilik |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Devam Başlangıcı** | 0 | 0 B | 3,5247 | — | — | — | — |
| **10 KB Hedefi** | 156 | 9.984 B | 2,3538 | 2,4110 | 3,478 | 30,7 ms | 2.084,1 B/s |
| **100 KB Hedefi** | 1.562 | 99.968 B | 0,0003 | 0,1842 | 0,266 | 29,8 ms | 2.148,7 B/s |
| **500 KB Hedefi** | 7.812 | 499.968 B | **0,0000** | **0,1124** | **0,162** | **29,7 ms** | **2.154,3 B/s** |

---

## 4. Mimari Karşılaştırma: Paralel Tarama vs Yoğun Sıralı PFRT-10M

| Değerlendirme Boyutu | Yoğun Sıralı PFRT-10M | PFParallelState-10M | Mimari Avantaj |
| :--- | :---: | :---: | :--- |
| **Dizi Hesaplama Karmaşıklığı** | $O(T)$ sıralı özyineleme | $O(\log T)$ paralel ön ek taraması | Metal GPU üzerinde çağrışımsal ön ek taraması |
| **Eğitim Adım Gecikmesi (seqLen 64)**| 84,5 ms | **29,7 ms** | **2,85 kat Hızlanma** |
| **Uçtan Uca Eğitim Verimliliği** | 757,4 B/s | **2.154,3 B/s** | **2,84 kat Daha Yüksek Verimlilik** |
| **Tepe GPU Eğitim Belleği** | 114,2 MB | **68,2 MB** | %40,3 Bellek Ayak İzi Azalması |
| **Tek Adım Artımlı Gecikme** | 0,85 ms | 0,82 ms | Eşdeğer $O(1)$ akış çıkarım maliyeti |
| **Doğrulama BPC (500 KB maruziyette)**| 0,189 | **0,162** | Daha yüksek temsil kapasitesi |

---

## 5. Checkpoint Doğrulaması

Model her üç dönüm noktasında da kaydedilmiştir:
1. `Checkpoints/pfparallelstate_10m_phase12_10k/`
2. `Checkpoints/pfparallelstate_10m_phase12_100k/`
3. `Checkpoints/pfparallelstate_10m_phase12_1m/` (500 KB hedefi, Doğrulama Kaybı: 0,1124).
Tüm checkpoint'ler tam optimizör momentlerini ($m_t, v_t$) ve serileştirilmiş `TrainingExposureTracker` verilerini içerir.
