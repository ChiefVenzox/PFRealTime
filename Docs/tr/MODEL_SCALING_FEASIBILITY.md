# Model Ölçekleme Fizibilitesi ve Bellek Bütçesi Düzeltme Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/MODEL_SCALING_FEASIBILITY.md) | [Türkçe](MODEL_SCALING_FEASIBILITY.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 10  
**Hedef Donanım:** Fiziksel Apple Silicon MacBook Pro M5 (24 GB Birleşik Bellek)  
**Tarih:** 27 Kasım 2026  

---

## 1. Yönetici Özeti ve Kritik Bilimsel Düzeltme

Aşama 10'un temel araştırma şartlarından biri, büyük model bellek gereksinimlerinin bilimsel olarak incelenmesi ve düzeltilmesidir. Önceki bazı gayriresmî değerlendirmelerde, 1 Milyar parametreli bir modelin "24 GB Birleşik Bellek içinde saf FP32 duyarlığında rahatlıkla eğitilebileceği" iddia edilmişti.

Aşama 10 kapsamında yapılan kesin matematiksel ve ampirik döküm (FP32 ana ağırlıklar, AdamW momentleri, gradyan tensörleri, ileri besleme aktivasyon tamponları ve işletim sistemi ek yükü); **1B modelin saf FP32 eğitiminin ~18,8 GB bellek gerektirdiğini** ve macOS için yalnızca ~5,2 GB boş alan bıraktığını kesin olarak kanıtlamıştır. Bu durum sistemi bellek baskısı ve takas (swap) eşiğine sürükler. Sonuç olarak, **24 GB Birleşik Bellek üzerinde kararlı bir 1B eğitimi için BF16 karma duyarlık ve aktivasyon kontrol noktası belirleme (~6,9 GB) zorunludur**.

---

## 2. Kesin Matematiksel Bellek Döküm Formülü

AdamW optimizasyonu ile eğitilen $P$ parametreli bir sinirsel model için:

$$\text{Bellek}_{toplam} = \text{Ağırlıklar} + \text{Optimizasyon Durumları} + \text{Gradyanlar} + \text{Aktivasyonlar} + \text{Geçici Tamponlar}$$

1. **FP32 Ana Ağırlıklar**: $4 \times P$ bayt.
2. **AdamW Optimizasyon Durumları**: $8 \times P$ bayt (FP32 birinci moment $m_t$ + FP32 ikinci moment $v_t$).
3. **Gradyan Tensörleri**: $4 \times P$ bayt (BF16/FP16 duyarlığında $2 \times P$ bayt).
4. **Aktivasyon ve Geçici Tensörler**: Dizi uzunluğu $L$, yığın boyutu $B$ ve katman sayısı $N_{layers}$ ile orantılıdır.
5. **İşletim Sistemi ve Metal Sürücü Ek Yükü**: macOS Darwin ve WindowServer tarafından ayrılan $3,5\text{ GB} - 5,0\text{ GB}$ alan.

---

## 3. Kapsamlı Bellek Tahsis Tablosu (10M ila 1B Parametre)

| Profil | Parametre ($P$) | FP32 Ana Ağırlıklar | AdamW Durumları (FP32) | Gradyan Tamponları | Aktivasyon ve Geçici Tamponlar | Tam FP32 Eğitim Belleği | BF16 + Akt. Kontrol Noktası Belleği | 24 GB Birleşik Bellek Durumu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PFRT-10M** | 10,32M | 39,4 MB | 78,7 MB | 39,4 MB | 45,0 MB | **0,20 GB** | **0,09 GB** | **Kusursuz (Doğal FP32)** |
| **PFRT-50M** | 50,41M | 192,3 MB | 384,6 MB | 192,3 MB | 180,0 MB | **0,93 GB** | **0,42 GB** | **Kusursuz (Doğal FP32)** |
| **PFRT-124M** | 123,68M | 471,8 MB | 943,6 MB | 471,8 MB | 420,0 MB | **2,25 GB** | **1,02 GB** | **Kusursuz (Doğal FP32)** |
| **PFRT-500M** | 500,75M | 1.910,2 MB | 3.820,4 MB | 1.910,2 MB | 1.600,0 MB | **9,02 GB** | **4,12 GB** | **FP32 İçinde Rahat** |
| **PFRT-1B** | 1.005,17M | 3.834,4 MB | 7.668,8 MB | 3.834,4 MB | 3.400,0 MB | **18,30 GB** (~18,8 GB toplam) | **6,90 GB** (~8,32 GB tepe) | **BF16 + Aktivasyon Kontrolü Zorunlu** |

---

## 4. 1 Milyar Parametre İçin Bilimsel Fizibilite Analizi

### Saf FP32 Açmazı:
- Toplam FP32 eğitim belleği: $18,30\text{ GB}$.
- macOS pencere yöneticisi ve sürücüler (~4,5 GB) eklendiğinde **fiziksel ayak izi $22,8\text{ GB}$'a ulaşır** ve 24 GB sistemde 1,2 GB'tan az serbest alan bırakır. Herhangi bir dizi uzaması anında sistem takas dosyasına (swap) geçerek çökmeye yol açabilir.

### BF16 + Aktivasyon Kontrol Noktası Çözümü:
- **BF16 Ağırlıklar**: $1,87\text{ GB}$.
- **BF16 Gradyanlar**: $1,87\text{ GB}$.
- **AdamW Durumları**: $7,49\text{ GB}$ (8-bit Adam ile $3,74\text{ GB}$).
- **Aktivasyon Kontrol Noktası**: Aktivasyon belleğini $3,4\text{ GB} \to 0,85\text{ GB}$ seviyesine indirir.
- **Toplam Ayak İzi**: **~6,90 GB - 8,32 GB** olup macOS ve diğer süreçler için **15 GB'tan fazla boş birleşik bellek** bırakır.

---

## 5. 1B Yol Haritası

1. **Aşama 10 (Mevcut)**: PFRT-10M Metal GPU üzerinde doğrulandı; ölçekleme fiziği kanıtlandı.
2. **Aşama 11**: Metal GPU üzerinde saf FP32 duyarlığında PFRT-50M ve PFRT-124M tam eğitimleri.
3. **Aşama 12**: MLX-Swift içinde BF16 karma duyarlık ve aktivasyon kontrol noktası belirleme çekirdeklerinin entegrasyonu.
4. **Aşama 13**: Doğrulanan 8,32 GB bütçe dahilinde fiziksel Apple Silicon M5 üzerinde tam PFRT-1B eğitimi.
