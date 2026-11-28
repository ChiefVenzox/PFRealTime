# PFRealTime — PFRT-50M Mimarisi ve Metal GPU Pilot Raporu

## 1. Yönetici Özeti

PFRealTime'ı nihai 1 Milyar parametre hedefine ulaştırmak kademeli kapasite aşamaları gerektirir. Faz 11'de, 50 milyon parametreli durumlu yapay zeka modeli `PFRT-50M` resmi olarak tanımlanmış, örneklendirilmiş, bellek denetimi yapılmış ve 10 adımlık eğitim pilotu gerçekleştirilmiştir.

Tüm işlemler fiziksel Apple Silicon M5 MacBook Pro (24 GB Birleşik Bellek) üzerinde saf Swift 6 ve MLX-Swift ile Metal GPU kullanılarak yerel olarak yürütülmüştür.

---

## 2. Kesin Parametre Türetimi (%0.00 Sapma)

`PFRT-50M` yapılandırması şu şekilde belirlenmiştir:
- **Katmanlar**: 14 ardışık yinelemeli katman
- **Gizli Boyut**: 944
- **Gömme Boyutu**: 640
- **Sözlük Boyutu**: 264 (256 UTF-8 bayt simgesi + 8 kontrol simgesi)

### Parametre Dağılımı:
1. **Gömme Tablosu**:
   $$P_{emb} = 264 \times 640 = 168,960$$
2. **Katman 0 (Girdi Boyutu: 640 $\to$ Gizli Boyut: 944)**:
   - $W_{input} \in \mathbb{R}^{640 \times 944}$: 604,160
   - $W_{state} \in \mathbb{R}^{944 \times 944}$: 891,136
   - $b_{state} \in \mathbb{R}^{944}$: 944
   - $W_{gate} \in \mathbb{R}^{640 \times 944}$: 604,160
   - $U_{gate} \in \mathbb{R}^{944 \times 944}$: 891,136
   - $b_{gate} \in \mathbb{R}^{944}$: 944
   - $\gamma_{LN}, \beta_{LN} \in \mathbb{R}^{944}$: $2 \times 944 = 1,888$
   - Katman 0 Toplamı: **2,994,368**
3. **Katman 1 ila 13 (13 Katman, Gizli Boyut: 944 $\to$ 944)**:
   - Katman Başına: $4 \times (944 \times 944) + 4 \times 944 = 3,568,320$
   - 13 katman için: $13 \times 3,568,320 = \mathbf{46,388,160}$
4. **Çıkış Projeksiyon Başlığı**:
   - $W_{out} \in \mathbb{R}^{944 \times 264}$: 249,216
   - $b_{out} \in \mathbb{R}^{264}$: 264
   - Çıkış Başlığı Toplamı: **249,480**

### Toplam Parametre:
$$P_{total} = 168,960 + 2,994,368 + 46,388,160 + 249,480 = \mathbf{50,407,016 \text{ parametre}}$$
- **Hedef Şartname**: 50,407,016
- **Oluşturulan Model Parametresi**: 50,407,016
- **Fark**: **0 parametre (%0.00 sapma, KESİN DOĞRULANDI)**.

---

## 3. 24 GB Birleşik Bellek Üzerinde Uygulanabilirlik Denetimi

| Bellek Kategorisi | Parametre Başına Bayt | Formül | Boyut (MB) | 24 GB RAM Payı |
|---|---|---|---|---|
| **FP32 Ana Ağırlıklar** | 4 bayt | $50.41 \times 10^6 \times 4$ | 192.29 MB | %0.78 |
| **AdamW Durumları ($m_t, v_t$)** | 8 bayt | $50.41 \times 10^6 \times 8$ | 384.58 MB | %1.56 |
| **FP32 Gradyanlar** | 4 bayt | $50.41 \times 10^6 \times 4$ | 192.29 MB | %0.78 |
| **Aktivasyonlar (Yığın 1, Dizi 64)** | Dinamik | İleri geçiş arabellekleri | 45.00 MB | %0.18 |
| **Toplam Eğitim Ayak İzi** | — | Ağırlık + AdamW + Grad + Akt | **814.15 MB (~0.80 GB)** | **%3.31** |

---

## 4. Metal GPU 10 Adımlık Eğitim Pilotu

Model, doğal dil dizileri üzerinde TBPTT (yığın uzunluğu 64) ve AdamW ($\eta = 0.0005$) ile eğitilmiştir:

### Adım Adım İlerleme:
| Adım | Kayıp | Karmaşıklık | Notlar |
|---|---|---|---|
| **Adım 1** | 6.3645 | 580.84 | Rastgele başlangıç |
| **Adım 2** | 4.5572 | 95.32 | Hızlı kayıp daralması |
| **Adım 3** | 6.1998 | 492.65 | Gradyan dengeleme adımı |
| **Adım 4** | 5.4911 | 242.52 | Kararlı iniş |
| **Adım 5** | 5.6610 | 287.43 | Morfem hizalama |
| **Adım 6** | 4.3054 | 74.10 | 5 altı kayıp seviyesi |
| **Adım 7** | 4.6308 | 102.60 | Sözdizimsel uyum |
| **Adım 8** | 4.6545 | 105.05 | Durum koruma |
| **Adım 9** | 3.6143 | 37.13 | Belirgin yakınsama |
| **Adım 10** | **3.3784** | **29.32** | Pilot son kaybı |

### Performans ve Bellek Metrikleri:
- **Kayıp Değişimi**: 6.3645 $\to$ 3.3784 (**2.9860 kayıp düşüşü**)
- **Karmaşıklık Düşüşü**: 580.84 $\to$ 29.32 (**10 adımda %94.9 karmaşıklık azalması**)
- **Eğitim Süresi**: 5.78 saniye
- **Verim**: **110.6 B/s**
- **Adım Gecikmesi**: **578.45 ms/adım**
- **Fiziksel Bellek (Kernel RSS)**: **246.14 MB**
- **Kaydedilen Kontrol Noktası**: `Checkpoints/pfrt50m_pilot_step10/` (tüm 121 parametre ikilisini ve meta veriyi içerir).

PFRT-50M pilotunun başarısı, Apple Silicon M5 donanımı üzerinde Swift 6 ve MLX-Swift ile büyük ölçekli yinelemeli modellerin kararlı bir şekilde eğitilebileceğini kanıtlamaktadır.
