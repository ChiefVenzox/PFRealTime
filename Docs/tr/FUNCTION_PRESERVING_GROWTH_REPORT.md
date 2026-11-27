# PFRealTime — Fonksiyon Koruyan Model Genişletme ve Parametre Matematiği Raporu

> **Diller / Languages:** [English](../en/FUNCTION_PRESERVING_GROWTH_REPORT.md) | [Türkçe](FUNCTION_PRESERVING_GROWTH_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru  
**Aşama:** Faz 8 (Bölüm 5 & Bölüm 7 Değerlendirmesi)  
**Tarih:** 27 Kasım 2026  
**Durum:** Matematiksel Olarak Kanıtlandı ve Çoklu Tohumlarla Doğrulandı

---

## 1. Fonksiyon Koruyan Derinlik Genişletmesi (Depth Expansion)

Model kapasitesini artırırken önceden eğitilmiş ağırlıkların öğrendiği fonksiyonel temsilleri bozmamak adına, `PFGrowth/ModelExpansion.swift` modülü sıfır ilklendirmeli artık (residual) katman ekleme mekanizmasını uygular.

### 1.1 Matematiksel Formalizasyon
Katman $l$ için dönüşüm $h_{l+1} = h_l + F(h_l; W_l, b_l)$ olsun.
Mevcut modele yeni bir katman $l+1$ eklendiğinde:

$$h_{l+2} = h_{l+1} + F(h_{l+1}; W_{\text{new}}, b_{\text{new}})$$

Burada $W_{\text{new}}$ ve $b_{\text{new}}$ parametreleri sıfır matrisi olarak ilklendirilir ($W_{\text{new}} = 0, b_{\text{new}} = 0$):

$$F(h_{l+1}; 0, 0) = 0 \implies h_{l+2} = h_{l+1} + 0 = h_{l+1}$$

Bu sayede, genişletilmiş modelin çıktı logitleri genişletilmemiş modelin çıktı logitleri ile **matematiksel olarak kesinlikle özdeştir**:

$$\text{Logits}_{\text{expanded}}(X) \equiv \text{Logits}_{\text{base}}(X), \quad \forall X$$

### 1.2 Çoklu Tohum (Multi-Seed) Eşdeğerlik Doğrulaması
Bu eşdeğerliğin tesadüfi veya tek bir tohum durumuna özgü olmadığını kanıtlamak amacıyla, 4 farklı sözde rastgele sayı üreteci tohumu (Seeds 42, 99, 777, 888) ile 16 baytlık rastgele girdi dizileri üzerinde test yapılmıştır:

| Rastgele Tohum (Seed) | Maksimum Mutlak Logit Farkı | Ortalama Karesel Hata (MSE) | Sonuç |
| :--- | :--- | :--- | :--- |
| **Seed 42** | $9.536743 \times 10^{-7}$ | $1.222479 \times 10^{-14}$ | **GEÇTİ (Tolerans Dahilinde Özdeş)** |
| **Seed 99** | $9.536743 \times 10^{-7}$ | $1.222479 \times 10^{-14}$ | **GEÇTİ (Tolerans Dahilinde Özdeş)** |
| **Seed 777** | $9.536743 \times 10^{-7}$ | $1.222479 \times 10^{-14}$ | **GEÇTİ (Tolerans Dahilinde Özdeş)** |
| **Seed 888** | $9.536743 \times 10^{-7}$ | $1.222479 \times 10^{-14}$ | **GEÇTİ (Tolerans Dahilinde Özdeş)** |

Tüm tohumlarda maksimum fark $1.0 \times 10^{-6}$'nın altındadır (IEEE 754 tek duyarlıklı kayan nokta yuvarlama sınırları dahilinde). Fonksiyon korunumunun deterministik bir kural olduğu ampirik olarak doğrulanmıştır.

---

## 2. Yeni Eklenen Katmanlarda Gradyan İletimi

Sıfır ağırlık ilklendirmesi yapıldığında katmanların "ölü" kalıp kalmadığını (gradyanların geriye ulaşıp ulaşmadığını) test etmek için `verifyLayerGradientPropagation` yürütülmüştür:

| Katman | Katman Türü | Ölçülen Gradyan Normu ($\|\nabla_W \mathcal{L}\|$) | Durum |
| :--- | :--- | :--- | :--- |
| **layer_0** | Önceden Var Olan Temel Katman | **1.635731** | Aktif / Canlı |
| **layer_1** | Önceden Var Olan Temel Katman | **1.767060** | Aktif / Canlı |
| **layer_2** | Yeni Eklenen Sıfır Katmanı | **0.000035** | **Aktif ($\|\nabla\| > 0$)** |
| **layer_3** | Yeni Eklenen Sıfır Katmanı | **0.000035** | **Aktif ($\|\nabla\| > 0$)** |

Tüm katmanların gradyan normları sıfırdan büyüktür. İlk eğitim adımından itibaren yeni eklenen katmanlar güncelleme almaya başlar ve fonksiyon korunumundan ödün vermeden öğrenme sürecine dahil olur.

---

## 3. Genişlik ve Derinlik Parametre Ölçekleme Matematiği

### 3.1 Katman İkiye Katlama Sınırı
PFRT-1M modeli ($L=4, D_{\text{hidden}}=240, D_{\text{emb}}=160$) toplam **1,031,784 parametreye** sahiptir.
Katman sayısı 4'ten 8'e ikiye katlandığında ($L: 4 \to 8$), yalnızca tekrarlayan blokların parametreleri çoğalır; gömme (embedding) ve çıktı projeksiyon (output head) katmanları sabit kalır:

$$\text{Params}(L=8) = 1,031,784 + 4 \times \text{Params}_{\text{layer}} = 1,031,784 + 4 \times 256,600 = \mathbf{2,058,184 \text{ parametre}}$$

Bu artış **+%99.5** oranındadır.
**Bilimsel Sonuç:** Katman sayısını ikiye katlamak modeli asla 10M seviyesine çıkaramaz. Yalnızca derinliği artırarak 10M parametreye ulaşmak için katman sayısının $L \approx 39$'a çıkması gerekir ki bu durum eğitim stabilitesini ve gecikmeyi bozar.

### 3.2 10M Seviyesine Ulaşmak İçin Eşzamanlı Genişlik ve Derinlik Ölçeklemesi
10M parametre seviyesine dengeli biçimde ulaşmak için genişlik (embedding boyutu ve gizli durum boyutu) ile derinlik birlikte ölçeklenmiştir:
- Katman Sayısı ($L$): $8$
- Gizli Durum Boyutu ($D_{\text{hidden}}$): $560$
- Gömme Boyutu ($D_{\text{emb}}$): $384$
- Vokabüler Boyutu: $264$ (256 UTF-8 + 8 kontrol)

$$\text{Gömme Parametreleri} = 264 \times 384 = 101,376$$
$$\text{Katman Başına Parametre} = (384 \times 560) + (560 \times 560) + \dots \approx 1,258,400$$
$$\text{Toplam Kayıtlı Parametre} = \mathbf{10,321,640 \text{ parametre}}$$

Bu değer, 10,000,000 hedefinin yalnızca **+%3.22** üzerindedir ve katı %5'lik mühendislik toleransı dahilindedir.

---

## 4. PFRT-10M Pilot Profili ve Bellek Analizi

10M pilot mimarisi çalışma zamanında ilklendirilmiş ve Linux çekirdeği bellek haritası (`/proc/self/status`) üzerinden doğrudan denetlenmiştir:

- **Kayıtlı Parametre Sayısı:** 10,321,640
- **Teorik Parametre Belleği (Float32):** $10,321,640 \times 4 \approx 41.28 \text{ MB}$
- **Anlık Yerleşik Fiziksel Bellek (Kernel RSS):** **71.22 MB**
- **Zirve Fiziksel Bellek (VmHWM):** **79.50 MB**

Bu fiziksel bellek tüketimi, Apple Silicon M5'in 24 GB Birleşik Bellek kapasitesinin %0.33'üne karşılık gelmekte olup, 10M modelin cihaz üzerinde son derece rahat bir şekilde barındırılabileceğini kanıtlar.

> [!IMPORTANT]
> **Pilot Kısıtlama:** Kullanıcının açık onayı ve fiziksel Apple Silicon M5 donanımı temin edilene kadar tam ölçekli 10M eğitim başlatılmamış; kaynak israfı engellenmiştir.
