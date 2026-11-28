# Bir Milyar Parametreli Sinir Mimarisi Gerçeği ve Bellek Analizi
## PFRT-1B Derin Yığınlı 27 Katmanlı Fiziksel Mimarinin (1.020.836.616 Parametre) Biçimsel Uzlaşısı

### Yönetici Özeti

Faz 18 dokümantasyonunda, bir milyar parametreli modelin mimari düzenine ilişkin metinsel bir uyumsuzluk tespit edilmişti: bazı açıklamalarda $E=8192, S=16384$ boyutlarında varsayımsal bir tek katmanlı tasarımdan söz edilmişti.

Bu rapor, konuya ilişkin matematiksel ve fiziksel uzlaşıyı kesinleştirir:
1. **Tek Katmanlı Tasarım Yazım Hatası:** $E=8192, S=16384$ boyutlarındaki tek katmanlı bir yapı yalnızca $\approx 536 \times 10^6$ parametre içermekte olup (1B hedefinin ancak yarısıdır) **hiçbir zaman derlenmemiş veya bellekte oluşturulmamıştır**. Tek katmanlı bir model ile 27 katmanlı bir model arasında ağırlık aktarımı yapısal olarak imkansızdır.
2. **Doğrulanmış Fiziksel Gerçeklik:** `ArchitectureRegistry.swift` içerisinde tescil edilen ve Faz 15, 16, 17, 18 ve 19 testlerinde doğrulanan gerçek bir milyar parametreli model **`PFRT-1B-Parallel-Dense-27L`** (`pfrt1B_parallel_dense`) mimarisidir. Bu model, 27 katmanlı derin paralel durum yığınından oluşur ve **tam olarak 1.020.836.616 eğitilebilir parametre** içerir (1,00B hedefinden +%2,08 sapma).
3. **Donanım Uyumluluğu:** 24 GiB Birleşik Belleğe sahip Apple Silicon MacBook Pro M5 üzerinde eğitim süreci **11,088 GB (10,327 GiB)** yer kaplar ve macOS takas (swap) belleğine hiç girmeden **12,912 GB (12,025 GiB)** boş alan bırakır.

---

### 1. Ayrıntılı Parametre Çıkarımı

`PFRT-1B-Parallel-Dense-27L` mimarisi [PFParallelState1B.swift](../../Sources/PFNeural/PFParallelState1B.swift) dosyasında şu boyutlarla tanımlanmıştır:
- Katman Sayısı: $L = 27$
- Giriş ve Gömme Boyutu: $D_{\text{giriş}} = E = 2048$
- Yinelemeli Durum Boyutu: $D_{\text{durum}} = S = 4608$
- Sözlük Boyutu: $V = 264$ (256 UTF-8 bayt + 8 kontrol simgesi)

#### Katman Başına Parametreler (`ParallelStateLayer1B`):

| Tensör Parametresi | Şekil | Parametre Sayısı | İşlev |
| :--- | :---: | :---: | :--- |
| $W_A$ (Sönümleme Geçişi) | $[2048, 4608]$ | $9.437.184$ | Girişten sönümleme kapısına projeksiyon |
| $b_A$ (Sönümleme Sapması) | $[4608]$ | $4.608$ | Öğrenilen sönümleme tabanı ($b_A = 3,0$) |
| $W_B$ (Giriş Dönüşümü) | $[2048, 4608]$ | $9.437.184$ | Yinelemeli giriş projeksiyonu |
| $b_B$ (Giriş Sapması) | $[4608]$ | $4.608$ | Giriş taban sapması |
| $W_{\text{kapı}}$ (Çıkış Kapısı) | $[2048, 4608]$ | $9.437.184$ | Çarpımsal çıkış kapısı |
| $b_{\text{kapı}}$ (Çıkış Kapı Sapması) | $[4608]$ | $4.608$ | Kapı taban sapması |
| $W_{\text{proj}}$ (Durum Projeksiyonu) | $[4608, 2048]$ | $9.437.184$ | Durumdan artık bağlantıya projeksiyon |
| $b_{\text{proj}}$ (Durum Proj Sapması) | $[2048]$ | $2.048$ | Artık bağlantı sapması |
| $\gamma_{\text{LN}}$ (LayerNorm Ölçeği) | $[2048]$ | $2.048$ | Yineleme sonrası LayerNorm ölçeği |
| $\beta_{\text{LN}}$ (LayerNorm Kayması) | $[2048]$ | $2.048$ | Yineleme sonrası LayerNorm kayması |
| **Katman Başına Toplam ($P_{\text{katman}}$)** | — | **$37.768.704$** | **4 Projeksiyon $\times 9,44\text{M} + 20\text{K}$ Sapma** |

#### Toplam 27 Katman:
$$P_{\text{katmanlar}} = 27 \times 37.768.704 = 1.019.755.008 \text{ parametre}$$

#### Gömme ve Çıkış Başlığı:
- Giriş Gömme: $W_{\text{gömme}} \in \mathbb{R}^{264 \times 2048} = 540.672$
- Çıkış Projeksiyonu: $W_{\text{çıkış}} \in \mathbb{R}^{2048 \times 264} = 540.672$
- Çıkış Sapması: $b_{\text{çıkış}} \in \mathbb{R}^{264} = 264$
$$P_{\text{başlık}} = 540.672 + 540.672 + 264 = 1.081.608 \text{ parametre}$$

#### Genel Toplam Eğitilebilir Parametre Sayısı:
$$P_{\text{toplam}} = 1.019.755.008 + 1.081.608 = \mathbf{1.020.836.616} \text{ parametre}$$

Bu kesin değer, `testBillionParameterDeepStackedIdentity` birim testi ([Phase19ArchitectureTests.swift](../../Tests/PFNeuralTests/Phase19ArchitectureTests.swift)) ile doğrulanmaktadır.

---

### 2. Apple Silicon M5 (24 GiB RAM) Fiziksel Bellek Tablosu

Tekli yığın boyutu ($B=1, T=64$) için hesaplanan bellek ayak izi:

| Bileşen | Hassasiyet / Biçim | Ondalık GB ($10^9$) | İkili GiB ($2^{30}$) | RAM Oranı |
| :--- | :--- | :---: | :---: | :---: |
| **Model Ağırlıkları ($\Theta$)** | FP32 (4 bayt / param) | 4,083 GB | 3,803 GiB | %17,0 |
| **Gradyanlar ($\nabla_\Theta$)** | FP32 (4 bayt / param) | 4,083 GB | 3,803 GiB | %17,0 |
| **Optimizatör Durumu ($m, v$)** | 8-Bit Kuantize Blok | 2,072 GB | 1,930 GiB | %8,6 |
| **Aktivasyonlar ve Arabellekler** | Metal Birleşik Bellek | 0,850 GB | 0,792 GiB | %3,5 |
| **Toplam Zirve Süreç Belleği** | Birleşik Dinamik | **11,088 GB** | **10,327 GiB** | **%46,2** |
| **macOS Sistem Rezervleri** | Darwin Çekirdeği | 3,500 GB | 3,260 GiB | %14,6 |
| **Kullanılabilir Boş Bellek** | Tamamen Serbest | **11,162 GB** | **10,395 GiB** | **%39,2** |

M5 MacBook Pro donanımında $24\text{ GiB} \approx 25,77\text{ GB}$ birleşik bellek bulunmaktadır. Zirve eğitim yükü olan 11,088 GB, 14,68 GB'tan fazla güvenlik payı bırakarak sistemin takas belleğe girmeden tam hızda çalışmasını temin eder.
