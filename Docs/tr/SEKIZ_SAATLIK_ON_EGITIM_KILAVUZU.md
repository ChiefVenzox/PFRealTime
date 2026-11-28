# Sekiz Saatlik Bağımsız Ön Eğitim Kılavuzu
## Apple Silicon M5 Üzerinde Uzun Süreli Temel Model Eğitimi İçin Kullanıcı Kılavuzu

### Yönetici Özeti

PFRealTime, harici bulut sunucularına bağımlı kalmaksızın, doğrudan tüketici sınıfı Apple Silicon donanımı üzerinde güvenilir ve kesintisiz yerel ön eğitim yapabilecek biçimde tasarlanmıştır. Kısa deneysel denemelerden derin temel dil edinimi aşamasına geçiş için bu kılavuz; **8 saatlik kesintisiz ön eğitim oturumunun** tam yapılandırmasını, deneysel veri projeksiyonlarını ve sistem önkoşullarını sunar.

---

### 1. Deneysel Eğitim Hızı ve Veri Maruziyeti Projeksiyonları

Apple Silicon M5 üzerinde `PFRT-10M-Parallel-Single-1L` (9.470.728 parametre) ile ölçülen net işlem hızı:
$$\text{Ölçülen Metal Hızı} = 1.268,2 \text{ denetimli bayt / saniye}$$

Uzun süreli eğitim ufukları için kesin matematiksel projeksiyonlar:

| Süre Ufku | Toplam Saniye | Denetimli Hedef Bayt | Ondalık Boyut (MB) | İkili Boyut (MiB) | Toplam Optimizasyon Adımı ($T=64$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 Saat** | 3.600 sn | 4.565.520 bayt | 4,57 MB | 4,35 MiB | 71.336 adım |
| **6 Saat** | 21.600 sn | 27.393.120 bayt | 27,39 MB | 26,12 MiB | 428.017 adım |
| **8 Saat (Hedef)** | **28.800 sn** | **36.524.160 bayt** | **36,52 MB** | **34,83 MiB** | **570.690 adım** |
| **12 Saat** | 43.200 sn | 54.786.240 bayt | 54,79 MB | 52,25 MiB | 856.035 adım |
| **24 Saat** | 86.400 sn | 109.572.480 bayt | 109,57 MB | 104,49 MiB | 1.712.070 adım |

---

### 2. Doğrulanmış CLI Çalıştırma Komutu

macOS sisteminin ekranı karartmasını, boştayken uyku moduna geçmesini veya App Nap özelliğini devreye sokmasını engellemek için oturum mutlaka yerel `caffeinate` komutuyla sarılarak başlatılmalıdır:

```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --model pfrt10m_parallel_single \
  --duration 28800 \
  --dataset Datasets/genuine_corpus_10mb.txt \
  --checkpoint-frequency 2000 \
  --checkpoint-dir Checkpoints/pfrt_8hour_session \
  --lr 5e-4 \
  --min-lr 1e-5 \
  --warmup-steps 1000
```

#### Bayrakların Anlamı:
- `caffeinate -dimsu`:
  - `-d`: Ekranın uykuya dalmasını önler
  - `-i`: Sistemin boşta uyku moduna geçmesini engeller
  - `-m`: Sabit diskin rölantiye geçmesini önler
  - `-s`: Prizdeyken sistemin uyumasını durdurur
  - `-u`: Kullanıcı oturumunun aktif olduğunu bildirir
- `--duration 28800`: Saniye cinsinden tam 8 saat ($8 \times 3600$).
- `--checkpoint-frequency 2000`: Her 2.000 adımda bir (~100 saniye) model durumunu diske kaydeder; olası bir elektrik kesintisinde veri kaybını önler.
- `--checkpoint-dir`: Düzenli kayıt noktalarının saklanacağı dizin.

---

### 3. Çalıştırma Öncesi Sistem Kontrol Listesi

8 saatlik oturumu başlatmadan önce şu kontrolleri tamamlayınız:

1. **Güç Adaptörü:**
   MagSafe şarj cihazını takınız. macOS'un güç koruma kısıtlamalarını tetiklememek için pille eğitim yapmayınız.
2. **Termal Havalandırma:**
   MacBook Pro'yu sert ve düz bir zemine (masa veya dizüstü bilgisayar standı) koyunuz. M5 SoC sıcaklığı kesintisiz Metal hesaplaması altında 75°C altında stabil kalacaktır.
3. **Boş Disk Alanı:**
   Diskte en az **5 GB boş alan** bulunduğundan emin olunuz. Her kontrol noktası yaklaşık 38 MB yer kaplar.
4. **Yarıda Kalan Eğitimi Devam Ettirme:**
   Eğitim kesilirse, `--resume` parametresi ile kalınan adımdan sorunsuz şekilde devam edilebilir:
   ```bash
   caffeinate -dimsu swift run -c release pfcli pretrain \
     --resume Checkpoints/pfrt_8hour_session \
     --duration 28800
   ```
