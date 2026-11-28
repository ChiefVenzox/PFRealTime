# PFRealTime — Uzun Süreli Ön Eğitim Kılavuzu ve Çok Saatlik CLI Profilleri

## 1. Genel Bakış ve Çalışma İlkeleri

Apple Silicon M5 üzerinde 18 dakikalık kesintisiz ön eğitimin başarıyla tamamlanmasının ardından, PFRealTime artık çok saatlik ve gece boyu süren temel model ön eğitimlerini destekleyecek altyapıya sahiptir.

Fiziksel bir dizüstü bilgisayarda uzun süreli eğitim yaparken şu hususlar hayati önem taşır:
1. **Bellek Kararlılığı**: 8-bit kuantize optimize edici tamponları sayesinde sıfır sızıntılı sabit bellek kullanımı.
2. **Termal Denge**: Aşırı fan gürültüsü ve termal yavaşlamayı (thermal throttling) önleyen dengeli GPU yükü.
3. **Kesintisiz Çalışma**: macOS Darwin güç yönetiminin bilgisayarı veya ekranı uyku moduna almasını engellemek.
4. **Periyodik Atomik Kontrol Noktaları**: Olası güç kesintilerine karşı her 250-500 adımda bir ağırlıkların atomik olarak diske kaydedilmesi.

---

## 2. Doğrulanmış Çok Saatlik CLI Profilleri

Tüm uzun süreli eğitimler sürüm modunda (`-c release`) çalışan `pfcli` komut satırı arayüzü ile başlatılır:

### Profil A: 1 Saatlik Temel Oturum
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 3600 \
  --use-8bit \
  --checkpoint-frequency 500
```
- **Hedef Süre**: 3.600 saniye (1,00 saat)
- **Öngörülen İşlenen Veri**: **~32,4 MB** temiz metin
- **Zirve İşlem RAM**: ~940 MB
- **Kontrol Noktası Dizini**: `Checkpoints/pfrt_10m_phase18_sustained/`

### Profil B: 6 Saatlik Derin Ön Eğitim
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 21600 \
  --use-8bit \
  --checkpoint-frequency 1000
```
- **Hedef Süre**: 21.600 saniye (6,00 saat)
- **Öngörülen İşlenen Veri**: **~194,4 MB** temiz metin
- **Öngörülen Optimize Edici Adımı**: ~140.000 adım
- **Tavsiye**: MacBook'u mutlaka MagSafe şarj adaptörüne bağlı tutun.

### Profil C: 12 Saatlik Gece Boyu Ön Eğitim
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 43200 \
  --use-8bit \
  --checkpoint-frequency 2000
```
- **Hedef Süre**: 43.200 saniye (12,00 saat)
- **Öngörülen İşlenen Veri**: **~388,8 MB** temiz metin
- **Öngörülen Optimize Edici Adımı**: ~280.000 adım
- **Kayıt Sıklığı**: Yaklaşık 15 dakikada bir otomatik kayıt.

### Profil D: 24 Saatlik Maraton Ön Eğitim
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 86400 \
  --use-8bit \
  --checkpoint-frequency 5000
```
- **Hedef Süre**: 86.400 saniye (24,00 saat)
- **Öngörülen İşlenen Veri**: **~777,6 MB** temiz metin
- **Öngörülen Optimize Edici Adımı**: ~560.000 adım
- **10MB Korpus Üzerinde Tur**: İnsan metinleri veri setinin baştan sona yaklaşık 75 tam tekrarı (epoch).

---

## 3. macOS Üzerinde Gözetimsiz Eğitim İçin En İyi Uygulamalar

1. **`caffeinate` Aracını Kullanın**:
   `caffeinate -dimsu` komutu macOS güç yönetimine eğitim boyunca ekranın, işlemcinin ve diskin uyku moduna geçmesini engellemesini bildirir.
2. **MagSafe Şarj Bağlantısı**:
   Eğitim sırasında cihazı daima şarj adaptörüne bağlı tutun. Pilde çalışırken macOS enerji tasarrufu için GPU saat frekansını %15-25 oranında kısabilir.
3. **Kaldığı Yerden Devam Etme (Resumption)**:
   Eğitim herhangi bir nedenle durursa, en son kaydedilen ağırlıklardan optimize edici durumunu kaybetmeden devam etmek için `--resume` bayrağını kullanın:
   ```bash
   swift run -c release pfcli pretrain --config 10m --duration 3600 --use-8bit --resume Checkpoints/pfrt_10m_phase18_sustained/
   ```
4. **Kayıtları İzleme**:
   Çıktıları hem ekranda görmek hem de günlük dosyasına yazmak için `tee` kullanın:
   ```bash
   swift run -c release pfcli pretrain --config 10m --duration 21600 --use-8bit 2>&1 | tee Logs/pretrain_$(date +%Y%m%d_%H%M%S).log
   ```
