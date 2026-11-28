# Apple Silicon M5 İçin Kullanıma Hazır Uzun Süreli Eğitim Yapılandırmaları

## 1. Yönetici Özeti

Faz 16'da ortaya çıkan temel bir kısıt, zamanlayıcı ilerlemesinin sabitlenmiş olması ve süre bazlı durdurma koşullarının bulunmaması nedeniyle model eğitimlerinin kısa patlamalarla (ör. 5–100 adım) sınırlı kalmasıydı. Faz 17, bu operasyonel darboğazı şu adımlarla çözmüştür:
- `PFPretrainingEngine` içerisine `PretrainingStopCondition.duration(TimeInterval)` entegrasyonu ([Sources/PFTraining/PFPretrainingEngine.swift](../../Sources/PFTraining/PFPretrainingEngine.swift)).
- Kullanıcının hedeflediği toplam eğitim süresine göre ölçeklenen dinamik doğrusal ısınma ve kosinüs sönümlenmesi zamanlayıcısı.
- Otomatik periyodik kontrol noktası kaydı, gradyan kırpma, bellek kararlılığı izleme ve akışkan kayıp telemetrisi.

Bu belge, Apple Silicon M5 donanımı üzerinde 30 dakika, 1 saat, 6 saat, 12 saat ve 24 saatlik sürelerde yürütülecek uzun süreli eğitimler için kullanıma hazır komut ve profilleri sunar.

---

## 2. Standartlaştırılmış Uzun Süreli Eğitim Profilleri

Tüm yapılandırmalar, Birleşik Bellek boşluğunu maksimize etmek ve termal kararlılığı güvenceye almak için 8-bit kuantize `PFMemoryOptimizer` motorunu kullanır.

### Profil 1: 30 Dakikalık Hızlı Sprint
- **Komut**: `swift run -c release pfcli pretrain --config 10m --duration 1800 --use-8bit`
- **Hedef Süre**: 1.800 saniye (30 dakika)
- **Hedef Maruziyet**: $\approx 6,35 \times 10^6$ denetimli bayt ($\approx 6,35$ MB)
- **Beklenen Adım Sayısı**: $\approx 99.000$ optimize edici adımı
- **Yerleşik RAM Ayak İzi**: $\approx 68,0$ MB
- **Kontrol Noktası**: `Checkpoints/pfrt_10m_30m/`
- **Kullanım Amacı**: Hızlı mimari yineleme ve hiperparametre doğrulaması.

### Profil 2: 1 Saatlik Temel Oturum
- **Komut**: `swift run -c release pfcli pretrain --config 10m --duration 3600 --use-8bit`
- **Hedef Süre**: 3.600 saniye (1 saat)
- **Hedef Maruziyet**: $\approx 12,71 \times 10^6$ denetimli bayt ($\approx 12,71$ MB)
- **Beklenen Adım Sayısı**: $\approx 198.000$ optimize edici adımı
- **Yerleşik RAM Ayak İzi**: $\approx 68,0$ MB
- **Kontrol Noktası**: `Checkpoints/pfrt_10m_1h/`
- **Kullanım Amacı**: Başlangıç sözcüksel edinimi ve alt-kelime morfem kararlılığı.

### Profil 3: 6 Saatlik Derin Ön Eğitim
- **Komut**: `swift run -c release pfcli pretrain --config 10m --duration 21600 --use-8bit`
- **Hedef Süre**: 21.600 saniye (6 saat)
- **Hedef Maruziyet**: $\approx 76,27 \times 10^6$ denetimli bayt ($\approx 76,27$ MB)
- **Beklenen Adım Sayısı**: $\approx 1.190.000$ optimize edici adımı
- **Yerleşik RAM Ayak İzi**: $\approx 68,0$ MB
- **Kontrol Noktası**: `Checkpoints/pfrt_10m_6h/`
- **Kullanım Amacı**: Gün boyu arka planda tam katman yakınsamalı otonom ön eğitim.

### Profil 4: 12 Saatlik Gece Boyu Ön Eğitim
- **Komut**: `swift run -c release pfcli pretrain --config 10m --duration 43200 --use-8bit`
- **Hedef Süre**: 43.200 saniye (12 saat)
- **Hedef Maruziyet**: $\approx 152,54 \times 10^6$ denetimli bayt ($\approx 152,54$ MB)
- **Beklenen Adım Sayısı**: $\approx 2.380.000$ optimize edici adımı
- **Yerleşik RAM Ayak İzi**: $\approx 68,0$ MB
- **Kontrol Noktası**: `Checkpoints/pfrt_10m_12h/`
- **Kullanım Amacı**: Çok konulu korpus üzerinde eksiksiz sözdizimsel ve dilbilgisel edinim.

### Profil 5: 24 Saatlik Temel Model Maratonu
- **Komut**: `swift run -c release pfcli pretrain --config 10m --duration 86400 --use-8bit`
- **Hedef Süre**: 86.400 saniye (24 saat)
- **Hedef Maruziyet**: $\approx 305,08 \times 10^6$ denetimli bayt ($\approx 305,08$ MB)
- **Beklenen Adım Sayısı**: $\approx 4.760.000$ optimize edici adımı
- **Yerleşik RAM Ayak İzi**: $\approx 68,0$ MB
- **Kontrol Noktası**: `Checkpoints/pfrt_10m_24h/`
- **Kullanım Amacı**: Kapsamlı çok dilli korpus üzerinde tam temel model yakınsaması.

---

## 3. Uzun Süreli Çalıştırmalar İçin Operasyonel Kılavuz

1. **macOS Güç ve Uyku Yönetimi**:
   Çok saatlik eğitim başlatmadan önce sistemin uykuya geçmesini engellemek için `caffeinate` kullanılmalıdır:
   ```bash
   caffeinate -dimsu swift run -c release pfcli pretrain --config 10m --duration 43200 --use-8bit
   ```
2. **Apple Silicon Termal Yönetimi**:
   Apple Silicon M5, $\%100$ kesintisiz GPU yükünde yaklaşık $15\text{--}22$ Watt güç harcayarak sessiz çalışır; ek soğutma gerekmez.
3. **Kontrol Noktasından Devam Etme**:
   Her kontrol noktası hem model ağırlıklarını hem de serialize edilmiş optimize edici momentlerini saklar. `--resume-from` parametresi ile eğitim istenen adımdan kesintisiz devam ettirilebilir.
