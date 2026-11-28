# Uzun Soluklu Gözetimsiz Ön Eğitim İşletim Kılavuzu

## Yönetici Özeti

Faz 16, Apple Silicon M5 üzerinde çok saatlik kesintisiz nöral ön eğitimlerin zeminini hazırlamıştır. Uzun soluklu eğitim seanslarının termal kısılma, işletim sistemi uyku modları veya durum kaybı riski olmaksızın gözetimsiz çalışabilmesi amacıyla bu kılavuz; hazır komut satırı konfigürasyonlarını (1 saatlik, 6 saatlik, 12 saatlik ve 24 saatlik hedefler), macOS sistem optimizasyonlarını ve sıfır sapmalı kurtarma protokollerini sunar.

---

## 1. Önceden Yapılandırılmış Eğitim Profilleri

Tüm uzun soluklu eğitim akışları, 8-bit kuantize optimizatörün devrede olduğu (`--use-8bit`) `swift run pfcli pretrain` komutu üzerinden yürütülür:

### 1.1 1 Saatlik Hızlı Doğrulama Seansı
- **Hedef Model**: `PFRT-10M` (10.299.656 parametre)
- **Komut**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 3600 --use-8bit --output Checkpoints/pfrt_10m_1h
  ```
- **Kestirilen Veri Hacmi**: ~28,08 MB denetimli bayt
- **Tepe RAM**: ~68 MB
- **Kayıt Sıklığı**: Her 300 saniyede bir

### 1.2 6 Saatlik Derin Gramer Seansı
- **Hedef Model**: `PFRT-10M`
- **Komut**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 21600 --use-8bit --output Checkpoints/pfrt_10m_6h
  ```
- **Kestirilen Veri Hacmi**: ~168,48 MB denetimli bayt
- **Tepe RAM**: ~68 MB
- **Kayıt Sıklığı**: Her 900 saniyede bir

### 1.3 12 Saatlik Gece Boyu Temel Dil Seansı
- **Hedef Model**: `PFRT-10M` (veya ~103 MB hacimle `PFRT-50M`)
- **Komut**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 43200 --use-8bit --output Checkpoints/pfrt_10m_12h
  ```
- **Kestirilen Veri Hacmi**: ~336,96 MB denetimli bayt
- **Tepe RAM**: ~68 MB
- **Kayıt Sıklığı**: Her 1.800 saniyede bir

### 1.4 24 Saatlik Maraton Temel Model Yakınsaması
- **Hedef Model**: `PFRT-10M`
- **Komut**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 86400 --use-8bit --output Checkpoints/pfrt_10m_24h
  ```
- **Kestirilen Veri Hacmi**: ~673,92 MB denetimli bayt
- **Tepe RAM**: ~68 MB
- **Kayıt Sıklığı**: Her 3.600 saniyede bir

---

## 2. macOS Sistem Optimizasyonu ve Uyku Engelleme

macOS'un gözetimsiz eğitim sırasında sistemi uykuya almasını veya Metal GPU'yu yavaşlatmasını önlemek için:

### 2.1 Uyku Modunu Devre Dışı Bırakma (`caffeinate`)
Eğitim komutunu her zaman `caffeinate` ile sarmalayarak çalıştırın:
```bash
caffeinate -dims swift run pfcli pretrain --config 10m --duration 43200 --use-8bit
```
- `-d`: Ekranın uykuya geçmesini engeller.
- `-i`: Sistemin boşta kalma uykusunu engeller.
- `-m`: Diskin uykuya geçmesini engeller.
- `-s`: Prizdeyken sistemin uyumasını engeller.

### 2.2 Uçbirim Çoklayıcı ile Arka Planda Çalıştırma (`tmux`)
```bash
tmux new -s pfrt_egitim
caffeinate -dims swift run pfcli pretrain --config 10m --duration 86400 --use-8bit
# [Ctrl+B] ardından [D] tuşlayarak oturumu arka plana alın
```

---

## 3. Gerçek Zamanlı Telemetri ve Sağlık İzleme

Eğitim arka planda devam ederken sistem durumunu ikinci bir uçbirimden izleyin:

1. **Sanal Bellek ve Takas (Swap) Durumu**:
   ```bash
   vm_stat 5
   ```
   *Beklenen*: `pageouts` değeri daima `0` kalmalıdır.

2. **Metal GPU Güç Tüketimi ve Termal Durum**:
   ```bash
   sudo powermetrics --samplers gpu_power,thermal -i 5000
   ```
   *Beklenen*: GPU gücü 12W ile 20W arasında; termal durum `Nominal`.

3. **Canlı Kayıp Kütükleri**:
   ```bash
   tail -f Evidence/phase16/experiments_evidence.jsonl
   ```

---

## 4. Güvenli Durdurma ve Sıfır Sapmayla Devam Etme

Eğitimin durdurulması gerektiğinde:
1. **SIGINT Gönderin (`Ctrl+C`)**: `PFPretrainingEngine`, anlık parçayı tamamlar, tüm AdamW moment vektörlerini içeren son `PretrainingCheckpoint` dosyasını diske yazar ve manifestoyu kaydeder.
2. **Kaldığı Yerden Başlatma**:
   ```bash
   swift run pfcli pretrain --config 10m --resume Checkpoints/pfrt_10m_12h --use-8bit
   ```
   Faz 16 birim testlerinde kanıtlandığı üzere, bu işlem kayıp sıçraması olmaksızın birebir devamlılığı garanti eder.
