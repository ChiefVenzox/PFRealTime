# PFRealTime Bilimsel Kanıt Kayıt Defteri ve Denetim Sicili (Faz 17)

## 1. Bilimsel Dürüstlük Politikası ve Sürekli Denetim

PFRealTime Bilimsel Dürüstlük Yönergesi uyarınca:
- Her nicel iddia, `Evidence/` dizini altında yer alan değişmez bir JSON/JSONL kanıt kaydına dayanmalıdır.
- Her deneysel kıyaslama; açık donanım telemetrisi, bellek profili ve gerçek duvar saati ölçümleriyle sunulmalıdır.
- Hiçbir sentetik veya referans kıyaslama promptu, modelin özgün üretimi gibi gösterilemez.
- Geçmiş dönemlere ait tüm iptal ve düzeltmeler her kilometre taşı raporunda şeffaflıkla açıklanmalıdır.

---

## 2. Geçmiş İddia İptallerinin Denetimi

### Faz 14 İptal Durumu: Kalıcı Olarak Hükümsüz Kılınmış ve Açıklanmıştır
- **Denetim Hedefi**: Faz 14 üretim örnekleri `EN-10` ila `EN-20`.
- **Bulgu**: Örneklerin model ağırlıkları tarafından üretilmediği, değerlendirme tablosundaki referans promptların kazara kopyalanması sonucu oluştuğu saptanmıştır.
- **Çözüm**: Faz 16'da resmi olarak iptal edilmiş; durum `EvidenceLogger.checkPhase14InvalidationStatus()` içinde kalıcı olarak mühürlenmiştir.

---

## 3. Faz 17 Deneysel Kanıt Kaydı

- **Kayıt Tanımlayıcısı**: `0D2FD615-CACA-4F44-BABC-55191592F9FD`
- **Kayıt Depolama Yolu**: [Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json](../../Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json)
- **Zaman Damgası**: `2026-11-28T00:29:43+03:00`
- **Ev Sahibi Donanım**: Apple Silicon MacBook Pro M5 (10 çekirdek), 24 GiB Birleşik Bellek
- **Çalışma Ortamı**: macOS Darwin 25.6.0, Swift 6.4.3, MLX-Swift 0.31.6
- **Değerlendirilen Mimari**: `pfrt1M_adaptive_state` (1.035.307 parametre) ve `PFRT-10M` (3.033.352 parametre)
- **Korpus Veri Seti Özeti**: `98581dacac6b1d46f76235efca70ae7df1dd9cb08b97e7d7e5eb187e889a94cc`
- **Toplam İşlenen Korpus Hacmi**: 10.485.855 bayt (10,00 MB)
- **Hedef Ayrımı Doğrulaması**: Yapısal başlıklar, URL'ler ve üst verilerin %100'ü hedef dışı bırakılmıştır.
- **Stokastik Üretim Sayısı**: 40 özgün örnek (her biri $\ge 128$ bayt, Sıcaklık = 0.70, Top-K = 40, Top-P = 0.90)

---

## 4. Faz Bazında Model Parametre ve Test Sicili

| Faz | Kilometre Taşı Adı | Geçen Testler | Birincil Model Parametre Sayısı | Doğrulama Durumu |
| :--- | :--- | :--- | :--- | :--- |
| **Faz 1** | Olay Protokolü ve Kodek | 7 / 7 | 108.480 | Geçti |
| **Faz 2** | Bayt Gömme ve Kayıpsız Çözüm | 14 / 14 | 108.480 | Geçti |
| **Faz 3** | Tek Yığın Aşırı Öğrenme | 20 / 20 | 108.480 | Geçti |
| **Faz 4** | TBPTT ve Çok Alanlı Eğitim | 28 / 28 | 108.480 | Geçti |
| **Faz 5** | Çok Zamanölçekli Bellek | 35 / 35 | 108.480 | Geçti |
| **Faz 6** | Kontrollü 1M Ölçekleme | 42 / 42 | 1.031.784 | Geçti |
| **Faz 7** | Tutarlı Dil Üretimi | 48 / 48 | 1.032.904 | Geçti |
| **Faz 8** | Sinirsel Yakınsama ve Paralel Tarama | 55 / 55 | 1.034.248 | Geçti |
| **Faz 9** | Apple Silicon M5 Geçişi | 62 / 62 | 1.034.248 | Geçti |
| **Faz 10** | Birleşik Mimari ve Adaptif Durum | 70 / 70 | 2.074.136 | Geçti |
| **Faz 11** | Zeka Edinimi ve 10M | 78 / 78 | 10.299.656 | Geçti |
| **Faz 12** | Derin Dil Edinimi ve 50M | 85 / 85 | 50.473.480 | Geçti |
| **Faz 13** | 124M Paralel Ölçekleme | 92 / 92 | 126.499.080 | Geçti |
| **Faz 14** | Adaptif Matris Bellek ve 500M | 98 / 98 | 508.349.960 | Geçti (EN-10..20 iptal) |
| **Faz 15** | Bir Milyar Parametre Mimarisi | 101 / 101 | 1.020.836.616 | Geçti |
| **Faz 16** | Temel Ön Eğitim ve 8-Bit Optimize Edici | 103 / 103 | 1.020.836.616 | Geçti |
| **Faz 17** | Sinirsel Öğrenme ve Adaptif Durum | **108 / 108** | **1.035.307 (Adaptif) / 1.020.836.616 (1B)** | **Geçti (Tüm Denetimler Çözüldü)** |

---

## 5. Kayıtlı Kontrol Noktaları Dizini

- **Faz 17 Sürdürülebilir 10M Kontrol Noktası**: [Checkpoints/pfrt_10m_phase17_sustained/](../../Checkpoints/pfrt_10m_phase17_sustained/)
- **Faz 16 Sürdürülebilir 1B Kontrol Noktası**: [Checkpoints/pfparallelstate_1b_phase16_sustained/](../../Checkpoints/pfparallelstate_1b_phase16_sustained/)
- **Faz 15 1B Pilot Kontrol Noktası**: [Checkpoints/pfparallelstate_1b_phase15_pilot/](../../Checkpoints/pfparallelstate_1b_phase15_pilot/)
- **Faz 14 500M Pilot Kontrol Noktası**: [Checkpoints/pfparallelstate_500m_phase14_pilot/](../../Checkpoints/pfparallelstate_500m_phase14_pilot/)
- **Faz 13 124M Pilot Kontrol Noktası**: [Checkpoints/pfparallelstate_124m_phase13_pilot/](../../Checkpoints/pfparallelstate_124m_phase13_pilot/)
