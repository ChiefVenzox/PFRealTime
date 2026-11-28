# Üretim Sekiz Saatlik Sürdürülebilir Eğitim Protokolü V2

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/SEKIZ_SAATLIK_EGITIM_PROTOKOLU_V2.md](../../Docs/tr/SEKIZ_SAATLIK_EGITIM_PROTOKOLU_V2.md)

---

## 1. Yönetici Özeti

Bu protokol, Apple Silicon M5 üzerinde uzun soluklu çok saatlik temel model eğitim oturumlarının yürütülmesi için resmi prosedürleri tanımlar. 8 saat ve üzeri kesintisiz oturumlarda deterministik sürdürme, bellek sınırlaması, termal kararlılık ve kriptografik denetlenebilirlik garantisi sağlar.

---

## 2. Üretim Terminal Komutu

Sistem uykusunu engelleyen `caffeinate` sarıcısı ile 8 saatlik eğitimi başlatmak için:

```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --model unified-v1 \
    --duration-hours 8.0 \
    --optimizer metal-8bit \
    --learning-rate 4e-4 \
    --chunk-size 64 \
    --checkpoint-interval-mins 15 \
    --checkpoint-dir Checkpoints/phase21_sustained_production
```

### Parametre Açıklamaları:
- `caffeinate -dimsu`: Ekran, sistem ve disk uykusunu engeller.
- `--model unified-v1`: `PFUnifiedNeuralArchitectureV1` modelini seçer.
- `--duration-hours 8.0`: 8 saatlik çalışma süresi belirler.
- `--optimizer metal-8bit`: `PFMetalOptimizerV2` optimizatörünü GPU üzerinde çalıştırır.
- `--checkpoint-interval-mins 15`: Her 15 dakikada bir model ağırlıklarını ve derlem akış durumunu kaydeder.

---

## 3. Yeniden Başlatma ve Çökme Kurtarma

Güç kesintisi veya kullanıcı müdahalesi durumunda:
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --resume-from Checkpoints/phase21_sustained_production
```
Motor en son `CorpusCheckpoint` durumunu (dönem, belge sırası, bayt konumu) yükleyerek eğitime veri tekrarı olmadan kaldığı noktadan devam eder.
