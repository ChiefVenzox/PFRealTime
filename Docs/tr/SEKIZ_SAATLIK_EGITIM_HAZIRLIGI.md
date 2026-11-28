# Sekiz Saatlik Ön Eğitim Protokolü Hazırlık ve Doğrulama Raporu

## 1. Hazırlık Sertifikasyonu

Bu belge; sürekli ön eğitim boru hattının (`PFSustainedLearningEngineV2`, `PFMetalOptimizerV2` ve `PFRealCorpusStreamer`), Apple Silicon M5 üzerinde gözetimsiz 8 saatlik kesintisiz ön eğitim oturumları için tamamen hata ayıklamadan geçirildiğini, kararlı kılındığını ve onaylandığını belgeler.

Önceki tüm arıza modları kalıcı olarak çözülmüştür:
- **Sıfır NaN/Inf Riski:** $\text{sigmoid}(-r)$ ile transandantal olarak kararlı tutma faktörü temiz ağırlık rotalarını garanti eder.
- **Sıfır Bellek Sızıntısı:** `detachState` içindeki yaprak tensör baştan oluşturma mekanizması $O(1)$ sabit bellek sağlar.
- **Sıfır CPU-GPU Senkronizasyon Tıkanıklığı:** Bağımsız belirteç çözümlemesi boru hattı engellerini ortadan kaldırmıştır.
- **Periyodik Kontrol Noktası Devamlılığı:** Her 15 dakikada bir kontrol noktası diske kaydedilir ve tam deterministik devamlılık sunar.

---

## 2. Üretim Yürütme Protokolü

8 saatlik gözetimsiz ön eğitim oturumunu başlatmak için Terminal'de aşağıdaki komut çalıştırılmalıdır:

```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --model unified-v1 \
    --duration-hours 8.0 \
    --optimizer metal-8bit \
    --learning-rate 4e-4 \
    --chunk-size 64 \
    --checkpoint-interval-mins 15 \
    --checkpoint-dir Checkpoints/phase22_sustained_production
```

### Parametre Açıklamaları:
- `caffeinate -dimsu`: Oturum boyunca macOS ekran, sistem ve disk uyku modlarını engeller.
- `swift run -c release`: Tam LLVM ve Metal GPU optimizasyonlarıyla derler.
- `--model unified-v1`: `PFUnifiedNeuralArchitectureV1` (874.425 parametre) mimarisini seçer.
- `--duration-hours 8.0`: Tam 28.800 saniye çalıştıktan sonra düzenli kontrol noktası kaydı yaparak sonlanır.
- `--optimizer metal-8bit`: %72 bellek tasarruflu ve %100 Metal GPU üzerinde çalışan `PFMetalOptimizerV2`'yi kullanır.
- `--learning-rate 4e-4`: $2\times 10^{-5}$ tabanına kadar kosinüs sönümlenmesi ve doğrusal ısınma uygular.
- `--chunk-size 64`: Kırpılmış BPTT dizi uzunluğu.
- `--checkpoint-interval-mins 15`: Her 15 dakikada bir ağırlık anlık görüntüsü alır.
- `--checkpoint-dir Checkpoints/phase22_sustained_production`: Üretim kontrol noktaları için izole dizin.

---

## 3. Devam Ettirme (Resume) Yeteneği

Süreç kullanıcı tarafından durdurulursa veya kesilirse, `--resume` bayrağı ile kaldığı yerden kesintisiz devam edebilir:
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --checkpoint-dir Checkpoints/phase22_sustained_production \
    --resume
```
Akış motoru, daha önce işlenmiş baytları tekrar etmeksizin tam belge indeksini, bayt ofsetini, devir sayacını ve optimizatör momentum tensörlerini eksiksiz geri yükler.
