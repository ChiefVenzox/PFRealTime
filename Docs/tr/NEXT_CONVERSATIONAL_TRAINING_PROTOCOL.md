# Sonraki Uzun Süreli Diyalog Eğitim Protokolü ve Birleşik Ölçeklendirme Yol Haritası

**Doğrulanan CLI Araçları:** `.build/release/pfcli train-sustained`, `.build/release/pfcli chat`  
**Donanım Hedefi:** MacBook Pro M5 (`24 GiB` birleşik bellek; ölçülen `282 MB` RSS / `2,41 GiB` tepe Metal havuzu)

---

## 1. Doğrulanmış Manuel Diyalog Pekiştirme Protokolü (`4–8 Saat`, Bölüm 24)

Aşağıdaki tüm komutlar fiziksel Apple Silicon M5 üzerinde derlenip test edilmiştir:

### 1.1 Önerilen 6 Saatlik Bilgi Koruyucu Diyalog Pekiştirme Koşusu (`Adım 176.382` Kaynağından)

```bash
swift build -c release

.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --dialogue-corpus-dir Datasets/dialogue_phase27 \
  --initial-checkpoint Checkpoints/phase26_production_10m/latest \
  --checkpoint-dir Checkpoints/phase27_manual_sustained_10m \
  --dialogue-ratio 0.40 \
  --replay-ratio 0.60 \
  --validation-mode combined \
  --anchor-lambda 0.03 \
  --batch-size 4 \
  --chunk-size 384 \
  --learning-rate 4e-5 \
  --min-lr 6e-6 \
  --warmup-steps 250 \
  --validation-every-steps 250 \
  --checkpoint-every-steps 500 \
  --duration-hours 6.0
```

### 1.2 Güvenli Durdurma (`Ctrl+C`) ve Soğuk Devam Etme (`--resume`)

```bash
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --dialogue-corpus-dir Datasets/dialogue_phase27 \
  --checkpoint-dir Checkpoints/phase27_manual_sustained_10m \
  --dialogue-ratio 0.40 \
  --replay-ratio 0.60 \
  --validation-mode combined \
  --anchor-lambda 0.03 \
  --batch-size 4 \
  --chunk-size 384 \
  --learning-rate 4e-5 \
  --min-lr 6e-6 \
  --resume \
  --duration-hours 4.0
```

### 1.3 Doğrulanmış Etkileşimli Çıkarım Komutları (`pfcli chat`)

```bash
# 1. İzole tek-turlu soru-cevap modu (her sorudan önce durumu temizler — bağımsız sorular için önerilir)
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_dialogue_consolidation/best_combined_validation \
  --mode qa \
  --reset-each-turn \
  --language tr \
  --temperature 0.55 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 192

# 2. Çok turlu kalıcı diyalog modu (turlar arası <EOS=257> ve <SYSTEM_CONTEXT=263> durumunu korur)
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_dialogue_consolidation/best_combined_validation \
  --mode dialogue \
  --language auto \
  --temperature 0.60 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 192

# 3. 160-örneklik kontrollü öğrenebilirlik kontrol noktasını inceleme
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_supervised_learnability/latest \
  --mode qa \
  --reset-each-turn \
  --language en \
  --temperature 0.0 \
  --max-bytes 128 \
  --prompt "Hello, how are you?"

# 4. Deneysel Delta Kuralı 10M ilişkisel bellek kontrol noktasını gecikmeli geri çağırmada test etme
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase27_delta_memory_experimental/latest \
  --mode qa \
  --reset-each-turn \
  --language en \
  --temperature 0.0 \
  --max-bytes 48 \
  --prompt "DELAY K2=jade. Steady winds blow across calm rivers daily. | K2?"
```

---

## 2. Birleşik Mimari Ölçeklendirme Yol Haritası (`874K → 1,02B`, Bölüm 23)

Faz 27 bulguları, `10,13M` ölçeğindeki temel darboğazın ham parametre sayısından ziyade (a) tek-baytlı seçici-silme bellek operatörü (`Delta Kuralı ile 8 görevli akıl yürütmede +%14,6 sıçrama`) ve (b) kısa, temiz Türkçe soru-cevap verisi azlığı (`oasst1+oasst2` içinde yalnızca `57,6 KB`) olduğunu kanıtladığından `50M` genişlemesi bilinçli olarak Faz 28/29'a bırakılmıştır.

| Profil | Mimari Ailesi | Tam Parametre | Durum Boyutu | Matris Bellek | Tahmini 8-Bit RAM | Durum |
|---|---|---:|---:|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | Birleşik | `874.425` | `256` (4 bant) | `64 × 64` | `18,5 MB` | Üretim Eğitimi Tamamlandı (`Adım 46.600`) |
| `PFUnifiedNeuralArchitectureV2-10M` | Birleşik | `10.130.329` | `1.280` (5 bant) | `128 × 256` | `142,0 MB` | Aktif Üretim Temeli (`Adım 176.382`, `2,115` BPB) |
| `PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental` | Birleşik + Delta | `10.130.201` | `1.280` (5 bant) | `256 × 128` Delta | `148,0 MB` | Faz 27'de Doğrulandı (`%56,25` 8-görev akıl yürütme) |
| `PFUnified-50M` | Birleşik + Delta | `50.184.456` | `2.560` (5 bant) | `256 × 512` Delta | `620,0 MB` | Faz 28/29 Hedefi (`>=10 MB` iki dilli QA derlemi sonrası) |
| `PFUnified-124M` | Birleşik + Delta | `124.862.216` | `3.840` (6 bant) | `384 × 768` Delta | `1.480 MB` | Planlanan Birleşik Ölçek |
| `PFUnified-250M` | Birleşik + Delta | `251.412.744` | `5.120` (6 bant) | `512 × 1024` Delta | `2.890 MB` | Planlanan Ara Birleşik Ölçek |
| `PFUnified-500M` | Birleşik + Delta | `503.884.040` | `6.144` (6 bant) | `512 × 1536` Delta | `5.640 MB` | Planlanan Birleşik Ölçek |
| `PFRT-1B-Parallel-Dense-27L` | Paralel Yoğun | `1.020.836.616` | `4.608` (27K) | İlmekli Durum | `11.088 MB` | 24 GiB M5 Üzerinde Bellek Sertifikalı |
| `PFUnified-1B` | Birleşik + Delta | `1.020.836.616` | `8.192` (6 bant) | `768 × 2048` Delta | `11.420 MB` | Uzun Vadeli Yakınsama Hedefi |
