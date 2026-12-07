# Faz 26 — Eğitim İş Çıkışı Analizi V3 (`PFUnifiedNeuralArchitectureV2-10M`)

## 1. Faz 25 Taban Çizgisi ve Faz 26 Yerel Metal Hızlandırması
Faz 25'te `10.130.329` parametreli `PFUnifiedNeuralArchitectureV2-10M` modeli `B=4, T=128` ayarında `1.934,6–2.529,1 B/s` efektif hıza ulaşabilmişti. Faz 26'da `PFMetalAssociativeScan` çekirdekleriyle `25` farklı `(B, T)` kombinasyonunun tamamı yalnızca gerçek gözetimli hedef baytlar (`lossMask > 0,5`) sayılarak ölçülmüştür.

## 2. Seçilmiş `(B, T)` Kalibrasyon Sonuçları (`M5`, `24 GB`)

| Yığın `B` | Uzunluk `T` | Adım Süresi (`ms`) | Aktif GPU (`B/s`) | Efektif Duvar Saati (`B/s`) | MLX Zirve (`MB`) | Süreç RSS (`MB`) | Kararlı |
|---:|---:|---:|---:|---:|---:|---:|---|
| `4` *(Ardışık Ref)* | `128` | `156,8` | `3.266` | `243` *(kısa)* / `1.935` *(sürekli)* | `689` | `1.925` | Evet |
| `1` | `1024` | `91,7` | `11.169` | `6.768` | `1.178` | `1.928` | Evet |
| **`2` *(Seçilen)*** | **`1024`** | **`129,5`** | **`15.814`** | **`10.856`** | **`1.432`** | **`1.933`** | **Evet** |
| `4` | `512` | `125,6` | `16.302` | `10.643` | `1.433` | `1.938` | Evet |
| `4` | `1024` | `225,3` | `18.181` | `14.439` | `1.824` | `1.939` | Evet |
| `8` | `256` | `118,6` | `17.216` | `10.258` | `1.436` | `1.943` | Evet |
| `8` | `512` | `217,4` | `18.828` | `14.332` | `1.826` | `1.944` | Evet |
| `8` | `1024` | `415,1` | `19.735` | `16.245` | `2.907` | `1.946` | Evet |
| `16` | `1024` | `798,8` | `20.470` | `18.421` | `5.056` | `169`–`1.951` | Evet |

*(25 noktanın tamamı `Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json` içinde kayıtlıdır.)*

## 3. Kesintisiz Üretim Ölçümü (`+2.779` Adım — Doğrulama ve Atomik Kayıtlar Dahil)
- **7,0 Dakikalık Birincil Uyarlama (`B=2, T=1024`)**: **`15.194,4 B/s` Aktif GPU** (`110,25 ms` İleri+Geri, `21,95 ms` optimizatör) ve tüm doğrulama ile atomik disk kayıtları dahil **`9.844,7 B/s` Efektif Duvar Saati** hızına ulaşılmıştır (Faz 25'teki `1.934,6 B/s` taban çizgisine göre **`5,09x` gerçek eğitim hızlanması**).
- Kısa süreli `pfcli train-sustained` doğrulamasında (`B=4, T=256`, doğrulama yükü olmadan) **`12.267,9 B/s` efektif (`13.419,1 B/s` aktif GPU)**, yüksek doluluklu `B=8..16, T=1024` rejimlerinde ise **`16.245–18.421 B/s` efektif (`19.735–20.470 B/s` aktif GPU)** doğrulanmıştır.

Sınıflandırma: **Doğrulandı**.
