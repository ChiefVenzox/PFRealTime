# Faz 27: Anlamsal Koşullandırma, İlişkisel Sinirsel Bellek, Gözetimli Diyalog Öğrenimi ve Bağlamsal Zekâ

**Proje:** PFRealTime (`https://github.com/ChiefVenzox/PFRealTime`)  
**Üretim Mimarisi:** `PFUnifiedNeuralArchitectureV2-10M` (`10.130.329` parametre)  
**İzole Deneysel Mimari:** `PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental` (`10.130.201` parametre)  
**Kayıtlı 1B Ölçek Hedefi:** `PFRT-1B-Parallel-Dense-27L` (`1.020.836.616` parametre)  
**Donanım ve Yığın:** Apple MacBook Pro M5 (`24 GiB` birleşik bellek), Swift 6, MLX-Swift `0.31.6`, yerel Metal çekirdekleri  
**Ana Kanıt Dosyası:** `Evidence/phase27/PHASE_27_MASTER_EVIDENCE.json`

---

## 1. Yönetici Bilimsel Özeti

Faz 26 kapsamındaki uzun süreli manuel ön eğitim oturumunun (`Adım 49.579 → 176.382`, `264.045.372` kümülatif gözetimli bayt, `~2,09–2,12` bağımsız test BPB) ardından `PFUnifiedNeuralArchitectureV2-10M`, dilbilgisel olarak düzgün Türkçe ve İngilizce cümleler üretebilmiş ancak etkileşimli soru-cevap testlerinde bağlama koşullu yanıtlar verememiştir (`=== Eser ==` başlık kalıntıları, ansiklopedik devam metinleri ve `%0` `<EOS>` sonlandırma oranı).

Faz 27, parametre sayısını 50M ölçeğine büyütmeden, harici tokenizer veya öğretmen LLM kullanmadan ve kural tabanlı/ezberlenmiş yanıt kısayollarına başvurmadan istatistiksel dil modelleme ile koşullu soru-cevap iletişimi arasındaki bu boşluğu incelemiştir:

1. **Uzun Süreli Faz 26 Temel Denetimi (`Doğrulandı / Validated`)**: `best_validation` (`Adım 109.579`, `1,4974` test NLL / `2,160` BPB) ve `latest` (`Adım 176.382`, `1,4662` test NLL / `2,115` BPB; Türkçe bağımsız test `1,4490` NLL / **`2,090` BPB**) kontrol noktalarında SHA-256 bütünlüğü ve `0` sonlu olmayan (`NaN/Inf`) parametre doğrulanmıştır. Tüm temel ağırlıklar `backups/phase26_sustained_baseline/` altına bayt-özdeş olarak yedeklenmiştir.
2. **Uçtan Uca Diyalog Hattı Adli Analizi (`Doğrulandı / Validated`)**: Kaydırılmış yanıt maskelemesinin (`inputs[k]=262 → targets[k]=ilk_yanıt_baytı`, `targetMask=1.0`) ve aynı parça içi soru gradyan akışının (`||∇_emb('?')||_2 = 0,7777`) matematiksel olarak doğru çalıştığı kanıtlanmış; başarısızlığın **altı birincil kök nedeni** nicel olarak ortaya konulmuştur:
   - `corpus_phase26` içindeki ağır Türkçe diyalog kıtlığı (`80` TR diyalog / `87.033 B` = `%0,92` karşısında `5.287` EN diyalog / `9.422.679 B` = `%99,08`; Türkçe gözetimli baytların `%97,39`'unun Vikipedi metinlerinden gelmesi).
   - Uzun OpenAssistant deneme yanıtları (`ortalama 908,5 B`, `%79,75 > 256 B`) nedeniyle `256` baytlık üretim pencerelerinde `<EOS=257>` olasılığının bastırılması ve soru başlangıç koşullandırmasının seyrelmesi.
   - `PFAdaptiveMemoryV6` içindeki tek baytlık durumsallıksız `k_t, v_t, q_t` izdüşümü (`<ASSISTANT_TURN>=262` konumunda farklı sorular arasındaki sorgu farkı = `0,00e+00`; çok baytlı bağlam koşullu Delta bellekte `0,8523`) ve dik olmayan satır-yayılımlı silme (`üzerine yazma MSE = 0,01221` karşısında Delta kuralında `0,000012`).
   - Eski etkileşimli CLI'da turlar arasında `<EOS=257>` ve `<SYSTEM_CONTEXT>` beslenmeden biriken durum kayması (`118,98` L2 normu) ve `214` belgede kalan MediaWiki `=== Eser ==` alt başlık izleri.
3. **Zorunlu Küçük Veri Öğrenebilirlik Kanıtı (`Ezberleme için Doğrulandı, Yeniden İfade Genellemesi için Kısmen Doğrulandı`)**: `160` kontrollü iki dilli soru-cevap ve anahtar-değer örneği üzerinde (`480` adım, `59,70 sn`), `PFUnifiedNeuralArchitectureV2-10M` yanıt NLL değerini `1,6246 → 0,0113` düzeyine indirerek **`%96,88` (`155 / 160`) tam bayt eşleşmesi** elde etmiştir (eğitim öncesi `%0,00`). Bağımsız `64` görülmemiş test sorusunda yanıt NLL `2,2289 → 0,9660` düzeyine iyileşmiş (`%18,75` yeniden ifade tam eşleşmesi, `%12,50` değiştirilmiş soru eşleşmesi, görülmemiş kombinasyon ve olgularda `%0,00`).
4. **Delta Kuralı İlişkisel Bellek ve Özel Metal Çekirdekleri (`Doğrulandı ve Deneysel`)**: `PFDeltaRuleRelationalMemory` ($M_t = M_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$, çok baytlı `(sFast+sMid+sPhrase)/3` bağlam koşullu L2-normalize anahtar/sorgu) ve yazmaç-yerleşik Metal ileri + parçalı ters-zamanlı tam VJP çekirdekleri (`fwdDiff = 2,81e-7`, `wyDiff = 2,98e-7`, `gradCos = 1,0000000`, **`7,26x` hızlanma**: `17,89 ms → 2,46 ms`) gerçeklenmiştir. `48` görülmemiş akıl yürütme testinde doğruluk Faz 26 temelinde **`%0,0` (`0/48`)** iken Seçici-Silme V6 ile **`%41,7` (`20/48`)** ve eş-parametreli Delta Kuralı ile **`%56,2` (`27/48`)** düzeyine yükselmiştir (`+14,5` puan fark).
5. **Gözetimli Diyalog Pekiştirme ve Bilgi Korunumu (`Kısmen Doğrulandı`)**: `Datasets/dialogue_phase27` (`1.599` doğrulanmış iki dilli konuşma ağacı, `468.174` benzersiz bayt, `%0` test sızıntısı) oluşturulmuş; `%30` diyalog / `%70` genel tekrar (`anchorLambda = 0,03`, `520` adım, `[4 × 384]`) ile 104 soruluk iki dilli ölçütte yanıt NLL **`1,7796 → 1,6065`** düzeyine düşürülmüş, `<EOS>` sonlandırma **`%0,0 → %24,0`** düzeyine çıkarılmış, dil tutarlılığı **`%99,04`** olmuş, Türkçe selamlama yanıtı ansiklopedik metin yerine `"Merhaba, bir yardımcı olabilirim?"` yapısına geçmiş ve genel dil modelleme korunmuştur (`1,4733` NLL / **`2,126` BPB**). Bununla birlikte açık uçlu olgusal doğruluk halen sınırlıdır ve daha geniş iki dilli diyalog derlemi gerektirmektedir.

---

## 2. Otomatik Eğitim Süresi Sınırı Uyumu

| Çalıştırma Bölümü | Sinirsel GPU Eğitim Süresi | Durum |
|---|---|---|
| Tanısal Çalıştırma #1 (Kök Neden Keşfi ve Hiperparametre Stres Testi) | `246,04 sn` (`4,10 dk`) | `failedExperimentsLog` altında kayıtlı |
| Üretim Doğrulama Paketi Çalıştırma #2 (Aşama 4, 5 ve 6) | `262,48 sn` (`4,37 dk`) | `Checkpoints/phase27_*` altında kayıtlı |
| CLI Devam Etme (`--resume`) Duman Testi | `4,00 sn` (`0,07 dk`) | Geçici dizinde doğrulandı ve temizlendi |
| **Toplam Otomatik Sinirsel Eğitim Süresi** | **`512,52 sn` (`8,54 dk`)** | **`<= 1.800 sn` (`30,0 dk` üst sınırı içinde)** |

---

## 3. Faz 27 Hedeflerinin Bilimsel Sınıflandırması

| Alt Sistem / Hipotez | Sınıflandırma | Temel Nicel Kanıt |
|---|---|---|
| Uzun Süreli Faz 26 Yedekleme ve Bağımsız Test Denetimi | **Validated (Doğrulandı)** | `0` NaN/Inf; Adım `176.382` genel `2,115` BPB (TR `2,090` BPB) |
| Diyalog Hattı Adli Kök Neden Kanıtı | **Validated (Doğrulandı)** | `%0,92` TR diyalog payı; `%79,8 > 256 B`; `0,00e+00` V6 tek-bayt sorgu farkı |
| Küçük Veri Tam Soru-Cevap Öğrenebilirliği (`160` çift) | **Validated (Doğrulandı)** | `%96,88` (`155/160`) tam eşleşme (`NLL 1,6246 → 0,0113`) |
| Görülmemiş Yeniden İfade / Kombinasyon Genellemesi (`64` test) | **Partially validated (Kısmen doğrulandı)** | `NLL 2,2289 → 0,9660`; `%18,75` yeniden ifade tam eşleşmesi; görülmemiş olgularda `%0` |
| Delta Kuralı Metal İleri + Parçalı Tam VJP | **Validated (Doğrulandı)** | `fwdDiff 2,81e-7`, `gradCos 1,0000000`, `7,26x` Metal hızlanması, `1.002x` daha düşük üzerine yazma hatası |
| 8 Görevli Görülmemiş Bağlamsal Akıl Yürütme (`48` deneme) | **Partially validated (Kısmen doğrulandı)** | `%0,0` (Faz 26) → `%41,7` (Seçici-V6) → **`%56,2` (Delta Kuralı)** |
| Açık Alan Diyalog Pekiştirme ve Genel Dil Korunumu | **Partially validated (Kısmen doğrulandı)** | `RespNLL 1,7796 → 1,6065`, `EOS %0 → %24,0`, `2,126` genel BPB korundu; olgusal doğruluk düşük |
| Yüksek Öğrenme Oranı (`2e-4`) / `%90` OpenAssistant SFT | **Unsuccessful (Başarısız)** | Genel bilgiyi aşındırdı ve üçüncü taraf asistan kimliği üretti; belgelendi ve düzeltildi |
| 50M Birleşik Mimariye Genişleme | **Not implemented (Uygulanmadı)** | Bölüm 23 uyarınca 10M diyalog verisi ve Delta bellek olgunlaşana dek ertelendi |
