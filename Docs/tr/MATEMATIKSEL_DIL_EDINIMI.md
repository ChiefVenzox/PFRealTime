# PFRealTime Mimarisi İçin Doğal Dil Ediniminin Matematiksel İlkeleri

## 1. Genel Bakış ve Kuramsal Çerçeve

Geleneksel dil modelleri, metin dizilerini yapay sözcük parçalarına ayıran alt-kelime tokenizer'larına (BPE, WordPiece, SentencePiece) dayanır. PFRealTime ise sabit sözlükleri ve harici dilsel önkabulleri tamamen dışlayarak doğrudan 8-bit ayrık ham bayt olayları ($V = 264$) üzerinde çalışır.

Temel bilimsel soru şudur: **Sürekli bir durum-uzayı özyinelemeli mimarisi; heceler, biçimbirimler (morfoloji), kelime sınırları ve sözdizim gibi üst düzey dilsel temsilleri yapılandırılmamış bir ham bayt akışından nasıl edinir?**

## 2. Çok Zaman-Ölçekli Zamansal Rezonans

Doğal dil zaman ekseninde hiyerarşik bir yapı sergiler:
- **Hızlı Ölçek** ($\tau \sim 1 - 4$ bayt): Alt-kelime fonotaktiği, harf geçişleri, diftonglar (ör. `th`, `sh`, `ch`, `lar`, `ler`).
- **Orta Ölçek** ($\tau \sim 5 - 20$ bayt): Sözcüksel biçimbirimler, kelime sınırları, boşluk ve noktalama (ör. `discovery`, `öğreniminde`).
- **Yavaş Ölçek** ($\tau \sim 20 - 100$ bayt): Sözdizimsel yan tümceler, özne-yüklem uyumu, durum ekleri.
- **Ultra-Yavaş Ölçek** ($\tau \sim 100 - 3000+$ bayt): Söylem konusu, anlatı bağlamı, anlamsal kalıcılık.

`PFAdaptiveMemoryV5` mimarisinde zamansal rezonans, geometrik olarak kademelendirilmiş 4 sönümlenme bandıyla sağlanır:
$$h_{\text{hızlı}, t} = \sigma(-r_{\text{hızlı}, t}) \odot h_{\text{hızlı}, t-1} + (1 - \sigma(-r_{\text{hızlı}, t})) \odot \tilde{h}_{\text{hızlı}, t}$$
$$h_{\text{orta}, t} = \sigma(-r_{\text{orta}, t}) \odot h_{\text{orta}, t-1} + (1 - \sigma(-r_{\text{orta}, t})) \odot \tilde{h}_{\text{orta}, t}$$
$$h_{\text{yavaş}, t} = \sigma(-r_{\text{yavaş}, t}) \odot h_{\text{yavaş}, t-1} + (1 - \sigma(-r_{\text{yavaş}, t})) \odot \tilde{h}_{\text{yavaş}, t}$$
$$h_{\text{ultra}, t} = \sigma(-r_{\text{ultra}, t}) \odot h_{\text{ultra}, t-1} + (1 - \sigma(-r_{\text{ultra}, t})) \odot \tilde{h}_{\text{ultra}, t}$$

Sürdürme oranlarının kesin üstel yarılanma ömürleriyle ($t_{1/2} = [1.7\text{ B}, 13.9\text{ B}, 121.7\text{ B}, 2980.0\text{ B}]$) yapılandırılması sayesinde mimari akustik-dilsel bir filtre bankası gibi davranarak kısa vadeli geçiş istatistiklerini uzun vadeli tematik durumlardan otomatik olarak ayrıştırır.

## 3. Dilsel Belirmenin Matematiksel Mekanizması

### 3.1 Unigram ve Entropi Azalımı
Ağırlıkların ilk başlatılmasında model çıkışları $V = 264$ simge üzerinde tekdüze dağılıma yaklaşır:
$$H_{\text{tekdüze}} = \ln(264) \approx 5.5759\text{ nat} \quad (8.044\text{ bit/bayt})$$
İlk adımlarda (0–40. adımlar), gradyanlar unigram öncüllerini doğal dil istatistiklerine hizalayarak çapraz entropi kaybını hızla düşürür:
$$P(\text{boşluk}) \approx 0.18, \quad P(\text{'e'}) \approx 0.08, \quad P(\text{'a'}) \approx 0.07$$
Bu durum doğrulama kaybını 5.58 nat'tan ~3.80 nat seviyesine ($H \approx 5.48$ bit/bayt) indirir.

### 3.2 Alt-Kelime Geçiş Kümeleri
Hızlı ve orta bellek durumları oturdukça (40–120. adımlar), özyinelemeli matris karakter bağlamlarını gizil manifoldlarda kümelendirir. Örneğin `'t'` harfi koşullandığında bir sonraki belirteç olasılık dağılımı `'h'` ($P \approx 0.45$) veya `'o'` ($P \approx 0.20$) etrafında keskinleşerek İngilizce digrafları (`th`, `to`) oluşturur. Türkçe metinlerde ise `'l'` harfinden sonra `'a'` ve `'e'` olasılıkları keskinleşerek ek morfolojisini (`la`, `le`, `lar`, `ler`) belirginleştirir.

### 3.3 Kelime Sınırı İndüksiyonu
Boşluk karakteri doğal nesirde en sık geçen simge olduğundan (baytların yaklaşık %19'u), kelime sınırı tahmini entropi çöküşünün ana çekim noktasıdır. Faz 23'te modelin kelime sınırı boşluk oranı **%19.27**'ye ulaşarak doğal dil aralığını (%14–22) tam olarak yakalamıştır. Eksiksiz doğal sözcükler (`a`, `at`, `o`, `as`, `it`, `do`, `or`), kararlı sınır tahminleri ile alt-kelime morfemlerinin kesişim noktasında kendiliğinden belirir.

## 4. Doğrulama ve Deneysel Kanıtlar

- **UTF-8 Geçerliliği**: %100.0 temiz çoklu bayt yeniden inşası.
- **Kelime Parçacığı Üretimi**: İstem başına 8.05 parçacık (Faz 22'ye göre 3.8 kat artış).
- **Belirme Düzeyi**: Karakter düzeyinden **Beliren Sözcüksel (Emergent Lexical)** düzeye yükseldi.
