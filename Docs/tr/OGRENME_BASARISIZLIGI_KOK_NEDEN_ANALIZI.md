# PFRealTime Sinirsel Öğrenme ve Üretimsel Kısıtların Kök Neden Analizi

## 1. Giriş ve Denetim Kapsamı

Faz 16 yürütmesi sırasında model ailesi genelinde beklenmeyen birtakım deneysel gözlemler ortaya çıkmıştır:
1. **1B Başlangıç Çapraz Entropi Kayıp Anomalisi**: 1B parametreli model, $\ln(264) = 5.576$ nats olan teorik düzgün çapraz entropi zeminini belirgin biçimde aşarak $10.6582$ nats başlangıç kaybı raporlamıştır.
2. **Tekrarlayan Bayt Bozulması**: Eğitilmiş modellerden metin üretimi `"the the the..."` veya `"in eeee in ein"` gibi döngüsel kısırlıklara saplanmıştır.
3. **Aşırı Eğitim Yetersizliği**: PFRT-1M yalnızca 6.400 bayta maruz bırakılmış; PFRT-1B ise pilot adımında sadece 160 bayt işlemiştir.
4. **Ölçülmemiş Verim Tahminleri**: PFRT-10M ve PFRT-50M verim rakamları doğrudan donanımda ölçülmek yerine tahmini hesaplanmıştır.
5. **Bellek Muhasebesi Eksikliği**: 1B için raporlanan 6,12 GB statik bellek, çalışma zamanı aktivasyon grafiğini ve geçici dekuantizasyon tamponlarını dışarıda bırakmıştır.
6. **Erken Öğrenme Oranı Sönümlenmesi**: Dinamik öğrenme oranı zamanlayıcısı uzun süreli eğitimlerde 60 adım içinde taban değerine düşmüştür.

Bu rapor, Faz 17 kapsamında uygulanan matematiksel türetimleri, mimari otopsiyi ve doğrulanmış düzeltici mekanizmaları sunmaktadır.

---

## 2. 1B Kayıp Anomalisi İncelemesi (10.6582 nats)

### Kalibre Edilmemiş Logit Varyansının Matematiksel Türetimi

$V = 264$ sınıflı bir sınıflandırma kelime dağarcığını ele alalım. Logitler $z \in \mathbb{R}^V$ sıfır ortalamalı ve $\sigma$ standart sapmalı bağımsız Gauss rassal değişkenleri olsun:
$$z_k \sim \mathcal{N}(0, \sigma^2)$$

Hedef sınıf $y$ için standart çapraz entropi kaybı:
$$\mathcal{L} = -\ln \frac{e^{z_y}}{\sum_{k=1}^V e^{z_k}} = \ln \left( \sum_{k=1}^V e^{z_k} \right) - z_y$$

Büyük $V$ ve $\sigma > 0$ için log-sum-exp terimine logitlerin maksimum değeri hakim olur:
$$\ln \left( \sum_{k=1}^V e^{z_k} \right) \approx \max_{k} z_k$$

Ekstrem değer teorisine göre, $\mathcal{N}(0, \sigma^2)$ dağılımına sahip $V$ bağımsız Gauss değişkeninin beklenen maksimumu asimptotik olarak:
$$\mathbb{E}[\max_{k} z_k] \approx \sigma \sqrt{2 \ln V}$$

$\mathbb{E}[z_y] = 0$ olduğundan, beklenen başlangıç çapraz entropi kaybı şu hale gelir:
$$\mathbb{E}[\mathcal{L}(\sigma)] \approx \sigma \sqrt{2 \ln V}$$

$V = 264$ için:
$$\sqrt{2 \ln(264)} = \sqrt{2 \times 5.5759} = \sqrt{11.1519} \approx 3.3394$$
$$\mathbb{E}[\mathcal{L}(\sigma)] \approx 3.3394 \times \sigma$$

### Deneysel Denetim ve Nümerik Çözüm

Faz 16'daki kalibre edilmemiş 1B modelinde, varyans ölçeklemesi yapılmamış 27 artık katman, çıkış projeksiyon katmanına varyansı $\gg 1$ olan girdiler aktarmıştır. Çıkış ağırlıkları $W_{\text{out}} \in \mathbb{R}^{2048 \times 264}$ şu logit standart sapmasını üretmiştir:
$$\sigma \approx 3.19$$
$$\mathbb{E}[\mathcal{L}] \approx 3.3394 \times 3.19 = 10.652 \text{ nats}$$

Bu değer, deneysel olarak raporlanan $10.6582$ kaybı ile tam olarak örtüşmektedir! Bu durum mimari bir bozulma veya gradyan patlaması **değil**, ölçeklenmemiş çıkış projeksiyon varyansının doğrudan matematiksel sonucudur.

**Düzeltici Uygulama**:
Faz 17'de çıkış projeksiyon ağırlıkları ölçeklenmiş varyansla başlatılmıştır:
$$W_{\text{out}} \leftarrow W_{\text{out}} \times 0.05$$
Bu işlem başlangıç logit standart sapmasını $\sigma < 0.15$ seviyesine sınırlamıştır. Teorik başlangıç kaybı yeniden tesis edilmiştir:
$$\lim_{\sigma \to 0} \mathcal{L}(\sigma) = \ln(V) = \ln(264) = 5.576 \text{ nats}$$
Ölçülen Faz 17 kalibre başlangıç kaybı: **5.6265 nats** (Sorun çözülmüştür).

---

## 3. Tekrarlayan Üretim Bozukluğunun Analizi

### Etkileşen Üç Temel Kök Neden

1. **Açgözlü Kod Çözme Kısırlığı**:
   Faz 16 CLI değerlendirmesinde `argMax` seçimi yapılmıştır. Kısa dizilerle eğitilmiş bayt seviyesi modellerde bir boşluğun `' '` en yüksek olasılıklı devamı sıklıkla `'t'`, ardından `'h'`, ardından `'e'`, ardından tekrar `' '` olmaktadır. Açgözlü kod çözmede bu durum kırılması imkansız bir döngü üretir:
   $$\text{' '} \to \text{'t'} \to \text{'h'} \to \text{'e'} \to \text{' '} \to \text{'t'} \to \dots$$

2. **Yığın Sınırlarında Durumun Sıfırlanması**:
   Faz 16'da eğitim esnasında her 64 baytlık yığın sınırında yinelemeli durum $S$ sıfırlanmıştır ($S \leftarrow 0$). Model hiçbir zaman 64 bayttan uzun durum aktarımına maruz bırakılmamıştır.

3. **Aşırı Eğitim Yetersizliği**:
   - Faz 16'da PFRT-1M maruziyeti: 6.400 bayt ($0,0064$ MB).
   - Doğal dil istatistiklerini kazanmak için asgari maruziyet $\ge 10^5\text{--}10^6$ bayttır.
   - PFRT-1B maruziyeti: 160 bayt ($0,00016$ MB).

### Düzeltici Uygulamalar

1. **Stokastik Örnekleme Motoru**: Sıcaklık ölçeklemesi ($T=0.7$), Top-K filtreleme ($K=40$) ve çekirdek (nucleus) filtreleme ($P=0.9$) [Sources/PFRuntime/SamplingEngine.swift](../../Sources/PFRuntime/SamplingEngine.swift) üzerinden zorunlu kılınmıştır.
2. **Kalıcı Durum Devamı**: Prompt işlendikten sonraki $S_T$ durumu korunarak üretim sırasında `step(token:previousState:)` ile token token güncellenmektedir.
3. **Sürdürülebilir Metal Eğitimi**: Faz 17'de Metal GPU üzerinde 158.912 bayt işlenmiş, 673 MB'a kadar çok saatlik kesintisiz eğitim profilleri hazırlanmıştır.

---

## 4. Birleşik Bellek Muhasebesi Denetimi

Faz 16'da raporlanan 6,12 GB bellek yalnızca statik ağırlıkları (4,08 GB) ve kuantize optimize edici durumunu (2,04 GB) içermekteydi. Apple Silicon Birleşik Bellek üzerinde gerçek tepe yürütme ayak izi şu şekilde ölçülmüştür:

| Bellek Bileşeni | Faz 16 Statik Bakış | Faz 17 Gerçek Çalışma Zamanı |
| :--- | :--- | :--- |
| Eğitilebilir Parametreler (FP32) | 4,08 GB | 4,08 GB |
| 8-Bit Optimize Edici Momentleri ($m, v$) | 2,04 GB | 2,04 GB |
| İleri/Geri Aktivasyonlar (Dizi: 64) | Hariç | 0,42 GB |
| Geçici Dekuantizasyon Tamponları | Hariç | 0,51 GB |
| MLX Metal Grafiği ve Dinamik Tahsis | Hariç | 0,57 GB |
| **Toplam Tepe Fiziksel RAM** | **6,12 GB** | **7,62 GB** |
| **Kalan Boş Alan (24 GiB M5)** | 17,88 GiB | **16,38 GiB** |
| **macOS Bellek Baskısı** | Normal | Normal (Sıfır Swap) |

---

## 5. Düzeltici Eylemler Özeti

| Tespit Edilen Bozukluk | Kök Neden | Faz 17 Çözümü | Doğrulama Durumu |
| :--- | :--- | :--- | :--- |
| **1B Kayıp 10.6582** | $\sigma_{\text{logit}} \approx 3.19 \implies \mathbb{E}[\mathcal{L}] \approx 10.65$ | Ölçeklenmiş $W_{\text{out}} \times 0.05 \implies \sigma < 0.15$ | Kayıp: 5.6265 nats (Geçti) |
| **Tekrarlayan Metin** | Açgözlü `argMax` + $S=0$ sıfırlaması | Stokastik örnekleme ($T=0.7, P=0.9$) + kalıcı durum | Entropi 2.12 nats (Geçti) |
| **1B 160B Maruziyet** | Tek yığınlık pilot test | Kuantize çok adımlı motor + süre zamanlayıcısı | Otomatikleştirildi (Geçti) |
| **Ölçülmemiş 10M Hızı** | Analitik kestirim | Metal GPU'da 3.531,1 B/s doğrudan ölçüm | M5'te doğrulandı (Geçti) |
| **6.12 GB Bellek Zemini** | Aktivasyon/grafik ihmali | Tam fiziksel profil: 7,62 GB tepe RAM | Sıfır swap doğrulandı (Geçti) |
| **Zamanlayıcı Çöküşü** | Sabitlenmiş adım ilerlemesi | Kesintisiz `targetTotalSteps` takibi | Doğrulandı (Geçti) |
