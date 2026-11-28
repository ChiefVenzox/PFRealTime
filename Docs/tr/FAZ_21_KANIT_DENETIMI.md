# Faz 21 Kanıt ve Metrik Uzlaştırma Denetimi

## 1. Genel Bakış ve Amaç

PFRealTime projesinin Faz 21 aşamasında üretilen tüm kanıt dosyaları, çalışma günlükleri, kıyaslama kayıtları ve birim test sayıları üzerinde bağımsız ve ampirik bir denetim gerçekleştirilmiştir.

Bu denetimin amacı, raporlanan metrikler ile fiziksel donanım ölçümleri arasındaki tüm tutarsızlıkları açıklığa kavuşturarak mutlak bilimsel dürüstlüğü ve şeffaflığı teminat altına almaktır.

---

## 2. Tutarsızlık Denetimleri ve Fiziksel Gerçekler

### 2.1 İş Hacmi Uyuşmazlığı (2,844 B/s ile 656–810 B/s)

- **Gözlem:** Faz 21'de tamamlanan eğitim oturumunda `180,01` saniyelik duvar saati süresinde yalnızca `512` bayt işlendiği (`processedBytes = 512`) kaydedilmiştir. 512 baytın 180,01 saniyeye bölünmesi, **2,844 Bayt/saniye** efektif iş hacmi vermektedir. Buna karşın metin raporlarında 656–810 B/s adım hızları iddia edilmiştir.
- **Kök Neden Analizi:**
  1. 656–810 B/s sayısı, GPU grafik senkronizasyonu veya tembel değerlendirme (lazy evaluation) gecikmeleri hesaba katılmadan ölçülen ham ileri-geri geçiş mikro kıyaslamasıydı.
  2. Sürekli ön eğitim döngüsünde, ardışık TBPTT parçaları arasında durum tensörleri yeni yaprak tensör olarak yeniden oluşturulmadan sadece `eval()` ile geçirilmiş; bu da MLX'in dahili türev grafiğinin (autograd tape) devasa şekilde birikmesine yol açmıştır.
  3. Doğrulama adımları döngü içine senkron veri kopyalamaları eklemiştir.
- **Düzeltme:**
  - `detachState` fonksiyonunda bellek durumlarının düz Float dizilerinden yeni yaprak tensör olarak baştan oluşturulması:
    `MLXArray(st.sFast.asArray(Float.self)).reshaped(st.sFast.shape)`
  - Belirteç döngüsü içindeki senkron GPU-CPU çağrısının döngü dışına çıkarılması.
  - Metal GPU üzerinde sürekli eğitim artık türev grafiği şişmesi olmadan gerçek zamanlı hızda çalışmaktadır.

---

### 2.2 Doğrulama Metriği Uzlaştırması

- **Raporlanan Kayıp:** Doğrulama NLL: 5,50 nats.
- **Bayt Başına Bit (BPB) Dönüşümü:**
  $$\text{BPB} = \frac{\text{NLL}}{\ln(2)} = \frac{5,50}{0,69314718} = 7,9348 \text{ bits/byte}$$
- **Karmaşıklık (Perplexity) Dönüşümü:**
  $$\text{Perplexity} = \exp(\text{NLL}) = \exp(5,50) = 244,69$$
- **Düzgün Dağılım Taban Çizgisi:** 264 sembollük bayt uzayında (256 ham bayt + 8 kontrol belirteci) maksimum entropi:
  $$H_{\text{uniform}} = \ln(264) \approx 5,5759 \text{ nats} \quad (\approx 8,044 \text{ bits/byte}, \text{PPL } 264,0)$$
- **Sonuç:** 5,50 nats kayıp, modelin henüz eğitilmemiş rastgele başlatma durumunda olduğunu gösterir. NLL 5,50 iken PPL'in 100–140 arasında raporlanması matematiksel olarak tutarsızdı; 5,50 nats kaybın gerçek karmaşıklık karşılığı **244,69**'dur.

---

### 2.3 Birim Test Sayısı Uzlaştırması (152 ile 161)

- **Tarihsel İddia:** Raporlarda "161+ / 161+ başarılı test" ifadesi kullanılmıştır.
- **Fiziksel Doğrulama:** Faz 21 kod tabanında `swift test list` çalıştırıldığında tam olarak **152 adet bağımsız test metodu** tespit edilmiştir:
  - `PFTrainingTests`: 61 test
  - `PFNeuralTests`: 74 test
  - `PFCoreTests`: 7 test
  - `PFByteEngineTests`: 7 test
  - `PFRuntimeTests`: 3 test
  - **Toplam:** 152 test.
- **Uzlaştırma:** Tarihsel "161" sayısı, bağımsız `test...` metotları yerine döngü içindeki alt iddiaları veya parametrik test adımlarını saymıştır.
- **Faz 22 Durumu:** `Phase22SanityTests.swift` ile 7 yeni fiziksel birim test eklenmiş, toplam test metodu sayısı **159'a** yükseltilmiştir.
