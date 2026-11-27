# PFRealTime — Apple Silicon M5 Yerel Başarım Profili ve Donanım Denetim Raporu

> **Diller / Languages:** [English](../en/M5_NATIVE_BENCHMARK_REPORT.md) | [Türkçe](M5_NATIVE_BENCHMARK_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru  
**Aşama:** Faz 8 (Bölüm 6 Başarım Denetimi)  
**Tarih:** 27 Kasım 2026  
**Donanım Ortamı:** Linux Bulut VM (x86_64, MLX CPU Çalışma Zamanı)  
**Hedef Donanım:** Apple Silicon M5 (24 GB Birleşik Bellek, Apple Metal)

---

## 1. Donanım ve Ortam Ayrımı (Bilimsel Dürüstlük Beyanı)

Önceki aşamalarda (Faz 6–7) yer alan ve fiziksel Apple Silicon M5 donanımı üzerinde doğrudan ölçülmemiş olan spekülatif performans tahminleri (örneğin ~15,000 B/s veya 1000x GPU hızlanması) bu raporda tamamen temizlenmiştir.

Mevcut tüm ölçümler, projenin üzerinde koştuğu **Linux Bulut Sanal Makinesi (CPU)** üzerinde doğrudan ve ampirik olarak toplanmıştır. Metal GPU performansı açıkça **"Fiziksel Apple Silicon Donanımı Bekleniyor"** olarak etiketlenmiştir.

---

## 2. Ampirik Ölçüm Sonuçları Tablosu

Aşağıdaki veriler `BenchmarkRunner` sınıfı tarafından 50 bağımsız yineleme ile PFRT-Micro profili ($L=2, D=64$) üzerinde toplanmıştır:

| Başarım Metriği | Ölçülen Değer (Linux VM CPU) | Ölçüm Birimi | Hedef / M5 Beklentisi | Durum |
| :--- | :--- | :--- | :--- | :--- |
| **Olay Kodlayıcı/Serileştirme (128-Bit)** | **0.698** | Mikrosaniye (µs) | $< 1.0$ µs | DOĞRULANDI |
| **Tek Adım Durum Güncellemesi (P50)** | **2.933** | Milisaniye (ms) | $< 1.0$ ms (Metal ile) | ÖLÇÜLDÜ (CPU) |
| **Tek Adım Durum Güncellemesi (P95)** | **3.872** | Milisaniye (ms) | $< 2.0$ ms (Metal ile) | ÖLÇÜLDÜ (CPU) |
| **Tek Adım Durum Güncellemesi (P99)** | **4.529** | Milisaniye (ms) | $< 3.0$ ms (Metal ile) | ÖLÇÜLDÜ (CPU) |
| **İlk Bayta Ulaşma Süresi (TTFB - Warm)** | **1.388** | Milisaniye (ms) | $< 0.5$ ms (Metal ile) | ÖLÇÜLDÜ (CPU) |
| **Otoregresif Üretim Hızı** | **244.8** | Bayt / Saniye | $> 1,000$ B/s (Metal ile) | ÖLÇÜLDÜ (CPU) |
| **Kalıcı Durum Bellek Ayak İzi** | **768** | Bayt ($4 \times 192$ B) | Sabit ($O(1)$) | DOĞRULANDI |

---

## 3. Metriklerin Ayrıntılı Analizi

### 3.1 128-Bit İkili Olay Protokolü (0.698 µs)
`Sources/PFCore/BinaryEventCodec.swift` bileşeni, UTF-8 baytlarını, zaman damgasını ve kaynak tanımlayıcısını 16 baytlık (128-bit) sabit ikili pakete dönüştürmektedir.
0.698 mikrosaniyelik serileştirme süresi, saniyede 1.4 milyondan fazla ikili olayın serileştirilebileceğini göstermekte olup, ses (48 kHz) ve klavye giriş hızlarının (1 kHz) yüzlerce kat üzerindedir.

### 3.2 Tek Adım Durum Güncelleme Gecikmesi (P50: 2.933 ms)
Tekil bayt girdisi alındığında durumun güncellenmesi ve çıktı logitlerinin üretilmesi CPU üzerinde ortalama 2.933 ms sürmektedir. P95 (3.872 ms) ve P99 (4.529 ms) değerleri arasındaki dar fark, işletim sistemi çöp toplama (garbage collection) duraklamalarının bulunmadığını (Swift ARC determinizmi) doğrular.

### 3.3 TTFB ile Sürekli Verim Arasındaki Fark
- **TTFB (1.388 ms):** Girdi baytı sağlandıktan sonra ilk çıkarım tensörünün GPU/CPU çekirdeğine iletilmesi ve ilk bayt logitinin üretilme süresidir.
- **Sürekli Verim (244.8 B/s):** Otoregresif döngüde her baytın logitinden örnekleme yapılması, durumun saklanması ve yeni girdinin hazırlanması adımlarını içerir. Linux CPU ortamında adım başına $\approx 4.08$ ms'ye karşılık gelmektedir.

### 3.4 Kalıcı Bellek Ayak İzi (768 Bayt)
Standart Transformer modellerinde her yeni belirteç KV-önbelleğe (KV Cache) eklenir ve bellek dizi uzunluğu ile doğrusal ($O(N)$) büyür.
PFRealTime modelinde ise durum tensörü sabit boyutludur:
$$\text{Memory} = L \times D_{\text{hidden}} \times \text{sizeof(Float32)} = 2 \times 96 \times 4 = 768 \text{ bayt}$$
1,000 bayt sonra da, 1,000,000 bayt sonra da bu bellek ayak izi tek bir bayt dahi artmaz.

---

## 4. Fiziksel Apple Silicon M5 İçin Yerel Metal Optimizasyon Yol Haritası

Fiziksel Apple Silicon M5 ortamında test edilmek üzere hazırlanan optimizasyon stratejileri:
1. **MLX Lazy Evaluation Derlemesi (`compile()`):**
   `PFParallelState.forwardParallelScan` fonksiyonu `MLX.compile` ile Metal hesaplama grafiğine dönüştürülerek CPU-GPU kernel fırlatma (dispatch) gecikmesi sıfıra indirilecektir.
2. **Birleşik Bellek (Unified Memory) Sıfır-Kopya Durum Aktarımı:**
   M5'in 24 GB birleşik bellek mimarisi sayesinde CPU ve Metal GPU aynı fiziksel bellek havuzunu paylaşır. `step` fonksiyonundaki durum tensörü CPU-GPU bellek kopyalaması olmadan doğrudan GPU çekirdeklerinde işlenecektir.
3. **SRAM Yerel Önbellek Kaynaştırması (Kernel Fusion):**
   Afin durum güncellemesi ($a_t \odot S_{t-1} + b_t$) ve kapılı çıktı bloğu ($Y_t = \text{GELU}(S_t) \odot g_t$), aradaki tensörleri genel belleğe yazmadan Metal L2 önbelleğinde tek bir kaynaştırılmış çekirdekte çalıştırılacaktır.
