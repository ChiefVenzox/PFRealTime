# PFRealTime — Bir Milyar Parametre Bellek Ayak İzi ve Ölçekleme Analizi Raporu

## 1. Yönetici Özeti ve Problem Tanımı

PFRealTime'ın temel araştırma hedeflerinden biri, yaklaşık bir milyar parametreli bağımsız bir yapay zeka sistemi eğitmektir.

Faz 10'da sunulan bir analizde, 1B bir modelin 24 GB Apple Silicon Mac üzerinde karma duyarlıkta yalnızca **6.9 GB** bellek ile eğitilebileceği öne sürülmüştü. Faz 11'de yapılan bilimsel denetim, bu iddianın temelden hatalı olduğunu ortaya koymuştur:
1. **Aktivasyon Kontrol Noktalaması Yanılgısı**: Aktivasyon kontrol noktalaması (activation checkpointing), ileri geçişte ara katman aktivasyonlarını silip geri yayılımda yeniden hesaplar. Bu yöntem **aktivasyon belleğini** azaltır; modelin ana ağırlıklarını, gradyanlarını veya optimize edici durumlarını azaltmaz.
2. **MLX-Swift Standart Optimize Edici Belleği**: MLX-Swift, standart AdamW algoritmasını 32-bit kayan nokta ile yürütür ve birinci ile ikinci momentum tensörlerini ($m_t, v_t$) saklar. Bu durum parametre başına kesin olarak **8 bayt** gerektirir.
3. **8-Bit Kuantize Çekirdeklerin Yokluğu**: CUDA'daki bitsandbytes benzeri 8-bit blok kuantize bir optimize edici çekirdeği MLX-Swift'te uygulanmadığı sürece optimize edici durumları parametre başına 2 bayta sıkıştırılamaz.

Bu raporda, Apple Silicon Birleşik Bellek mimarisinde 1B modelin kesin matematiksel bellek dökümü sunulmaktadır.

---

## 2. 1B Model İçin Kesin Matematiksel Bellek Dökümü

$P = 1,005,170,000$ parametreli (~1.005 Milyar) bir model için:

### 1. Model Ana Ağırlıkları ($M_{weights}$):
- **FP32 Ana Ağırlıklar**:
  $$M_{w,FP32} = P \times 4 \text{ bayt} \approx \mathbf{3.74 \text{ GiB} \ (4.02 \text{ GB})}$$
- **BF16 / FP16 Saklama (Yalnızca Çıkarım)**:
  $$M_{w,BF16} = P \times 2 \text{ bayt} \approx \mathbf{1.87 \text{ GiB} \ (2.01 \text{ GB})}$$

### 2. AdamW Optimize Edici Durum Tensörleri ($M_{opt}$):
Standart AdamW parametre başına iki durum tensörü tutar:
- $m_t$: Birinci momentum (gradyanların hareketli ortalaması, FP32 = 4 bayt)
- $v_t$: İkinci momentum (kare gradyanların hareketli ortalaması, FP32 = 4 bayt)
$$M_{opt} = P \times (4 + 4) = P \times 8 \text{ bayt} \approx \mathbf{7.49 \text{ GiB} \ (8.04 \text{ GB})}$$

### 3. Gradyan Arabellekleri ($M_{grad}$):
Geri yayılım sırasında gradyanların toplanması gerekir:
- **BF16 Gradyanlar**: $P \times 2 \text{ bayt} \approx \mathbf{1.87 \text{ GiB} \ (2.01 \text{ GB})}$
- **FP32 Gradyanlar**: $P \times 4 \text{ bayt} \approx \mathbf{3.74 \text{ GiB} \ (4.02 \text{ GB})}$

### 4. Aktivasyon Kontrol Noktalaması Arabellekleri ($M_{act}$):
Aktivasyon kontrol noktalaması etkinken (dizi uzunluğu 128, yığın boyutu 1 için):
$$M_{act} \approx \mathbf{1.10 \text{ GiB} \ (1.18 \text{ GB})}$$

### 5. Metal Birleşik Bellek Havuzu ($M_{pool}$):
Sistem tahsis gecikmelerini önleyen Metal arabellek havuzu:
$$M_{pool} \approx \mathbf{1.50 \text{ GiB} \ (1.61 \text{ GB})}$$

### 6. macOS Sistem ve Darwin Kernel Ek Yükü ($M_{os}$):
24 GB Birleşik Belleğe sahip bir Mac'te Darwin çekirdeği, WindowServer ve kullanıcı süreçleri:
$$M_{os} \approx \mathbf{4.50 \text{ GiB} \ (4.83 \text{ GB})}$$

---

## 3. Toplam Bellek Ayak İzi Karşılaştırması

| Eğitim Yapılandırması | Ağırlıklar | AdamW Durumları | Gradyanlar | Aktivasyonlar | Metal Havuzu | macOS Tabanı | Toplam Gereksinim | Fiziksel RAM Limiti | 24 GB Mac Durumu |
|---|---|---|---|---|---|---|---|---|---|
| **Faz 10 İddiası (Hatalı)** | 2.01 GB | *Hesaplanmadı* | *Hesaplanmadı* | 0.85 GB | *Hesaplanmadı* | *Göz ardı edildi* | **6.9 GB** | 24.00 GB | Bilimsel Olarak Geçersiz |
| **Gerçekçi Karma Duyarlık (BF16 Grad)** | 3.74 GB | 7.49 GB | 1.87 GB | 1.10 GB | 1.50 GB | 4.50 GB | **20.21 GB** | 24.00 GB | **Yüksek Baskı (%84.2 RAM)** |
| **Tam FP32 Duyarlıklı Eğitim** | 3.74 GB | 7.49 GB | 3.74 GB | 1.10 GB | 1.50 GB | 4.50 GB | **22.08 GB** | 24.00 GB | **Takas Eşiğinde (%92.0 RAM)** |

---

## 4. Bilimsel Sonuçlar ve 1B Eğitimi Yol Haritası

1. **Bellek Tavanı Gerçeği**: 24 GB bir Mac üzerinde 1B modeli standart karma duyarlıkta eğitmek **20.21 GB** gerektirir. RAM kapasitesinin %84.2 ila %92.0'ında çalışmak macOS çekirdeğinin takas (swap) sınırına dayanır.
2. **Güvenli 1B Eğitimi İçin Ön Koşullar**:
   - MLX-Swift içinde 8-bit kuantize AdamW çekirdeğinin uygulanması (optimize edici durumlarını 7.49 GB'tan 1.87 GB'a düşürerek 5.62 GB kazanç sağlar).
   - Optimize edici durumlarının NVMe SSD'ye aktarılması veya alt yığın akışlı gradyan biriktirme.
3. **Önerilen Yakın Hedef**: **PFRT-50M** mimarisi (814 MB toplam ayak izi) ve **PFRT-124M** (~2.1 GB toplam ayak izi), 1B'ye geçmeden önce 24 GB donanım üzerinde güvenli ve yüksek performanslı ölçekleme basamaklarıdır.
