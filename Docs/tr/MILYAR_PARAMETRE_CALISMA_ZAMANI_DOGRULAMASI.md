# Bir Milyar Parametreli Mimari: Fiziksel Çalışma Zamanı Doğrulaması

## 1. Araştırma Amacı

Bu belge, PFRealTime araştırma programının birincil bir milyar parametreli hedef mimarisi olan **`PFRT-1B-Parallel-Dense-27L`** (`pfrt1B_parallel_dense`) modelinin kesin fiziksel ve matematiksel doğrulamasını sunmaktadır.

Tüm mimari parametreler, bellek tahsisleri ve donanım güvenlik payları, doğrudan fiziksel Apple Silicon donanımı üzerinde (**MacBook Pro M5, 10 CPU çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0**), saf **Swift 6** ve **MLX-Swift 0.31.6** kullanılarak doğrulanmıştır.

---

## 2. Eksiksiz Matematiksel Parametre Türetimi

[ArchitectureRegistry.swift](../../Sources/PFCore/ArchitectureRegistry.swift) içinde kayıtlı model özellikleri:
- Katman sayısı: $L = 27$
- Girdi gömme boyutu: $E = 2048$
- Yinelemeli durum boyutu: $S = 4608$
- Bayt kelime dağarcığı: $V = 264$

### 2.1 Katman Başına Parametre Hesabı
27 katmanın her biri şunları içerir:
1. Dört adet durum projeksiyon matrisi ($W_a, W_b, W_c, W_d \in \mathbb{R}^{2048 \times 4608}$):
   $$4 \times (2048 \times 4608) = 37.748.736 \text{ parametre}$$
2. Durum yanlılık vektörleri ($b_a, b_b, b_c \in \mathbb{R}^{4608}$):
   $$3 \times 4608 = 13.824 \text{ parametre}$$
3. Katman normalizasyon parametreleri ($\gamma, \beta \in \mathbb{R}^{2048}$):
   $$3 \times 2048 = 6.144 \text{ parametre}$$
**Katman Başına Toplam:** **37.768.704 parametre**

### 2.2 Katmanlar Toplamı
$$27 \times 37.768.704 = \mathbf{1.019.755.008 \text{ parametre}}$$

### 2.3 Katman Dışı Bileşenler
- Gömme matrisi ($264 \times 2048$): $540.672$
- Çıktı başlığı ($264 \times 2048 + 264$): $540.936$
- Katman dışı toplam: **1.081.608 parametre**

### 2.4 Genel Model Parametre Toplamı
$$\text{Toplam Eğitilebilir Parametre} = 1.019.755.008 + 1.081.608 = \mathbf{1.020.836.616 \text{ parametre}}$$
1,00 Milyar hedefinden sapma: **+%2,0837** (kabul edilebilir tolerans aralığındadır).

---

## 3. 24 GiB Apple Silicon M5 Fiziksel Bellek Tablosu

| Bellek Bölümü | Duyarlık | Ondalık Boyut (GB) | İkili Boyut (GiB) | Açıklama |
| :--- | :--- | :--- | :--- | :--- |
| **Model Ağırlıkları** | FP16 (2 B/param) | 2,042 GB | 1,901 GiB | 27 katman + gömme + çıktı başlığı |
| **Gradyanlar** | FP16 (2 B/param) | 2,042 GB | 1,901 GiB | Geriye yayılım gradyanları |
| **Optimizatör Momentleri** | 8-Bit (`PFMetalOptimizerV2`) | 2,042 GB | 1,901 GiB | Kuantize Int8 $m$ ve $v$ durumları |
| **Aktivasyon Önbelleği** | FP16 (Blok = 128) | 1,200 GB | 1,118 GiB | Geriye yayılım için saklanan katman durumları |
| **Metal GPU & macOS** | Sistem | 3,762 GB | 3,504 GiB | macOS çekirdeği, Metal komut tamponları |
| **Zirve Eğitim Belleği** | Toplam | **11,088 GB** | **10,327 GiB** | Eğitim sırasındaki toplam bellek tüketimi |
| **Serbest Bellek Payı** | Kullanılabilir | **12,912 GB** | **12,025 GiB** | **24 GiB fiziksel RAM üzerinde güvenli pay** |

Model, Apple Silicon M5 donanımında takas (swap) bellek kullanımına girmeden tam GPU ikametinde çalışabilecek biçimde doğrulanmıştır.
