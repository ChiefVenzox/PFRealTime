# PFParallelState1B Mimarisi ve Matematiksel Temelleri

## 1. Matematiksel Mimari Spesifikasyonu

`PFParallelState1B`, 1 Milyar parametre ölçeği için bağımsız olarak geliştirilmiş, çok katmanlı doğrusal çağrışımlı özyineleme mimarisidir.

### Hiperparametreler:
- **Özyinelemeli Katman Sayısı:** $L = 27$
- **Girdi / Model Boyutu:** $D_{in} = 2048$
- **Özyinelemeli Durum Boyutu:** $D_{state} = 4608$
- **Dağarcık Boyutu:** $V = 264$ (256 ham bayt + 8 kontrol belirteci)

---

## 2. Katman Bazında Matematiksel İşlemler

$l \in \{1, \dots, L\}$ katmanı ve $X \in \mathbb{R}^{B \times T \times D_{in}}$ girdi dizisi için:

1. **Kapı ve Girdi İzdüşümleri:**
   $$A_t = \sigma(X_t W_A + b_A) \in \mathbb{R}^{B \times D_{state}}$$
   $$B_t = X_t W_B + b_B \in \mathbb{R}^{B \times D_{state}}$$
   $$G_t = \sigma(X_t W_{gate} + b_{gate}) \in \mathbb{R}^{B \times D_{state}}$$

2. **Çağrışımlı Doğrusal Özyineleme:**
   $$S_t = A_t \odot S_{t-1} + B_t \in \mathbb{R}^{B \times D_{state}}$$

3. **Kapılı Çıktı İzdüşümü ve Kalıntı Bağlantı:**
   $$Y_t = (S_t \odot G_t) W_{proj} + b_{proj} \in \mathbb{R}^{B \times D_{in}}$$
   $$H_t = \text{LayerNorm}(X_t + Y_t) \in \mathbb{R}^{B \times D_{in}}$$

---

## 3. Kesin Parametre Muhasebesi

- **Belirteç Gömme:** $V \times D_{in} = 264 \times 2048 = 540.672$
- **Çıktı Başlığı:** $D_{in} \times V + V = 2048 \times 264 + 264 = 540.936$
- **Katman Başına Parametreler:**
  - $W_A, W_B, W_{gate} \in \mathbb{R}^{2048 \times 4608}$: $3 \times 9.437.184 = 28.311.552$
  - $b_A, b_B, b_{gate} \in \mathbb{R}^{4608}$: $3 \times 4608 = 13.824$
  - $W_{proj} \in \mathbb{R}^{4608 \times 2048}$: $9.437.184$
  - $b_{proj} \in \mathbb{R}^{2048}$: $2048$
  - $\gamma, \beta \in \mathbb{R}^{2048}$: $2 \times 2048 = 4096$
  - **Katman Başına Toplam:** $37.768.704$ parametre
- **27 Katman Toplamı:** $27 \times 37.768.704 = 1.019.755.008$
- **Kayıtlı Kesin Parametre:**
  $$1.019.755.008 + 540.672 + 540.936 = \mathbf{1.020.836.616 \text{ parametre}}$$
  $$\text{1.0B Sapması} = \frac{1.020.836.616 - 1.000.000.000}{1.000.000.000} = \mathbf{+\%2,08} \quad (\text{Hedef Tolerans: } \pm \%5,0)$$
