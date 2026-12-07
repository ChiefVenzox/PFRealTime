# Hata Düzeltmeli Delta Kuralı İlişkisel Sinirsel Bellek

**Kaynak Gerçekleme:** `Sources/PFNeural/PFDeltaRuleRelationalMemory.swift`  
**İzole Deneysel Kontrol Noktası:** `Checkpoints/phase27_delta_memory_experimental/latest`

---

## 1. `PFAdaptiveMemoryV6` İçinde Saptanan Yapısal Sınırlamalar (Bölüm 12)

1. **Tek Baytlık Durumsallıksız Anahtar ve Sorgular**: `k_t, v_t, q_t` yalnızca o anki `embedding[token_t]` vektöründen üretildiği için `<ASSISTANT_TURN> = 262` sembolünde farklı sorular arasındaki sorgu farkı tam **`0,00e+00`** idi.
2. **Satır-Yayılımlı Seçici Silme**: $M_t = M_{t-1} \odot (1 - w_t e_t \mathbf{1}^\top) + w_t k_t v_t^\top$ kuralı dik alt uzayları korumadığı için anahtar güncellemede eski değer izi (`üzerine yazma MSE = 0,012213`) ve ilişkili anahtarlarda çarpışma (`çarpışma MSE = 0,023538`) üretmekteydi.

---

## 2. `PFDeltaRuleRelationalMemory` Matematiksel Formülasyonu

`PFUnifiedNeuralArchitectureV2_DeltaExperimental` (`10.130.201` parametre; standart `V2-10M` ile `10.130.329` bütçesinde eşleştirilmiş) sabit boyutlu $M_t \in \mathbb{R}^{256 \times 128}$ ilişkisel matrisini günceller:

$$c_t = \frac{1}{3}\left(s_{f,t} + s_{m,t} + s_{p,t}\right)$$

$$k_t = \frac{x_t W_K + c_t W_{cK}}{\max(\|x_t W_K + c_t W_{cK}\|_2 + \epsilon, 10^{-3})}, \qquad q_t = \frac{x_t W_Q + c_t W_{cQ}}{\max(\|x_t W_Q + c_t W_{cQ}\|_2 + \epsilon, 10^{-3})}$$

$$\hat{v}_t = M_{t-1} k_t, \qquad M_t = r_t M_{t-1} + \beta_t\left(v_t - r_t \hat{v}_t\right) k_t^\top, \qquad o_t = M_t q_t$$

Burada $\beta_t \in (0, 0.98)$ ve $\|k_t\|_2 \le 1$ olduğundan geçiş operatörü $I - \beta_t k_t k_t^\top$ dik anahtarlarda tam sıfır girişim sağlar ve spektral normu $\|I - \beta_t k_t k_t^\top\|_2 = 1$ ile sınırlıdır. `<ASSISTANT_TURN>=262` konumunda farklı sorular arasındaki sorgu farkı **`0,8523`** L2 normuna yükselmiştir.

---

## 3. Girişim ve Kapasite Karşılaştırması (`Seçici-V6` vs `Delta Kuralı`)

| Bellek Ölçütü | Seçici-Silme `V6` | **Delta Kuralı İlişkisel Bellek** | İyileşme |
|---|---:|---:|---|
| Tek Çift Geri Çağırma Kosinüsü | `0,9999999` | **`0,9999999`** | Tam doğruluk |
| 8 Çift Eşzamanlı Geri Çağırma Kosinüsü | `0,9685` | **`0,9825`** | `+0,0140` kosinüs |
| 16 Çift Doygunluk Kapasitesi Kosinüsü | `0,8982` | **`0,9312`** | `+0,0330` kosinüs |
| **Anahtar Üzerine Yazma Artık Hatası (MSE)** | `0,012213` | **`0,000012`** | **`1.001,9x` daha düşük artık hata** |
| **İlişkili Anahtar (`cos ≈ 0,7`) Çarpışma MSE** | `0,023538` | **`0,000883`** | **`26,67x` daha düşük çarpışma girişimi** |
| 256 Adım Çeldirici Sonrası Korunum Kosinüsü | `0,9945` | **`0,9962`** | Uzun ufuklu korunum |
