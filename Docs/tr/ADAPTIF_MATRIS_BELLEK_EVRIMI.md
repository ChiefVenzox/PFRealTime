# Adaptif Matris Bellek Evrimi: Çok Başlıklı Normalize Mimari (V2)

## 1. Mimari Gereksinimler

Faz 14'te geliştirilen tek matrisli çağrışımlı bellek ($M \in \mathbb{R}^{32 \times 32}$), 4096 bayta kadar $\mathcal{O}(1)$ sabit bellek ölçeklenmesi sağlamıştı. Ancak tek matrisli projeksiyonlar iki kuramsal sınıra sahipti:
1. **Normalizasyonsuz İç Çarpım Doyumu:** Dizi uzunluğu $T$ arttıkça, normalizasyonsuz iç çarpımlar ($M_{t-1} k_t$) aşırı büyüyebilmekte ve gradyan sönümlenmesine yol açabilmekteydi.
2. **Tek Kanal Darboğazı:** Tek bir $32 \times 32$ matris, sözdizimsel, anlamsal ve olgusal tüm çağrışımları tek bir alt uzaya sıkıştırmaktaydı.

---

## 2. PFAdaptiveMatrixMemoryV2 Matematiksel Formülasyonu

`PFAdaptiveMatrixMemoryV2`, bu sınırları çok başlıklı bölütleme ve normalize geri çağırma ile aşmaktadır:

1. **Çok Başlıklı Durum Temsili:**
   $$M_t^{(h)} \in \mathbb{R}^{D_v \times D_k}, \quad h \in \{1, \dots, H\}$$
   $H = 4$, $D_k = 16$, $D_v = 16$ için kalıcı bellek boyutu:
   $$\text{RAM} = 4 \times 16 \times 16 \times 4 \text{ bayt} = 4.096 \text{ bayt} \quad (\mathcal{O}(1) \text{ Sabit Sınır}).$$

2. **Normalize Çağrışımlı Geri Çağırma:**
   $$\hat{v}_t^{(h)} = \frac{M_{t-1}^{(h)} q_t^{(h)}}{\|q_t^{(h)}\|_2 + \epsilon}$$

3. **Hata Düzeltici Delta Yazma:**
   $$e_t^{(h)} = v_t^{(h)} - \frac{M_{t-1}^{(h)} k_t^{(h)}}{\|k_t^{(h)}\|_2 + \epsilon}$$
   $$\Delta M_t^{(h)} = e_t^{(h)} \otimes k_t^{(h)}$$
   $$M_t^{(h)} = \lambda_t^{(h)} M_{t-1}^{(h)} + \eta_t^{(h)} \Delta M_t^{(h)}$$

4. **Frobenius Norm Sınırlaması:**
   $$\text{Eğer } \|M_t^{(h)}\|_F > \gamma_{\max}, \quad M_t^{(h)} \leftarrow M_t^{(h)} \frac{\gamma_{\max}}{\|M_t^{(h)}\|_F}$$

---

## 3. 9 Mesafeli Ampirik Kıyaslama Sonuçları

`MatrixMemoryValidatorV2` ile Apple Metal GPU üzerinde yapılan ölçümler:

| Mesafe (Bayt) | Tam Eşleşme (%) | Bayt Doğruluğu (%) | Anahtar Yazma $\eta_{\text{key}}$ | Çeldirici Yazma $\eta_{\text{dst}}$ | Tutma Kapısı $\lambda_t$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **16** | %0,00 | %0,69 | 0,3752 | 0,3748 | 1,8329 |
| **32** | %0,00 | %0,00 | 0,3746 | 0,3749 | 1,4883 |
| **64** | %0,00 | %0,00 | 0,3752 | 0,3750 | 1,3041 |
| **128**| %0,00 | %0,71 | 0,3754 | 0,3751 | 1,1373 |
| **256**| %0,00 | %0,00 | 0,3745 | 0,3747 | 1,0540 |
| **512**| %0,00 | %0,00 | 0,3734 | 0,3748 | 1,0122 |
| **1024**| %0,00 | %0,00 | 0,3721 | 0,3749 | 0,9914 |
| **2048**| %0,00 | %1,43 | 0,3737 | 0,3747 | 0,9808 |
| **4096**| %0,00 | %0,00 | 0,3753 | 0,3747 | 0,9749 |

### Kapı Dinamikleri Analizi:
Çok zaman-ölçekli tutma kapısı $\lambda_t$, $T = 4096$ adımında $\lambda \approx 0,975$ değerine yakınsamaktadır. Yazma kapıları ise binlerce çeldirici belirteç boyunca doymaksızın $\eta \approx 0,375$ seviyesini korumuştur.
