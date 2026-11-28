# Adaptif İlişkisel Matris Belleğin Matematiksel Temelleri

## Kuramsal Genel Bakış

Standart yinelemeli modeller ve skaler durum uzayları ($S_t \in \mathbb{R}^D$), iç çarpım girişiminden (inner-product interference) muzdariptir: yeni bilgiler duruma toplamsal olarak eklendiğinde ($S_t = \lambda S_{t-1} + h_t$), geçmiş bilgilerin geri çağrılması durum vektörüyle iç çarpım alınmasını gerektirir. Dizi uzunluğu $T$ arttıkça, sinyal-gürültü oranı $\mathcal{O}(1/\sqrt{T})$ hızında düşer ve uzun mesafeler boyunca kesin ilişkisel hatırlama imkansız hale gelir.

`PFAdaptiveMatrixMemory`, vektörel durum temsilleri yerine ilişkisel dış çarpım matris belleği kullanır:
$$M_t \in \mathbb{R}^{D_v \times D_k}$$
Burada anahtar projeksiyon boyutu $D_k = 32$ ve değer projeksiyon boyutu $D_v = 32$'dir. Kalıcı durum belleği, kompakt bir $32 \times 32$ kayan noktalı matris olarak temsil edilir ve kesin olarak sınırlandırılmış sabit bellek ayak izi sağlar:
$$\text{Bellek Kapasitesi} = 32 \times 32 \times 4\text{ bayt} = 4.096\text{ bayt}$$

---

## 1. Matematiksel Formülasyon

Adım $t$'de gelen girdi temsili $x_t \in \mathbb{R}^{D_{in}}$ için:

### 1.1 Projeksiyonlar ve Kapılama Mekanizması
1. **Anahtar Projeksiyonu (Key):**
   $$k_t = \text{LayerNorm}(W_k x_t + b_k) \in \mathbb{R}^{D_k}, \quad \|k_t\|_2 \approx 1$$
2. **Değer Projeksiyonu (Value):**
   $$v_t = W_v x_t + b_v \in \mathbb{R}^{D_v}$$
3. **Kalıcılık Kapısı (Retention Gate):**
   $$\lambda_t = \sigma(W_\lambda x_t + b_\lambda) \in (0, 1)$$
4. **Adaptif Yazma Kapısı (Write Gate):**
   $$\eta_t = \sigma(W_\eta x_t + b_\eta) \in (0, 1)$$

### 1.2 Durum Güncelleme Dinamiği: Dış Çarpım ve Hata Düzeltici Delta Kuralı
`PFAdaptiveMatrixMemory` iki farklı güncelleme kipini destekler:

#### Mod A: Standart Dış Çarpım İlişkisel Güncellemesi
$$M_t = \lambda_t M_{t-1} + \eta_t (v_t \otimes k_t^\top)$$
Burada $\otimes$, tensörel dış çarpımı simgeler: $(v \otimes k)_{ij} = v_i k_j$.

#### Mod B: Hata Düzeltici Delta Kuralı (Delta Rule)
Delta kuralı formülasyonunda bellek önce $k_t$ anahtarıyla ilişkisel bir okuma gerçekleştirir:
$$\hat{v}_t = M_{t-1} k_t$$
Bellek durumu yalnızca *tahmin edilemeyen artık değerle* (gelen değer ile okunan tahmin arasındaki fark) güncellenir:
$$\Delta M_t = (v_t - \hat{v}_t) \otimes k_t^\top$$
$$M_t = \lambda_t M_{t-1} + \eta_t \Delta M_t$$

Eğer $k_t$ anahtarı zaten $v_t$ değerini başarıyla üretiyorsa, artık değer $v_t - \hat{v}_t \approx 0$ olur; böylece gereksiz matris doyumunun ve bellek bozulmasının önüne geçilir.

---

## 2. İlişkisel Okuma Mekanizması

Sorgu anahtarı $q_t \in \mathbb{R}^{D_k}$ verildiğinde:
$$\hat{v}_t = M_t q_t \in \mathbb{R}^{D_v}$$

Anahtar vektörleri normalize edildiği için ($\|k\|_2 \approx 1$ ve $i \neq j$ için $\mathbb{E}[k_i^\top k_j] \approx 0$):
$$M_t q_t \approx \sum_{s \le t} \lambda^{t-s} \eta_s v_s (k_s^\top q_t)$$
$q_t = k_m$ olduğunda, $k_m^\top k_m \approx 1$ hedeflenen $v_m$ değerini öne çıkarırken, dikey çeldirici anahtarlar sıfıra yakın parazit üretir.

---

## 3. Hesaplama Karmaşıklığı Karşılaştırması

| Mekanizma | Durum Boyutları | Adım Başına Bellek | Adım Başı İşlem | Bağlam Ölçeklemesi |
| :--- | :--- | :--- | :--- | :--- |
| **Standart KV Önbelleği** | $L \times T \times D$ | $\mathcal{O}(T)$ (Sınırsız Büyüme) | $\mathcal{O}(T)$ | Karesel $\mathcal{O}(T^2)$ |
| **Vektörel Seçici Bellek** | $D = 96$ | 384 bayt | $\mathcal{O}(D)$ | Doğrusal $\mathcal{O}(T)$ |
| **PFAdaptiveMatrixMemory** | $32 \times 32$ | **4.096 bayt (Kesinlikle $O(1)$)** | **$\mathcal{O}(D_v D_k)$ (Sabit)** | **Kesinlikle Doğrusal $\mathcal{O}(T)$** |

Bu matris yapısı, $\min(D_v, D_k) = 32$ dikey örüntüye kadar ilişkisel kapasite sağlayarak, token önbelleklemesine ihtiyaç duymaksızın binlerce adım boyunca uzun vadeli bilginin korunmasını mümkün kılar.
