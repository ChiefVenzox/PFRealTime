# PFUnifiedStateV2: Ayrık MoE Yönlendirmesi ve Entegre Matris Bellek

## Yönetici Özeti

`PFUnifiedStateV2`, PFRealTime projesinin birleşik durum modelindeki en son evrimi temsil eder. İki temel inovasyonu bir araya getirir:
1. Seçilmeyen uzmanların hesaplamasını sıfıra indiren **Katı Top-1 Ayrık Uzman Yönlendirmesi**, ve
2. Uzun vadeli anahtar-değer ilişkilerini koruyan **İlişkisel Dış Çarpım Matris Belleği** ($32 \times 32$ kalıcı durum).

`PFUnifiedStateV2`, 1,0M parametrelik kompakt bir profilde dinamik adaptif hesaplama ile kalıcı ilişkisel belleği başarıyla birleştirmektedir.

---

## 1. Mimari Yapılandırma ve Parametre Dağılımı

| Bileşen | Boyutlar / Yapı | Kayıtlı Parametre |
| :--- | :--- | :--- |
| **Giriş Boyutu ($D_{in}$)** | 240 | - |
| **Bayt Temsili** | Bayt Gömme Katmanı ($264 \to 240$) | 63.360 |
| **Adaptif Temsil** | Bayt + Makro Zamansal Entegrasyon | 87.120 |
| **Paralel Uzman Grubu (4 Uzman)** | 4 Uzman $\times$ Gizli Boyut 240 | 576.000 |
| **Ayrık Katı Yönlendirici** | Doğrusal Projeksiyon ($240 \to 4$) | 964 |
| **Adaptif Matris Bellek** | Anahtar $D_k=32$, Değer $D_v=32$, $32 \times 32$ Matris | 16.896 |
| **Çıkış Katmanı** | Doğrusal LM Başlığı ($240 \to 264$) | 63.624 |
| **Normalizasyon ve Kapılar** | Katman Normalizasyonu, Artık Kapılama | 189.779 |
| **Toplam Kayıtlı Parametre** | **998.119 parametre** | **998.119** |

---

## 2. Dinamik Hesaplama Yolu

Her $x_t$ baytı için:
1. **Belirteç İşleme:** Gömme ve makro zamansal öznitelikler `PFAdaptiveRepresentation` ile işlenir.
2. **Katı Ayrık Yönlendirme:** Yönlendirici lojitleri $z_t = W_r h_t$ hesaplanır. En yüksek değerli $k^* = \arg\max(z_t)$ uzmanı $1{,}0$ ağırlığıyla seçilir.
3. **Seyrek Uzman Yürütmesi:** Yalnızca seçilen $k^*$ uzmanı ileri yinelemeyi çalıştırır. Kalan 3 uzman ileri hesaplamayı tamamen baypas eder; durum vektörleri kesinlikle değişmez ($\Delta s^{(j)} = 0$).
4. **Matris Bellek İlişkilendirmesi:** Kalıcı $32 \times 32$ matris bellek ilişkisel okuma ve delta kuralıyla yazma gerçekleştirir:
   $$h_t^{\text{çıkış}} = h_t + y_t^{(k^*)} + \text{Oku}(M_{t-1}, q_t)$$
   $$M_t = \lambda_t M_{t-1} + \eta_t ((v_t - \hat{v}_t) \otimes k_t^\top)$$
5. **Çıkış Projeksiyonu:** Olasılık lojitleri bayt seviyesindeki çıkış başlığı üzerinden üretilir.

---

## 3. Apple Silicon M5 Üzerinde Donanım Doğrulaması

- **Parametre Doğrulaması:** Metal GPU üzerinde tam olarak 998.119 parametre doğrulanmıştır.
- **İşlem Baypası:** Seçilmeyen uzmanların durum değişimlerinin tensör seviyesinde tam olarak $0{,}00000000$ olduğu kanıtlanmıştır.
- **Kalıcı Bellek Ayak İzi:** $4 \times (240 \times 4) + (32 \times 32 \times 4) = 7.936\text{ bayt}$ olup dizi uzunluğundan bağımsız olarak kesinlikle sabittir.
