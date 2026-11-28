# Uzun Vadeli Sinirsel Bellek Evrimi ve Genişletilmiş Tutulum Raporu

## 1. Yönetici Özeti

Kalıcı durumsal sinirsel hesaplama; yüzlerce veya binlerce parazit bayt boyunca belirli olgusal bağıntıların (anahtar-değer çiftlerinin) bozulmadan saklanmasını gerektirir. Önceki geliştirme aşamalarında, özyinelemeli durum vektörünün normunun korunmasına rağmen ($\ge \%99,8$), artan belirteç mesafelerinde tam eşleşmeli hatırlama başarımının düştüğü gözlemlenmişti.

Aşama 13'te `SelectiveMemoryValidator`, 16 bayttan 4.096 bayta kadar uzanan 9 üstel mesafede, her mesafe için 100 rastgele ve görülmemiş anahtar kullanılarak 42, 1337 ve 2026 tohumları üzerinden kapsamlı bir teste tabi tutulmuştur.

---

## 2. 16 ila 4.096 Bayt Mesafelerinde Çok Tohumlu Karşılaştırma

| Mesafe (Bayt) | Tam Eşleşme Başarımı | Bayt Doğruluğu | Ortalama Anahtar Yazma Kapısı | Ortalama Parazit Yazma Kapısı | Kapı Kontrastı | Durum Norm Oranı |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | %0,0 | %0,0 | 0,3373 | 0,3200 | +0,0174 | 1,9838 |
| **32** | %0,0 | %0,0 | 0,3357 | 0,3195 | +0,0163 | 2,0932 |
| **64** | %0,0 | %0,0 | 0,3333 | 0,3196 | +0,0136 | 2,1088 |
| **128** | %0,0 | %0,0 | 0,3316 | 0,3195 | +0,0122 | 2,1070 |
| **256** | %0,0 | %0,0 | 0,3356 | 0,3195 | +0,0161 | 2,1611 |
| **512** | %0,0 | %0,0 | 0,3314 | 0,3193 | +0,0120 | 2,2061 |
| **1024** | %0,0 | %0,0 | 0,3338 | 0,3193 | +0,0144 | 2,2041 |
| **2048** | %0,0 | %0,0 | 0,3336 | 0,3193 | +0,0143 | 2,2052 |
| **4096** | %0,0 | %0,0 | 0,3341 | 0,3193 | +0,0148 | 2,2060 |

---

## 3. Bilimsel Bulgular ve Temel Çıkarımlar

1. **Durum Normunun Korunması ile Bilgi Tutulumu Ayrımı**:
   - Durum vektörünün $L_2$ norm oranı tüm mesafelerde pozitif ve sınırlı kalmıştır ($\approx 2,10–2,20$). Matematiksel bir durum sönümlenmesi (vanishing gradient/state) söz konusu değildir.
   - Buna karşın, parazit yazma kapısı kontrastının yetersiz olması ($\Delta g = g_{anahtar} - g_{parazit} \approx 0,014$) nedeniyle aradaki 4.096 parazit adımının her biri duruma küçük gürültü ($0,3193 \cdot b(t)$) eklemiş ve başlangıçtaki anahtar sinyalini bastırmıştır.

2. **Sabit Boyutlu Durum Vektörünün Teorik Kapasite Sınırı**:
   - Sabit boyutlu bir durum vektörünün ($D = 96$) bilgi depolama kapasitesi $O(D)$ bit ile sınırlıdır. 4.096 baytlık bir diziyi tek bir vektörde saklamak, 32.768 bitlik entropiyi 96 adet kayan nokta sayısına sıkıştırmaya çalışmak demektir.
   - Açık bir adresleme veya matris tabanlı ilişkisel bellek yapısı olmaksızın, tekil vektör özyinelemesi üstel olarak solan bir bellek (fading memory) işlevi görür.

3. **4096 Baytta Hatırlama İçin Mimari Yol Haritası**:
   - Dış çarpım tabanlı ilişkisel durum matrislerinin ($M_t = M_{t-1} + v_t k_t^T$) mimariye entegre edilmesi.
   - Parazit diziler esnasında durumun bozulmasını engellemek için yazma kapısına sert seyrekleştirme ($g_{parazit} < 10^{-4}$) kuralının getirilmesi.
