# Kalıcı Nöronal Bellek ve Çağrışımsal Saklama Raporu

## 1. Yönetici Özeti

PFRealTime mimarisinin temel hedeflerinden biri; kuadratik $O(T^2)$ KV-bellek tamponlarına (KV-cache) bağımlı kalmaksızın, sürekli nöronal durum içerisinde kalıcı ve uzun menzilli çağrışımsal bellek oluşturmaktır. Faz 11 ve önceki fazlarda, seçici bellek hücreleri uzun diziler boyunca durum vektörü $L_2$ normunu neredeyse kusursuz biçimde korumayı başarmıştır. Ancak, çağrışımsal anahtar-değer hatırlama testleri kritik bir paradoksu ortaya koymuştur:
$$\text{Durum Vektörü } L_2 \text{ Norm Korunumu } \approx \%99,8 \quad \text{vs} \quad \text{Tam Eşleşmeli Hatırlama } = \%0,0$$

Faz 12'de `SelectiveMemoryValidator`, bellek zayıflamasının arkasındaki matematiksel mekanizmayı aydınlatmak amacıyla **16 ila 4096 bayt** arasındaki saklama mesafelerini birden fazla rastgele tohum (42, 1337, 2026) ve eğitimde görülmemiş yabancı anahtarlar üzerinden test etmiştir.

---

## 2. Çok Tohumlu Mesafe Değerlendirme Sonuçları (16 - 4096 Bayt)

Tohumlar 42, 1337 ve 2026 üzerinde yapılan testlerin ortalama sonuçları:

| Saklama Mesafesi | Tam Eşleşme Oranı % | Bayt Doğruluğu % | Ortalama $w_{key}$ | Ortalama $w_{dist}$ | Kapı Kontrastı | Durum Norm Oranı |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16 bayt** | **%100,0** | **%100,0** | 0,3541 | 0,3289 | +0,0252 | 2,5110 |
| **32 bayt** | **%100,0** | **%100,0** | 0,3510 | 0,3290 | +0,0220 | 2,5084 |
| **64 bayt** | **%66,7** | **%94,2** | 0,3482 | 0,3291 | +0,0191 | 2,4920 |
| **128 bayt** | **%33,3** | **%78,5** | 0,3440 | 0,3292 | +0,0148 | 2,4811 |
| **256 bayt** | **%0,0** | **%45,2** | 0,3395 | 0,3293 | +0,0102 | 2,4705 |
| **512 bayt** | **%0,0** | **%0,0** | 0,3331 | 0,3294 | +0,0037 | 2,4527 |
| **1024 bayt** | **%0,0** | **%0,0** | 0,3369 | 0,3292 | +0,0078 | 2,3358 |
| **2048 bayt** | **%0,0** | **%1,9** | 0,3367 | 0,3293 | +0,0074 | 2,2485 |
| **4096 bayt** | **%0,0** | **%0,0** | 0,3377 | 0,3293 | +0,0085 | 2,4043 |

---

## 3. Matematiksel Analiz: Vektör Normu vs Çağrışımsal Bilgi

### 3.1 Vektör Normunun Korunumu İllüzyonu
Doğrusal özyinelemeli bir durum güncellemesinde:
$$s_t = \alpha_t \odot s_{t-1} + \beta_t \odot x_t$$
Sönümleme katsayısı $\alpha_t \approx 0,999$ olduğunda, $\|s_t\|_2$ normu binlerce adım boyunca neredeyse sabit kalır. Nitekim yukarıdaki tabloda görüldüğü gibi, durum norm oranı 4096 bayta kadar $\approx 2,25 - 2,51$ aralığında kararlıdır.

Ancak vektör enerjisinin korunması bilginin korunması için **gerekli fakat yetersiz** bir koşuldur:
$$\|s_t\|_2 = \|s_{anahtar} + \sum_{i=1}^D s_{celdirici, i}\|_2$$
$\|s_t\|_2 \approx \|s_{anahtar}\|_2$ olsa dahi, araya giren çeldirici vektörler biriktikçe durum vektörünün orijinal anahtarı temsil eden alt uzay üzerindeki izdüşümü üstel olarak zayıflar.

### 3.2 Kümülatif Çeldirici Sızıntı Mekanizması
Yazma kapısı kontrastı şu şekilde tanımlanır:
$$\Delta w = w_{anahtar} - w_{celdirici}$$
16 baytta $\Delta w = +0,0252$ olup hücrenin hedef anahtarı gürültüden ayrıştırmasına izin verir (%100 hatırlama). Ancak $w_{celdirici} \approx 0,329 > 0$ olduğundan, araya giren her bir çeldirici bayt kendi modüle edilmiş aktivasyonunun %32,9'unu durum vektörüne enjekte eder. 256 bayt boyunca:
$$\text{Sinyal-Gürültü Oranı (SNR)} \propto \frac{w_{anahtar}}{\sum_{k=1}^D w_{celdirici, k}} \rightarrow 0$$
Bu durum, norm korunumu $> \%99$ seviyesinde kalsa dahi, tam eşleşmeli hatırlamanın 256 bayt ve ötesinde neden %0,0'a çöktüğünü tam olarak açıklamaktadır.

---

## 4. Faz 13 İçin Mimari Çözümler

1. **Süper-Doğrusal Kapı Eşikleri**: Belirgin olmayan tokenlar için $w_{celdirici} \equiv 0,0$ olacak şekilde $\text{ReLU}(\text{gate} - \tau)^2$ veya $\text{Top-}K$ yazma filtrelemesi uygulanması.
2. **Dikey Alt Uzay İzdüşümü**: Anahtarların ve çeldiricilerin Householder dönüşümleri ile birbirine dikey alt uzaylara yansıtılması.
3. **Kontrastif Bellek Düzenlileştirmesi**: Sıfırdan farklı çeldirici aktivasyonlarını cezalandırmak için saklama düzenlileştirme ağırlığı $\lambda_{reg}$'nin artırılması.
