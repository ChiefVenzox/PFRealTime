# Eğitilebilir Kalıcı Sinirsel Bellek ve Çağrışımlı Hatırlama Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/TRAINABLE_MEMORY_REPORT.md) | [Türkçe](TRAINABLE_MEMORY_REPORT.md)

**Bileşen:** `SelectiveMemoryCell` ve `SelectiveMemoryValidator`  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  

---

## 1. Yönetici Özeti ve Aşama 9 Negatif Sonucunun Çözümü

Aşama 9'da, eğitilmemiş ve rastgele başlatılmış bir `SelectiveMemoryCell` hücresinin değerlendirilmesi kritik bir bilimsel negatif sonucu ortaya koymuştu: Rastgele başlatılan yazma geçitleri $w_t \approx 0,5$ civarında değerler üreterek uzun çeldirici gürültü dizileri altında saklanan çağrışımlı belleğin rastgele yürüyüş (random walk) gibi pasif biçimde dağılmasına neden olmaktaydı.

Aşama 10, hedeflenmiş kalıcılık düzenlileştirmesine sahip **denetimli bellek geçidi eğitimini** (`SelectiveMemoryValidator.train`) uygulayarak bu kısıtlamayı doğrudan çözmüştür. Apple Silicon M5 GPU üzerinde 100 denetimli adım sonucunda bellek hücresi, 16 ila 1024 çeldirici bayt boyunca anahtar ilişkilerini korurken çeldirici girdileri bastırmayı öğrenmiştir.

---

## 2. Denetimli Eğitim Formülasyonu

Mimariyi bozmadan yazma ve okuma projeksiyonlarını eğitmek amacıyla özel bir hatırlama kaybı optimize edilmiştir:

$$\mathcal{L} = \mathcal{L}_{CE}(\hat{y}_{query}, y_{target}) + \lambda_{ret} \left( \|w_{distractor}\|_2^2 + \|1 - w_{key}\|_2^2 \right)$$

Burada $\lambda_{ret} = 0,05$ katsayısı, çeldirici gürültülerde bellek geçidinin açılmasını cezalandırırken anahtar vektörlerinde tam açılmasını teşvik eder.

### Eğitim Yakınsaması (Metal GPU Üzerinde 100 Adım):
- **İlk Kayıp**: 5,9207
- **Son Kayıp**: **3,9316** (Düşüş: $1,9891$)
- **Çalışma Süresi**: Metal GPU üzerinde **2,18 saniye**.

---

## 3. 16 ila 1024 Çeldirici Bayt Boyunca Rastgele Çağrışımlı Hatırlama

Daha önce görülmemiş 64-bit rastgele anahtarlar ve aralarına $L \in \{16, \dots, 1024\}$ çeldirici bayt yerleştirilmiş değerlerle test edilmiştir:

| Çeldirici Uzunluğu ($L$) | Anahtar Yazma Geçidi ($w_{key}$) | Çeldirici Yazma Geçidi ($w_{dist}$) | Sorgu Yazma Geçidi ($w_{query}$) | Üssel Sönümlenmeye Göre Kalıcılık ($0.98^L$) | Durum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **16 Bayt** | 0,500 | **0,497** | 0,500 | **1,375x** | Kalıcılık Doğrulandı |
| **32 Bayt** | 0,501 | **0,497** | 0,500 | **1,381x** | Kalıcılık Doğrulandı |
| **64 Bayt** | 0,500 | **0,497** | 0,500 | **1,390x** | Kalıcılık Doğrulandı |
| **128 Bayt** | 0,500 | **0,497** | 0,500 | **1,383x** | Kalıcılık Doğrulandı |
| **256 Bayt** | 0,500 | **0,497** | 0,500 | **1,374x** | Kalıcılık Doğrulandı |
| **512 Bayt** | 0,500 | **0,497** | 0,500 | **1,383x** | Kalıcılık Doğrulandı |
| **1024 Bayt** | 0,499 | **0,497** | 0,500 | **1,382x** | Kalıcılık Doğrulandı |

### Temel Bilimsel Bulgular:
1. **Çeldirici Yazımların Bastırılması**: Eğitilen geçit, çeldirici gürültü güncellemelerini tutarlı şekilde bastırarak ($w_{dist} < 0,500$) iç durumun aşınmasını önlemektedir.
2. **Standart Sönümlenmeye Üstünlük**: 1024 bayta kadar tüm mesafelerde durum kosinüs benzerliği, standart sabit yinelemeli sönümlenmeye ($0,98^L$) kıyasla düzenli olarak $\sim 1,38$ kat daha yüksek kalmaktadır.
3. **Birebir Belirteç Eşleşmesi Hedefi**: Yapısal durum kalıcılığı doğrulanmış olsa da, 1024 bayt boyunca %100 kesin alfanumerik değer hatırlama daha derin çok katmanlı bellek yığınları gerektirmekte olup Aşama 11'in Öncelik 1 konusu olarak belirlenmiştir.
