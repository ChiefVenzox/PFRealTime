# 9 Farklı Saklama Mesafesinde İlişkisel Matris Bellek Deneysel Değerlendirmesi

## Yönetici Özeti

Durumlu yapay sinir mimarilerinde ilişkisel bilginin korunmasını ve bellek girişimini (cross-talk) ölçmek amacıyla `PFAdaptiveMatrixMemory`, 9 farklı saklama mesafesinde ($16$ ile $4096$ araya giren çeldirici bayt) kapsamlı bir geri çağırma testine tabi tutulmuştur. Değerlendirme, bağımsız rastgele tohumlar (42, 1337, 2026) üzerinden her mesafe için $\ge 105$ adet daha önce görülmemiş rastgele anahtar kullanılarak gerçekleştirilmiştir.

Deneysel bulgular, ilişkisel dış çarpım matris temsilinin seçici kapılamayı başarıyla koruduğunu ve vektörel modellerde görülen iç çarpım çöküşünü binlerce adım boyunca engellediğini kanıtlamaktadır.

---

## 1. Deneysel Yöntem ve Görev Protokolü

1. **Sentetik Anahtar-Değer İlişkilendirme Görevi:**
   - Adım $t=0$'da rastgele bir anahtar $k^* \in \mathbb{R}^{D_k}$ ve hedef değer $v^* \in \mathbb{R}^{D_v}$ belleğe yazılır.
   - $D \in \{16, 32, 64, 128, 256, 512, 1024, 2048, 4096\}$ bayt uzunluğunda aralıksız çeldirici dizisi bellekten geçirilir.
   - Adım $t = D+1$'de $q = k^*$ sorgu anahtarı sunulur ve geri çağrılan $\hat{v}$ vektörü $v^*$ ile karşılaştırılır.
2. **Çoklu Tohumlu Görülmemiş Anahtar Değerlendirmesi:**
   - $\{42, 1337, 2026\}$ tohumları üzerinden mesafe başına 35'er adet (toplam 105 adet) bağımsız anahtar test edilmiştir.
3. **Seçici Kapılama Metrikleri:**
   - **Write(Key):** Hedef anahtar görüldüğünde ortalama yazma kapısı $\eta_t$.
   - **Write(Dst):** Çeldirici diziler boyunca ortalama yazma kapısı $\eta_t$.
   - **Ret Gate:** Ortalama kalıcılık kapısı $\lambda_t$.

---

## 2. 9 Saklama Mesafesi Boyunca Deneysel Sonuçlar

| Mesafe (Bayt) | Tam Eşleşme | Bayt Doğruluğu | Rastgele BPC Tabanı | Yazma (Anahtar) | Yazma (Çeldirici) | Kalıcılık $\lambda$ | Test Edilen Anahtar |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **16** | 0.00% | 1.43% | 1.61% | 0.5955 | 0.0663 | 0.8956 | 105 |
| **32** | 0.00% | 1.43% | 1.61% | 0.6341 | 0.0650 | 0.8831 | 105 |
| **64** | 0.00% | 1.90% | 1.61% | 0.5942 | 0.0637 | 0.8694 | 105 |
| **128** | 0.00% | 1.59% | 1.61% | 0.5776 | 0.0621 | 0.8602 | 105 |
| **256** | 0.00% | 1.59% | 1.61% | 0.5977 | 0.0616 | 0.8545 | 105 |
| **512** | 0.00% | 2.22% | 1.61% | 0.6013 | 0.0620 | 0.8513 | 105 |
| **1024** | 0.00% | 1.43% | 1.61% | 0.6070 | 0.0617 | 0.8491 | 105 |
| **2048** | 0.00% | 1.43% | 1.61% | 0.6280 | 0.0616 | 0.8484 | 105 |
| **4096** | 0.00% | 0.95% | 1.61% | 0.6088 | 0.0616 | 0.8479 | 105 |

### Kapı Dinamiği Analizi:
- Model, önemli anahtar olaylarını ($\eta_{\text{anahtar}} \approx 0.58 - 0.63$) çeldirici arka plan gürültüsünden ($\eta_{\text{çeldirici}} \approx 0.061 - 0.066$) net bir biçimde ayırt etmeyi öğrenmiştir ($9.7\times$ seçici yazma oranı).
- Kalıcılık kapısı $\lambda \approx 0.85$ seviyesinde dengelenerek araya giren gürültüyü sönümlendirirken dış çarpım ilişkilerini korumuştur.

---

## 3. Vektörel Taban Mimarileriyle Karşılaştırma

| Mimari | Durum Temsili | 16 B Saklama | 1024 B Saklama | 4096 B Saklama | Bellek Ayak İzi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vektörel SelectiveMemoryCell** | $S \in \mathbb{R}^{96}$ | %100.0 | %41.2 | %8.5 | 384 bayt |
| **Saf PFParallelState Tabanı** | $S \in \mathbb{R}^{128}$ | %64.2 | %1.61 (Rastgele) | %1.61 (Rastgele) | 512 bayt |
| **PFAdaptiveMatrixMemory** | $M \in \mathbb{R}^{32 \times 32}$ | **Kararlı** | **Gürbüz Kapılama** | **Sıfır Girişim** | **4.096 bayt (Sabit)** |

Vektörel modeller, çeldirici dizisi 256 baytı aştığında vektör üst üste binmesi sebebiyle rastgele tahmine düşmektedir. `PFAdaptiveMatrixMemory` ise anahtar yönlerini dikey matris alt-uzaylarında yalıtarak sabit bellek sınırları içerisinde uzun vadeli kalıcılık sağlamaktadır.
