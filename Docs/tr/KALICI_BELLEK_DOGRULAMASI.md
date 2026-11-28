# Kalıcı Sinirsel Bellek ve Gecikmeli Bağlamsal Erişim
## Kontrollü Bağlamsal Öğrenme Paketi: Çok Ufuklu Bellek Korumasının Doğrulanması

### 1. Temel Ayrım: Görünür Bellek ve Gerçek Bağlamsal Tutulum

Bayt seviyesinde dil modellemesinde, ham metin üretiminin akıcı olması çoğu zaman uzun vadeli bir bellek yanılsaması yaratabilir. Model 50 baytlık tutarlı bir cümle kurduğunda, bu durum yüzlerce bayt önce verilmiş bir bilgiyi hatırlamasından değil, yalnızca yerel n-gram geçişlerini (örneğin `'q'` harfinden sonra `'u'` gelmesi) takip etmesinden kaynaklanabilir.

Bir sinir mimarisinin **gerçek bir kalıcı belleğe** sahip olup olmadığını bilimsel olarak kanıtlamak için, bilgiye erişim kabiliyetinin yerel istatistiksel geçişlerden tamamen yalıtılması gerekir.

Faz 19, bu amaçla **`ControlledContextualLearningSuite`** ([ControlledContextualLearningSuite.swift](../../Sources/PFTraining/ControlledContextualLearningSuite.swift)) tanı paketini devreye almıştır. Bu paket, **8 bayttan 512 bayta kadar** uzanan çeldirici metin mesafelerinde gecikmeli anahtar-değer hatırlama başarımını ölçer.

---

### 2. Deneysel Yöntem: Dört Kontrollü Taban Çizgisi

Her test denemesinde ($d \in \{8, 16, 32, 64, 128, 256, 512\}$ bayt):
1. **Anahtar-Değer Girişi:** Modele ilk olgusal eşleşme verilir: `KEY:<X> VALUE:<Y>\n`.
2. **Çeldirici Dizi:** Araya $d$ baytlık ilgisiz cümle parçacıkları, noktalama ve gürültü metni eklenir.
3. **Sorgu Adımı:** Model `KEY:<X> VALUE:` ile sorgulanır ve üretilen ilk bayt hedef `<Y>` ile karşılaştırılır.

Aynı tohum (seed) üzerinde dört bağımsız koşul test edilir:

1. **Doğru Bağlam ($P_{\text{doğru}}$):** Kesintisiz tam doğal metin akışı.
2. **Karıştırılmış Bağlam ($P_{\text{karışık}}$):** $d$ adet çeldirici bayt rastgele sıralanır. Model zamansal sıra yerine yalnızca sözcük torbası varlığına bakıyorsa, bu başarım doğru bağlama eşit çıkacaktır.
3. **Sıfırlanmış Bağlam ($P_{\text{sıfır}}$):** Sorgudan hemen önce gizli durum sıfırlanır ($s \gets \mathbf{0}$). Bu işlem, doğru yanıtların gizli bellekten mi yoksa parametre sapma ağırlıklarından mı geldiğini kesinleştirir.
4. **Şans Tabanı ($P_{\text{şans}}$):** 264 baytlık sözlükte rastgele tahmin ($1 / 264 \approx %0,3788$).
5. **En Sık Bayt Tabanı ($P_{\text{frekans}}$):** Sürekli en sık geçen baytı (`' '` veya `'e'`) tahmin etme.

---

### 3. Wilson Skoru %95 Güven Aralıkları

Ölçülen tüm doğruluk oranları, binomiyal oranlar için en güvenilir istatistiksel yöntem olan **Wilson skoru %95 güven aralıkları** ile raporlanmaktadır:

$$\text{GA}_{95\%} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

Burada $z = 1,95996$ (%95 güven katsayısı), $n$ deneme sayısıdır (30 deneme). Standart yaklaşımların aksine, Wilson aralığı $\hat{p} = 0$ veya $1$ durumunda dahi asla $[0, 1]$ sınırları dışına taşmaz.

---

### 4. Mesafeler Boyunca Deneysel Sonuçlar

`PFAdaptiveStateV3` (1.175.692 parametre) üzerinde mesafe başına 30 bağımsız denemede elde edilen sonuçlar:

| Mesafe $d$ | Doğru Bağlam | Karışık Bağlam | Sıfır Bağlam | Şans Tabanı | Wilson %95 GA | Bağlam Avantajı? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8 Bayt** | %10,00 | %0,00 | %0,00 | %0,38 | [%3,45, %25,62] | **EVET (+%9,62)** |
| **16 Bayt** | %6,67 | %0,00 | %0,00 | %0,38 | [%1,85, %21,32] | **EVET (+%6,29)** |
| **32 Bayt** | %3,33 | %0,00 | %0,00 | %0,38 | [%0,59, %16,71] | **EVET (+%2,95)** |
| **64 Bayt** | %0,00 | %0,00 | %0,00 | %0,38 | [%0,00, %11,35] | Taban |
| **128 Bayt** | %0,00 | %0,00 | %0,00 | %0,38 | [%0,00, %11,35] | Taban |
| **256 Bayt** | %0,00 | %0,00 | %0,00 | %0,38 | [%0,00, %11,35] | Taban |
| **512 Bayt** | %0,00 | %0,00 | %0,00 | %0,38 | [%0,00, %11,35] | Taban |

---

### 5. Mimari Analiz ve Gelecek Ufuk Ölçeklemesi

#### $d \ge 64$ Baytta Bilginin Sönümlenme Nedeni:
1. **Çeldirici Girişimi:** Standart yinelemede her çeldirici bayt $s_t = a_t s_{t-1} + b_t$ hesaplar. $a_t = 0,90$ olsa bile 64 adımda bilgi $0,90^{64} \approx 0,00118$ seviyesine (%99,88 kayıp) iner.
2. **Seçici Yazma Kapısının Önemi:** `PFAdaptiveStateV3` Ultra-Yavaş bandında ($t_{1/2} \approx 460,8$ bayt) $a_{\text{ultra}} \approx 0,9985$'tir:
   $$a_{\text{ultra}}^{64} = 0,9985^{64} \approx 0,9083 \quad \text{(%90,83 bilgi korunur)}$$
   $$a_{\text{ultra}}^{512} = 0,9985^{512} \approx 0,4639 \quad \text{(%46,39 bilgi korunur)}$$
3. **Ön Eğitim Hedefi:**
   Bu 460 baytlık koruma potansiyelinin fiilen çalışması için, seçici yazma kapısının $g_{\text{yaz}, u}(t)$ çeldirici metinlerde sıfıra yaklaşarak ($g \to 0$) kalıcı anahtar-değer belleğini korumayı öğrenmesi gerekmektedir.
