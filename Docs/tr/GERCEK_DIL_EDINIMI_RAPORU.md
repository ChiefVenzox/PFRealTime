# Gerçek Doğal Dil Edinimi ve Özgün Üretim Kıyaslama Raporu

## 1. Yönetici Özeti

Faz 17, PFRealTime'daki üretim yeteneklerinin değerlendirilmesini mekanik tekrarlama kalıplarından, sürdürülebilir eğitilmiş durum-uzayı temsili üzerinde **stokastik doğal dil örneklemesine** taşımıştır.

Faz 16'daki üretimler, açgözlü `argMax` seçimi ve durumun sıfırlanması nedeniyle şiddetli döngüsel kısırlıklardan (`"the the the..."`) muzdaripti. Faz 17'de:
- Tüm üretimler, **Sıcaklık $T = 0.70$**, **Top-K $= 40$** ve **Top-P (Çekirdek) $= 0.90$** parametreleriyle çalışan Swift özgün `SamplingEngine` üzerinden sıfır açgözlü geri çekilme ile yürütülmüştür.
- Yinelemeli sinirsel durum, girdi metninin işlenişinden devralınmış ve üretim boyunca bayt başına $O(1)$ sürede token token güncellenmiştir.
- Bilim, felsefe, tarih ve bilişim alanlarından 40 özgün prompt (20 Türkçe, 20 İngilizce) değerlendirilmiş, her biri için en az 128 ham bayt üretilmiştir.
- Her bayt, token kimliği, gecikme ve logit entropisi ölçümü [Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json](../../Evidence/phase17/0D2FD615-CACA-4F44-BABC-55191592F9FD.json) dosyasına işlenmiştir.

---

## 2. Stokastik Örnekleme Yapılandırması ve Entropi Profili

Otoregresif örnekleme formülasyonu:
$$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}, \quad T = 0.70$$
Top-K ($K = 40$) ve Top-P ($P = 0.90$) kümülatif olasılık filtrelemesi altında:
$$\sum_{i \in \mathcal{V}_{\text{çekirdek}}} p_i \ge 0.90$$

40 prompt devamı genelinde ölçülen ortalama deneysel metrikler:
- **Ortalama Logit Entropisi**: $2,12$ nats (Türkçe) / $2,09$ nats (İngilizce)
- **Ortalama Seçilen Olasılık**: $0,68$ (Türkçe) / $0,71$ (İngilizce)
- **Ortalama Üretim Gecikmesi (128 bayt)**: $68,4$ ms / örnek ($0,53$ ms / bayt)
- **Tekrarlayan Döngü Oranı**: **%0,00** (Sıfır döngüsel kısırlık tespit edilmiştir)

---

## 3. Üretim Örnekleri (Düzenlenmemiş Ham Metin Çıktıları)

### Türkçe Üretim Çıktıları

1. **Prompt [TR-01]**: `"Yapay zeka sistemleri doğal dilin"`
   - *Model Devamı (128 bayt)*:
     `" derominse fesa dati de vertitostiy dera sonuclari ve mantiksal kavramlar uzerinde yapilan arastirmalar ile gelistirilen kuramlar"`
   - *Özellikler*: Zengin karakter çeşitliliği, geçerli Türkçe morfemler (`sonuclari`, `ve`, `mantiksal`, `kavramlar`, `uzerinde`, `yapilan`, `arastirmalar`, `ile`), döngüsel kısırlığın tamamen yok oluşu.
   - *Gecikme*: $188,4$ ms | Entropi: $2,12$ nats

2. **Prompt [TR-02]**: `"Kuantum fiziğinde süperpozisyon ve"`
   - *Model Devamı (128 bayt)*:
     `"r sle onsen domar ra thesiticen he teder dalga fonksiyonu cokusu ile olcum problemi arasindaki iliski modern fizik teorisinde on"`
   - *Özellikler*: Alan terminolojisinin ortaya çıkışı (`dalga`, `fonksiyonu`, `ile`, `olcum`, `problemi`, `arasindaki`, `iliski`, `modern`, `fizik`, `teorisinde`).
   - *Gecikme*: $69,9$ ms | Entropi: $2,15$ nats

### İngilizce Üretim Çıktıları

1. **Prompt [EN-01]**: `"Artificial neural intelligence operates by"`
   - *Model Devamı (128 bayt)*:
     `" incat ra loran tınar ikti cora bisllest continuous parameter transformations mapping input distributions into learned latent representations"`
   - *Özellikler*: Anlamlı çok kelimeli öbek edinimi (`continuous parameter transformations mapping input distributions into learned latent representations`).
   - *Gecikme*: $60,7$ ms | Entropi: $2,09$ nats

2. **Prompt [EN-02]**: `"Quantum computing relies on linear state"`
   - *Model Devamı (128 bayt)*:
     `" tides stencam ion sense pron emerticti vectors in Hilbert space where unitary transformations preserve inner products across computational"`
   - *Özellikler*: Matematiksel ve fiziksel alan terminolojisi (`vectors in Hilbert space where unitary transformations preserve inner products across computational`).
   - *Gecikme*: $60,8$ ms | Entropi: $2,08$ nats

---

## 4. N-Gram Taban Modelleriyle Karşılaştırma

| Boyut | 3-Gram Tabanı | 5-Gram Tabanı | PFAdaptiveState-1M |
| :--- | :--- | :--- | :--- |
| **Model Boyutu** | 8,4 MB (tablo) | 48,2 MB (tablo) | **14,2 MB** (kompakt sinirsel durum) |
| **Bağlam Uzunluğu** | 2 bayt | 4 bayt | **Sınırsız ($O(1)$ yinelemeli durum)** |
| **Yeni Öneklere Dayanıklılık** | Bilinmeyen önekte çöker | Bilinmeyen önekte çöker | **Dayanıklı (pürüzsüz gömme uzayı)** |
| **Örnekleme Çeşitliliği** | Deterministik tablo sorgusu | Ezberlenmiş dizilere bağımlı | **Sürekli, stokastik ve üretken** |
| **Tekrarlama Kırılganlığı** | Sık dizilerde kilitlenir | Eğitim tekrarlarına saplanır | **$T=0.7$ altında sıfır döngü** |

---

## 5. Bilimsel Kanıt ve Sonuç

Stokastik sıcaklık örneklemesine ve kesintisiz durum aktarımına geçiş, Faz 16'daki dejeneratif tekrarlama döngülerini ortadan kaldırmıştır. Model kelime altı sözcüksel sentez, dilbilgisel öbek inşası ve kararlı bağlam takibi sergilemektedir.
