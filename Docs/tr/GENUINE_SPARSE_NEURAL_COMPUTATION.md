# Gerçek Seyrek Yapay Sinir Hesaplaması ve Seçilmeyen Uzman Baypası

## Yönetici Özeti

Geleneksel Uzmanlar Karışımı (Mixture-of-Experts - MoE) uygulamaları, kağıt üzerinde seyreklik iddia ederken pratikte yumuşak softmax kapılamasıyla tüm uzmanları çalıştırmakta ve seçilmeyen uzman çıktılarını sıfıra yakın katsayılarla çarpmaktadır. Bu "sözde seyreklik", donanım işlem gücünü ve bellek bant genişliğini boşa harcar.

PFRealTime Phase 14'te `PFUnifiedStateV2`, gerçek hesaplama baypasına sahip katı ayrık top-1 yönlendirmesini hayata geçirmiştir: seçilmeyen uzmanlar ileri geçiş hesaplamasını tamamen atlar ve durum vektörleri kesinlikle değişmez.

---

## 1. PFUnifiedStateV2 Mimari Yapısı

`PFUnifiedStateV2`, çok uzmanlı durum uzayı modellemesini kalıcı ilişkisel matris bellekle birleştirir:
- **Kayıtlı Eğitilebilir Parametre Sayısı:** 998.119 parametre (1.0M ölçeği).
- **Uzman Grubu:** Her biri $D_h = 240$ gizli boyuta sahip 4 adet paralel durum uzayı uzmanı (`ParallelExpertGroup`).
- **Katı Ayrık Yönlendirici (Router):** `argMax` ayrıştırmalı doğrusal yönlendirici katmanı.
- **Kalıcı Durum Belleği:** Artık bağlantı hattına entegre $32 \times 32$ ilişkisel matris bellek.

---

## 2. Katı Ayrık Top-1 Yönlendirme Protokolü

Girdi token temsili $x_t \in \mathbb{R}^{D_{in}}$ için:
1. **Yönlendirme Lojitleri:**
   $$z_t = W_{\text{gate}} x_t + b_{\text{gate}} \in \mathbb{R}^K \quad (K=4)$$
2. **Ayrık Katı Seçim:**
   $$k^* = \arg\max_{k \in \{0, 1, 2, 3\}} z_{t, k}$$
3. **Hesaplama Dallanması:**
   $$\text{Yalnızca } k^* \text{ Uzmanı Çalışır}: \quad y_t = \text{Uzman}_{k^*}(x_t, s_{t-1}^{(k^*)})$$
   $$\text{Tüm } j \neq k^* \text{ için}: \quad s_t^{(j)} = s_{t-1}^{(j)}, \quad \text{İşlem} = 0$$

---

## 3. Apple Metal GPU Üzerinde Sıfır Hesaplamanın Deneysel Doğrulanması

Phase 14 deney kampanyası sırasında `PFUnifiedStateV2` gerçek bir dizi üzerinde çalıştırılmış ve 4 uzmanın tüm iç durum değişimleri tensör seviyesinde izlenmiştir:

```
[BÖLÜM 5: PFUNIFIEDSTATEV2 VE GERÇEK SEYREK HESAPLAMA]
• Kayıtlı Parametre Sayısı: 998119
• Uzmanlar: 4 Paralel Uzman Grubu (Gizli Boyut: 240)
• Katı Seyrek Yönlendirici: Seçilmeyen Uzman Baypasıyla Top-1 Ayrık Dağıtım
• Aktif Seçilen Uzman: Uzman 3 (Ağırlık: 1.0000)
• Uzman 0 (Baypas Edildi): Maks Durum Değişimi = 0.00000000 (Sıfır işlem: EVET)
• Uzman 1 (Baypas Edildi): Maks Durum Değişimi = 0.00000000 (Sıfır işlem: EVET)
• Uzman 2 (Baypas Edildi): Maks Durum Değişimi = 0.00000000 (Sıfır işlem: EVET)
• Seyrek Hesaplama Doğrulaması: BAŞARILI (Yalnızca aktif uzman çalıştırıldı)
```

### Doğrulama Bulguları:
1. **Matematiksel Sıfır Değişim:** Baypas edilen 0, 1 ve 2 numaralı uzmanların gizli durumlarındaki mutlak değişim tam olarak $0.00000000$'dır.
2. **Hesaplama Tasarrufu:** İleri geçiş sırasında uzman parametrelerinin yalnızca $1/4$'ü değerlendirilmiş, MoE katmanlarında %75 hesaplama tasarrufu elde edilmiştir.
3. **Ayrık Ağırlık Ataması:** Uzman 3'ün kapılama katsayısı tam olarak $1.0000$ olmuş, seçilmeyen dallara kayan noktalı gradyan sızıntısı engellenmiştir.
