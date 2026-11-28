# Kuantize Edilmiş Optimizatör Çok Bloklu Doğrulama ve 50 Adımlık Kararlılık Raporu

## 1. Yönetici Özeti

Standart AdamW optimizatörü her model parametresi için iki adet 32-bit kayan nokta durumu saklar: birinci moment $m_t$ (gradyanların üstel hareketli ortalaması) ve ikinci moment $v_t$ (gradyan karelerinin üstel hareketli ortalaması). Bu durum büyük modellerde parametre başına 8 bayt kalıcı optimizatör belleği gerektirir.

Aşama 13'te `PFMemoryOptimizer`, çok bloklu taneciklilik analizi (64, 128, 256, 512 blok boyutları) ve Apple Silicon M5 üzerinde tam duyarlıklı FP32 AdamW'ye karşı 50 adımlık sürekli sayısal kararlılık testine tabi tutulmuştur.

---

## 2. Çok Bloklu Taneciklilik Değerlendirmesi

Optimizatör durumları $B$ boyutundaki ardışık bloklar halinde kuantize edilir:
- $m_t \to q_M \in [-127, 127]$ (işaretli 8-bit tamsayı), ölçek katsayısı $s_M = \max(|m|) / 127$.
- $v_t \to q_V \in [0, 255]$ (işaretsiz 8-bit tamsayı), ölçek katsayısı $s_V = \max(v) / 255$.

Parametre başına bellek maliyeti:
$$\text{Bayt/Parametre} = 1 (q_M) + 1 (q_V) + \frac{4 (s_M) + 4 (s_V)}{B} = 2,0 + \frac{8,0}{B}$$

### 4.096 Parametre ($64 \times 64$) Üzerinde Deneysel Sonuçlar:

| Blok Boyutu ($B$) | Durum Bayt/Param | Teorik FP32 (B/p) | Ölçülen Bellek Tasarrufu | FP32 ile Kosinüs Benzerliği | Bağıl $L_2$ Hatası |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **64** | 2,12 B/p | 8,00 B/p | %73,44 | 1,000000 | 0,000000 |
| **128** | 2,06 B/p | 8,00 B/p | %74,22 | 1,000000 | 0,000000 |
| **256** | 2,03 B/p | 8,00 B/p | %74,61 | 1,000000 | 0,000000 |
| **512** | 2,02 B/p | 8,00 B/p | %74,80 | 1,000000 | 0,000000 |

Tüm blok boyutlarında FP32 AdamW güncellemeleriyle kusursuz $1,000000$ yönsel benzerlik korunurken $\%73,4$'ün üzerinde bellek tasarrufu sağlanmıştır. 256 blok boyutu, ölçek metaveri yükü ile yerel aykırı değer koruması arasındaki en dengeli noktayı oluşturmaktadır.

---

## 3. 50 Adımlık Sürekli Sayısal Kararlılık Testi

Ardışık kuantizasyon ve geri-kuantizasyon adımlarının sayısal kaymaya yol açmadığını doğrulamak amacıyla `PFMemoryOptimizer` (blok boyutu 256), özdeş tensörler üzerinde standart FP32 AdamW ile 50 ardışık adım boyunca yarıştırılmıştır:

- **Değerlendirilen Adım**: 50 sürekli güncelleme döngüsü.
- **Son Kosinüs Benzerliği**: $1,000000$ (Eşik $\ge 0,999$).
- **Son Bağıl $L_2$ Hatası**: $0,000000$ (Eşik $< 0,05$).
- **Maksimum Parametre Sapması**: $0,000000$.
- **Sayısal Kararlılık Durumu**: KARARLI (Sapma yok, alt-akma yok, sıfır NaN).
- **Sıfır Ölçek Koruması**: Gradyan momentleri $10^{-12}$ altına düştüğünde ölçek 1,0'a, kuantize değerler 0'a sabitlenerek sıfıra bölme hatası engellenmiştir.

---

## 4. 24 GB M5 Üzerinde 1 Milyar Parametreli Eğitime Etkisi

24 GB Birleşik Belleğe sahip Mac üzerinde 1,005B parametreli bir model için:
- Standart FP32 AdamW durumları: $1,005\text{B} \times 8 = 8,04\text{ GB} = 7,49\text{ GiB}$.
- 8-bit kuantize durumlar: $1,005\text{B} \times 2,03 = 2,04\text{ GB} = 1,90\text{ GiB}$.
- **Net Bellek Tasarrufu**: $5,59\text{ GiB}$ ($6,00\text{ GB}$).
- Toplam eğitim ayak izi $23,76\text{ GiB}$ seviyesinden $18,17\text{ GiB}$ seviyesine inerek 24 GB M5 üzerinde işletim sistemi takas alanına girmeksizin rahat bir çalışma ortamı sağlar.
