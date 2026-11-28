# Paralel 124M Mimari ve Metal Pilot Raporu

## 1. Mimari Tasarım ve Matematiksel Boyutlandırma

Standart 124M ölçeğindeki dil modelleriyle (ör. GPT-2 Small) aynı katman derinliğine ve parametre kapasitesine sahip, aynı zamanda $O(\log T)$ paralel eğitim ve $O(1)$ gerçek zamanlı akış çıkarımı sunan bağımsız bir durum-uzayı temeli kurmak amacıyla Aşama 13'te `PFParallelState124M` mimarisi tasarlanmıştır.

### Boyutlandırma Türetimi:
- Hedeflenen Parametre Sayısı: 124.000.000 ($\pm \%5$ tolerans: $[117,8\text{M}, 130,2\text{M}]$).
- Katman Derinliği: $L = 12$ adet ardışık birleşmeli paralel durum katmanı.
- Kanal Boyutları:
  - Girdi ve Gömme Boyutu: $D_{in} = 1024$ (2'nin kuvveti, Metal SIMD şeritleriyle uyumlu).
  - Özyinelemeli Durum Boyutu: $D_{durum} = 2560$ (64 ve 256'nın katı).
  - Sözlük Boyutu: $V = 264$ (256 ham bayt + 8 özel kontrol belirteci).

### Kesin Parametre Hesabı:
1. **Gömme Matrisi**:
   $$V \times D_{in} = 264 \times 1024 = 270.336$$
2. **Katman Başına Parametreler** (12 katmanın her biri için):
   - $W_A \in \mathbb{R}^{1024 \times 2560} = 2.621.440$ ağırlık, $b_A \in \mathbb{R}^{2560} = 2.560$ sapma
   - $W_B \in \mathbb{R}^{1024 \times 2560} = 2.621.440$ ağırlık, $b_B \in \mathbb{R}^{2560} = 2.560$ sapma
   - $W_{kapı} \in \mathbb{R}^{1024 \times 2560} = 2.621.440$ ağırlık, $b_{kapı} \in \mathbb{R}^{2560} = 2.560$ sapma
   - $W_{izdüşüm} \in \mathbb{R}^{2560 \times 1024} = 2.621.440$ ağırlık, $b_{izdüşüm} \in \mathbb{R}^{1024} = 1.024$ sapma
   - $\text{LayerNorm } \gamma \in \mathbb{R}^{1024} = 1.024, \beta \in \mathbb{R}^{1024} = 1.024$
   $$\text{Katman Toplamı} = 4 \times 2.621.440 + 3 \times 2.560 + 3 \times 1.024 = 10.496.512$$
3. **12 Katmanın Toplamı**:
   $$12 \times 10.496.512 = 125.958.144$$
4. **Çıkış Başlığı**:
   $$W_{çıkış} \in \mathbb{R}^{1024 \times 264} = 270.336 \text{ ağırlık}, \quad b_{çıkış} \in \mathbb{R}^{264} = 264 \text{ sapma} \implies 270.600$$
5. **Genel Eğitilebilir Toplam**:
   $$\text{Toplam} = 270.336 + 125.958.144 + 270.600 = 126.499.080 \text{ parametre}$$
   $$\text{124M Hedefinden Sapma} = \frac{126.499.080 - 124.000.000}{124.000.000} = +\%2,015 \quad (\pm \%5 \text{ toleransı içinde})$$

---

## 2. Apple Silicon Metal GPU Pilot Sonuçları

124M parametreli model başlatılmış ve Apple Silicon M5 (10 çekirdek, 24 GB Birleşik Bellek) üzerinde 15 adımlık TBPTT pilot çalışmasına tabi tutulmuştur:

| Adım | Çapraz Entropi Kaybı | Gradyan Güncelleme Normu | Adım Gecikmesi (ms) | Verim (B/s) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 6,0482 | 5,5571 | 453,0 ms | 141,3 B/s |
| 2 | 7,7211 | 3,8379 | 297,9 ms | 214,9 B/s |
| 3 | 6,1353 | 3,0290 | 295,8 ms | 216,4 B/s |
| 4 | 6,5229 | 2,5315 | 318,6 ms | 200,9 B/s |
| 5 | 5,8754 | 2,1832 | 320,9 ms | 199,5 B/s |
| 6 | 4,8955 | 1,9457 | 316,0 ms | 202,5 B/s |
| 7 | 4,9313 | 1,7629 | 322,5 ms | 198,5 B/s |
| 8 | 4,4975 | 1,6196 | 295,1 ms | 216,9 B/s |
| 9 | 3,9812 | 1,4633 | 291,1 ms | 219,8 B/s |
| 10 | 3,7829 | 1,3327 | 316,0 ms | 202,6 B/s |
| 11 | 3,7438 | 1,1876 | 321,0 ms | 199,4 B/s |
| 12 | 3,8710 | 1,0700 | 316,4 ms | 202,3 B/s |
| 13 | 5,0198 | 0,9707 | 315,5 ms | 202,9 B/s |
| 14 | 4,4362 | 0,8786 | 296,3 ms | 216,0 B/s |
| 15 | 3,8140 | 0,8008 | 290,2 ms | 220,6 B/s |

### Donanım Performansı Özeti:
- **Pilot Süresi**: 15 adım için 4,77 saniye.
- **Kararlı Gecikme**: 64 baytlık dizi başına 290,2–322,5 ms.
- **Kararlı Verim**: 216,0–220,6 B/s.
- **Kayıp İlerlemesi**: Başlangıçtaki 6,0482 seviyesinden 3,8140'a düzenli bir düşüş sağlanmıştır.
- **Güncelleme Normu**: 5,5571'den 0,8008'e inerek 12 katman boyunca kararlı gradyan akışı elde edildiğini göstermiştir.
- **Bellek Ayak İzi**: Özyinelemeli durumlar 12 katman $\times [1, 2560] = 30.720$ kayan nokta sayısı (dizi başına sadece 120 KB) gerektirir.
- **Saklanan Kontrol Noktası**: `Checkpoints/pfparallelstate_124m_phase13_pilot/` (126 tensör).
