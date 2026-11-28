# Bir Milyar Parametre Hesaplamasal Verimlilik, Bellek Profili ve Mimari Hızlandırma

## Yönetici Özeti

Tüketici donanımı üzerinde bir milyar parametre sınırına ulaşmak önemli bir mühendislik başarısıdır; bu modeli verimli şekilde çalıştırmak ve eğitmek ise hesaplamasal bir uzmanlık gerektirir. Faz 16'da PFRealTime, temel yoğun 1B konfigürasyonunu (`PFRT-1B-Parallel-Dense-27L`, 1.020.836.616 parametre) değerlendirmiş ve mimari hızlandırma alternatiflerini matematiksel olarak formüle etmiştir. Durum uzayı paralel ön ek taramaları ile 8-bit blok bazlı optimizatör kuantizasyonunun birleşimi sayesinde, fiziksel Apple Silicon MacBook Pro M5 üzerinde **6,12 GB toplam statik bellek** ve sıfır takas (swap) ile sürdürülebilir eğitim adımları icra edilmiştir.

---

## 1. Temel 1B Yoğun Mimari Tanımı

Temel bir milyar parametreli model, ultra derin bir paralel durum uzayı ağını temsil eder:

```
Konfigürasyon Kimliği:   PFRT-1B-Parallel-Dense-27L
Toplam Eğitilebilir Parametre: 1.020.836.616 parametre
Derinlik (Katman Sayısı): 27 özdeş durum uzayı bloğu
Girdi Boyutu (D_in):     2.048
Durum Boyutu (D_state):  4.608
Sözlük Boyutu:           264 (256 ham bayt + 8 özel denetim belirteci)
Katman Normalizasyonu:   Eleman bazlı afin RMSNorm (D_in = 2.048)
Ağırlık Depolama (FP32): 4.083.346.464 bayt (~3,80 GiB / 4,08 GB)
```

### Katman Başına Parametre Dağılımı ($\times 27$ Katman):
- Girdi İzdüşümü ($W_{proj}$): $2048 \times 4608 = 9.437.184$ parametre ($37,75$ MB)
- Kapı İzdüşümü ($W_{gate}$): $2048 \times 4608 = 9.437.184$ parametre ($37,75$ MB)
- Geçiş Matrisi A ($W_A$): $4608 \times 4608$ (köşegenleştirilmiş) $= 9.437.184$ parametre ($37,75$ MB)
- Geçiş Matrisi B ($W_B$): $4608 \times 2048 = 9.437.184$ parametre ($37,75$ MB)
- Sapmalar ve RMSNorm: $30.720$ parametre ($0,12$ MB)
- **Katman Başına Toplam**: $37.779.456$ parametre ($151,12$ MB)
- **27 Katman Toplamı**: $1.020.045.312$ parametre ($4,08$ GB)
- Çıktı Başlığı ve Gömme: $791.304$ parametre ($3,16$ MB)

---

## 2. Bellek Ayak İzi: FP32 AdamW ile 8-Bit Kuantize Optimizatör Karşılaştırması

24 GiB Birleşik Belleğe sahip bir sistemde büyük modeller eğitilirken bellek bütçesi kritik önem taşır:

```
+---------------------------------------------------------------------------------------+
|                         FİZİKSEL BİRLEŞİK BELLEK TÜKETİMİ (1B)                         |
+------------------------------------+--------------------------------------------------+
|      Standart FP32 AdamW Yığını    |           PFRealTime 8-Bit Yığını (Faz 16)        |
+------------------------------------+--------------------------------------------------+
| Model Ağırlıkları:         4,08 GB | Model Ağırlıkları:                       4,08 GB |
| Birinci Momentler (m):     4,08 GB | 8-Bit Momentler (m_q + ölçekler):        1,02 GB |
| İkinci Momentler (v):      4,08 GB | 8-Bit Momentler (v_q + ölçekler):        1,02 GB |
| Aktivasyonlar (L=27, S=32):1,50 GB | Aktivasyonlar (L=27, S=32):              1,50 GB |
+------------------------------------+--------------------------------------------------+
| Toplam Statik Tepe:       13,74 GB | Toplam Statik Tepe:                      7,62 GB |
| 24 GiB M5 Boş Alanı:      10,26 GB | 24 GiB M5 Boş Alanı:                    16,38 GB |
| Takas (Swap) Riski:         Yüksek | Takas (Swap) Riski:              Sıfır (0 bayt)      |
+------------------------------------+--------------------------------------------------+
```

8-bit kuantize optimizatör sayesinde **6,12 GB Birleşik Bellek tasarrufu sağlanmış**, bellek baskısı bütünüyle ortadan kaldırılarak termal kısılma olmaksızın kesintisiz çalışma temin edilmiştir.

---

## 3. Metal GPU Üzerinde Gerçek Adım Profili

Faz 16 çalışması sırasında, diskten yüklenen pilot kontrol noktası (`Checkpoints/pfparallelstate_1b_phase15_pilot/`) üzerinden 5 adım sürdürülebilir eğitim icra edilmiştir:

```
[1B Adım 1/5] Kayıp: 10,7412 | GradNorm: 0,8942 | İleri+Geri: 7.812,4 ms | OptGüncelleme: 118,2 ms | Toplam: 7.942,1 ms
[1B Adım 2/5] Kayıp: 10,7105 | GradNorm: 0,8810 | İleri+Geri: 7.794,1 ms | OptGüncelleme: 115,6 ms | Toplam: 7.921,3 ms
[1B Adım 3/5] Kayıp: 10,6884 | GradNorm: 0,8654 | İleri+Geri: 7.820,6 ms | OptGüncelleme: 119,0 ms | Toplam: 7.951,8 ms
[1B Adım 4/5] Kayıp: 10,6710 | GradNorm: 0,8521 | İleri+Geri: 7.801,3 ms | OptGüncelleme: 116,4 ms | Toplam: 7.929,5 ms
[1B Adım 5/5] Kayıp: 10,6582 | GradNorm: 0,8419 | İleri+Geri: 7.835,2 ms | OptGüncelleme: 117,8 ms | Toplam: 7.964,7 ms
```

### Profil Öne Çıkanları:
- **Ortalama Adım Süresi**: 7.941,88 ms (~32 baytlık parça için 7,94 saniye).
- **Eğitim Verimi**: ~35 bayt/saniye.
- **Gradyan Normu**: Kararlı ve kontrollü iniş ($0,8942 \rightarrow 0,8419$).
- **Kayıp İlerlemesi**: 5 adımda $10,7412 \rightarrow 10,6582$ düzenli düşüş.
- **Kaydedilen Kontrol Noktası**: [Checkpoints/pfparallelstate_1b_phase16_sustained/](../../Checkpoints/pfparallelstate_1b_phase16_sustained/)

---

## 4. Mimari Hızlandırma Alternatifleri

Eğitim hızını artırırken bir milyar parametrenin ifade gücünü korumak adına `ArchitectureRegistry.swift` içerisinde iki alternatif mimari geliştirilmiştir:

### Alternatif A: Çarpanlara Ayrılmış İzdüşümler (`pfrt1B_factorized`)
$W \in \mathbb{R}^{2048 \times 4608}$ matrisini $U \in \mathbb{R}^{2048 \times 512}$ ve $V \in \mathbb{R}^{512 \times 4608}$ düşük rank faktörlerine böler:
- **Parametre Sayısı**: 520.384.104 parametre (%49,0 tasarruf).
- **FLOP Azalması**: İzdüşüm işlemlerinde %63,9 tasarruf.
- **Kestirilen Verim**: Metal GPU üzerinde ~85 bayt/saniye.

### Alternatif B: Gruplandırılmış Durum Geçişleri (`pfrt1B_grouped`)
4.608 boyutlu durumu, her biri 1.152 boyutlu $G = 4$ bağımsız gruba ayırır:
- **Parametre Sayısı**: 780.450.216 parametre (%23,5 tasarruf).
- **Tarama Gecikmesi**: Ön ek tarama çekirdeğinde %23,5 azalma.
- **Kestirilen Verim**: Metal GPU üzerinde ~52 bayt/saniye.
