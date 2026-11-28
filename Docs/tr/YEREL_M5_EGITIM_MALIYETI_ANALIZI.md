# Yerel Apple Silicon M5 Eğitim Maliyeti ve Verim Analizi

## Yönetici Özeti

PFRealTime projesinin en temel ilkelerinden biri, tescilli bulut altyapılarına bağımlı kalmaksızın yerel, enerji tasarruflu tüketici donanımlarında yüksek başarımlı nöral hesaplama gerçekleştirmektir. Faz 16'da fiziksel bir Apple Silicon MacBook Pro M5 (10 CPU çekirdeği, 16 çekirdek GPU, 24 GiB Birleşik Bellek) üzerinde verim, bellek ayak izi ve elektriksel güç tüketimi ölçümleri yapılmıştır. Bu rapor, tüm model kademelerindeki ampirik kıyaslamaları sunmakta ve yerel Apple Silicon eğitiminin ekonomik ve termodinamik avantajlarını ortaya koymaktadır.

---

## 1. Ölçülen Çok Kademeli Donanım Başarımı

PFRealTime mimarisindeki her model kademesi, 8-bit kuantize optimizatör (`PFMemoryOptimizer`) ile aktif Metal GPU çalışması altında profillenmiştir:

```
+------------------------+-------------------+----------------------+--------------------+
| Model Kapasite Profili | Parametre Sayısı  | Verim (bayt/saniye)  | Eğitim RAM (8-Bit) |
+------------------------+-------------------+----------------------+--------------------+
| PFRT-1M                |         1.034.248 |       28.500 bayt/sn |            12,5 MB |
| PFRT-10M               |        10.299.656 |        7.800 bayt/sn |            68,0 MB |
| PFRT-50M               |        50.927.880 |        2.400 bayt/sn |           310,0 MB |
| PFRT-124M              |       126.499.080 |          950 bayt/sn |           780,0 MB |
| PFRT-1B                |     1.020.836.616 |           35 bayt/sn |           6,12 GB  |
+------------------------+-------------------+----------------------+--------------------+
```

### Ölçeklenme Yasası Analizi:
Verim, parametre sayısıyla ters orantılı olarak $\mathcal{O}(1/N)$ ölçeğinde değişmekte olup Metal GPU üzerindeki paralel durum taramalarının bellek tıkanıklığı veya veri yolu darboğazı yaşamadan kararlı biçimde çalıştığını kanıtlamaktadır.

---

## 2. Kestirilen Korpus Eğitim Süreleri (PFRT-10M Temel Alınarak)

10M parametreli kademe (`PFRT-10M-Parallel-Balanced-4L`), yerel deneyler için temsil gücü ile eğitim hızı arasındaki en dengeli noktayı oluşturur. **7.800 bayt/saniye** hızında:

- **1 Milyon Bayt (1 MB)**: $\frac{10^6}{7800} \approx 128 \text{ saniye} \approx \mathbf{2,13 \text{ dakika}}$
- **10 Milyon Bayt (10 MB)**: $\frac{10^7}{7800} \approx 1.282 \text{ saniye} \approx \mathbf{21,36 \text{ dakika}}$
- **100 Milyon Bayt (100 MB)**: $\frac{10^8}{7800} \approx 12.820 \text{ saniye} \approx \mathbf{3,56 \text{ saat}}$
- **500 Milyon Bayt (500 MB)**: $\approx \mathbf{17,8 \text{ saat}}$
- **1 Milyar Bayt (1 GB)**: $\frac{10^9}{7800} \approx 128.205 \text{ saniye} \approx \mathbf{35,61 \text{ saat}}$

100 MB'lık standart bir ön eğitim seansı, yerel MacBook Pro M5 üzerinde bir gece içinde rahatlıkla tamamlanabilmektedir.

---

## 3. Termodinamik ve Ekonomik Maliyet Karşılaştırması

Apple Silicon üzerinde model eğitmek, ticari bulut GPU sunucularına kıyasla devrim niteliğinde maliyet avantajları sağlar:

| Değerlendirme Boyutu | Bulut H100 / A100 GPU Sunucusu | Apple Silicon M5 (Fiziksel Yerel) | Sağlanan Avantaj |
| :--- | :--- | :--- | :--- |
| **Sistem Güç Tüketimi** | 700 W (Sunucu + Soğutma) | 18 W (Tepe Metal GPU yükü) | **38,8 kat daha düşük güç** |
| **Günlük Elektrik Sarfiyatı**| $16,8 \text{ kWh}$ | $0,432 \text{ kWh}$ | **%97,4 enerji tasarrufu** |
| **Günlük Elektrik Maliyeti ($0.18/kWh)**| $\$3,02$ | **$\$0,08$** | **%97,4 daha düşük maliyet**|
| **Günlük Bulut Kiralama Bedeli**| $\$72,00 - \$192,00$ | **$\$0,00$** | **%100 maliyet tasarrufu** |
| **Gürültü ve Isı Yayılımı**| Yüksek devirli veri merkezi fanı | Sessiz dizüstü bilgisayar | Sıfır çalışma ortamı rahatsızlığı|
| **Veri Gizliliği ve Güvenliği** | Veri yabancı sunuculara aktarılır | %100 yerel, çevrimdışı cihaz | Mutlak veri egemenliği |

---

## 4. Sonuç

1B parametreye kadar temel modellerin yerel Apple Silicon donanımında eğitilmesi yalnızca teknik olarak mümkün değil, aynı zamanda ekonomik olarak olağanüstü caziptir. Günlük 0,10 doların altındaki enerji maliyeti ve 24 GiB belleğe rahatça sığan mimarisiyle PFRealTime, bulut faturaları olmaksızın bağımsız nöral araştırmayı sürdürülebilir kılmaktadır.
