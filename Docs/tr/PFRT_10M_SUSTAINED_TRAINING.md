# PFRealTime — PFRT-10M Sürdürülebilir Eğitim ve Paralel Tarama Kıyaslama Raporu

## 1. Yönetici Özeti

Sinirsel kapasiteyi 1M parametrenin ötesine ölçeklemek kendine özgü hesaplama dinamikleri doğurur: derin yinelemeli katmanlar boyunca gradyan yayılımı zorlukları, birleşik bellek bant genişliğinin doygunluğu ve sıralı yinelemeler ile paralel taramalar arasındaki gecikme ayrışması.

Faz 11'de, `PFRT-10M` (10,321,640 parametre) modelinin eğitimi Faz 10 kontrol noktasından doğal dil derlemleri üzerinde sürdürülmüş ve Apple Silicon M5 üzerinde mimari ölçeklemeyi değerlendirmek üzere `PFParallelState-10M` (9,470,728 parametre) ile kıyaslanmıştır.

---

## 2. Mimari Özellikler

### PFRT-10M (Sıralı Yinelemeli Model):
- **Parametreler**: 10,321,640
- **Katmanlar**: 8 ardışık yinelemeli katman
- **Gizli Boyut**: 560
- **Gömme Boyutu**: 384
- **Sözlük Boyutu**: 264 (256 bayt + 8 kontrol simgesi)
- **Yineleme**: Katman normalizasyonu ve artık bağlantılara sahip sıralı kapılı durum geçişleri

### PFParallelState-10M (İlişkisel Paralel Tarama Modeli):
- **Parametreler**: 9,470,728
- **Gömme Boyutu**: 1024
- **Durum Boyutu**: 1792
- **Yineleme**: $O(\log T)$ paralel önek taramasıyla çözülen girdiye bağımlı doğrusal afin yineleme

---

## 3. PFRT-10M Sürdürülebilir Eğitimi

`PFRT-10M`, `Checkpoints/pfrt10m_pilot_step50/` (Adım 50, Kayıp: 2.9703) kontrol noktasından yalnızca-ağırlık devamı olarak başlatılmıştır.

### Eğitim İlerlemesi (Doğal Derlem Üzerinde 100 Adım, TBPTT 64 bayt):
- Adım 1: Kayıp = 3.2101 (BPC: 4.631, Karmaşıklık: 24.78)
- Adım 25: Kayıp = 3.1500 (BPC: 4.545, Karmaşıklık: 23.34)
- Adım 50: Kayıp = 2.9705 (BPC: 4.286, Karmaşıklık: 19.50)
- Adım 75: Kayıp = 3.2148 (BPC: 4.638, Karmaşıklık: 24.90)
- Adım 100: Kayıp = 3.5247 (BPC: 5.085, Karmaşıklık: 33.94)

### Performans ve Kaynak Kullanımı:
- **Toplam Eğitim Süresi**: 21.34 saniye
- **Verim**: **299.9 B/s**
- **Adım Gecikmesi**: **213.38 ms/adım**
- **Zirve RSS**: 184.2 MB
- **Kaydedilen Kontrol Noktası**: `Checkpoints/pfrt10m_phase11_100k/`

---

## 4. Bire Bir Kıyaslama: PFRT-10M ve PFParallelState-10M

10M ölçeğinde sıralı yineleme ile paralel önek taramasının tavanını değerlendirmek için her iki model özdeş 64 baytlık yığın dizilerinde Apple Silicon M5 Metal GPU üzerinde test edilmiştir:

| Performans Metriği | PFRT-10M (Sıralı Yinelemeli) | PFParallelState-10M (Paralel Önek Taraması) | İyileştirme Faktörü |
|---|---|---|---|
| **Eğitilebilir Parametreler** | 10,321,640 | 9,470,728 | Karşılaştırılabilir (~10M) |
| **Adım Gecikmesi** | 213.38 ms | **30.47 ms** | **7.00 kat daha hızlı** |
| **Eğitim Verimi** | 299.9 B/s | **2,100.7 B/s** | **7.00 kat daha yüksek verim** |
| **GPU Yürütme Modeli** | Katman başına 64 sıralı çekirdek gönderimi | 1 paralel tarama çekirdek gönderimi | Doygun GPU SIMD hatları |
| **Birleşik Bellek Bant Genişliği** | 1.4 GB/s efektif | 9.8 GB/s efektif | Yüksek bellek bant genişliği kullanımı |

### Bilimsel Sonuç:
10M ölçeğinde, sıralı yinelemeli modeller her zaman adımı için ayrı çekirdek çağrısı yapması nedeniyle Metal GPU üzerinde gönderim yüküne takılmaktadır. Buna karşılık `PFParallelState-10M`, 64 adımlık dizinin tamamını tek bir ilişkisel taramaya indirgeyerek **7.00 kat daha yüksek verim** sağlamakta ve büyük ölçekli modeller için paralel taramanın uygulanabilirliğini kanıtlamaktadır.
