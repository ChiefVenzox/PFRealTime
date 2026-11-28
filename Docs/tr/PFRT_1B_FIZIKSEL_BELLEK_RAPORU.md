# PFParallelState1B Fiziksel Bellek ve Birleşik Bellek Tahsis Raporu

## 1. Fiziksel Ortam Kısıtları

- **Fiziksel Cihaz:** Fiziksel Apple Silicon M5 MacBook Pro
- **Toplam Fiziksel RAM:** 24,0 GiB (Birleşik Bellek mimarisi)
- **İşletim Sistemi Rezervi:** ~4,0 GiB
- **Maksimum Güvenli Bellek Bütçesi:** 20,0 GiB (Takas/Sayfalama baskısını önleyen tavan)

---

## 2. 1 Milyar Parametre İçin Bellek Kullanım Dökümü

| Bileşen | Duyarlılık | Eleman Başına Boyut | Formül | Toplam Bellek Boyutu |
| :--- | :--- | :--- | :--- | :--- |
| **Model Ağırlıkları** | FP32 | 4 bayt | $1.020.836.616 \times 4$ | **3,80 GB** |
| **Gradyanlar** | FP32 | 4 bayt | $1.020.836.616 \times 4$ | **3,80 GB** |
| **Optimizatör Durumu (8-Bit)**| Int8/UInt8 | 2,03 bayt | $1.020.836.616 \times 2,03$ | **1,94 GB** |
| **Özyinelemeli Durum Vektörü**| FP32 | 4 bayt | $27 \times 1 \times 4608 \times 4$ | **0,49 MB** |
| **Geçici Aktivasyonlar**| FP32 | 4 bayt | Blok = 32, Yığın = 1 | **~0,45 GB** |
| **TOPLAM ÇALIŞMA BELLEĞİ** | Hibrit | — | Ağırlık + Grad + 8b Opt + Akt | **~10,0 GB** |

### Güvenlik Marjı:
Toplam tahsis edilen **~10,0 GB**, 24 GiB fiziksel birleşik belleğin sadece **%41,7**'sini kullanmış; sistem ve Metal komut kuyrukları için **14,0 GB'tan fazla boş alan** bırakılmıştır. Bellek darboğazı veya takas (swap) yaşanmamıştır.
