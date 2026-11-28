# Özgün Metal Performans Kurtarımı ve GPU Optimizasyon Raporu

## 1. Yönetici Özeti

Faz 21'de, ana bilgisayar-cihaz (host-device) senkronizasyon tıkanıklıkları ve kesilmeyen türev grafikleri sebebiyle efektif eğitim iş hacmi 2,844 Bayt/saniye düzeyine kadar gerilemişti.

Faz 22, yürütme boru hattındaki her darboğazı sistematik olarak teşhis etmiş ve düzelterek 874.425 parametreli birleşik mimaride sürekli Apple Silicon Metal GPU iş hacmini **693,3 Bayt/saniye** seviyesine çıkarmıştır.

---

## 2. Tespit Edilen Darboğazlar ve Mimari Düzeltmeler

### 2.1 Belirteç Döngüsündeki Senkronizasyon Tıkanıklığı
- **Sorun:** `forwardSequence` içinde, her adımda belge sıfırlama koşulunu kontrol etmek için `tokT.item(Int32.self)` çağrısı yapılıyordu.
- **Etki:** Bir GPU tensörü üzerinde `.item()` çağrılması, Metal GPU boru hattını tamamen boşaltarak (pipeline drain) CPU'ya skaler dönmesini bekler. 64 baytlık bir dizide bu durum ileri geçiş başına 64 adet senkron GPU-CPU engeli (barrier) oluşturmuştur.
- **Düzeltme:** Belirteçler döngü öncesinde tek seferde CPU dizisine aktarılmıştır:
  `let cpuTokens = tokens.asArray(Int32.self)`
  Adım döngüsü artık sıfırlama kontrolünü sıfır GPU senkronizasyon maliyetiyle doğrudan L1 önbelleğinde yapmaktadır.

### 2.2 Autograd Hesaplama Grafiği Birikmesi
- **Sorun:** Kırpılmış BPTT'de (TBPTT) tekrarlayan bellek durumları $S_t$ sonraki adıma sadece `eval(state)` çağrılarak aktarılıyordu. MLX'te `eval` işlemi tensörü hesaplasa da türev geçmişini (autograd tape) sıfırlamaz.
- **Etki:** 10. adıma gelindiğinde geriye yayılım grafiğinde binlerce geçmiş işlem birikmiş; adım süresi milisaniyelerden onlarca saniyeye uzamıştır.
- **Düzeltme:** Durum tensörleri ham Float dizilerinden yeni yaprak tensör olarak baştan oluşturulmuştur.
  Bu işlem geçmişi tamamen kopararak adım gecikmesini sınırsız adım boyunca sabit ($O(1)$) tutmuştur.

---

## 3. Apple Silicon M5 Fiziksel Donanım Ölçümleri

- **Donanım:** Fiziksel Apple Silicon MacBook Pro M5 (10 CPU Çekirdeği, Metal GPU, 24 GiB Birleşik Bellek)
- **İleri-Geri Geçiş Gecikmesi:** 64 baytlık blok başına ~92,3 ms
- **Sürekli Ön Eğitim İş Hacmi:** **693,3 Bayt/saniye** (Faz 21'deki 2,844 B/s değerine kıyasla **243,7 kat hızlanma**)
- **Yerleşik İşlem Belleği:** Sürekli eğitim boyunca 174 MB ile 269 MB arasında kararlı kalmış, sıfır bellek sızıntısı gözlenmiştir.
