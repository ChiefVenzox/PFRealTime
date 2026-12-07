# Faz 26 — Bağlamsal Bellek ve Akıl Yürütme Doğrulaması (10 Görevlik Ayrık Paket)

## 1. Sıfır Sızıntılı Deney Tasarımı
`PFPhase26ContextualReasoningSuite`, eğitim müfredatıyla (`ALPHA/BETA/GAMMA`, `1..4`) sıfır anahtar, değer veya sayı örtüşmesine sahip `10` görevde (`40` görülmemiş deneme) çıkarım içine hiçbir kural tabanlı çözücü eklenmeden değerlendirilmiştir.

## 2. Ölçülen 10 Görev Sonuçları (`40` Görülmemiş Deneme)

| Görev | Tam Eşleşme (`%95` Wilson GA) | Faz 26 Hedef NLL | Faz 25 Hedef NLL | Eğitimsiz NLL | Sıfırlanmış Durum NLL | Karıştırılmış Bağlam NLL | Standart RNN (`PFRT-1M`) NLL | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. İlişkisel Hatırlama | `0/4` (`%0,0`) | **`3,4954`** | `3,7509` | `5,5577` | `9,1918` | `3,4377` | `3,5611` | `0,234` |
| 2. Rastgele Anahtar-Değer Bağlama | `0/4` (`%0,0`) | **`3,5509`** | `4,0624` | `5,5609` | `9,9414` | `3,1915` | `3,1532` | `0,208` |
| 3. Çoklu Bağımsız Bağlama | `0/4` (`%0,0`) | **`3,6212`** | `3,7513` | `5,5582` | `12,9224` | `3,1558` | `3,4441` | `0,168` |
| 4. Gecikmeli Geri Çağırma (`96B+`) | `0/4` (`%0,0`) | **`3,3395`** | `3,3561` | `5,5696` | `10,0554` | `3,0250` | `3,2955` | `0,388` |
| 5. Çeldirici Direnci | `0/4` (`%0,0`) | **`4,0324`** | `4,2464` | `5,5786` | `14,2331` | `4,4676` | `5,3381` | `0,242` |
| 6. Sembolik İlişkiler | `0/4` (`%0,0`) | **`6,0852`** | `9,2617` | `5,5451` | `37,0357` | `5,4297` | `6,5792` | `0,277` |
| 7. Örüntü Devamı | `0/4` (`%0,0`) | **`4,3388`** | `5,7791` | `5,6018` | `15,1331` | `7,1093` | `7,5664` | `0,110` |
| 8. Basit Bileşimsel Kurallar | `0/4` (`%0,0`) | **`2,3688`** | `2,8023` | `5,5814` | `4,9647` | `2,8877` | `4,6660` | `0,118` |
| 9. Görülmemiş Tek Basamak Aritmetik | `0/4` (`%0,0`) | **`5,7875`** | `5,8201` | `5,5995` | `17,9298` | `7,7929` | `8,4542` | `0,087` |
| 10. Bağlam Koşullu Seçim | `0/4` (`%0,0`) | `2,6832` | **`2,6070`** | `5,5398` | `5,6467` | `3,5407` | `3,9165` | `0,157` |

## 3. Bilimsel Sonuç
- **Tam Eşleşme Doğruluğu (`0 / 40 = %0,00`)**: Bölüm 17 uyarınca tam eşleşmeli bağlamsal akıl yürütme **Başarısız (`Unsuccessful`)** olarak sınıflandırılmıştır; düzgün dağılımın (`5,576` nat) altındaki NLL değerleri doğrulanmış akıl yürütme sayılmaz.
- **Tam Eşleşme Altı Olasılıksal Koşullanma**: Faz 26 modeli **10 görevin 9'unda** Faz 25 hedef NLL değerini iyileştirmiş (Örüntü Devamı `5,7791 -> 4,3388`, Bileşimsel Kurallar `2,8023 -> 2,3688`, Çeldirici Direnci `4,2464 -> 4,0324`); durum sıfırlandığında NLL'nin `4,96–37,04` nat aralığına sıçraması özyinelemeli durumun bağlamsal bilgi taşıdığını ancak henüz keskin çok-baytlı kopyalama yapamadığını göstermektedir.

Sınıflandırma: **Başarısız (`Unsuccessful` — `0 / 40` tam eşleşme)**.
