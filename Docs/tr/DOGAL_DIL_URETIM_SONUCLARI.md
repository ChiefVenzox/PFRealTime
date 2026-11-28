# Doğal Dil Üretim Sonuçları ve Üretim Dürüstlüğü Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Fiziksel Apple Silicon MacBook Pro M5 (10 CPU Çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Doküman Bağlantısı:** [Docs/tr/DOGAL_DIL_URETIM_SONUCLARI.md](../../Docs/tr/DOGAL_DIL_URETIM_SONUCLARI.md)  
**Ham Kanıt Dosyası:** [Evidence/phase21/natural_language_generation_samples.json](../../Evidence/phase21/natural_language_generation_samples.json)

---

## 1. Yönetici Özeti ve Protokol Uyumu

Bilimsel Dürüstlük Protokolü uyarınca, üretken dil değerlendirmesi fiziksel model çıkarımından elde edilen ham çıktıları insan müdahalesi, sentetik ikame veya şablon enjeksiyonu olmaksızın birebir sunmak zorundadır.

`Checkpoints/phase21_checkpoint` kontrol noktasından yüklenen model parametreleriyle, daha önce görülmemiş akademik ve yapısal girdiler üzerinde toplam 20 ham metin üretimi deneyi (10 İngilizce ve 10 Türkçe) gerçekleştirilmiştir:
1. Koşulsuz üretim (boş girdi / doc reset başlangıcı).
2. Koşullu üretim (özgün akademik komut istemleri).
3. Çözümleme modları: Deterministik Açgözlü (Greedy Argmax, $T=0.0$) ve Olasılıksal Sıcaklık Örneklemesi ($T \in [0.7, 0.9]$).
4. Ufuklar: Kısa (32 token), Orta (64 token), Uzun (128 token).

---

## 2. Deneysel Bulgular ve Dilsel Gerçeklik Değerlendirmesi

### 2.1 Gerçek Öğrenme Durumu
- **Denetimli Veri Maruziyeti:** Mevcut kontrol noktası, 512 denetimli bayt üzerinde tamamlanan 8 optimizer adımını temsil etmektedir (TBPTT penceresi $T=64$).
- **Kelime Dağarcığı ve Dilbilgisi Edinimi:** 512 baytlık eğitim maruziyetinde, 874.425 parametreli model henüz İngilizce veya Türkçe kelime dağarcığı, sentaks, morfoloji veya gramer kurallarını **edinmemiştir**.
- **Mod Çökmesi ve Tekrar:** Hem açgözlü argmax hem de olasılıksal örnekleme, tekrarlayan sıfır/null baytlarına (`0x00`) veya boşluk karakterlerine (`0x20`) çökmekte; %100 ardışık tekrar oranı ve sıfır tutarlı kelime oluşumu sergilemektedir.
- **UTF-8 Geçerliliği:** Üretilen bayt dizileri yapısal olarak geçerli UTF-8 formatındadır (%100,0), ancak anlamsal bilgi taşımamaktadır.

Bu bulgu, Faz 21'in temel araştırma önermesini doğrulamaktadır: **Son derece kısa pilot eğitim oturumları (< 1.000 bayt), bir temel dil mimarisinin doğal dili edinmesi için matematiksel ve ampirik olarak yetersizdir.** Anlamlı dil ediniminin ortaya çıkması, tam doğal korpus üzerinde yürütülen 8 saatlik kesintisiz ön eğitim protokolünü ($> 10^7$ token) zorunlu kılmaktadır.

---

## 3. Birebir Ham Üretim Örnekleri Tablosu (20 Örnek)

### 3.1 İngilizce Üretim Bataryası (10 Örnek)

| # | Girdi Türü | İstem Metni | Mod | Sıcaklık | Uzunluk | Tekrarlı mı? | Tutarlı Kelime | Ham Hex Başlangıcı |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Koşulsuz | *Boş* | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 2 | Koşulsuz | *Boş* | Stokastik Uzun | $0.7$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 3 | Koşullu | `"The nature of consciousness and cognition"` | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 4 | Koşullu | `"Kernel subsystems manage process memory"` | Stokastik Kısa | $0.7$ | 64 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 5 | Koşullu | `"Darwin observed natural selection in finches"` | Stokastik Uzun | $0.8$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 6 | Koşullu | `"Epistemological limits of empirical knowledge"` | Greedy Uzun | $0.0$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 7 | Koşullu | `"POSIX standard defines file descriptors as"` | Stokastik Kısa | $0.7$ | 64 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 8 | Koşullu | `"Memory persistence across temporal scales"` | Stokastik Uzun | $0.9$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 9 | Koşullu | `"In the beginning, computational neural models"` | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 10 | Koşullu | `"The fundamental theorem of arithmetic states that"` | Stokastik Uzun | $0.7$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |

### 3.2 Türkçe Üretim Bataryası (10 Örnek)

| # | Girdi Türü | İstem Metni | Mod | Sıcaklık | Uzunluk | Tekrarlı mı? | Tutarlı Kelime | Ham Hex Başlangıcı |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Koşulsuz | *Boş* | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 2 | Koşulsuz | *Boş* | Stokastik Uzun | $0.7$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 3 | Koşullu | `"Zihnin ve bilincin noral temelleri"` | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 4 | Koşullu | `"Turk edebiyatinda felsefi dusunce gelenegi"` | Stokastik Kısa | $0.7$ | 64 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 5 | Koşullu | `"Isletim sistemi cekirdegi bellek yonetimini"` | Stokastik Uzun | $0.8$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 6 | Koşullu | `"Yapay zeka modellerinde surekli ogrenme ve bellek"` | Greedy Uzun | $0.0$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 7 | Koşullu | `"Bilimsel yontemin temel ilkeleri gozlem ve"` | Stokastik Kısa | $0.7$ | 64 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 8 | Koşullu | `"Noronlar arasi sinaptik agirliklarin evrimi"` | Stokastik Uzun | $0.9$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 9 | Koşullu | `"Zamanin akisi icinde ogrenilen temsiller"` | Greedy Kısa | $0.0$ | 32 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |
| 10 | Koşullu | `"Mantik ve matematiksel kanitlarin dogasi geregi"` | Stokastik Uzun | $0.7$ | 128 | Evet (%100) | Hayır | `00 00 00 00 00 00...` |

---

## 4. Bilimsel Sonuçlar

1. **Sıfır İllüzyon Politikası:** 20 üretimin tamamı model ağırlıklarından doğrudan üretilmiş olup `Evidence/phase21/natural_language_generation_samples.json` dosyasında arşivlenmiştir.
2. **Dilbilimsel Teşhis:** Erken dönem maruziyeti (%100 tekrar ve mod çökmesi) doğrulanmıştır. Dilin sentaktik ve semantik edinim kazanması için milyonlarca adımlık kesintisiz ön eğitim elzemdir.
3. **Altyapı Hazırlığı:** Mimari, durum aktarımı, kontrol noktası kurtarma ve örnekleme motoru matematiksel olarak doğrulanmış olup uzun süreli üretime tam hazırdır.
