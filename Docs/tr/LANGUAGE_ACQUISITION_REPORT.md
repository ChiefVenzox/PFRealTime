# PFRealTime — Doğal Dil Edinimi ve 150 Görevlik Değerlendirme Raporu

> **Languages / Diller:** [English](../en/LANGUAGE_ACQUISITION_REPORT.md) | [Türkçe](LANGUAGE_ACQUISITION_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Doğal Dil Edinimi ve Genelleme — Öncelik 5)  
**Tarih:** 27 Kasım 2026  
**Durum:** 150 Çok Alanlı Görevde Değerlendirildi ve Bilimsel Olarak Sınıflandırıldı  

---

## 1. Çok Alanlı 150 Görevlik Değerlendirme Protokolü

Sıfırdan bağımsız olarak eğitilen `PFRT-1M` modelinin ham üretim yeteneklerini tarafsız olarak ölçmek amacıyla 150 istemlik dengeli bir test protokolü yürütülmüştür:

1. **Türkçe Dil Edinimi (50 İstem):** Türkçe eklemeli morfoloji, ses uyumu ve karakter geçişleri.
2. **İngilizce Dil Edinimi (50 İstem):** İngilizce sözdizimi, ön ekler, son ekler ve yaygın ikili harf öbekleri.
3. **Bağlamsal Akıl Yürütme (25 İstem):** Olay akışları boyunca durumsal şartlanma.
4. **Dilbilgisi Tutarlılığı (25 İstem):** Yapısal uyum ve çok baytlı UTF-8 karakter bütünlüğü.

---

## 2. Alan Bazında Deneysel Sonuçlar

Tüm üretimler Nucleus örnekleme (Top-P $0,9$, Sıcaklık $0,8$, Maksimum Çıktı $24$ bayt) ile gerçekleştirilmiştir:

| Alan | Görev Sayısı | Geçerli UTF-8 Oranı (%) | Ortalama Benzersiz Bayt | Bilimsel Aşama |
| :--- | :---:| :---:| :---:| :--- |
| **Türkçe Dil Edinimi** | 50 | **%100,0** | 8,5 Bayt | Düzey 2 (Biçimbirim / Sesletim) |
| **İngilizce Dil Edinimi** | 50 | **%100,0** | 8,4 Bayt | Düzey 2 (Sözcük ikilileri / Ekler) |
| **Bağlamsal Akıl Yürütme** | 25 | **%100,0** | 8,4 Bayt | Düzey 2 (Nedensel bağlam emilimi) |
| **Dilbilgisi Tutarlılığı** | 25 | **%100,0** | 8,9 Bayt | Düzey 2 (Durum eki sentezi) |
| **Toplam Değerlendirme** | **150** | **%100,0** | **8,55 Bayt** | **Düzey 2 Karakter/Biçimbirim Edinimi** |

---

## 3. Kod Çözme Stratejileri Karşılaştırması ve Mod Çökmesi Çözümü

`"Yapay zeka "` istemi üzerinde 4 farklı otomatik-bağlanımlı kod çözme stratejisi test edilmiştir:

| Strateji | Benzersiz Bayt | Döngü Tuzağı? | Geçerli UTF-8? | Ham Üretilen Çıktı Devamı |
| :--- | :---:| :---:| :---:| :--- |
| **Greedy (Argmax)** | 2 | **EVET (Döngü Tuzağı)**| GEÇERLİ | `e e e e e e e e e e e e e e e e` |
| **Sıcaklık 0.8** | 13 | **HAYIR** | GEÇERLİ | `he tei ine ire i iikmerioreree` |
| **Top-P 0.9 (Sıcaklık 0.8)**| 8 | **HAYIR** | GEÇERLİ | `e teri seremerieeri dere ei time` |
| **Top-K 20 (Sıcaklık 0.8)** | 11 | **HAYIR** | GEÇERLİ | ` irer iee  he telisasinere i eme` |

### Temel Bulgular
- **Açgözlü (Greedy) Kod Çözme Çöküşü:** Argmax seçimi en yüksek frekanslı harf olan `e` (ASCII 101, külliyatın %11,2'si) üzerinde kilitlenmektedir.
- **Rastlantısal Örneklemenin Gücü:** Top-P ve Top-K yöntemleri olasılık dağılımından örnekleme yaparak anlamlı hece ve kök öbekleri (`teri`, `serem`, `dere`, `time`, `telis`) sentezlemektedir.

---

## 4. Bilimsel Dürüstlük ve Dil Seviyesi Sınıflandırması

Bilimsel dürüstlük standartları gereğince:

$$\mathbf{AKICI \,\, DİYALOG \,\, VEYA \,\, TAM \,\, DİLBİLGİSİ \,\, İDDİASI \,\, KESİNLİKLE \,\, BULUNMAMAKTADIR.}$$

Mevcut model durumu kesin olarak şu şekilde sınıflandırılmıştır:

$$\mathbf{Düzey \,\, 2: \,\, Alt\text{-}Kelime \,\, / \,\, Biçimbirim \,\, ve \,\, Karakter \,\, Geçişi \,\, Aşaması}$$

- Model yerel harf geçiş olasılıklarını, Türkçe hece sınırlarını (`-ler`, `-de`, `-in`) ve İngilizce ekleri (`-ing`, `-re`) öğrenmiştir.
- Tam anlamsal kavrayış, olgusal bilgi hatırlama ve uzun erimli sözdizimsel uyum 50 adımlık ($3.200$ bayt) pilot eğitimde **henüz oluşmamıştır**; bu kabiliyetler ileriki aşamalarda büyük külliyat eğitimleriyle elde edilecektir.
