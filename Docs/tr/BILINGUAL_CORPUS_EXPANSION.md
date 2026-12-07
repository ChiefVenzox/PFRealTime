# Faz 26 — İki Dilli Derlem Genişletmesi ve Dengeli Zamanlama

## 1. Fiziksel Derlem Büyümesi (`3,11 MB -> 53,86 MB`)
Faz 26, PFRealTime'ın temizlenmiş özgün iki dilli derlemini **`18,13x`** büyütmüş (`3.114.547` bayt -> `10.280` belgede `56.479.594` bayt) ve yaklaşık 50/50 dil dengesini korumuştur:
- **İngilizce Özgün Temiz Bayt**: `30.032.206 B` (`28,64 MB`, **`%53,17`**)
- **Türkçe Özgün Temiz Bayt**: `26.447.388 B` (`25,22 MB`, **`%46,83`**)

## 2. Fiziksel Dağılım ve Efektif Gözetimli Örnekleme Dağılımı
`PFPhase26CorpusScheduler`, küçük alanların binlerce kez tekrar örneklenmesini önlemek amacıyla açık bir aşırı örnekleme tavanı (`maxOversamplingMultiplier = 6.0`) uygular:

$$\tilde{w}_b = \min\!\left(w_{\text{dil}}(b)\cdot w_{\text{alan}}(b),\; \gamma_{\max}\cdot \frac{B_{\text{fiz}}(b)}{\sum_{k} B_{\text{fiz}}(k)}\right)$$

| Bilgi Alanı | Hedef Karışım | Fiziksel Özgün Bayt | Fiziksel Pay | Ölçülen Gözetimli Pay |
|---|---:|---:|---:|---:|
| Genel Doğal Dil | `%25,0` | `33.112.744 B` | `%58,63` | `%31,80` |
| Bilimsel ve Ansiklopedik | `%20,0` | `1.754.810 B` | `%3,11` | `%21,95` |
| Günlük Konuşma ve Diyalog | `%15,0` | `9.509.712 B` | `%16,84` | `%14,18` |
| Edebiyat ve Anlatı | `%15,0` | `1.776.468 B` | `%3,15` | `%12,31` |
| Teknik ve Programlama | `%10,0` | `1.316.973 B` | `%2,33` | `%7,64` |
| Tarih ve Kültür | `%5,0` | `8.692.875 B` | `%15,39` | `%7,54` |
| Matematik ve Mantık | `%10,0` | `316.012 B` | `%0,56` | `%4,59` *(`6x` tavanlı)* |

## 3. İki Dilli Genelleme Etkisi (`PFUnifiedNeuralArchitectureV2-10M`)
- **İngilizce Doğrulama NLL**: `2,1467` (Faz 25 10M) seviyesinden **`1,9650`** (`-0,1817` nat; adım `49.579`'da `1,9365`) değerine inmiştir.
- **Türkçe Doğrulama NLL**: `2,5725` (Faz 25 10M) seviyesinden **`2,0794`** (`-0,4931` nat; adım `49.579`'da `2,0391`) değerine inmiştir.

Sınıflandırma: **Doğrulandı**.
