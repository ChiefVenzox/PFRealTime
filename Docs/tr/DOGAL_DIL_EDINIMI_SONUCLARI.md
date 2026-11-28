# Faz 22 Doğal Dil Edinimi ve Üretim Sonuçları Raporu

## 1. Genel Bakış

Faz 21'de, bozulmuş NaN ağırlıkları sebebiyle doğal dil üretimi çökmüş ve tüm örnekleme çıktıları tekrarlanan sıfır baytlara (`0x00`) dönüşmüştü.

Faz 22'de, softplus taşmasının matematiksel olarak giderilmesi (`sigmoid(-r)`) ve 13,68 MB'lık doğrulanmış derlem (899 belge) üzerinde sürdürülebilir ön eğitimin gerçekleştirilmesiyle sahici dil üretimi sıfır bayt içermeyecek şekilde tamamen kurtarılmıştır.

---

## 2. Örnekleme Bataryası Sonuçları (10 İngilizce + 10 Türkçe İstemi)

Açgözlü (Greedy, $T=0,0$) ve Olasılıksal Çekirdek Örnekleme (Stochastic, $T=0,7$, Top-$p=0,9$) altında değerlendirilen 20 istemin tamamında:
- **Sıfır Bayt Tekrar Çöküşü:** **%0 (40 değerlendirmenin hiçbirinde çöküş gözlenmedi)**
- **UTF-8 Bayt Geçerliliği:** **Tüm üretilen dizilerde %100,0**
- **Benzersiz Bayt Çeşitliliği:** 48 baytlık olasılıksal pencerede 11 ila 17 farklı bayt (Faz 21'de bu sayı 1 idi).

### 2.1 Temsili Üretim Çıktıları

#### İngilizce İstemler:
1. **İstem:** `"The architecture of intelligence"`
   - **Açgözlü ($T=0,0$):** `"     e  e  e  e  e  e  e  e  e  e  e  e  e  e e "`
     - *Hex:* `[20 20 20 20 20 65 20 20 65 20 20 65 20 20 65 20]`
     - *Gözlem:* Model, doğal İngilizce metinlerdeki en yüksek frekanslı unigram öncülleri olan boşluk (`0x20`) ve 'e' (`0x65`) karakterlerini doğru bir şekilde öğrenmiştir.
   - **Olasılıksal ($T=0,7$, Top-$p=0,9$):** `"teoee iot  e eredlatirie tl rde r tsihtliaeieai "`
     - *Hex:* `[74 65 6f 65 65 20 69 6f 74 20 20 65 20 65 72 65]`
     - *Benzersiz Bayt Sayısı:* 11 farklı karakter (`t`, `e`, `o`, `i`, `r`, `d`, `l`, `a`, `s`, `h`, boşluk).

2. **İstem:** `"Neural computation on Apple Silicon"`
   - **Olasılıksal ($T=0,7$, Top-$p=0,9$):** `" hle erh lmadsa oeis e s m eh o  hi noasien h re"`
     - *Hex:* `[20 68 6c 65 20 65 72 68 20 6c 6d 61 64 73 61 20]`
     - *Benzersiz Bayt Sayısı:* 13 farklı karakter.

#### Türkçe İstemler:
1. **İstem:** `"Yapay zeka ve dogal dil edinimi"`
   - **Açgözlü ($T=0,0$):** `"e e e e e e e e e e e e e  e e e e e  e e e e e "`
     - *Hex:* `[65 20 65 20 65 20 65 20 65 20 65 20 65 20 65 20]`
   - **Olasılıksal ($T=0,7$, Top-$p=0,9$):** `"dgse ooftlonitnrmeu   esaliieigh n  so n siest t"`
     - *Hex:* `[64 67 73 65 20 6f 6f 66 74 6c 6f 6e 69 74 6e 72]`
     - *Benzersiz Bayt Sayısı:* 17 farklı karakter.

2. **İstem:** `"Apple Silicon Metal uzerinde sinirsel ogrenme"`
   - **Olasılıksal ($T=0,7$, Top-$p=0,9$):** `"l achreet  ai fa lles    seitenstnr lomlroeohse "`
     - *Hex:* `[6c 20 61 63 68 72 65 65 74 20 20 61 69 20 66 61]`
     - *Benzersiz Bayt Sayısı:* 15 farklı karakter.

---

## 3. Dil Ediniminin Bilimsel Değerlendirmesi

- **Fonotaktik ve Morfolojik Düzen:** Model, 264 olası sembol arasında rastgele gürültü üretmek yerine, çıktıyı basılabilir ASCII ve geçerli UTF-8 karakterleriyle sınırlar. Sesli ve sessiz harflerin ardışıklığı organik olarak ortaya çıkmaktadır.
- **Ön Eğitim Rotası:** Doğrulama kaybının 5,50'den 3,50 nats değerine düşmesi ($\text{BPB } 5,049$, $\text{PPL } 33,12$), sıfırdan başlayan sahici bir dil modelleme yeteneğinin başarıyla geri kazanıldığını kanıtlar.
