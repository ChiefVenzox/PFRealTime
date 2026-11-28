# Parametre Verimliliği ve Zeka Kıyaslaması

Ayrılmış Faz 25 dengeli iki dilli test kümesi üzerindeki karşılaştırmalı sonuçlar:

| Model / Taban Çizgisi | Parametre | Doğrulama NLL | Test NLL | Test BPB | Test PPL | Top-1 / Top-5 | Eğitim Hızı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faz 25 Genişletilmiş `V2-10M`** | `10.130.329` | **`2,2009`** | **`2,0864`** | **`3,010`** | **`8,06`** | **`%31,64` / `%77,34`** | `1.934,6 B/s` |
| **Faz 25 İyileştirilmiş `V1-874K`** | `874.425` | `2,2199` | `2,1363` | `3,082` | `8,47` | `%28,91` / `%76,17` | **`10.045,8 B/s`** |
| **Faz 25 Rastgele `V2-10M`** | `10.130.329` | `2,4760` | `2,2110` | `3,190` | `9,13` | `%25,39` / `%65,63` | `2.529,1 B/s` |
| **Düzleştirilmiş Bigram ($N=2$)** | `65.536` | `3,6858` | `3,6858` | `5,318` | `39,88` | `%20,32` / — | — |
| **Eş-Parametreli Klasik RNN (`PFRT-1M`)** | `1.032.904` | `4,3577` | `4,3577` | `6,287` | `78,08` | `%16,00` / `%41,00` | `645,2 B/s` |
| **Düzleştirilmiş Trigram ($N=3$)** | `16.777.216` | `4,3732` | `4,3732` | `6,309` | `79,29` | `%14,39` / — | — |

**Bağlamsal Akıl Yürütme Dürüstlük Raporu**: 5 akıl yürütme görevinde tam eşleşme doğruluğu **`%0,0` (`0/32`)** olup olasılıksal NLL değerleri sembolik/morfolojik kurallarda (`2,8717` vs `3,6932` sıfırlanmış durum) anlamlı düşüş göstermiştir (**Deneysel / Tam Eşleşmede Başarısız**).
