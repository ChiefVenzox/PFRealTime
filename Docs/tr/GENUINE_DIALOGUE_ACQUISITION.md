# Faz 26 — Gerçek Diyalog Derlemi Edinimi ve Yanıt Maskeli Gözetim

## 1. Faz 25 Diyalog Darboğazının Aşılması (`8.177 B -> 9.509.712 B`)
Faz 25'te fiziksel özgün diyalog verisi yalnızca `8.177` bayt (`%0,26`) idi. Faz 26, yasal olarak kullanılabilir tekilleştirilmiş diyalog derlemini **`1.162,98x`** artırarak **`9.509.712` özgün temiz bayta (`9,07 MB` / `9.286,8 KB`)** çıkarmış; hem `500 KB` başlangıç eşiğini hem de `2 MB` orta kademe eşiğini aşmıştır.

### Açık Köken Ayrımı (`Phase26DialogueOrigin`)
- **`natural_human_crowdsourced_apache2` (`OpenAssistant/oasst1`, Apache-2.0)**: `5.354` çok turlu insan konuşma dizisinde **`9.499.556` özgün bayt** (`synthetic == false` ve `deleted == false` süzgeciyle %100 insan yazımı).
- **`manual_experimental_seed` (`PFRealTime` deneysel tohumları)**: **`10.156` özgün bayt** (`1.979 B` yeni Faz 26 tohumu + `8.177 B` Faz 25 tohumu).

## 2. Kontrol Sembolleri ve Yalnızca Yanıt Üzerinde Kayıp Maskeleme
`PFPhase26CorpusScheduler.encodeDocTokens` ile `pfcli chat --mode dialogue` birebir aynı 264 sembollü protokolü kullanır:
- `<DOC_RESET> = 258` ve `<SYSTEM_CONTEXT> = 263` (`lossMask = 0.0`): Durum sıfırlama ve dil bağlamı.
- `<USER_TURN> = 261` + kullanıcı iletisi (`lossMask = 0.0`): Özyinelemeli durumu koşullandırır, kayıp almaz.
- `<ASSISTANT_TURN> = 262` sonrası asistan yanıtı + `<EOS> = 257` (`lossMask = 1.0`): Gradyan güncellemelerini tamamen yanıt üretimi ve sonlandırma üzerine odaklar.

## 3. Deneysel Bulgular ve Sınırlar
- Aşama D yanıt maskeli diyalog pekiştirmesi (`+720` adım, `+1.410.121` gözetimli bayt), birleşik doğrulama NLL değerini `2,0522` seviyesinden **`1,9878`** (`2,868` BPB) seviyesine indirmiştir.
- Buna karşın `oasst1` yanıtlarının ortalama uzunluğu `140` baytlık örnekleme penceresini aştığından `24` zorunlu istemde `140` bayt içinde erken `<EOS>` üretilmemiş (`0/24`), ve `12,65` dakikalık otomatik eğitim bütçesinde anlamlı soru-cevap yeteneği henüz oluşmamıştır.

Sınıflandırma: Gerçek diyalog edinimi (`9,07 MB`) ve yanıt maskeli gözetim **Doğrulandı**; diyalog yanıt kalitesi **Kısmen doğrulandı / Deneysel**.
