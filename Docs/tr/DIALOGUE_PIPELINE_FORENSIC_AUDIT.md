# Uçtan Uca Diyalog Hattı ve Derlem Adli Denetimi

**Kaynak Gerçekleme:** `Sources/PFTraining/PFDialogueForensicAndQualityAudit.swift`  
**Doğrulanan Testler:** `Tests/PFTrainingTests/Phase27ComprehensiveTests.swift`

---

## 1. Kontrol Sembolleri ve Kaydırılmış Hedef Maskesi Doğrulaması

`PFPhase27DialogueFormatter`, gözetimli eğitim ile etkileşimli çıkarım arasında birebir aynı bayt ve kontrol dizilimini zorunlu kılar:

- `<PAD> = 256`, `<EOS> = 257`, `<DOC_RESET> = 258`, `<REVISION> = 259`, `<GENERATE> = 260`, `<USER_TURN> = 261`, `<ASSISTANT_TURN> = 262`, `<SYSTEM_CONTEXT> = 263`

Örnek Türkçe tur kodlaması (`"Nasılsın?"` → `"İyiyim!"`):
- `tokens`: `[258, 263, 76, 65, 78, 71, 61, 84, 82, 10, 261, ..., 262, 196, 176, 121, 105, 121, 105, 109, 33, 257]`
- `lossMask`: Kullanıcı ve `<ASSISTANT_TURN>=262` konumlarında `0.0`, ilk yanıt baytından `<EOS>=257` sonuna kadar `1.0`.

### Doğrulanan Değişmezler
- `controlTokensVerified`: **`true`**
- `trainInferenceRolePrefixIdentical`: **`true`**
- `noDocResetBetweenQuestionAndAnswerVerified`: **`true`**
- `firstAssistantByteReceivesLossVerified`: **`true`** (`inputs[k] = 262` konumu `targets[k] = ilk_yanıt_baytı` hedefini `targetMask = 1.0` ile tahmin eder)
- `eosReceivesSupervisionVerified`: **`true`** (`<EOS=257>` doğrudan kayıp gözetimi alır)
- **Soru Gradyan Akışı**: Kullanıcı baytlarında `lossMask = 0.0` olmasına karşın, aynı parça (`chunk`) içinde yanıt kaybının tekrarlayan bellek üzerinden geriye yayılımı **`||∇_embedding('?')||_2 = 0,777721`** üretmektedir (`> 0`). Buna karşılık soru ve yanıt TBPTT `stopGradient` sınırıyla iki parçaya bölündüğünde soru gradyan normu **`0,000000`** olmaktadır.

---

## 2. `Datasets/corpus_phase26` Diyalog Alt Kümesinin Nicel Kalite Denetimi

| Denetim Ölçütü | Ölçülen Değer | Faz 26 Modeline Etkisi |
|---|---:|---|
| Toplam Diyalog Belgesi | `5.367` (`9.509.712 B`) | Benzersiz derlemin `%15,9`'u |
| **İngilizce Diyaloglar** | **`5.287` (`9.422.679 B`, `%99,08`)** | Diyalog temsillerini domine etti |
| **Türkçe Diyaloglar** | **`80` (`87.033 B`, `%0,92`)** | **İngilizceden 108 kat küçük; `116,45 MB` TR Vikipedi karşısında 46 kez tekrarlandı** |
| Çok Turlu Konuşma Ağaçları | `3.250` (`8.747` soru-cevap çifti) | Çoğunlukla İngilizce |
| **Ortalama Asistan Yanıt Uzunluğu** | **`908,49 bayt`** | **`%79,75 > 256 bayt` → `256` baytlık üretimde `<EOS=257>` bastırıldı** |
| Yinelenen Soru / Yanıt Oranı | `%57,21` / `%20,19` | Dallanan OpenAssistant ağaçlarında aynı kök sorular tekrarlandı |
| MediaWiki / Markdown Başlık Kalıntıları | `214` belge | Simetrik olmayan `=== Eser ==` başlıkları eski temizleyiciden sızdı |
| Dil Karışımı / Kesik Yanıt Sayısı | `99` / `426` | Yanıt sonu sınırlarını zayıflattı |
| Faz 27'de Maskelenen Kişisel Veri (PII) | `20` | `[REDACTED]` ile temizlendi |

---

## 3. 13 Adli Hipotezin Tam Sınıflandırması (Bölüm 6)

| # | Hipotez | Sınıflandırma | Nicel Kanıt |
|---:|---|---|---|
| 1 | Yetersiz yanıt-koşullu öğrenme | **Birincil Doğrulanmış Kök Neden** | `%85,12` koşulsuz düzyazı + `908,5 B` uzun yanıtlar soru başlangıç sinyalini seyretti |
| 2 | Dengesiz hedefler ve TR ansiklopedik baskınlığı | **Birincil Doğrulanmış Kök Neden** | `116,45 MB` TR Vikipedi karşısında yalnızca `87 KB` benzersiz TR diyalog |
| 3 | Rol sembolü tutarsızlıkları | **Katkıda Bulunan Doğrulanmış Neden** | Faz 25 `<GENERATE>"Assistant: "` ile Faz 26 `<ASSISTANT_TURN>` farkı |
| 4 | Yanıt kayıp maskeleme hatası | **Çürütüldü / Doğru Çalıştığı Kanıtlandı** | Maske hizası ve aynı-parça soru gradyan normu (`0,7777`) doğrulandı |
| 5 | Bir-bayt kayma (`off-by-one`) hatası | **Çürütüldü / Doğru Çalıştığı Kanıtlandı** | `inputs[k]=262` tam olarak ilk yanıt baytını tahmin ediyor |
| 6 | Eksik `<EOS>` sonlandırma geçişleri | **Birincil Doğrulanmış Kök Neden** | Yanıtların `%79,75`'inin `256 B` üstü olması `<EOS>` olasılığını bastırdı |
| 7 | Turlar ve parçalar arası durum girişimi | **Katkıda Bulunan Doğrulanmış Neden** | Eski CLI durum kayması `118,98`; parça bölünmesinde soru gradyanı `0,0` |
| 8 | Hızlı/orta bantlarda aşırı bağlam sönümü | **Katkıda Bulunan Doğrulanmış Neden** | `sFast` (`0,41 B`) ve `sMid` (`1,46 B`) 35 baytlık soruda `>%99,9` sönümleniyor |
| 9 | Tek-bayt matris bellek anahtar/sorgu ve yayılımlı silme | **Birincil Doğrulanmış Kök Neden** | `262` sembolünde V6 sorgu farkı `0,00e+00` (Delta'da `0,8523`); üzerine yazma hatası `1.002x` yüksek |
| 10 | Kısa ve doğrudan yanıtlara yetersiz maruziyet | **Birincil Doğrulanmış Kök Neden** | Faz 26'da kısa soru-cevap pekiştirme aşaması yoktu |
| 11 | Diyalog veri kalitesi ve EN/TR asimetrisi | **Birincil Doğrulanmış Kök Neden** | `oasst1` içinde `39.603` EN mesaja karşılık yalnızca `239` TR mesaj |
| 12 | Eğitim-çıkarım tutarsızlıkları | **Katkıda Bulunan Doğrulanmış Neden** | Eski CLI `<EOS=257>` ve `<SYSTEM_CONTEXT>` adımlarını beslemiyordu; Faz 27'de giderildi |
| 13 | `10,13M` parametrede yetersiz kapasite | **Kontrollü Soru-Cevap İçin Çürütüldü / Açık Dünya Bilgisi İçin Kısmen Sınırlayıcı** | `160` kontrollü çiftte `%96,88` tam ezberleme başarısı kanıtlandı |

---

## 4. Temizlenmiş `Datasets/dialogue_phase27` Özeti

Apache-2.0 lisanslı `OpenAssistant/oasst1` ve `OpenAssistant/oasst2` insan yazımı (`synthetic == false`) ağaçlarından MediaWiki/HTML/PII ve üçüncü taraf asistan kimlikleri temizlenerek ve değerlendirme soruları ile `%0` örtüşen `30` adet açık etiketli `manual_experimental_seed` (`4.236 B`, `%0,90`) eklenerek oluşturulmuştur:

- **Toplam Doğrulanmış Ağaç**: `1.599` (`1.268` eğitim / `155` doğrulama / `176` test; `zeroTreeOverlapVerified = true`)
- **Toplam Benzersiz Bayt**: `468.174 B` (`315.874` gözetimli yanıt baytı)
- **Dil Dağılımı**: `1.410` kısa İngilizce ağaç (`410.593 B`) + **`189` Türkçe ağaç (`57.581 B` — tamamı `<= 420 B` yanıt uzunluğunda)**
- **Lisans ve Kaynak**: `%99,10` Apache-2.0 insan yazımı (`oasst1` + `oasst2`) + `%0,90` açık etiketli deneysel çekirdek (`zeroHeldOutPromptLeakageVerified = true`).
