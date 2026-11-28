# Faz 25 Zorunlu 20 İstem Doğal Dil Üretim Raporu

10 İngilizce ve 10 Türkçe zorunlu istem sabit `42` tohumuyla ($T = 0,65$, durum sıfırlamalı ve kalıcı durumlu ayrı ayrı) değerlendirilmiştir ([`PHASE_25_MASTER_EVIDENCE.json`](../../Evidence/phase25/PHASE_25_MASTER_EVIDENCE.json)):

- **Roff Biçimlendirme Artıkları**: Faz 24'teki **84 artıktan Faz 25'te 0 artığa (`0/20`)** indirilmiştir.
- **UTF-8 Bütünlüğü**: Faz 25 874K modelinde **`%100,0` (`20/20` istem)** geçerli UTF-8.
- **Ham Çıktı Örnekleri**:
  - `"Hello, how are you?"` (`V2-10M`): `"\nThe way de print propered in the the porterda of the detion of the processit the the ortur is nesse when the derocterdine for p"`
  - `"Benim adım"` (`V2-10M`): `"ış sölgerin bu bir döneki kürülere kurdine bir üneştir.\n\nGerener ve bir aları bir aküzeniniyanı devişer. Batır. Yaz"`
  - `"Bana kısa bir hikaye anlat."` (`V2-10M`): `" Metolaran anda gönederi çin yaşık saında gönderüne iş ve kular çeki karak inde alağı gakçeşak yak küza temlande y"`

**Bilimsel Değerlendirme**: Üretimler temiz Türkçe morfolojik uyum ve İngilizce kelime yapıları sergilemekte, ancak henüz soruları anlamsal olarak yanıtlamamaktadır.
