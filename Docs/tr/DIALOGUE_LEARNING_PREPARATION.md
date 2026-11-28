# Yerel Diyalog Öğrenimi Hazırlığı

[`PFDialogueLearningPipeline.swift`](../../Sources/PFTraining/PFDialogueLearningPipeline.swift), harici belirteçleyici veya sabit kodlu yanıt tabloları olmadan 264 simgeli yerel sözlükteki kontrol simgelerini eğitim ve çıkarımda tutarlı biçimde kullanır:

- `257` `<EOS>` (yanıt sonu), `258` `<DOC_RESET>` (sohbet sıfırlama), `260` `<GENERATE>` (üretim geçişi), `261` `<USER_TURN>` (kullanıcı), `262` `<ASSISTANT_TURN>` (asistan), `263` `<SYSTEM_CONTEXT>`.
- `responseLossMask` ile asistan yanıt baytları ve `<EOS>` üzerinde odaklanmış kayıp maskelemesi desteklenmektedir.
- **Bilimsel Durum**: Diyalog altyapısı ve iki dilli çok turlu veri dizilimi **Doğrulandı (Validated)**; gerçek diyalog anlayışı ise mevcut veri ölçeğinde **Deneysel (Experimental)** aşamadadır.
