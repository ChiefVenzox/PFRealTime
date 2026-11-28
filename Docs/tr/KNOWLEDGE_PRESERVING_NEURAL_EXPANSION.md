# Bilgi Koruyucu Sinirsel Genişletme (874K → 10,13M)

[`UnifiedKnowledgeExpansion.swift`](../../Sources/PFGrowth/UnifiedKnowledgeExpansion.swift), `874.425` parametreli V1 modelini **Alt-Uzay İzometrik 4x Blok Çoğaltma ve Sıfır-Toplamlı Dikgen Simetri Kırma** yöntemiyle `10.130.329` parametreli `V2-10M` modeline taşır:

| Başlatma Yöntemi (`10.130.329` Parametre) | Doğrulama NLL ($t=0$) | Test NLL ($t=0$) | Kaynağa Göre JSD | 300 Adım Sonrası Test NLL |
| :--- | :---: | :---: | :---: | :---: |
| **Kaynak `V1-874K`** | `2,219913` | `2,136331` | `0,0000000` nat | — |
| **Bilgi Koruyucu Genişletilmiş `V2-10M`** | **`2,219920`** | **`2,136358`** | **`3,12e-7` nat** | **`2,0864` nat (`PPL 8,06`)** |
| **Naif Sıfır Dolgulu Genişletme** | `27,879840` | — | Norm bozulması | — |
| **Rastgele Başlatılmış `V2-10M`** | `5,572159` | `5,568639` | Tekdüze başlangıç | `2,2110` nat (`PPL 9,13`) |
