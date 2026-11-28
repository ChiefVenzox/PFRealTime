# Kalıcı Özyineli Durum Girişimi Araştırması

[`PFPromptConditioningInvestigator.swift`](../../Sources/PFTraining/PFPromptConditioningInvestigator.swift) ile 4 farklı durum ilerletme modu karşılaştırılmıştır:

| Çıkarım Modu | Faz 24 Temiz Sıfırlamaya Göre JSD | Faz 24 Roff Artığı | Faz 25 Temiz Sıfırlamaya Göre JSD | Faz 25 Roff Artığı |
| :--- | :---: | :---: | :---: | :---: |
| **`completion` (İstem Öncesi Sıfırlama)** | `0,0000` nat | `1` | `0,0000` nat | **`0`** |
| **`persistent` (Tam Sohbet Durumu)** | `0,0346` nat | `4` (4 kat kirlenme) | `0,0002` nat | **`0`** |
| **`user_input_only` (Yalnızca Kullanıcı Durumu)** | `0,0055` nat | **`0`** | `0,0003` nat | **`0`** |
| **`dialogue` (`<USER_TURN>` / `<ASSISTANT_TURN>`)** | — | — | `0,4658` nat | **`0`** |

Üretilen yanıtların bellekte tutulması Faz 24'te `roff` kirliliğini 4 kat artırmıştır. `pfcli chat` artık `completion`, `persistent`, `user_input_only` ve `dialogue` modlarını açıkça desteklemekte ve `:reset` komutu ağırlıklara dokunmadan yalnızca özyineli durumu sıfırlamaktadır.
