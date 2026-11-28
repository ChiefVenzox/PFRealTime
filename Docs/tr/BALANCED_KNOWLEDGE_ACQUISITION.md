# Dengeli Bilgi Edinimi (`PFAdaptiveCorpusScheduler`)

[`PFAdaptiveCorpusScheduler.swift`](../../Sources/PFTraining/PFAdaptiveCorpusScheduler.swift), dar alan uzmanlaşmasını önlemek için `(dil, alan)` kovaları arasında deterministik açık-ağırlıklı (deficit-weighted) örnekleme uygular:

- **Deneysel Karışım Ağırlıkları**: `%50` İngilizce / `%50` Türkçe dil dengesi ve `%25` Genel, `%20` Diyalog, `%15` Edebiyat, `%15` Bilim, `%15` Teknik, `%10` Matematik alan dağılımı.
- Belge içi ardışık bayt yapısı korunur; belge sınırlarında `<DOC_RESET>` (`258`) enjekte edilir.
- **8 Alanlı Kontrollü Karşılaştırma**: Dengesiz teknik akış ortalama `3,7189` nat NLL verirken, dengeli `PFAdaptiveCorpusScheduler` **`3,1161` nat** (`-0,6028` nat üstünlük) elde etmiştir.
