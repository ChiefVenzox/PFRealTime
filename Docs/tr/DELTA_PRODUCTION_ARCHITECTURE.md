# Delta Kuralı Üretim Aday Mimarisi (`PFUnifiedNeuralArchitectureV3-10M-Delta`)

**Kaynak Uygulama:** `Sources/PFNeural/PFUnifiedNeuralArchitectureV3_10M_Delta.swift`  
**Mimari Kimliği:** `PFUnifiedNeuralArchitectureV3-10M-Delta`  
**Örneklenen Tam Parametre Sayısı:** **`10,130,713`** (Hedef: `~10.13M`; `V2-10M` ile fark: `+384` parametre = `+%0.0038`)

---

## 1. Mimari Genel Bakış

`PFUnifiedNeuralArchitectureV3-10M-Delta`, PFRealTime'ın Transformer-dışı ve dış sözcükleştiricisiz (tokenizer-free) bayt zekâsı hattını çok baytlı bağlam koşullu Delta Kuralı ilişkisel belleği (`PFDeltaRuleMemoryV3`) ile birleştirir; aynı zamanda `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` parametre) modelini dokunulmamış güvenilir temel mimari olarak korur.

### Korunan Birleşik Alt Sistemler
- **264 Sembollü Bayt Sözlüğü ve Gömme Katmanı**: Ham UTF-8 baytlarını (`0..255`) ve yerel kontrol sembollerini (`256 <PAD>`, `257 <EOS>`, `258 <DOC_RESET>`, `259 <REVISION>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, `263 <SYSTEM_CONTEXT>`) destekleyen `[264, 512]` (`135,168` parametre) matrisi.
- **5 Bantlı Çok Zaman Ölçekli RMS Yinelemesi (`PFMetalAssociativeScan`)**: `fastDim = 256`, `midDim = 256`, `phraseDim = 256`, `slowDim = 256`, `ultraDim = 256` bantları ve bantlar arası bağlantılar.
- **Bağlam Modülasyonlu 3 Aşamalı Hiyerarşi**: `ctxBottleneckDim = 96` (`wMemCtxBottleneck [1280, 96]`, `wCtxToStage3 [96, 1536]`) ile `Aşama 1 (768) -> Aşama 2 (1152) -> Aşama 3 (1536)` aşamaları, erken çıkış başlıkları ve `[2816, 264]` son okuma projeksiyonu.

### Yeni Delta Kuralı İlişkisel Bellek (`PFDeltaRuleMemoryV3`)
Tek baytlık eleman bazlı seçici silme yerine çok baytlı özet $c_t = \frac{1}{3}(s_t^{\text{fast}} + s_t^{\text{mid}} + s_t^{\text{phrase}}) \in \mathbb{R}^{256}$ kullanılarak L2-normalize anahtar ve sorgular tek bir birleştirilmiş matris çarpımıyla üretilir:

$$
M_t = (r_t M_{t-1})(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top = r_t M_{t-1} + \beta_t (v_t - r_t M_{t-1} k_t) k_t^\top \in \mathbb{R}^{256 \times 128}
$$

$$
o_t^{\text{delta}} = \alpha \cdot g_{\text{path}} \odot (M_t q_t) \in \mathbb{R}^{256}
$$

---

## 2. Tam Tensör Bazlı Parametre Muhasebesi (`V2` vs `V3`)

| Bileşen | `V2-10M` | `V3-10M-Delta` | Fark |
| :--- | :---: | :---: | :---: |
| Gömme `[264, 512]` | `135,168` | `135,168` | `0` |
| 5 Bantlı Çok Zaman Ölçekli Yineleme + Highway | `2,824,704` | `2,824,704` | `0` |
| Anahtar / Değer / Sorgu / Beta Kapısı Projeksiyonları | `328,193` | `328,193` | `0` |
| Kaldırılan V2 Seçici Silme Kapısı (`wEraseGate + bEraseGate`) | `65,664` | `0` | `-65,664` |
| Eklenen V3 Çok Baytlı Bağlam Projeksiyonları (`wCtxKey + wCtxQuery`) | `0` | `65,536` | `+65,536` |
| Eklenen V3 Anahtar/Sorgu Eğilimleri ve Okuma Kapısı (`bKey + bQuery + deltaPathwayGate`) | `0` | `512` | `+512` |
| Hiyerarşik Aşamalar 1–3 (`768 -> 1152 -> 1536`, `ctxBottleneckDim = 96`) | `5,833,824` | `5,833,824` | `0` |
| Erken Çıkış + LayerNorm + Son Çıkış Projeksiyonu `[2816, 264]` | `942,776` | `942,776` | `0` |
| **Toplam Eğitilebilir Parametre** | **`10,130,329`** | **`10,130,713`** | **`+384`** |

Akış başına kalıcı sinirsel durum kesin olarak $O(1)$ (`34,048` float = **`133.0 KiB`**) boyutundadır.
