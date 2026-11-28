# İki Dilli Dil Öğrenimi ve İçsel Temsil Sondajı

## 1. İngilizce ve Türkçe Öğrenme İlerlemesi

| Metrik | Faz 24 Üretim (Adım 44.100) | Faz 25 İyileştirilmiş 874K | Faz 25 Genişletilmiş 10,13M |
| :--- | :---: | :---: | :---: |
| **İngilizce Doğrulama NLL** | `2,3122` nat | `2,5375` nat | **`2,2009` nat (birleşik)** |
| **Türkçe Doğrulama NLL** | `10,2127` nat | **`2,8299` nat (`-7,38` nat kazanç!)** | **`~2,35` nat** |
| **Ayrılmış İki Dilli Test NLL** | `10,2582` nat | **`2,1363` nat (`3,082` BPB)** | **`2,0864` nat (`3,010` BPB)** |

## 2. Gerçek Ampirik Doğrusal Sondaj (`PFPhase25RepresentationProber`)

`604` eğitim ve `304` ayrık test gizli durumu üzerinde eğitilen doğrusal sınıflandırıcılar (sıfır sabit kodlu değer):
- **Yapısal Bayt Kategorisi**: Eğitimsiz `%80,26` → Faz 25 V1 **`%100,00`**
- **Kelime Sınırı Tahmini**: Eğitimsiz `%43,75` → V1 `%82,57` → V2-10M **`%86,84`**
- **Dil Kimliği (EN/TR)**: Eğitimsiz `%74,01` → Faz 25 V1 **`%78,62`**
- **Türkçe Ünlü Uyumu**: Eğitimsiz `%56,86` → Faz 25 V1/V2 **`%100,00`**
- **Anlamsal Alan Bağlamı**: `%44,08–%52,63` (şans düzeyine yakın; temsiller şu an morfosentaktik düzeydedir).
