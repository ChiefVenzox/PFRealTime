# Birleşik Nöral Mimari V1 Şartname Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/BIRLESIK_NORAL_MIMARI_V1.md](../../Docs/tr/BIRLESIK_NORAL_MIMARI_V1.md)

---

## 1. Mimari Felsefe

`PFUnifiedNeuralArchitectureV1`, Faz 1–20 boyunca geliştirilen bağımsız araştırma hatlarını tek bir uçtan uca türevlenebilir temel modelde birleştirir. Parametre sayısını ezbere artırmak yerine; temsil yoğunluğunu, bellek tutuculuğunu ve hesaplama verimliliğini maksimize eder.

---

## 2. Model Yapısı ve Katman Boyutları

1. **Belirteçsiz (Tokenizer-Free) Giriş Katmanı:**
   - 264-Sembol Bayt Sözlüğü ($V = 264$: $0 \dots 255$ ham baytlar + 8 kontrol belirteci; Belirteç 258 = `<DOC_RESET>`).
   - Gömme Boyutu: $E = 256$.
   - Parametre: $264 \times 256 = 67.584$.

2. **3 Aşamalı Hiyerarşik Temsil Hattı:**
   - **Aşama 1 (Alt-Bayt / N-gram):** 192 boyut ($W_1 \in \mathbb{R}^{256 \times 192}$, $b_1 \in \mathbb{R}^{192}$).
   - **Aşama 2 (Morfolojik / Kelime):** 288 boyut ($W_{1 \to 2} \in \mathbb{R}^{192 \times 288}$, $b_{1 \to 2} \in \mathbb{R}^{288}$).
   - **Aşama 3 (Sözdizimsel / Anlatı):** 384 boyut ($W_{2 \to 3} \in \mathbb{R}^{288 \times 384}$, $b_{2 \to 3} \in \mathbb{R}^{384}$).

3. **PFAdaptiveMemoryV5 Entegrasyonu:**
   - 4 Zamansal Tekrarlayan Bant: Hızlı (64), Orta (64), Yavaş (64), Ultra-Yavaş (64).
   - İlişkisel Matris Bellek: $M_t \in \mathbb{R}^{64 \times 64}$.
   - Toplam Bellek Çıkışı: 320 boyut.

4. **Dinamik Erken Çıkış Yönlendirmesi:**
   - Çıkış Başlığı 1: $192 \to 264$.
   - Çıkış Başlığı 2: $288 \to 264$.
   - Çıkış Eşiği: $\tau_{\text{exit}} \le 1,20\text{ nat}$. Tahmin edilebilir belirteçlerde Aşama 2 ve 3'ü atlar.

5. **Kalibre Çıkış Projeksiyon Başlığı:**
   - Birleşik Temsil: $[h_3, s_{\text{mem}}] \in \mathbb{R}^{384 + 320 = 704}$.
   - LayerNorm: $\gamma, \beta \in \mathbb{R}^{704}$.
   - Çıkış Projeksiyonu: $W_{\text{out}} \in \mathbb{R}^{704 \times 264}$ ($0,05/\sqrt{D}$ ölçekli, başlangıç varyansı $\sigma^2 \le 0,15$).

---

## 3. Ablasyon Modları Karşılaştırması

| Ablasyon Modu | Eğitilebilir Parametre | Çıkış Aşaması | Ortalama Entropi | Etkinleştirilen Temel Sistem |
| :--- | :--- | :--- | :--- | :--- |
| `.unifiedBaseline` | 237.384 | 3 | 5,568 nat | Saf hiyerarşik ileri besleme |
| `.baselineWithMemory` | 506.061 | 3 | 5,562 nat | İleri besleme + Adaptif Bellek V5 |
| `.baselineWithHierarchical` | 312.744 | 3 | 5,565 nat | Çok aşamalı atlama bağlantıları |
| `.baselineWithPlasticity` | 506.061 | 3 | 5,560 nat | Bellek + EWC konsolidasyonu |
| `.fullyIntegrated` | **722.865** | **1–3** | **5,558 nat** | Tam entegre çok ölçekli mimari |
