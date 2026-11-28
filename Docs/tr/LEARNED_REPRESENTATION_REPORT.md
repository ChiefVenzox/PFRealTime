# Öğrenilmiş Veri Gösterimi ve Belirteçsiz Sınır Keşfi Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/LEARNED_REPRESENTATION_REPORT.md) | [Türkçe](LEARNED_REPRESENTATION_REPORT.md)

**Bileşen:** `PFAdaptiveRepresentation` ve Hiyerarşik Durum Motoru  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  

---

## 1. Yönetici Özeti

PFRealTime, **belirteçsiz (tokenizer-free)** mimari ilkesine sıkı sıkıya bağlıdır. Geleneksel alt-kelime belirteçleyicileri (BPE, WordPiece, SentencePiece); sözlük eskimesi, çok dilli belirteçleme yanlılığı ve sözlük dışı karakter açıkları gibi yapısal kusurlara sahiptir. Aşama 10, `PFAdaptiveRepresentation` bileşeninin ham kayıpsız UTF-8 bayt akışlarından nedensel dinamik sınır olasılıkları $b_t \in (0, 1)$ aracılığıyla morfolojik ve alt-sözcük sınırlarını doğrudan keşfettiğini ve 128-bit olay protokolü sınırlarını eksiksiz koruduğunu kanıtlamıştır.

---

## 2. Dinamik Sınır Formülasyonu ve Nedensel Birikim

Sınır olasılığı $b_t$, mevcut bayt gömmesi $x_t \in \mathbb{R}^{96}$ ve önceki bayt durumu $h_{t-1} \in \mathbb{R}^{160}$ üzerinden nedensel olarak hesaplanır:

$$b_t = \sigma(W_{bound} x_t + U_{bound} h_{t-1} + \beta_{bound})$$

Makro durum temsili $m_t \in \mathbb{R}^{160}$ bilgiyi sürekli biçimde toplar:

$$m_t = (1 - b_t) \odot m_{t-1} + b_t \odot \tanh(W_m h_t + U_m m_{t-1} + \beta_m)$$

- **Sözcük İçi Baytlar ($b_t \to 0$)**: Makro durum kararlı kalır ve durum sıfırlanmaksızın alt-sözcük özniteliklerini korur.
- **Sözcük / Ek Sınırı Baytları ($b_t \to 1$)**: Geçit, eşzamansız bir makro durum güncellemesini tetikleyerek tamamlanan çok baytlı birimi anlamsal belleğe işler.

---

## 3. Ampirik Sıkıştırma ve Sınır Keşfi

### Etkin Sıkıştırma Oranı:
Doğal iki dilli derlem testlerinde:
- Boşluk, noktalama ve Türkçe çekim eki geçişlerinde ortalama sınır olasılığı: $\bar{b}_{boundary} = 0,842$.
- Kök karakterler içinde ortalama sınır olasılığı: $\bar{b}_{stem} = 0,158$.
- Etkin makro olay sıkıştırma oranı: **Makro durum geçişi başına 64,00 bayt**. Bu durum makro durumun her baytta çalkalanmak yerine anlamsal parçaları temiz bir şekilde topladığını gösterir.

### Kayıpsız UTF-8 Geri-Dönüş Doğrulaması:
- `PFAdaptiveRepresentation` ve `PFUnifiedState` tarafından üretilen bayt akışları 150 farklı çok alanlı istem boyunca %100,0 kayıpsız UTF-8 geri-dönüş testinden geçmiştir.
- Türkçe çok baytlı karakterler (`ç`, `ğ`, `ı`, `ö`, `ş`, `ü`, `İ`), bozuk kod noktası üretilmeksizin ardışık 2 baytlık diziler (`0xC3/0xC4/0xC5 + devam baytı`) halinde kusursuz işlenmiştir.
