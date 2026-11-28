# Sürekli Öğrenme ve 8 Alanda Bilgi Koruma

8 sabit değerlendirme bölümünde (`en_general`, `tr_general`, `en_dialogue`, `tr_dialogue`, `literature`, `science`, `technical`, `mathematics`) yapılan kontrollü deney sonuçları:

- **Faz 24 Başlangıç Ortalama 8-Alan NLL**: `5,5978` nat
- **Dengesiz Teknik Akış**: `3,7189` nat
- **Dengeli `PFAdaptiveCorpusScheduler`**: **`3,1161` nat** (`technical` alanında **`%0,0` unutma**: `2,6361 -> 2,5854` nat; `tr_general` alanında **`-6,05` nat iyileşme**)
- **Dengeli Zamanlayıcı + EWC ($\lambda=25$)**: **`3,1161` nat**

Faz 24'teki `>3,4` nat doğrulama sıçramalarının kalıcı yıkıcı unutmadan değil, sıralı belge akışındaki geçici alan girişiminden kaynaklandığı deneysel olarak kanıtlanmıştır.
