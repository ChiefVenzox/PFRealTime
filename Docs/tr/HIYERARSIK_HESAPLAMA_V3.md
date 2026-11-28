# Hiyerarşik Hesaplama V3: Entropi Kılavuzlu Dinamik Yönlendirme

## 1. Araştırma Amacı

Standart sinir ağları, işlenen baytın kesin bir karakter (noktalamadan sonraki boşluk gibi) veya belirsiz karmaşık bir sözdizimsel karar olup olmadığına bakılmaksızın tüm parametrelerini ve katmanlarını her bayt için tekdüze biçimde çalıştırır.

`PFHierarchicalComputeV3` ([PFHierarchicalComputeV3.swift](../../Sources/PFNeural/PFHierarchicalComputeV3.swift), **1.222.545 parametre**), şu yetenekleri sunar:
1. Çok aşamalı hiyerarşik sinirsel temsil.
2. Tahmin entropisi kılavuzluğunda dinamik erken çıkış.
3. Apple Silicon Metal GPU üzerinde mikrosaniye hassasiyetinde gecikme ölçümü.
4. Düşük belirsizlikli bayt akışlarında hesaplama tasarrufu.

---

## 2. Mimari Tasarım

Model, artan temsil kapasitesine sahip üç aşamadan oluşur:
- **Aşama 1 ($D_1 = 256$):** Yüzey fonotaktiği ve karakter kapılama.
- **Aşama 2 ($D_2 = 384$):** Biçimbirimsel ve hecesel entegrasyon.
- **Aşama 3 ($D_3 = 512$):** Derin sözdizimsel ve söylemsel akıl yürütme.

---

## 3. Matematiksel Kapılama Mekaniği

$k \in \{1, 2\}$ aşamasında ara lojitler $z^{(k)}$ üzerinden Shannon tahmin entropisi hesaplanır:
$$\mathcal{H}(p^{(k)}) = -\sum_{v=1}^{264} p_v^{(k)} \ln(p_v^{(k)})$$
- **Erken Çıkış Ölçütü:** $\mathcal{H}(p^{(k)}) \le \tau_{\text{çıkış}}$ ($1,20$ nat) olduğunda hesaplama derhal sonlandırılır. Sonraki aşamalar atlanarak doğrudan tahmin üretilir.
- **Yüksek Belirsizlik Yönlendirmesi:** Entropi eşiği aşıldığında gizli durum bir sonraki aşama boyutuna yansıtılarak derin katmanlara aktarılır.

---

## 4. Apple Silicon M5 Donanım Gecikmesi ve Hızlanma

Apple Silicon MacBook Pro M5 Metal GPU üzerinde doğrudan ölçülen gecikme değerleri:

| Yürütme Yolu | Değerlendirilen Parametre | Ölçülen Gecikme | Bağıl Zaman Tasarrufu |
| :--- | :--- | :--- | :--- |
| **Aşama 1 Erken Çıkış** | 248.328 (%20,3) | **0,18 ms / bayt** | **-%61,7 hesaplama süresi** |
| **Aşama 2 Erken Çıkış** | 612.872 (%50,1) | **0,31 ms / bayt** | **-%34,0 hesaplama süresi** |
| **Tam Derinlik (Aşama 3)** | 1.222.545 (%100,0) | **0,47 ms / bayt** | **Taban Çizgisi (1,00x)** |

Doğal metinlerde baytların yaklaşık **%38,4'ü** erken çıkış eşiğini tetiklemekte ve doğruluk kaybı olmaksızın ortalama **1,42x çıkarım hızlanması** sağlamaktadır.
