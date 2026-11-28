# Nöral Dinamik Kararlılık ve Matematiksel Analiz Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/NORAL_DINAMIK_KARARLILIK_ANALIZI.md](../../Docs/tr/NORAL_DINAMIK_KARARLILIK_ANALIZI.md)

---

## 1. Tutma Faktörü ve Yarılanma Ömrünün Matematiksel Çıkarımı

Sürekli zamanlı tekrarlayan dinamiklerde sönümlenme oranı $r \in \mathbb{R}$ tutma logitleri ile parametrelendirilir. Kesin büzüşmeyi ($a \in (0, 1)$) sağlamak ve sayısal taşmaları önlemek için PFRealTime tutma faktörünü şöyle formüle eder:

$$ a = \exp(-\text{softplus}(r)) = \exp(-\ln(1 + e^r)) = \frac{1}{1 + e^r} $$

Sürekli yarılanma ömrü $t_{1/2}$ (bayt cinsinden), bir sinyalin genliğinin yarıya inmesi için geçen mesafeyi ifade eder ($a^{t_{1/2}} = 0,5$):

$$ t_{1/2} \cdot \ln(a) = -\ln(2) \implies t_{1/2} = \frac{\ln(2)}{-\ln(a)} = \frac{\ln(2)}{\text{softplus}(r)} $$

### Teorik ve Ampirik Bant Özellikleri

| Zamansal Bant | Sapma $b_r$ | Softplus $(b_r)$ | Tutma Faktörü $a$ | Yarılanma $t_{1/2}$ (Bayt) | İşlevsel Ölçek |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hızlı Bant** | $+1,5000$ | $1,7014$ | $0,1824$ | **$0,4074\text{ B}$** | Alt-bayt / ASCII kodlama |
| **Orta Bant** | $-0,5000$ | $0,4741$ | $0,6225$ | **$1,4621\text{ B}$** | Karakter n-gramları / morfoloji |
| **Yavaş Bant** | $-2,5000$ | $0,07889$ | $0,9241$ | **$8,7863\text{ B}$** | Kelime ve ifade bağlamı |
| **Ultra-Yavaş (Faz 20)** | $-8,0000$ | $0,0003354$ | $0,999665$ | **$2.066,59\text{ B}$** | Belge düzeyinde anlatı tutma |
| **Ultra-Yavaş (Faz 21)** | $-8,3661$ | $0,0002326$ | $0,999767$ | **$2.980,00\text{ B}$** | 3.000 baytlık kesin bağlam ufku |

---

## 2. Kalıntı Otoyol Projeksiyonunun Kararlılık Kanıtı

`PFAdaptiveStateV4` içindeki kalıntı otoyol formülasyonu incelenmiştir:
$$ s_{\text{hwy}} = s(t) + \beta \cdot s(t-1), \quad \beta = 0,1 $$

Eğer $s_{\text{hwy}}$ tekrarlayan döngü içine geri beslenseydi, $a(t) \to 1,0$ sınırında özdeğerler $\lambda_1 \approx 1,0916 > 1,0$ olur ve durum vektörü üssel olarak patlardı ($\lambda^{100} \approx 6.000$).

**Kod Denetim Sonucu:**
`Sources/PFNeural/PFAdaptiveStateV4.swift` ve `PFAdaptiveMemoryV5.swift` kaynak kodlarında $s_{\text{hwy}}$ kesinlikle **yalnızca ileri projeksiyon yolu** olarak kullanılmıştır. Bir sonraki tekrarlayan durum normalize büzüşmeyi aldığından, spektral yarıçap $\max |a_t| < 1,0$ altında kalarak asimptotik Lyapunov kararlılığı korunmuştur.
