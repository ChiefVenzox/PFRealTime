# PFRealTime — Çok Zaman Ölçekli Tekrarlayan Durum Matematiği

## 1. Çok Zaman Ölçekli Doğrusal Tekrarlama Formülasyonu

Standart doğrusal durum-uzay modelleri ve tekrarlayan sinir ağları, gizli durum vektörü $S_t \in \mathbb{R}^D$'yi şu denklemle günceller:
$$S_t = \Lambda_t \odot S_{t-1} + (1 - \Lambda_t) \odot (W_B x_t)$$
Burada $\Lambda_t \in (0, 1)^D$ eleman bazlı tutma kapısı vektörü, $x_t \in \mathbb{R}^E$ girdi temsili ve $W_B \in \mathbb{R}^{D \times E}$ girdi izdüşüm matrisidir.

[PFAdaptiveStateV2.swift](../../Sources/PFNeural/PFAdaptiveStateV2.swift) mimarisinde gizli durum üç farklı zamansal banda ayrılmıştır:
$$S_t = \begin{bmatrix} S_t^{(\text{hızlı})} \\ S_t^{(\text{orta})} \\ S_t^{(\text{yavaş})} \end{bmatrix}, \quad D = D_{\text{hızlı}} + D_{\text{orta}} + D_{\text{yavaş}}$$

---

## 2. Tutma Kapısı Yarı Ömrünün Matematiksel Türetimi

Sabit bir $\lambda \in (0, 1)$ tutma katsayısı için $t$ adım sonrasındaki durum:
$$S_t = \lambda^t S_0$$
Yarı ömür $t_{1/2}$, başlangıç durumu $S_0$'ın etkisinin tam olarak yarıya inmesi ($S_{t_{1/2}} = 0,5 S_0$) için gereken adım (veya bayt) sayısıdır:
$$\lambda^{t_{1/2}} = 0,5$$
Her iki tarafın doğal logaritması alındığında:
$$t_{1/2} \cdot \ln(\lambda) = \ln(0,5) = -\ln(2)$$
$t_{1/2}$ çekildiğinde:
$$t_{1/2} = \frac{\ln(0,5)}{\ln(\lambda)} = \frac{-\ln(2)}{\ln(\lambda)}$$

### Sürekli Softplus Parametrizasyonu
`PFAdaptiveStateV2` içinde tutma sönümü sınırsız bir $r(t) \in \mathbb{R}$ logiti ile parametrize edilir:
$$a(t) = \exp(-\text{softplus}(r(t))) = \exp\left(-\ln(1 + e^{r(t)})\right) = \frac{1}{1 + e^{r(t)}}$$
Doğal logaritması alındığında:
$$\ln(a(t)) = -\text{softplus}(r(t))$$
Yarı ömür denkleminde yerine konulduğunda:
$$t_{1/2} = \frac{-\ln(2)}{-\text{softplus}(r(t))} = \frac{\ln(2)}{\text{softplus}(r(t))}$$

---

## 3. Kalibre Edilmiş Zamansal Bantlar ve İşlevleri

`PFAdaptiveStateV2` modelinde başlangıç logitleri $r$, hedeflenen sönüm ufuklarına göre ayarlanmıştır:

| Zaman Bandı | Boyut ($D_k$) | Başlangıç Logiti ($r_k$) | $\text{softplus}(r_k)$ | Tutma Oranı $a_k$ | Yarı Ömür ($t_{1/2}$) | Mimari İşlev |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hızlı Bant** | 170 | $+1,0$ | $1,313$ | $0,269$ | **0,53 bayt** | Bayt içi geçiş filtreleme |
| **Orta Bant** | 170 | $-0,9$ | $0,354$ | $0,702$ | **1,96 bayt** | Morfemik ve yerel kelime bağlamı |
| **Yavaş Bant** | 172 | $-3,5$ | $0,030$ | $0,970$ | **23,0 bayt** | Cümle ve söylem düzeyinde kalıcılık |

---

## 4. Zaman Ölçekleri Arası İleri Beslemeli Bağlaşım

Bağımsız durumlardan farklı olarak `PFAdaptiveStateV2`, tek yönlü ileri beslemeli bilgi akışı uygular:
$$\tilde{x}_t^{(\text{orta})} = x_t + W_{\text{hızlı}\to\text{orta}} S_t^{(\text{hızlı})}$$
$$\tilde{x}_t^{(\text{yavaş})} = x_t + W_{\text{orta}\to\text{yavaş}} S_t^{(\text{orta})}$$

Bu yapı, hızlı yerel geçişlerin orta düzey dilbilgisel gruplamaları beslemesini, bunların da uzun vadeli cümle temsillerini koşullandırmasını sağlar. Döngüsel bağımlılık içermediğinden paralel önek tarama (parallel scan) formülasyonu korunur.

---

## 5. Endüktif Önyargı ve Bilişsel İddiaların Sınırları

Bilimsel kesinlik şu ayrımı zorunlu kılar:
- Çok zaman ölçekli tekrarlama, zamansal dizi üzerine matematiksel olarak farklı frekans filtreleri uygular.
- Bantlara "alt kelime", "morfem" veya "sözdizimi" isimlerinin verilmesi, yarı ömür seçiminin arkasındaki **mühendislik hipotezidir**.
- Bu yapı öğrenmeyi hızlandıran güçlü bir endüktif önyargı sunar; ancak modüler bir bilişsel uzmanlaşmanın kendiliğinden ortaya çıktığının kanıtı olarak yorumlanmamalıdır.
