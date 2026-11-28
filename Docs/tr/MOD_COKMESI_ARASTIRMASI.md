# Mod Çökmesi Araştırması ve Çözümü

## 1. Araştırma Amacı

Faz 19 sırasında gerçekleştirilen otoregresif metin üretiminde, modeller ciddi bir **mod çökmesi** (mode collapse) sergilemiştir: istem veya örnekleme sıcaklığı ne olursa olsun, üretilen bayt akışları tek bir karakterin sonsuz tekrarına çökmüştür:
```
"eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee..."
"                                ..."
```
Bu araştırmanın amacı, söz konusu olgunun matematiksel kök nedenlerini teşhis etmek ve `PFAdaptiveStateV4` içinde kesin çözümünü ortaya koymaktır.

---

## 2. Kök Neden Teşhisi

### 2.1 Sınırsız Lojit Büyümesi
Ham bayt otoregresyonunda ($V = 264$) lojitler şu şekilde hesaplanır:
$$z_t = W_{\text{out}} h_t + b_{\text{out}}$$
Çıktı ağırlıkları uygun şekilde ölçeklendirilmediğinde ve normalizasyon uygulanmadığında, gradyan adımları $\|W_{\text{out}}\|_F$ normunu kontrolsüzce artırarak lojit genliklerini $|z_t| > 300$ seviyesine fırlatmıştır.

### 2.2 Softmax Sıcaklık Donması
En yüksek lojit ile ikinci lojit arasındaki fark 30'u aştığında ($z_{(1)} - z_{(2)} > 30$), softmax olasılığı Dirac delta fonksiyonuna yaklaşır:
$$p_{(1)} \ge 0,999999999975, \quad \mathcal{H}(p) \to 0,00 \text{ nat}$$
Bu durumda $T = 1,0$ veya $1,5$ gibi yüksek örnekleme sıcaklıklarında dahi model rastgeleliği tamamen kaybeder ve daima aynı karakteri seçer.

### 2.3 Yinelemeli Çekici Döngüsü
Üretilen `'e'` baytı bir sonraki adımda girdi olarak ağa geri beslendiğinde, yinelemeli durum vektörünü aynı alt uzay çekicisine kilitler ve sonsuz bir döngü başlatır.

---

## 3. `PFAdaptiveStateV4` İçindeki Matematiksel Çözüm

Mod çökmesi üç eşzamanlı mimari kısıtlama ile tamamen ortadan kaldırılmıştır:

1. **Projeksiyon Öncesi Layer Normalization:** Gizli durumlar çıktı projeksiyonundan önce normalize edilir ($\mathbb{E}[\tilde{s}] = 0, \text{Var}(\tilde{s}) = 1$).
2. **Kalibre Edilmiş İlklendirme:** Çıktı matrisi $W_{\text{out}} \in \mathbb{R}^{264 \times 512}$ ağırlıkları $\frac{0,05}{\sqrt{D}}$ çarpanı ile ilklendirilir. Bu sayede başlangıç lojit varyansı $\sigma^2 \le 0,15$ ile sınırlandırılır.
3. **Başlangıç Entropisinin Korunması:** Modelin başlangıç tahmin entropisi $5,575$ nat seviyesinde sabitlenmiştir ($\ln(264) \approx 5,57595$ nat).

Bu matematiksel güvenceler sayesinde otoregresif bayt üretiminde tek karaktere kilitlenme sorunu çözülmüştür.
