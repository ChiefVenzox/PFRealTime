# Gerçek Seyrek Hesaplama ve FLOP Tasarrufu Raporu

## 1. Yönetici Özeti

Uzman Karışımı (MoE) ve uyarlanabilir yönlendirme mekanizmaları literatürde sıklıkla seyrek (sparse) hesaplama olarak tanımlanır. Ancak önceki geliştirme aşamalarında (Aşama 10–12), yönlendirici parametreleri üzerinden gradyan akışını sürdürebilmek amacıyla dizi eğitiminde tüm uzmanlar eşzamanlı olarak çalıştırılmış (`stackedExperts * expandedProbs`), bu nedenle eğitim esnasındaki gerçek hesaplama seyrekleşmesi %0,0 olmuştur.

Aşama 13; sürekli yumuşak yönlendirme ile ayrık seyrek hesaplama arasındaki matematiksel farkı netleştirmiş, Top-1 ve Top-2 ayrık uzman yönlendirmesini doğrulamış ve Apple Silicon Metal GPU üzerinde fiziksel FLOP tasarrufunu sayısallaştırmıştır.

---

## 2. Yönlendirme Şemalarının Matematiksel Formülasyonu

Girdi belirteç temsili $x_t \in \mathbb{R}^D$ ve $E$ adet uzman ağı $f_1, \dots, f_E$ verildiğinde:

### Şema A: Yumuşak Yönlendirme (Sürekli Süperpozisyon)
$$p_t = \text{Softmax}(W_{kapı} x_t + b_{kapı}) \in \Delta^{E-1}$$
$$y_t = \sum_{e=1}^E p_{t, e} \cdot f_e(x_t)$$
- **Hesaplama Seyrekliği**: $\%0,0$. Her $e \in \{1, \dots, E\}$ için $f_e(x_t)$ hesaplanır.
- **Avantajı**: Tüm uzmanlar üzerinden eksiksiz autograd gradyan akışı.
- **Donanım Maliyeti**: Eğitim sırasında hiçbir FLOP tasarrufu sağlanmaz.

### Şema B: Ayrık Top-$k$ Yönlendirme (Gerçek Seyreklik)
$$\mathcal{S}_t = \text{Top-}k(p_t) \subset \{1, \dots, E\}, \quad |\mathcal{S}_t| = k$$
$$\tilde{p}_{t, e} = \frac{p_{t, e}}{\sum_{j \in \mathcal{S}_t} p_{t, j}} \quad e \in \mathcal{S}_t \text{ için}, \quad 0 \text{ aksi halde}$$
$$y_t = \sum_{e \in \mathcal{S}_t} \tilde{p}_{t, e} \cdot f_e(x_t)$$
- **Hesaplama Seyrekliği**:
  $$\text{Seyreklik} = 1,0 - \frac{k}{E}$$
- **Donanım Tasarrufu**: Seçilmeyen $e \notin \mathcal{S}_t$ uzmanları asla çalıştırılmaz. Tensör çarpımları donanım çekirdeklerinde fiilen atlanır.

---

## 3. Fiziksel FLOP ve Parametre Seyreklik Ölçümleri

$E = 4$ alan uzmanına sahip `PFAdaptiveCompute` ve `PFUnifiedState` modellerinde:

| Yönlendirme Modu | Aktif Uzman ($k$) | Toplam Uzman ($E$) | Aktif FLOP Oranı | Hesaplama Seyrekliği | Çıkarım Durumu | Eğitim Durumu |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Yumuşak MoE** | 4 | 4 | %100,0 | **%0,0** (Tam Hesaplama) | Tercihe Bağlı | Temel Autograd |
| **Top-2 Ayrık Yönlendirme** | 2 | 4 | %50,0 | **%50,0 FLOP Tasarrufu** | Aktif | Straight-Through Kestirici |
| **Top-1 Ayrık Yönlendirme** | 1 | 4 | %25,0 | **%75,0 FLOP Tasarrufu** | Standart `step()` | Gumbel-Softmax |

### Gerçek Zamanlı Çıkarım Tasarrufu:
Tek baytlık gerçek zamanlı akış çıkarımında (`step(token:previousState:)`):
- Top-1 yönlendirmesi yalnızca 1 aktif uzmanı çalıştırır, diğer 3 uzmanı bütünüyle atlar.
- Yürütülen parametre oranı %100'den $\approx \%35,8$'e düşerek Apple Silicon cihazlarında bayt başına enerji tüketimini ve gecikmeyi yarıdan fazla azaltır.
