# Hiyerarşik Sinirsel Hesaplama Evrimi
## Düz Yinelemeden Çok Düzeyli Türevlenebilir Zamansal Soyutlamalara

### 1. Düz Bayt Seviyesi İşlemenin Zorlukları

Doğal insan dili doğası gereği hiyerarşik bir dilbilgisel yapıya sahiptir:
$$\text{Ham Baytlar} \longrightarrow \text{Morfemler} \longrightarrow \text{Sözcükler} \longrightarrow \text{Öbekler} \longrightarrow \text{Cümleler} \longrightarrow \text{Söylem}$$

Alt-sözcük simgeleyicileri (tokenizers) kullanmayan standart bayt seviyeli modeller tüm bayt geçişlerini eşit görür. Paragrafları ayıran bir boşluk baytı ile Türkçe bir karakterin UTF-8 ardıl baytı (örneğin `ü` için `0xC3 0xBC`) özdeş yinelemeli durum adımıyla işlenir.

`PFParallelState` (9,47M parametre) veya `PFAdaptiveStateV2` (1,09M parametre) gibi düz mimarilerde, ağ hem düşük seviyeli karakter fonotaktiğini hem de yüksek seviyeli sözdizimsel kuralları tek bir homojen gizli durum içerisinde öğrenmek zorundadır. Bu yapısal gerilim, modelin öğrenme hızını düşürür ve erken doygunluğa yol açar.

---

### 2. Hiyerarşik Hesaplamanın Evrim Süreci

PFRealTime projesinde hiyerarşik sinir hesaplaması üç nesilde geliştirilmiştir:

#### Nesil 1: Faz 9 Çift Hızlı Hiyerarşi (`PFHierarchicalCompute`)
- **Yapı:** İki ayrık yinelemeli katman: her baytta güncellenen yüksek frekanslı Bayt Düzeyi ($D=128$) ve koşullu güncellenen Makro Düzey ($D=256$).
- **Kısıt:** Makro güncellemeler türevlenebilir bir sinir kapısı yerine sabit sezgisel kurallarla (boşluk ve noktalama) tetiklendiğinden uçtan uca gradyan akışı sağlanamamıştır.

#### Nesil 2: Faz 18 Üç Düzeyli Türevlenebilir Hiyerarşi (`PFHierarchicalComputeV2`)
- **Yapı:** 3 düzeyli katmanlı mimari ($D_1 = 128, D_2 = 256, D_3 = 512$, toplam **1.188.489 parametre**).
- **Türevlenebilir Sınır Kapısı:**
  $$p_{\text{sınır}}(t) = \sigma(x_t W_{\text{sınır}} + b_{\text{sınır}}) \in [0, 1]$$
- **Yumuşak Geçitli Yürütme:** Seviye 2 ve Seviye 3 durumları $p_{\text{sınır}}(t)$ ile modüle edilerek, $\frac{\partial \mathcal{L}}{\partial W_{\text{sınır}}}$ gradyanlarının sınır tespit ediciye sözcük ve tümcecik sınırlarını kendiliğinden öğretmesi sağlanmıştır.

#### Nesil 3: Faz 19 Çoklu Zaman Ölçekli Bütünleşik Hiyerarşi (`PFAdaptiveStateV3`)
- **Yapı:** Çoklu hız dinamiklerini ve seçici yazma kapılarını tamamen paralelleştirilebilir 4 bantlı bir durum uzayında birleştirir ($D_f=128, D_m=128, D_s=128, D_u=128$, **1.175.692 parametre**).
- **Seçici Bellek Bütünleşmesi:** Yavaş ve Ultra-Yavaş bantlar $g_{\text{yaz}}(t)$ kapısıyla korunarak makro bağlamın gürültülü baytlarla silinmesi engellenmiştir.

---

### 3. Deneysel Doğrulama: Düz ve Hiyerarşik Modellerin Karşılaştırması

Faz 18'de fiziksel Apple Silicon M5 üzerinde özdeş eğitim koşullarında (20 saniyelik eğitim, dizi uzunluğu 64) test edilen üç mimarinin 2.048 baytlık bağımsız test kümesi sonuçları:

| Mimari | Paradigma | Parametre | Test NLL | Test BPC | Doğruluk | Perpleksite |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PFAdaptiveStateV2** | Düz Çoklu Ölçekli | 1.093.447 | 2,5240 nats | 3,6414 bpc | %28,73 | 12,48 |
| **PFHierarchicalComputeV2** | 3 Düzeyli Türevlenebilir | 1.188.489 | **2,3932 nats** | **3,4526 bpc** | **%32,31** | **10,95** |
| **PFParallelState-10M** | Düz Tek Hızlı | 9.470.728 | 3,1250 nats | 4,5085 bpc | %12,10 | 22,76 |

#### Temel Bilimsel Çıkarımlar:
1. **Hiyerarşik Üstünlük:** 3 düzeyli hiyerarşik mimari, benzer parametre ölçeğindeki düz adaptif modele kıyasla **+%3,58 mutlak doğruluk avantajı** ve **0,1308 nats kayıp düşüşü** sağlamıştır.
2. **Parametre Verimliliği:** 1,18M parametreli hiyerarşik model, 9,47M parametreli düz modelden açık ara daha yüksek genelleme başarısı göstermiştir (%32,31'e karşılık %12,10). Bu durum, sınırlı veri ve sürede **mimari tümevarımsal önyargının ham parametre sayısından çok daha belirleyici olduğunu** kanıtlamaktadır.
3. **Otonom Sınır Keşfi:** Öğrenilen sınır kapısı ağırlıklarının incelenmesi, $p_{\text{sınır}}(t)$ değerinin ASCII boşluk (`0x20`), satır sonu (`0x0A`), virgül (`0x2C`) ve Türkçe ek sınırlarında tepe yaptığını, modelin denetimsiz olarak morfem sınırlarını keşfettiğini doğrulamıştır.
