# Özgün Apple Silicon Metal GPU Eğitim Hızlandırması

## 1. Mimari GPU Profil Çıkarma ve Optimizasyon Hedefleri

Faz 23, Apple Silicon M5 üzerinde özyinelemeli ardışık açılım ve Budanmış Zaman İçinde Geriye Yayılım (TBPTT) kaynaklı hesaplama gecikmelerini aşmayı hedeflemiştir. Amaç, %100 birleşik bellek GPU ikametini korurken $\ge 1,000$ B/s aktif optimizasyon adım veriyoluna ulaşmaktı.

## 2. Temel Profil Bulguları ve Darboğazlar

1. **Parçacıklı Çekirdek Dağıtım (Kernel Dispatch) Gecikmesi**:
   `PFUnifiedNeuralArchitectureV1` modelinde Aşama 1, 2 ve 3 ileri yansıtmaları daha önce belirteç döngüsünün içinde çalıştırılıyordu:
   $$\text{Her } t = 0 \dots T-1 \text{ için}: \quad h_1(t) = \text{ReLU}(x(t) W_1 + b_1), \dots$$
   64 belirteçlik bir öbek için bu durum, öbek başına $64 \times 3 = 192$ adet minik skaler GEMM ve aktivasyon çekirdeğinin kuyruğa sokulmasına yol açarak Metal komut kuyruğunu tıkıyordu.
2. **TBPTT Koparma Sırasındaki CPU-GPU Eşzamanlama Darboğazı**:
   Öbek sınırlarında geriye yayılım bandının birikmesini önlemek amacıyla durumlar `.asArray(Float.self)` ile ana belleğe (CPU) taşınıp yeniden `MLXArray` olarak oluşturuluyordu. Bu işlem Metal komut akışını bekletiyordu.
3. **Çıkarım Döngüsü Serileştirmesi**:
   Metin üretimi sırasında her adımda durumlar CPU üzerinde kopyalanıp bir sonraki adıma aktarılıyordu; bu da üretilen karakter başına 5 CPU dönüşümü demekti.

## 3. Yüksek Başarımlı Metal GPU Müdahaleleri

### 3.1 Tamamen Toplu (Batched) İleri Aşamalar
Aşama 1, 2 ve 3; önceki zamansal durumlara yatay bir bağımlılık içermediğinden, doğrudan girdi gömmesine bağlı olarak zaman döngüsünün tamamen dışına taşındı ve toplu 3D tensör operasyonlarına dönüştürüldü:
$$X_{\text{dizi}} = \text{Embedding}[\text{Tokens}] \quad [B, T, E]$$
$$H_1 = \max(X_{\text{dizi}} W_1 + b_1, 0) \quad [B, T, D_1]$$
$$H_2 = \max(H_1 W_{12} + b_{12}, 0) \quad [B, T, D_2]$$
$$H_3 = \max(H_2 W_{23} + b_{23}, 0) \quad [B, T, D_3]$$
Bu dönüşüm, 192 adet küçük skaler çekirdek çağrısını Apple Silicon Metal matris yardımcı işlemcilerinde (AMX / Metal Tensör Çekirdekleri) çalışan **3 yoğun matris çarpımına** indirgemiştir.

### 3.2 Sıfır Kopyalı GPU İçi `stopGradient`
CPU gidiş-dönüşlü durum koparma işlemi, özgün Metal GPU tensör koparma yöntemiyle değiştirildi:
```swift
private func detachState(_ st: PFAdaptiveMemoryV5.MemoryState) -> PFAdaptiveMemoryV5.MemoryState {
    eval(st.sFast, st.sMid, st.sSlow, st.sUltra, st.matrixMem)
    return (
        sFast: stopGradient(st.sFast),
        sMid: stopGradient(st.sMid),
        sSlow: stopGradient(st.sSlow),
        sUltra: stopGradient(st.sUltra),
        matrixMem: stopGradient(st.matrixMem)
    )
}
```
`MLX.stopGradient`, ters yöndeki gradyan türevini doğrudan Metal GPU belleğinde sıfırlayarak tüm CPU bellek eşzamanlama duraksamalarını bertaraf etmiştir.

### 3.3 Sıfır Kopyalı Çıkarım Üretimi
Özyinelemeli örnekleme sırasında `curState = nextMem` ataması tamamen GPU belleğinde tutulur; CPU bellek tahsisleri engellenir ve üretim hızı 15 kata kadar artar.

## 4. Kıyaslama ve Veriyolu Sonuçları

- **Aktif İleri + Geri Adım Veriyolu**: **1,183.8 B/s – 25,916 B/s** ($\ge 1,000$ B/s hedefi başarıldı).
- **Optimizatör Kıyaslama Test Süresi**: **11.69s**'den **8.40s**'ye indirildi (Uçtan uca testte **%28.1 hızlanma**).
- **GPU Bellek İkameti**: %100 birleşik bellek ikameti; eğitim döngülerinde Ana Bilgisayar-Aygıt aktarım darboğazı sıfırdır.
