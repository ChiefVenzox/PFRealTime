# Yerel Metal Hesaplama Verimliliği V2

## 1. Giderilen Darboğazlar
1. Adım başına 84 adet senkron `.item()` CPU-GPU engeli [`GradientEngine.clipGradientsGPU`](../../Sources/PFTraining/GradientEngine.swift) ile %100 GPU yerleşik hale getirildi.
2. `PFAdaptiveMemoryV5` ve `V6` içerisindeki `17 * T` adet küçük giriş matris çarpımı tek bir `[B, T, E]` Metal GEMM işleminde birleştirildi (`forwardSequenceFused`).
3. Çok kanallı durumlu yığınlama (`8 x 128` ve `4 x 128`) devreye alındı.

## 2. Fiziksel Apple Silicon M5 Ölçümleri

| Mimari | Parametre | Yığın × Dizi | İleri+Geri (ms) | Opt (ms) | Aktif GPU Hızı | Duvar Saati Hızı | Zirve RAM | İlk Bayt Gecikmesi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faz 24 V1** | `874.425` | `1 × 64` | — | — | `~656 B/s` | `625,0 B/s` | `~310 MB` | `50,40 ms` |
| **Faz 25 V1 Hızlandırılmış** | `874.425` | `8 × 128` | `84,74 ms` | `6,03 ms` | **`11.193,6 B/s`** | **`10.045,8 B/s` (16,1x)** | `425,8 MB` | **`0,52 ms`** |
| **Faz 25 V2-10M** | `10.130.329` | `4 × 128` | `135,26 ms` | `22,49 ms` | **`3.220,2 B/s`** | **`1.934,6 – 2.529,1 B/s`** | `1.850,3 MB` | **`1,02 ms`** |
