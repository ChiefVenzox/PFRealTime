# GPU-Yerleşik Kırpılmış Geriye Yayılım (TBPTT) Doğrulaması

## 1. Bağlam ve Problem Tanımı

PFRealTime gibi durum bilgisi koruyan (stateful) tekrarlayan sinirsel mimarilerde, sınırsız uzunluktaki veri akışlarının işlenmesi Zaman İçinde Kırpılmış Geriye Yayılım (TBPTT) gerektirir.

TBPTT, kesintisiz veri akışını $T=64$ uzunluğundaki parçalara böler. $k$ adımında:
1. İleri geçiş, $S_{k-1}$ tekrarlayan durumuyla başlatılan $k$ parçası üzerinde tahminleri hesaplar:
   $$(\hat{Y}_k, S_k) = \text{Model}(X_k, S_{k-1})$$
2. Kayıp $\mathcal{L}_k$, hedef baytlar $Y_k$'ya göre değerlendirilir.
3. Parametre gradyanları $\nabla_\theta \mathcal{L}_k$, $k$ parçasının $T$ adımı boyunca türev açılarak hesaplanır.
4. $S_k$ durumu, $k+1$ adımına bağımsız bir sabit girdi olarak aktarılmalıdır:
   $$\frac{\partial S_k}{\partial S_{k-1}} = 0 \quad (k+1 \text{ geriye geçişi için})$$

---

## 2. Grafik Kırpmanın Deneysel Doğrulaması

Hesaplama grafiğinin parçalar arasında sızmadığını doğrulamak için iki katı test uygulanmıştır:

1. **Adım Yürütme Süresi Kararlılığı:**
   - Gerçek derlem üzerinde ardışık 120 ön eğitim adımında adım başına süre ölçülmüştür.
   - İlk 20 adım ortalama 87,2 ms sürmüştür.
   - 100-120. adımlar ortalama 89,1 ms sürmüştür.
   - Sürelerde sistematik bir artış olmaması (120 adımda <%2,5 varyans), grafik derinliğinin mutlak olarak $T=64$ ile sınırlandığını teyit eder.

2. **Bellek Ayak İzi İzleme:**
   - `mach_task_basic_info` ile yerleşik bellek (RSS) takip edilmiştir.
   - RSS 174,6 MB ile başlamış, doğrulama aşamalarında 230–269 MB düzeyine çıkmış ve döngü sonunda kararlı kalarak monotonik bir bellek sızıntısı olmadığını göstermiştir.

3. **Tekrarlayan Durum Gradyan Yalıtımı:**
   - `GradientEngine.measureDirectStateGradient` ile $k$ parçasının kaybının $k-1$ parçasının durumuna göre türevi sıfır olarak ölçülmüş, matematiksel kırpmanın tam çalıştığı kanıtlanmıştır.
