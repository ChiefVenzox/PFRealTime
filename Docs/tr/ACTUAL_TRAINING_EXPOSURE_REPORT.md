# Gerçek Eğitim Maruziyeti ve Fiziksel Bayt Muhasebesi Raporu

## 1. Bilimsel Arka Plan ve Temel Problem

Yapay sinir ağları üzerine yapılan bilimsel araştırmalarda, eğitim sürecinin raporlanması modelin maruz kaldığı hesaplamalı verinin mutlak bir dürüstlükle kaydedilmesini gerektirir. Faz 12 öncesinde, PFRealTime deneylerinde eğitim bütçeleri sıklıkla diskteki dosya boyutuyla (örneğin "100 KB bütçe" veya "1 MB bütçe") anılmış, ancak ileri ve geri yayılımda fiilen işlenen fiziksel bayt sayısı açıkça ayrıştırılmamıştır.

Diskte 1.000.000 baytlık bir veri kümesi dosyasının bulunması, modelin 1.000.000 bayt işlediği anlamına **gelmez**. Eğer bir model, dizi uzunluğu 64 ve yığın boyutu 1 olan bir yapılandırmayla 350 optimizör adımı çalıştırılmışsa:
$$\text{Fiilen İşlenen Bayt} = 350 \times 64 = 22.400\text{ bayt}$$
Bu miktar, 1 MB'lık bir veri kümesinin yalnızca **%2,24**'üne tekabül eder. Benzer şekilde:
- `PFRT-10M` (100 adım $\times$ 64 bayt) tam olarak **6.400 bayt** işlemiştir (1 MB'ın %0,64'ü).
- `PFRT-50M` (10 adım $\times$ 64 bayt) tam olarak **640 bayt** işlemiştir (1 MB'ın %0,06'sı).

Faz 12, geliştirdiği `TrainingExposureTracker` modülüyle bu bilimsel belirsizliği kesin olarak ortadan kaldırmıştır.

---

## 2. Fiziksel Sayaçların Matematiksel Tanımı

`TrainingExposureTracker`, 8 temel fiziksel metriği kesin olarak kayıt altına alır:

1. **Benzersiz Külliyat Baytı ($B_{corpus}$)**:
   Aktif veri kümesinin eğitim bölümlerinde bulunan toplam tekrarsız UTF-8 bayt sayısı.
2. **İşlenen Girdi Baytı ($B_{in}$)**:
   $$\sum_{t=1}^{T_{adim}} B_{yigin} \times L_{dizi}$$
   Nöronal ağın gömme katmanına iletilen fiili bayt tokenlarının toplamı.
3. **Denetlenen Hedef Baytı ($B_{target}$)**:
   Kategorik çapraz entropi kayıp fonksiyonunda denetlenen gerçek sonraki-bayt hedeflerinin sayısı.
4. **Doldurma Baytları ($B_{pad}$)**:
   Sabit uzunluklu yığınlarda eklenen sıfır doldurma tokenları (PFRealTime'ın kayan pencere mekanizmasında kesinlikle 0'dır).
5. **Kontrol Sembolü Baytları ($B_{ctrl}$)**:
   Belge sınırlarını, durum sıfırlama işaretlerini veya alan geçişlerini temsil eden özel semboller.
6. **Optimizör Güncellemeleri ($U_{opt}$)**:
   AdamW veya MemoryOptimizer çekirdeği tarafından uygulanan kesin ağırlık tensörü güncellemeleri.
7. **Tamamlanan Epoch Oranı ($E$)**:
   $$E = \frac{B_{in}}{B_{corpus}}$$
   Temel benzersiz veri kümesi üzerinden tamamlanan tam ve kesirli tarama oranı.
8. **Kümülatif Eğitim Maruziyeti ($B_{total}$)**:
   Ardışık checkpoint devam süreçleri boyunca işlenen tüm baytların toplamı.

---

## 3. Faz 12 Modellerinde Gerçekleşen Maruziyet Denetimi

Faz 12 sırasında, `Datasets/controlled_10mb.txt` ($B_{corpus} = 2.725.468\text{ bayt}$) üzerinde gerçekleştirilen fiziksel bayt eğitimleri:

| Model Mimarisi | Hedef Aşama | Optimizör Adımı | İşlenen Girdi Baytı | Denetlenen Hedef Baytı | Tamamlanan Epoch | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PFParallelState-1M** | 100 KB Hedefi | 1.562 | 99.968 B | 99.968 B | 0,037 | Tamamlandı |
| **PFParallelState-1M** | 1 MB Hedefi | 15.625 | 999.936 B | 999.936 B | 0,367 | Tamamlandı |
| **PFParallelState-1M** | 2,5 MB Hedefi | 39.062 | 2.499.904 B | 2.499.904 B | **0,917** | Tamamlandı |
| **PFParallelState-10M** | 10 KB Hedefi | 156 | 9.984 B | 9.984 B | 0,004 | Tamamlandı |
| **PFParallelState-10M** | 100 KB Hedefi | 1.562 | 99.968 B | 99.968 B | 0,037 | Tamamlandı |
| **PFParallelState-10M** | 500 KB Hedefi | 7.812 | 499.968 B | 499.968 B | **0,183** | Tamamlandı |
| **PFParallelState-50M** | 15 Adımlık Pilot | 15 | 960 B | 960 B | 0,0004 | Tamamlandı |

---

## 4. Kesin Eğitim Devamı ile Yalnızca Ağırlık Devamı Ayrımı

Faz 12'de resmileştirilen diğer kritik bilimsel ayrım, checkpoint devamı sırasında optimizörün durumudur:
1. **Kesin Eğitim Devamı (Exact Resumption)**:
   Şunların eksiksiz geri yüklenmesini gerektirir:
   - Model ağırlık tensörleri ($\theta_t$).
   - AdamW birinci moment vektörleri ($m_t$).
   - AdamW ikinci moment vektörleri ($v_t$).
   - Dahili adım sayacı ($t$).
   - `TrainingExposureTracker` durumu.
   Kesin devam yürütüldüğünde, kayıp eğrisi herhangi bir gradyan şoku olmaksızın pürüzsüzce devam eder.
2. **Yalnızca Ağırlık Devamı (Weight-Only Continuation)**:
   Yalnızca model ağırlıkları ($\theta_t$) yüklenip $m_t$ ve $v_t$ sıfırlandığında:
   - İkinci momentler yeniden toplanana kadar başlangıç adımlarında etkin öğrenme oranında geçici bir sıçrama yaşanır.
   - Faz 12, ağırlık devamı ile kesin eğitimi birbirine karıştırmamak adına tüm kayıtları `isExactTrainingState: Bool` bayrağı ile etiketler.

Faz 12 tam checkpoint'leri optimizör momentlerini `optimizer/m.bin` ve `optimizer/v.bin` dosyalarında saklayarak %100 tekrarlanabilir kesin devamı sağlamıştır.
