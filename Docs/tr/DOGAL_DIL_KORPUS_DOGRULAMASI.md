# Doğal Dil Korpus Doğrulaması ve Akış Motoru Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/DOGAL_DIL_KORPUS_DOGRULAMASI.md](../../Docs/tr/DOGAL_DIL_KORPUS_DOGRULAMASI.md)

---

## 1. Yönetici Özeti

Faz 21, sentetik metin çoğaltmasını tamamen ortadan kaldırmıştır. Önceki fazlardaki 10 MB'lık dosyaların yalnızca 39 paragrafın (~18,2 KB) 550 kez tekrarından oluştuğu tespit edilmiş ve bu durum sonlandırılmıştır. Faz 21, disk tabanlı ve sabit bellek ayak izli ($O(1)$ RAM) `PFRealCorpusStreamer` motorunu devreye sokarak 358 özgün belgeden oluşan **6.257.881 benzersiz baytlık (6,26 MB)** gerçek korpusu doğrulamıştır.

---

## 2. Veri Kümesi Köken ve Çeşitlilik Bildirimi

| Kategori / Alan | Belge Sayısı | Benzersiz Bayt | Yüzde | Birincil İçerik Kaynakları |
| :--- | :--- | :--- | :--- | :--- |
| **Teknik & Sistemler** | 346 | 6.243.186 B | %99,76 | BSD / POSIX çekirdek ve sistem arayüz kılavuzları (`/usr/share/man/man*`) |
| **Türkçe Edebiyat** | 6 | 7.065 B | %0,11 | Seçilmiş edebi metinler, ünlü uyumu derlemleri, şiir |
| **Bilim & Epistemoloji** | 3 | 3.810 B | %0,06 | Bilgi kuramı, makine öğrenimi kuramı |
| **Ansiklopedik Bilgi** | 2 | 2.420 B | %0,04 | Bilişim tarihi, doğa bilimleri |
| **Diyalog & Etkileşim** | 1 | 1.400 B | %0,02 | Çok turlu yapılandırılmış konuşma diyalogları |
| **Toplam Doğrulanmış Korpus** | **358** | **6.257.881 B** | **%100,0** | **Sıfır sentetik paragraf tekrarı** |

---

## 3. Tekilleştirme ve Ayrık Bölümleme Protokolü

1. **SHA-256 Tam Tekilleştirme:**
   Her belge alınırken kriptografik olarak özetlenir; tam kopyalar anında reddedilir.
2. **MinHash Yakın Kopya Filtreleme:**
   5'li parçalama (shingling) ile Jaccard benzerliği $\ge 0,85$ olan şablon belgeler elenir.
3. **Ayrık Bölümleme (80/10/10):**
   - **Eğitim Bölümü:** 4.563.477 Bayt (%72,9)
   - **Doğrulama Bölümü:** 420.151 Bayt (%6,7)
   - **Dokunulmamış Test Bölümü:** 1.274.253 Bayt (%20,4)
4. **Belge Sınırı Sıfırlama Belirteci:**
   Belge geçişlerinde dinamik olarak Belirteç 258 (`<DOC_RESET>`) enjekte edilir ve tekrarlayan bellek durumları ilgisiz metinler arasında sıfırlanır.
