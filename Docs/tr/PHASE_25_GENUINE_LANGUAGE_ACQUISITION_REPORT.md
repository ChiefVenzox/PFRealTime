# PFRealTime — Faz 25: Gerçek Dil Edinimi, Dengeli Sinirsel Öğrenme, Bilgi Koruma ve Birleşik Mimari Ölçeklendirme

## 1. Yönetici Özeti

Faz 25, 44.100 adımlık Faz 24 üretim modelinin (`PFUnifiedNeuralArchitectureV1`, 874.425 parametre) neden aşırı teknik man-sayfası uzmanlaşması, zayıf istem koşullaması, `roff` biçimlendirme artıkları ve yetersiz Türkçe genellemesi sergilediğini kök neden düzeyinde çözmüş ve modeli `10.130.329` parametreli `PFUnifiedNeuralArchitectureV2-10M` ölçeğine kayıpsız genişletmiştir (birincil kanıt: [`PHASE_25_MASTER_EVIDENCE.json`](../../Evidence/phase25/PHASE_25_MASTER_EVIDENCE.json)).

1. **Çözülen Beş Kök Neden**:
   - **Son İstem Baytının Çift Beslenmesi Hatası**: Eski çıkarım döngüleri son istem baytı $x_T$'deki lojitleri atıp $x_T$'yi ikinci kez modele besleyerek özellikle çok baytlı Türkçe UTF-8 bitişlerini bozuyordu (`Ortalama JSD sapması = 0,0891` nat).
   - **Akışlı UTF-8 Karakter Yutma Hatası**: `pfcli chat` artık `StreamingByteDecoder` kullanarak çok baytlı Türkçe karakterleri kayıpsız akıtmaktadır.
   - **%99,89 İngilizce / >%96 Roff Derlem Dengesizliği**: [`Datasets/corpus_phase25/`](../../Datasets/corpus_phase25/manifest_phase25.json) (`269` özgün belge, `3.114.547` temiz bayt: **%49,52 İngilizce / %50,48 Türkçe**, **210.292** `roff`/HTML gürültüsü temizlendi) ile değiştirildi.
   - **Bağlam-Kör İleri Besleme Aşamaları**: `V2-10M` mimarisinde tüm hiyerarşik aşamalar bellek vektörüyle koşullandırıldı.
   - **Ana Kuyruk `SIGINT` Kilitlenmesi**: Arka plan kuyruklu `PFGracefulShutdownController` ile çözüldü ve gerçek `SIGINT` (PID `16272`) ve `SIGTERM` (PID `16295`) sinyalleriyle doğrulandı.
2. **16,1 Kat Metal GPU Eğitim Hızlanması**: 874K V1 eğitim hızı **625 B/s**'den **10.045,8 B/s**'ye (`11.193,6 B/s` aktif GPU) yükseldi.
3. **Dengeli İki Dilli Genelleme ve 10,13M Kayıpsız Genişletme**:
   - Ayrılmış iki dilli test kümesinde 874K V1 `Test NLL = 10,2582` seviyesinden **`2,1363` nat** (`BPB = 3,082`, `PPL = 8,47`) seviyesine indi; 20 istemdeki `roff` artıkları **84'ten 0'a** düştü (`%100` UTF-8 bütünlüğü).
   - Bilgi koruyucu genişletilen **`PFUnifiedNeuralArchitectureV2-10M`** (`10.130.329` parametre), $t=0$ anında V1 bilgisini tam korudu (`JSD = 3,12e-7` nat) ve 300 adım sonunda tüm modeller arasında en iyi sonuca ulaştı: **`Val NLL = 2,2009`**, **`Test NLL = 2,0864`** (`BPB = 3,010`, `PPL = 8,06`, `Top-5 = %77,34`).

## 2. Bilimsel Sınırlar ve Dürüstlük Beyanı

Faz 25 `roff` kirliliğini sıfırlamış ve iki dilli alt-kelime/kelime akıcılığını kanıtlamış olsa da **anlamsal diyalog kavrayışı ve kesin çok adımlı akıl yürütme (`%0` tam eşleşme) henüz elde edilmemiştir**. Bir sonraki aşamada `PFUnifiedNeuralArchitectureV2-10M` modelinin 50 MB+ temiz derlem üzerinde uzun süreli eğitilmesi önerilmektedir.
