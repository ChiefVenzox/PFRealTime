# PFRealTime — Faz Öncesi Depolama Denetimi, Adli Atıf ve Güvenli Konsolidasyon Planı

**Denetim Modu:** Salt-Okunur Adli İnceleme (`0` dosya silindi, değiştirildi, kuantize edildi veya taşındı)  
**Konsolidasyon Uygulama Durumu:** `PENDING_EXPLICIT_DEVELOPER_APPROVAL` (Açık Geliştirici Onayı Bekleniyor)  
**Denetim Zaman Damgası:** `2026-11-29T21:43:33Z` (`2026-11-30T00:43:33+03:00`)  
**Makine Tarafından Okunabilir Kanıt Manifestoları:**
- `Evidence/storage_audit/STORAGE_INVENTORY.json`
- `Evidence/storage_audit/DUPLICATE_FILE_GROUPS.json`
- `Evidence/storage_audit/CHECKPOINT_INTEGRITY_MANIFEST.json`
- `Evidence/storage_audit/DATASET_REFERENCE_MANIFEST.json`
- `Evidence/storage_audit/SAFE_CLEANUP_PROPOSAL.json`
- `Evidence/storage_audit/FUTURE_STORAGE_POLICY.md`

---

## 1. Yönetici Özeti ve 202 GB Boyutunun Kesin Kök Nedeni

`/Users/hakankaba/Desktop/PFRealTime` dizinindeki tüm **`61.817` dosya sistemi girdisi** (`57.803` normal dosya, `3.961` alt dizin, `53` sembolik bağlantı) üzerinde çekirdek düzeyinde APFS fiziksel blok haritalaması (`F_LOG2PHYS_EXT` + `getattrlist` `ATTR_CMNEXT_PRIVATESIZE` / `EF_MAY_SHARE_BLOCKS`), `SHA-256` kriptografik özet doğrulaması ve bayt-bayt (`memcmp`) eşdeğerlik denetimi salt-okunur olarak gerçekleştirilmiştir.

### Temel Depolama Ölçümleri
| Metrik | Kesin Bayt | Ondalık (`GB` / `MB`) | İkili (`GiB` / `MiB`) |
| :--- | ---: | ---: | ---: |
| **APFS Disk Toplam Kapasitesi (`/dev/disk3s1`)** | `994,610,155,520` | `994.61 GB` | `926.30 GiB` |
| **APFS Disk Kullanılan Alan** | `590,522,093,568` | `590.52 GB` | `549.97 GiB` |
| **APFS Disk Kullanılabilir Boş Alan** | `404,088,061,952` | `404.09 GB` | `376.34 GiB` |
| **PFRealTime Mantıksal Boyutu (`sum(st_size)`)** | **`202,101,341,934`** | **`202.10 GB`** | **`188.22 GiB`** |
| **PFRealTime POSIX Blok Tahsisi (`du` / `st_blocks*512`)** | **`202,128,900,096`** | **`202.13 GB`** | **`188.25 GiB`** |
| **PFRealTime Kesin Fiziksel NVMe Tahsisi (`F_LOG2PHYS_EXT` birleşimi)** | **`168,101,675,008`** | **`168.10 GB`** | **`156.56 GiB`** |
| **Proje İçi APFS Klonlarıyla Paylaşılan Fiziksel Alan** | **`34,027,225,088`** | **`34.03 GB`** | **`31.69 GiB`** |

### 202.10 GB Mantıksal (`168.10 GB` Fiziksel) Boyutun Üç Kök Nedeni
1. **`backups/` Altındaki Tekrarlı Tam Dizin Kopyaları (`170,184,569,234 B` = `170.18 GB` mantıksal / toplamın `%84.21`'i; `136.21 GB` bağımsız fiziksel NVMe alanı)**:
   - Faz 16 sonrasında `Checkpoints/` dizininde biriken ~`15.85 GB`'lık büyük ölçekleme kontrol noktaları (`PFParallelState-1B` `4.08 GB x 2`, `500M` `2.04 GB x 2`, `124M` `0.51 GB x 2`, `50M` `0.20 GB x 8`), **`phase17_baseline` ile `phase23_baseline` arasındaki 7 ardışık fazda** APFS klonlaması olmaksızın (`cp -R`) kopyalanarak **`111.68 GB`** gerçek SSD alanı tüketmiştir.
   - `phase26_sustained_baseline` (`9.66 GB`) ve `phase27_baseline` (`10.98 GB`), `Checkpoints/phase26_production_10m` dizinini (`58` adet `historical/step_*` dahil) klonsuz kopyalayarak **`+20.64 GB`** ek fiziksel alan harcamıştır.
   - `phase25_baseline` (`17.01 GB`) ve `phase25_pre_publication_backup` (`17.01 GB`) ise APFS copy-on-write klonu (`cp -c`) kullandığından mantıksal boyutu **`34.02 GB`** artırmış ancak `Checkpoints/` ile aynı fiziksel NVMe bloklarını paylaşmıştır.
2. **Faz 26 `historical/step_*` Sınırsız Periyodik Kayıtları (`Checkpoints/` içinde `9.18 GB`, yedeklerle birlikte `27.55 GB`)**:
   - `Checkpoints/phase26_production_10m/historical/` altında her biri `~154.7 MB` olan `58` tam durum kaydı saklanmıştır.
3. **Faz 21–28 `bplist00` Ağırlık Serileştirme Çarpanı (`3.25x` — parametre başına `4.00 B` yerine `13.00 B`)**:
   - `[String: [Float]]` sözlüğünün `PropertyListSerialization` ile ikili plist olarak yazılması her `Float` değerini ayrı `CFNumber` nesnesi (`5 B` + `4 B` dizi referansı + `4 B` ofset tablosu = `13 B`) olarak kutulamış; `10.13M` parametreli modelin `40.52 MB` beklenen ağırlık dosyasını **`131.69–131.70 MB`** boyutuna (`3.2499x`) çıkarmıştır.

---

## 2. Tam Dosya Sistemi Envanteri ve 24 Kategorili Atıf (`Bölüm 3 & 4`)

- **Normal Dosyalar**: `57.803` (`202,101,340,956 B`)
- **Dizinler**: `3.961` alt dizin (proje kökü dahil `3.962`)
- **Sembolik Bağlantılar**: `53` (`978 B`; **proje dışına işaret eden `0` bağlantı**; `4` geçerli SPM bağlantısı + `49` çakışma kopyası `.build/debug 2..38` ve `.build/release 2..13`)
- **Sabit Bağlantılar (`Hard Links`) / Seyrek Dosyalar (`Sparse Files`)**: **`0` / `0`**
- **APFS Şeffaf Sıkıştırmalı Dosyalar (`UF_COMPRESSED`)**: **`272`** (`.build/` önbelleklerinde)
- **Proje İçi APFS Klon Dosyaları**: `4.610` fiziksel blok grubunda **`13.655` dosya** (`34.03 GB` paylaşılan fiziksel alan)
- **Zaman Damgası Aralığı**: `2026-11-21T09:17:37Z` → `2026-11-29T09:49:11Z`

### 24 Zorunlu Depolama Kategorisi Dağılımı
| # | Kategori | Dosya | Mantıksal Bayt | Proje `%` | Fiziksel NVMe Bayt |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | Swift source code | `143` | `3,033,056` | `%0.0015` | `3,325,952` |
| 2 | Documentation | `507` | `2,283,854` | `%0.0011` | `3,248,128` |
| 3 | Unit tests | `41` | `203,492` | `%0.0001` | `278,528` |
| 4 | Swift Package Manager build artifacts | `9,364` | `2,104,168,883` | `%1.0411` | `2,065,747,968` |
| 5 | MLX build artifacts | `1,643` | `501,332,331` | `%0.2481` | `495,095,808` |
| 6 | Metal compiled libraries | `24` | `25,074,600` | `%0.0124` | `25,116,672` |
| 7 | Downloaded dependencies | `2,322` | `128,404,684` | `%0.0635` | `134,246,400` |
| 8 | Training datasets | `22` | `99,297,483` | `%0.0491` | `99,373,056` |
| 9 | Raw downloaded corpora | `15` | `100,425,020` | `%0.0497` | `100,454,400` |
| 10 | Cleaned corpora | `1,181` | `27,054,283` | `%0.0134` | `29,605,888` |
| 11 | Dataset shards | `18` | `68,156,978` | `%0.0337` | `68,190,208` |
| 12 | Dataset archives | `2` | `104,674,511` | `%0.0518` | `104,677,376` |
| 13 | Model weights | `1,465` | `10,415,647,928` | `%5.1537` | `10,417,254,400` |
| 14 | Optimizer states | `338` | `935,768,769` | `%0.4630` | `936,165,376` |
| 15 | Recurrent states | `17` | `7,817,973` | `%0.0039` | `7,864,320` |
| 16 | Historical checkpoints | `396` | `9,930,660,213` | `%4.9137` | `9,931,800,576` |
| 17 | Experimental checkpoints | `940` | `7,441,660,860` | `%3.6821` | `7,442,722,816` |
| 18 | **Backup snapshots (`backups/**`)** | **`39,088`** | **`170,183,761,950`** | **`%84.2071`** | **`153,227,866,112`** *(136.21 GB bağımsız)* |
| 19 | Telemetry | `2` | `10,241,382` | `%0.0051` | `10,244,096` |
| 20 | Training logs | `10` | `2,497,886` | `%0.0012` | `2,527,232` |
| 21 | Scientific evidence | `115` | `6,108,819` | `%0.0030` | `6,447,104` |
| 22 | Git objects | `42` | `2,023,186` | `%0.0010` | `2,158,592` |
| 23 | Temporary files | `161` | `1,043,793` | `%0.0005` | `1,302,528` |
| 24 | Unknown files | `0` | `0` | `%0.0000` | `0` |
| — | **TOPLAM (`%100.0000`)** | **`57,856`** | **`202,101,341,934`** | **`%100.0000`** | **`168,101,675,008`** |

---

## 3. Kontrol Noktası (Checkpoint), Veri Kümesi ve Yedek Denetimi (`Bölüm 5–12`)

- **Denetlenen Toplam Checkpoint Paketi**: **`787`** (`Checkpoints/` içinde `142`, `backups/` içinde `645`).
- **Benzersiz Tam Durumlu Checkpoint Sayısı**: **`138`** (`128` benzersiz ağırlık durumu + aynı ağırlığı farklı optimizer/recurrent/scheduler/metadata ile taşıyan `10` ayrı tam durum kaydı).
- **Bozuk Checkpoint Sayısı**: **`0`** (`metadata.json` içindeki tüm `weightsSHA256` özetleri diskteki gerçek `weights.bin` özetleriyle `%100` uyumludur).
- **Yedeklerdeki Checkpoint Kopyaları**: `backups/` altındaki **`645 / 645` (`%100.00`)** checkpoint paketinin tamamı `Checkpoints/` altındaki kanonik kayıtların bayt-bayt birebir kopyasıdır.
- **`backups/` İçindeki Korunması Zorunlu `259` Benzersiz Tarihsel Dosya (`7,642,543 B` = `7.64 MB`)**: `backups/` içinde ağırlık/optimizer dosyası bulunmamakla birlikte, önceki fazlara ait **`168` `.md`, `86` `.swift`, `3` `.jsonl` ve `2` erken dönem `.txt` dosyası** sonraki fazlarda güncellendiği için yalnızca `backups/` altında bulunmaktadır. Bu `259` dosyanın tamamı **`Class D — Irreplaceable`** olarak işaretlenmiştir ve herhangi bir yedek klasörü kaldırılmadan önce içerik-adresli `Storage/Objects/` deposuna kayıpsız aktarılacaktır.

---

## 4. Temizlik Sınıflandırması ve Depolama Geri Kazanım Planı (`Bölüm 13 & 14`)

| Sınıf | Dosya Sayısı | Mantıksal Boyut | Kesin Fiziksel NVMe Kazancı | Önerilen İşlem |
| :--- | ---: | ---: | ---: | :--- |
| **Class A — Yeniden Üretilebilir** | `11,184` | `2.63 GB` (`2,631,532,189 B`) | **`2.59 GB` (`2,587,156,480 B`)** | `.build/out`, `.build/plugins`, `.build/manifest.pif`, `49` çakışma sembolik bağı, `.git/index 2` ve `.DS_Store` temizliği *(çevrimdışı derleme için `.build/checkouts` ve `Package.resolved` korunur)* |
| **Class B — Birebir Kopya** | `38,829` | `170.18 GB` (`170,176,119,407 B`) | **`136.21 GB` (`136,205,643,776 B`)** | `259` benzersiz tarihsel dosya (`7.64 MB`) ve manifestolar `Storage/` altına alındıktan sonra `backups/` içindeki bayt-doğrulanmış kopyaların kaldırılması |
| **Class C — Arşivlenebilir (İsteğe Bağlı)** | `336` | `9.62 GB` (`9,618,256,083 B`) | **`3.35 GB` (`3,345,072,013 B`)** | Faz 26 `historical/step_*` ara kayıtlarının doğrulanmış kayıpsız `zlib`/`zstd` ile arşivlenmesi (`ölçülen oran: 0.659`) |
| **Class D — Yeri Doldurulamaz** | `7,507` | `19.68 GB` (`19,675,434,255 B`) | `0 B` (`%100` Korunur) | Tüm benzersiz ağırlıklar, AdamW/8-bit durumları, yinelemeli durumlar, veri kümeleri, bilimsel kanıtlar, `.git`, kaynak kodlar ve `259` tarihsel yedek dosyası |
| **Class E — Bilinmeyen / Güvensiz** | `0` | `0 B` | `0 B` | Bulunmadı |

### Onay Sonrası Beklenen Kesin Depolama Boyutu
- **Mevcut Durum**: `202.10 GB` mantıksal / **`168.10 GB` fiziksel NVMe**
- **`Class A + Class B` Onaylandığında**:
  - **Beklenen Mantıksal Boyut**: **`29.29 GB` (`29,293,690,338 B`, `-%85.51`)**
  - **Beklenen Fiziksel NVMe Tahsisi**: **`29.31 GB` (`29,308,874,752 B`)** — SSD üzerinde gerçek **`138.79 GB` (`129.26 GiB`)** fiziksel boş alan açılır (`Kullanılabilir alan: 404.09 GB -> 542.88 GB`).
  - **Tepe Geçici Disk Gereksinimi**: Yalnızca **`24.42 MB`**.
- **İsteğe Bağlı `Class C` Kayıpsız Arşivleme de Onaylandığında**: Fiziksel NVMe boyutu **`25.96 GB` (`25,963,802,739 B`)** seviyesine iner (`160.00 MB` geçici tampon).
