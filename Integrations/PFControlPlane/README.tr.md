# PFControlPlane

**Dil:** Türkçe | [English](README.md)

PFRealTime'ın eğitim sürecine bağlı, ayrı derlenen kontrol katmanı. SwiftState
`Store`, işin yaşam döngüsünü ve ilerleme adımını yönetir. SwiftCryptEngine
SHA-256, yazılmış kontrol noktasının `weights.bin` dosyasını metadata içindeki
özetle karşılaştırır. Model tensörleri ve Metal eğitimi PFRealTime'da kalır.

```text
pfcontrol → SwiftState durum deposu → pfcli eğitim süreci → Metal
          ↘ SwiftCryptEngine SHA-256 → yazılan kontrol noktasını doğrula
```

Bu ayrı paket Swift 6.4 gerektirir; ana PFRealTime paketi Swift 6.0 ve macOS 14
gereksinimini korur. SwiftState `54de81b6d75037e333958fca98a508298bc9c37b`
revizyonuna sabitlenmiştir. SwiftCryptEngine kaynak revizyonu ve macOS uyumluluk
düzeltmeleri [Vendor/README.md](Vendor/README.md) içinde açıklanır.

```bash
swift build -c release
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane

# Tüm desteklenen komutları listele
Integrations/PFControlPlane/.build/release/pfcontrol --help

# Mevcut V3 kontrol noktasını doğrula
Integrations/PFControlPlane/.build/release/pfcontrol verify-checkpoint \
  Checkpoints/phase28_production_delta_10m/latest

# Eğitimi kontrol katmanından başlat; başarıda <checkpoint-dir>/latest doğrulanır
Integrations/PFControlPlane/.build/release/pfcontrol run \
  --pfcli .build/release/pfcli -- train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 30 --duration-seconds 30 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline

# Kayıtlı durum ve sürdürülebilirlik bilgisini incele (kontrol noktasını değiştirmez)
Integrations/PFControlPlane/.build/release/pfcontrol status Checkpoints/local_quickstart

# Güvenli duruşla kesilen eğitimi SHA-256 doğrulamasıyla sürdür
Integrations/PFControlPlane/.build/release/pfcontrol resume Checkpoints/local_quickstart
```

`pfcontrol` SIGINT ve SIGTERM sinyallerini alt sürece iletir, iletilen sinyali
kaydeder ve V1, Faz 26, Faz 27 ile Faz 28 eğitim yollarından yayılan yapısal
`[pfcontrol]` yaşam döngüsü satırlarını ayrıştırır; `pfcli` böylece eğitim
başladıktan sonra güvenli duruş ve kayıt yolunu çalıştırabilir. İş başarılı
biterse `completed`, güvenli duruşla kesilip son kontrol noktası doğrulanırsa
`stopped` olarak kaydedilir ve `pfcontrol resume` ile sürdürülebilir hale gelir.
Özeti uyuşmayan ağırlıklar reddedilir. SHA-256 değişikliği tespit eder;
imzalayanın kimliğini doğrulamaz. Bu doğrulayıcı sembolik bağlantıları, FIFO
dosyalarını ve izin listesi dışındaki manifest kayıtlarını reddeder ve en fazla
512 MiB ikili dosya boyutunu destekler.
