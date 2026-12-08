# PFControlPlane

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
```

`pfcontrol` SIGINT ve SIGTERM sinyallerini alt sürece iletir; `pfcli` böylece
eğitim başladıktan sonra güvenli duruş ve kayıt yolunu çalıştırabilir. İş
başarılı biterse veya güvenli duruşla kesilirse son kontrol noktası doğrulanır;
güvenli duruş özette `stopped` olarak gösterilir. Özeti uyuşmayan ağırlıklar reddedilir. SHA-256 değişikliği
tespit eder; imzalayanın kimliğini doğrulamaz. Bu doğrulayıcı en fazla 512 MiB
`weights.bin` dosyalarını destekler ve dosyanın SHA-256 özetini tek seferde hesaplar.
