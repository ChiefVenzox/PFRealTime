# Güvenli Kapatma Doğrulaması (`SIGINT` ve `SIGTERM`)

## 1. Faz 24 `Ctrl+C` Hatasının Kök Nedeni
Faz 24, `signal(SIGINT, SIG_IGN)` ile çekirdek sinyalini kapatıp `DispatchSource` dinleyicisini bloklanmış olan `.main` kuyruğuna bağladığı için `Ctrl+C` sinyalleri hiçbir zaman işlenememiştir.

## 2. Arka Plan Sinyal Denetleyicisi ve Canlı İşletim Sistemi Doğrulaması
`PFGracefulShutdownController`, `SIGINT` ve `SIGTERM` dinleyicilerini özel `com.pfrealtime.shutdown` arka plan kuyruğunda çalıştırır; adım sonunda GPU senkronize edilir, `graceful_shutdown/` kontrol noktası yazılıp SHA-256 ile doğrulanır ve süreç temiz biçimde sonlanır ([`GRACEFUL_SHUTDOWN_EVIDENCE.json`](../../Evidence/phase25/GRACEFUL_SHUTDOWN_EVIDENCE.json)):
- **Gerçek `SIGINT` (`kill -INT 16272`)**: **Çıkış Kodu `0`**, eksiksiz `graceful_shutdown/` kaydedildi ve süreç sonlandı.
- **Gerçek `SIGTERM` (`kill -TERM 16295`)**: **Çıkış Kodu `0`**, eksiksiz `graceful_shutdown/` kaydedildi ve süreç sonlandı.
