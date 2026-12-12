import json
import statistics
from pathlib import Path

here=Path(__file__).resolve().parent
root=here.parents[1]
def get(name):return json.loads((here/name).read_text())

final=get('final_gate_summary.json')
inf=get('inference_equivalence.json')
train=get('training_equivalence.json')
data=get('repository_qa_data_ablation.json')
load=get('checkpoint_loading_equivalence.json')
reset=get('reset_numerical_audit.json')
pre=reset['preQACompatibleV3']
post=reset['postQAHistoricalV3']
flaky=get('flaky_test_analysis.json')
resume=get('save_resume_equivalence.json')
sha=get('sha256_equivalence.json')
integrity=get('integrity_after.json')
tests=get('final_command_results.json')

arms=data['records']
mean=lambda condition,key:statistics.mean(r['arms'][condition][key] for r in arms)
f=lambda number:format(number,'.6f')
root_full=[x for x in tests if x['name'].startswith('root_full_test_')]
root_target=[x for x in tests if x['name'].startswith('depth_equivalence_')]
command_table='\n'.join(f"| `{x['name']}` | {x['exitCode']} |" for x in tests)
sha_count=len(sha['cases'])
digest_count=integrity['checkpointCount']
integrity_text=str(digest_count)

common_table=f'''| Scope | Verdict |
|---|---|
| SwiftState | {final['SwiftState']} |
| SwiftCryptEngine | {final['SwiftCryptEngine']} |
| PFControlPlane interaction | {final['PFControlPlaneInteraction']} |
| Historical repository QA attribution | {final['repositoryQATraining']} |
| Full checkpoint restoration | {final['checkpointRestoration']} |
| Strict numerical reset | {final['numericalReset']} |
| Root test stability | {final['rootTestStability']} |
| Overall audit | {final['overallAudit']} |'''
turkish_table=f'''| Kapsam | Karar |
|---|---|
| SwiftState | {final['SwiftState']} |
| SwiftCryptEngine | {final['SwiftCryptEngine']} |
| PFControlPlane etkileşimi | {final['PFControlPlaneInteraction']} |
| Tarihsel depo QA nedenselliği | {final['repositoryQATraining']} |
| Tam checkpoint geri yüklemesi | {final['checkpointRestoration']} |
| Katı sayısal sıfırlama | {final['numericalReset']} |
| Kök test kararlılığı | {final['rootTestStability']} |
| Genel denetim | {final['overallAudit']} |'''

english=f'''# PFRealTime — Integration Regression Audit

Official Phase 29: **BLOCKED**. Phase 29A-R5 was not started. This audit used research-only executables, immutable checkpoint copies, and read-only historical source archives. Production neural source, optimizer implementations, existing checkpoints, and R1–R4 artifacts were not modified.

## Decision

{common_table}

The measured current-source runtime paths did not reveal an integration-specific neural inference regression. All 332 pre-existing checkpoint digests and the R1–R4 evidence inventory were preserved. The audit remains blocked by a failing strict cross-length reset comparison, incomplete full-state production resume, historical executable comparison, and an existing unstable root test. These findings do not establish that either external library is defective.

## Dependency and historical source evidence

The root neural package links MLX-Swift 0.31.6 and does not import SwiftState or SwiftCryptEngine. `Integrations/PFControlPlane` is a separate package: SwiftState manages the lifecycle, while vendored SwiftCryptEngine hashes checkpoint files. The pre-integration to repository-QA snapshot changed three CLI/training-data source files. The QA-to-integration snapshot changed the V3 checkpoint loader guard and added the control package; V3 forward and backward implementation did not change. Current root neural source matches that integration snapshot. See `source_change_audit.md`, `source_changes.json`, and `dependency_graph.json`.

The historical archives are available, but a disposable build of the pre-integration source initiated an implicit SwiftPM dependency Git clone. That build and its orphaned child were terminated to honor the no-Git restriction. No branch, commit, or working-tree Git command was run. Paired historical executable inference therefore remains **INCONCLUSIVE**. Comparing differently trained historical checkpoints is not a software regression test.

## Controlled runtime experiment

Three fixed seeds (290501, 290502, 290503) each used a prerecorded 100-example tape, batch 1, length 64, matching 63-byte target masks, FP32 V3 source checkpoint, optimizer state, LR 1e-4, gradient clip 1, and TF32 disabled. Each arm ran in an independent process. A ran the neural worker directly; W used a dependency-free process wrapper; B linked and exercised live SwiftState; C linked and exercised vendored SwiftCryptEngine verification; D exercised the existing PFControlPlane with both dependencies. All workers used the same Metal neural code. The tape's first token was `padTokenId=256`, and `isDocumentStart=true` reset state; the original script variable had mislabeled it a reset token. The actual document reset token is 258.

Across all three seeds and prompts, A/W/B/C/D produced **exactly identical raw full and incremental inference logits**, recurrent-state comparisons, and generated bytes. Maximum cross-arm raw logit difference was 0. Within an arm, full versus incremental raw logits differed by at most {f(inf['maxFullStepDifference'])}, below the unchanged 0.02 limit. Same-length future-prefix difference was 0. Cross-length prefix comparison reached {f(inf['maxCrossLengthPrefixDifference'])}; it is analyzed separately from future leakage.

Training started from identical 70 tensors and optimizer moments. All arms used identical example IDs, masks, and optimizer steps. At step 1 the first gradient digest difference appeared in the embedding path while loss remained identical. Direct A repeats on the same seed and tape also produced gradient and parameter differences. At step 100 the maximum cross-arm loss difference was {f(train['runtimeComparison']['variationComparison']['100']['maxCrossArmLossDifference'])}; the measured same-arm maximum was {f(train['runtimeComparison']['variationComparison']['100']['maxSameArmLossDifference'])}. The neutral wrapper and library arms did not show a stable library-specific divergence across seeds. Full gradient arrays were not retained, so tensor-level numerical gradient error is unavailable; group L2 differences and per-tensor digests are in `gradient_equivalence.json`.

## Checkpoints, cryptography, and lifecycle

The valid copied V3 checkpoint loaded all 70/70 tensors exactly ({load['validCheckpoint']['parameterCount']:,} parameters), with zero max and mean per-tensor difference; stored and restored optimizer moment bytes matched. A corrupted weights copy was rejected before parameter mutation. The source checkpoint metadata step is 176882 while its optimizer step is 130282, an inherited mismatch that predates the integration. The V3 loader does not restore recurrent state, and the source has no scheduler file. Disposable tests found that a missing shape entry can silently leave one random parameter and an optimizer state with a missing moment can return success. These loader completeness gaps are not established as library regressions.

All {sha_count} SHA-256 boundary/file cases matched Apple CryptoKit, vendored one-shot and streaming SHA-256, and macOS `shasum` where applicable. Verification did not mutate checkpoint files. Legacy V3 verification rejects corrupt/truncated weights but only checks presence of optimizer and recurrent files; the newer schema-29 manifest rejects optimizer corruption. This is an integrity-coverage distinction, not evidence of altered neural computation.

Live B and D training processes handled SIGINT at step 8 and SIGTERM at step 9, respectively, saved research checkpoints, entered `stopped`, and resumed to step 100. The 50+50 study ran in all five process conditions and three seeds. Weight and optimizer loading and tape index restoration were verified in the research runner. Continuous and resumed outputs were not bit-identical under the observed Metal training variability. Production V3 resume does not restore recurrent state or the dataset scheduler; therefore full checkpoint restoration is **FAIL** even though the measured interruption process completed safely.

## Training-data intervention

Using one V3 starting checkpoint and fixed runtime A, a 100-step 50% repository-QA diagnostic mixture increased Phase26 held-out test BPB by a paired mean of {f(data['pairedSummary']['repositoryMinusGeneralTestBPB']['mean'])} versus general-language-only training across three seeds. A matched non-repository QA mixture increased BPB by {f(data['pairedSummary']['nonRepositoryMinusGeneralTestBPB']['mean'])}; repository QA added {f(data['pairedSummary']['repositoryMinusNonRepositoryTestBPB']['mean'])} beyond that control. Repository-QA validation NLL improved by {f(-data['pairedSummary']['repositoryMinusGeneralQAValidationNLL']['mean'])}. Mean test BPB was {f(mean('general','testBPB'))} general, {f(mean('repositoryQA','testBPB'))} repository QA, and {f(mean('nonRepositoryQA','testBPB'))} non-repository QA. English and Turkish values and independent generated text are in `repository_qa_data_ablation.json`.

This is a measured **diagnostic distribution effect**. The short 50% QA tape truncates question and answer fields to 29 bytes and does not reproduce the historical curriculum or exposure. The historical R3 language regression cannot be assigned to repository QA from this experiment; its requested causal verdict remains **INCONCLUSIVE**. The V3 pre-QA and post-QA checkpoint evaluations also differ in learned weights and step counts, so they are reported separately.

## Numerical and test stability

The compatible pre-QA V3 checkpoint's strict cross-length reset maximum was {f(pre['modes'][0]['crossLengthRawLogitMax'])}; the post-QA checkpoint reached {f(post['modes'][0]['crossLengthRawLogitMax'])} on Metal and {f(post['modes'][1]['crossLengthRawLogitMax'])} in the sequential reference, above the unchanged 0.0001 limit. Same-length different-prior, split reset, and independent step/state checks were zero. The evidence points to shape/weight-sensitive numerical accumulation, while exact root cause remains open. The 0.02 full/step limit is not used to waive this strict failure.

New complete root suites: {len(root_full)} runs, {sum(x['exitCode']!=0 for x in root_full)} failures. Targeted depth equivalence: {len(root_target)} runs, {sum(x['exitCode']!=0 for x in root_target)} failures. R4 already recorded one pass, one complete-suite failure at max logit difference 0.00020861626 against 0.0001, then a targeted pass. The unseeded test remains classified **FAIL** for stability even if a focused run passes. Full logs and exact exits are retained.

## Final commands

| Command label | Exit code |
|---|---:|
{command_table}

## Preservation and limits

Integrity recheck: {integrity_text} pre-existing checkpoint digests matched; R1–R4 artifacts were unchanged. Peak RSS, Metal allocation, worker/wrapper wall time, supervised exposure, and throughput are in `performance_overhead.json`. System memory pressure was sampled once during the audit, not during every run. Concurrent SwiftState notification stress, full numerical gradient tensor differences, and paired historical executable evaluation remain unmeasured. See `failure_register.md` and `reproducibility.md` before any repair or R5 decision.
'''

turkish=f'''# PFRealTime — Entegrasyon Regresyon Denetimi

Resmî Phase 29 durumu: **BLOCKED**. Phase 29A-R5 başlatılmadı. Denetim yalnızca araştırma yürütülebilirleri, doğrulanmış checkpoint kopyaları ve salt okunur tarihsel kaynak arşivleriyle yapıldı. Üretim sinir ağı kaynakları, optimizer uygulamaları, mevcut checkpoint’ler ve R1–R4 kanıtları değiştirilmedi.

## Karar

{turkish_table}

Ölçülen güncel kaynak yürütümünde entegrasyona özgü bir sinir ağı çıkarım regresyonu bulunmadı. Önceden var olan 332 checkpoint özeti ve R1–R4 kanıtları korundu. Katı farklı uzunluk sıfırlama testi, eksik tam durum geri yüklemesi, tarihsel yürütülebilir karşılaştırma ve kararsız kök test nedeniyle denetimin genel kararı **BLOCKED**. Bu bulgular iki dış kütüphaneden birinin kusurlu olduğunu göstermiyor.

## Bağımlılıklar ve tarihsel kaynak

Kök sinir ağı paketi MLX-Swift 0.31.6 kullanıyor; SwiftState veya SwiftCryptEngine içe aktarmıyor. Ayrı `Integrations/PFControlPlane` paketinde SwiftState yaşam döngüsünü, vendored SwiftCryptEngine checkpoint SHA-256 doğrulamasını yürütüyor. Entegrasyon öncesi ile depo-QA commit’i arasında yalnızca üç CLI/eğitim verisi dosyası değişti. Depo-QA ile entegrasyon arasında V3 yükleme koruması ve kontrol düzlemi eklendi; V3 ileri/geri yayılım kaynağı değişmedi. Güncel kök sinir ağı kaynağı entegrasyon arşiviyle aynı.

Tarihsel arşivler alındı. Eski kaynak için ayrı geçici derleme SwiftPM’nin örtük Git bağımlılık klonlamasını başlatınca, “Git işlemi yok” kısıtı için derleme ve alt süreci durduruldu. Repo dalı veya commit durumu değiştirilmedi. Aynı checkpoint ile tarihsel yürütülebilir karşılaştırma bu nedenle **INCONCLUSIVE**. Farklı ağırlıklarla eğitilmiş tarihsel checkpoint’ler yazılım regresyonu çifti sayılamaz.

## Dört kol ve nötr süreç kontrolü

Üç sabit tohum (290501, 290502, 290503), önceden kaydedilmiş 100 örneklik bant, batch 1, 64 token, aynı hedef maskesi, aynı FP32 V3 başlangıç checkpoint’i ve optimizer durumu, 1e-4 öğrenme oranı, 1 gradyan kırpması ve kapalı TF32 kullanıldı. A doğrudan, W bağımlılıksız süreç sarmalayıcısıyla, B canlı SwiftState ile, C yalnız SwiftCryptEngine doğrulamasıyla, D mevcut PFControlPlane ile ayrı süreçlerde çalıştı. Bütün kollarda sinir ağı ve Metal işlemleri aynıydı. Bandın ilk tokenı 256 numaralı `pad` tokenıdır; gerçek belge sıfırlama tokenı 258’dir. Durum her örnekte `isDocumentStart=true` ile sıfırlandı. İlk betikteki “reset” değişken adı hatalıydı.

Üç tohum ve tüm promptlarda A/W/B/C/D’nin ham tam ve artımlı logitleri, durum karşılaştırmaları ve üretilen baytları **birebir aynıydı**. Kollar arası en büyük ham logit farkı 0. Tek bir kolun tam/artımlı farkı en çok {f(inf['maxFullStepDifference'])}; değişmeyen 0.02 sınırının altında. Aynı uzunluktaki gelecek önek sızıntısı 0’dı.

Eğitim 70 aynı tensor ve aynı optimizer momentlerinden başladı. Örnek kimlikleri, maskeler ve optimizer adımları eşleşti. İlk fark 1. adımda embedding gradyanı özetinde görüldü; kayıp aynıydı. Aynı A kolunun bağımsız tekrarlarında da gradyan ve parametre farkları oluştu. 100. adımda en büyük kollar arası kayıp farkı {f(train['runtimeComparison']['variationComparison']['100']['maxCrossArmLossDifference'])}, ölçülen A tekrarı farkı {f(train['runtimeComparison']['variationComparison']['100']['maxSameArmLossDifference'])}. Üç tohumda kütüphaneye özgü tutarlı bir sapma yok. Tam gradyan dizileri saklanmadığından tensor başına sayısal gradyan hata sınırı ölçülemedi; grup L2 farkları ve özetler `gradient_equivalence.json` içinde.

## Checkpoint, SHA-256 ve kesinti

Geçerli V3 kopyasında 70/70 tensor ({load['validCheckpoint']['parameterCount']:,} parametre) tam eşleşti; tensor başına maksimum ve ortalama fark 0. Optimizer moment baytları eşleşti. Bozuk ağırlık kopyası parametre mutasyonu olmadan reddedildi. Kaynak metadata adımı 176882, optimizer adımı 130282: bu fark entegrasyon öncesinden geliyor. V3 yükleyicisi recurrent durumu geri yüklemiyor; kaynakta scheduler dosyası yok. Atılabilir kopyalarda eksik shape girdisi bir parametreyi rastgele bırakabildi, eksik optimizer momenti ise başarılı olarak kabul edildi. Bu eksikliklerin dış kütüphanelerden kaynaklandığı gösterilmedi.

SHA-256 için {sha_count} sınır/dosya olayı Apple CryptoKit, vendored tek seferlik ve akış SHA-256, uygun yerde macOS `shasum` ile eşleşti. Doğrulama dosyaları değiştirmedi. Eski V3 şeması bozuk ağırlığı reddederken optimizer ve recurrent içeriğini yalnız dosya varlığıyla denetliyor; yeni schema-29 manifesti optimizer bozulmasını reddediyor.

Canlı B eğitimine 8. adımda SIGINT, D eğitimine 9. adımda SIGTERM gönderildi. İkisi araştırma checkpoint’i kaydetti, `stopped` durumuna geçti ve ayrı süreçte 100. adıma devam etti. 50+50 deneyi beş süreç kolu ve üç tohumda yürütüldü. Araştırma yürütücüsü ağırlık, optimizer ve bant konumunu geri yükledi; Metal eğitimindeki değişkenlik nedeniyle kesintisiz ve devam eden çıkışlar bit düzeyinde aynı değildi. Üretim V3 devam yolu recurrent durum ve veri scheduler’ını geri yüklemediği için tam durum kararı **FAIL**.

## Veri müdahalesi ve dil performansı

Sabit A yürütümü ve aynı V3 başlangıcıyla, 100 adımlık yüzde 50 depo-QA tanı bandı genel dil test BPB’sini yalnız genel dil eğitimine göre üç tohumda ortalama {f(data['pairedSummary']['repositoryMinusGeneralTestBPB']['mean'])} artırdı. Eşleşmiş depo dışı QA bandı da {f(data['pairedSummary']['nonRepositoryMinusGeneralTestBPB']['mean'])} artırdı; depoya özgü ek fark {f(data['pairedSummary']['repositoryMinusNonRepositoryTestBPB']['mean'])}. Depo-QA doğrulama NLL’si {f(-data['pairedSummary']['repositoryMinusGeneralQAValidationNLL']['mean'])} iyileşti. Ortalama test BPB: genel dil {f(mean('general','testBPB'))}, depo QA {f(mean('repositoryQA','testBPB'))}, depo dışı QA {f(mean('nonRepositoryQA','testBPB'))}. İngilizce/Türkçe ölçümler ve bağımsız üretim çıktıları veri artefaktında.

Bu **tanısal veri dağılımı etkisidir**. Bant soru ve yanıtları 29 bayta kesiyor; yüzde 50 oranı tarihsel eğitim programını temsil etmiyor. Bu deney tarihsel R3 dil kaybını depo QA’ya atfetmeye yetmez; tarihsel nedensellik **INCONCLUSIVE**. Eski ve yeni eğitim checkpoint’lerinin ağırlık ve adımları da farklıdır.

## Sayısal sıfırlama ve test kararlılığı

Entegrasyon öncesi V3 ağırlıklarında farklı uzunluk sıfırlama farkı {f(pre['modes'][0]['crossLengthRawLogitMax'])}; depo-QA sonrası ağırlıklarda Metal için {f(post['modes'][0]['crossLengthRawLogitMax'])}, sıralı referans için {f(post['modes'][1]['crossLengthRawLogitMax'])}. Son ikisi değişmeyen 0.0001 sınırını aşıyor. Aynı uzunluk farklı önceki içerik, bölünmüş sıfırlama ve bağımsız adım/durum farkları sıfır. Tutulan örnekler arası durum sızıntısı görülmedi; kesin sayısal kök neden açık. 0.02 tam/artımlı toleransı bu katı testi geçersiz kılmak için kullanılmadı.

Yeni tam kök takım koşuları: {len(root_full)}, başarısız: {sum(x['exitCode']!=0 for x in root_full)}. Odaklı derinlik eşdeğerliği koşuları: {len(root_target)}, başarısız: {sum(x['exitCode']!=0 for x in root_target)}. R4’te tam takım bir kez geçip bir kez 0.0001 sınırına karşı 0.00020861626 farkla kalmış, ardından odaklı koşu geçmişti. Test tohumlanmadığı ve eski hata çözülmediği için kararlılık **FAIL**.

## Son komutlar

| Komut etiketi | Çıkış kodu |
|---|---:|
{command_table}

## Koruma ve sınırlar

{integrity_text} eski checkpoint özeti eşleşti; R1–R4 kanıtları değişmedi. Tepe RSS, Metal bellek, süre, eğitim maruziyeti ve hız `performance_overhead.json` içinde. Sistem bellek basıncı her koşuda değil, denetim sırasında bir kez örneklendi. Eşzamanlı SwiftState bildirim stresi, tam sayısal gradyan tensor farkları ve eşleşmiş tarihsel yürütülebilir değerlendirme ölçülmedi. Herhangi bir onarım veya R5 kararı öncesinde `failure_register.md` ve `reproducibility.md` incelenmelidir.
'''

for language,content in [('en',english),('tr',turkish)]:
    output=root/'Docs'/language/'INTEGRATION_REGRESSION_AUDIT.md'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(content)
    print(output)
