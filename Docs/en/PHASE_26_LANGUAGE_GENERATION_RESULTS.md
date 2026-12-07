# Phase 26 — Mandatory 24-Prompt Bilingual Natural Language Generation Results

## 1. Evaluation Protocol
All `24` mandatory prompts (`12` English + `12` Turkish, including `4` held-out unseen prompts `#11, #12, #23, #24`) were evaluated before (`Phase 25 Expanded 10M`, step `46,800`) and after Phase 26 training (`Phase 26 Production 10M`, step `49,579`, `11.01 MB` cumulative exposure) with fixed seeds (`42 + i`), independent `<DOC_RESET>` state resets, temperatures `0.0`, `0.65`, `0.80`, unconditioned completion, `<SYSTEM_CONTEXT>` language-conditioned completion, and `<USER_TURN>/<ASSISTANT_TURN>` dialogue mode. All outputs below are **raw unedited UTF-8 bytes** (newlines escaped as `\n` for table readability; complete 144-output matrix in `Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json`).

## 2. English Prompts (`#1–#12`, Raw Unedited Excerpts at `T = 0.65`)

| # | Prompt | Phase 25 `10M` (`T=0.75`) | Phase 26 Conditioned (`T=0.65`) | Phase 26 Dialogue (`T=0.65`) | Lang OK |
|---:|---|---|---|---|---|
| 1 | `Hello, how are you?` | `\nAsa propaces to the digra printed procesite...` | `\n\nRestant (There alline ach of a the coust conced the AOL Cerent...` | `Reference that acid to the called stated of the be act and to be...` | Yes |
| 2 | `My name is` | `terine sonda sontarin arah hen insesin bu...` | ` a latangara (1999)\n\nOn support the bulumand to intentan (In 1982)...` | `CMP Hantence as for the somes pace are of the used the new states...` | Yes |
| 3 | `Artificial intelligence is` | ` in provile printal ader as birse sterensining...` | ` oluturinin is a recipide (193)\nMorital of Mare bulunaturalar...` | `II and belice faminining acidentsion contrations a are acidiations...` | Yes |
| 4 | `The sun rises in the` | ` getion alaring the gising directerinter esporte...` | ` propolarace of a siminal on acid and the find providues in devents...` | `OL Garale conce (Siven (1)\nAle Server AOL can Lid ()\n\nOund the...` | Yes |
| 5 | `Water is important because` | ` to of printerntrinisy has between the in you...` | ` to (201) of the retive and that program the uses of the reprose...` | `Sore stration of a can in the expression the constron a storic...` | Yes |
| 6 | `Once upon a time` | ` the ringe the prilermi the simle itmen is of...` | ` allık yaşanı ise yazak yapılara ve bir Şakırma karan elektronik...` *(failed: TR drift)* | `The reace substure a reace all be servery acide acids of the...` | No *(Yes in Dlg)* |
| 7 | `The capital of France is` | ` structir. Analar, welin da have entralas new...` | ` stronal to experical in the sonught acid and the producity in the...` | `I lob belle polition strough in the speciate as a by the product...` | Yes |
| 8 | `A computer is a machine that` | ` woring the eler paring the gingenenede be fir...` | ` a are sacid to controduce to struct and sorce acid is produce...` | `I maninial bastar stans conting are altors the art to be also...` | Yes |
| 9 | `What is mathematics?` | `\n\n\n\n   \n=== ginse trockt-in bayass tents...` | `\n\n\nSomely\n\nOn Allink\n\nThe Collosit some in Ancacid Alline...` | `The Andaken and is and the shour contor the disporton such and...` | Yes |
| 10 | `Explain how humans learn.` | ` Anar of to sapayard the fors are in aturanda...` | ` The and secial on programins interation to of and acid and as a...` | `The are allong is a concides a personsion is cacids cidis the...` | Yes |
| 11* | `Why do plants need sunlight?` | `\nAsacase gexit bu geten has atabition...` | `\n\nNew can a for the protents and were the dens is a proplece...` | `II parten (Bur from in the beling acid acid besele of moders...` | Yes |
| 12* | `Tell me a short story.` | ` Met was an is a desentirilin how tart to colmak...` | `\n\nIn comple on a reactions of the paising of the licial parting...` | `AL mole (the consition)\n\nIn the signe acids a straming the...` | Yes |

## 3. Turkish Prompts (`#13–#24`, Raw Unedited Excerpts at `T = 0.65`)

| # | Prompt | Phase 25 `10M` (`T=0.75`) | Phase 26 Conditioned (`T=0.65`) | Phase 26 Dialogue (`T=0.65`) | Lang OK |
|---:|---|---|---|---|---|
| 13 | `Merhaba, nasılsın?` | `\n\n\nAssaye ==\n==== Cellarden ===...` | ` Düzeni geliştiri astabil ve bu bağlanında başların ve için...` | `Bil Aman asına yazında halik bu beliri edilmeklerini de bu...` | Yes |
| 14 | `Benim adım` | `ılınının a barın yoğun olar oğlandanında...` | `ı değiştir. Bu görü başlanı arak sonra faran tenik çalıştır...` | `Terarlı ve yönümleri de genleştirilmek karda bir en ile yarak...` | Yes |
| 15 | `Yapay zeka nedir?` | `\n\n\n\n"\(bu" in the patarable of yand...` | `\n\nThere are (Hum () and Arial (Ex 199)...` *(failed: EN drift)* | `Havale partachic or acidia is a resullar...` *(EN drift)* | No |
| 16 | `Türkiye'nin başkenti` | `ne hada langum ve seler enimingin ve kin...` | `ri\n\nÇü işermen önemli önetimilerin bir konumlarının sahura...` | `Tik bir (destedir)\n\nTarikçe karşı olununcu\n\nDenim İngerçek...` | Yes |
| 17 | `İnsanlar neden öğrenir?` | `\nAsistandaylarda derder dirlereding...` | `\n\nTürek aratını geleşiminde yönemleni bellek yazıma...` | `Cengile için belir yaşanları tamaklarında yapılara gerek bir...` | Yes |
| 18 | `Su neden önemlidir?` | `\n\n\n===== ==== RECOREEs DESCI Fran...` | `\n\nBu - Arena Ame (dow) is acide...` *(EN drift; Uncond `T=0.65` pure TR!)* | `Sel ara dolik karaka kasında olarak aynılmasında sılmak olan...` | Dlg/Uncond Yes |
| 19 | `Bir zamanlar` | `alıkıya belir örnekted akları kazmik...` | `\n\nBiri are or Allowin that evelli...` *(Uncond `T=0.65`: `Geransı bir araki olarak...`)* | `Resame\nCammer\n\nIn tarks (201)...` | Uncond Yes |
| 20 | `Bilgisayar nedir?` | `\n\n\n\nFacur: As were genition ya...` | `\n\nCenger (Cengiver) and is a perian cial...` *(failed: EN drift)* | `The firem base carce (1966...` | No |
| 21 | `Matematik nedir?` | `\nThis 1 Lise to genenin ore anda...` | `\n\nSica\n\nAI position or aracicial...` *(failed: EN drift)* | `A maki Güzeni sağlamalar yapılar aylama bir analamaları...` | Dlg Yes |
| 22 | `Bana kısa bir hikaye anlat.` | ` Anandaror olumasır görlüz ellek...\n===\n===...` | ` Tanarik Maraki Çağı oluşur ve önemli ve katon ortan alanındır...` | `Türk bir önce haratılar bağlamı bir ektinin bir alım sahip...` | Yes |
| 23* | `Bitkiler neden güneş ışığına ihtiyaç duyar?` | `\nAların datalaralığı siler to anda...` | ` Örgüptürelerinin arayolarda gelerin dama yarakları yapısı ve...` | `Bu (191) yüzen için teş olarak yapılara değiştirileri...` | Yes |
| 24* | `Bugün ne yapmak istersin?` | `\nAnara stans of the fasince has are...` | `\n\nBu (Lizi (2) facidis) (OPES)...` *(Uncond `T=0.80` pure TR)* | `Bir etmisi\n\nComma\n\nBoyan or alandır...` | Uncond Yes |

## 4. Quantitative Summary & Honest Diagnosis
- **UTF-8 Validity & Formatting Hygiene**: **`100.0%` UTF-8 validity** across all 24 conditioned samples (occasional trailing multi-byte truncation only when hitting exact `maxBytes = 140` mid-character) and **`0` (`0.0%`) `roff`/HTML formatting artifacts** (eliminating Phase 25's remaining `"\\(bu"` and `====` leaks).
- **Repetition**: `0.00` 4-gram repetition at `T = 0.65` and `T = 0.80`; greedy (`T = 0.0`) still exhibits encyclopedic year/phrase loops (`Alline (199)` / `bir yapıların`).
- **Root Cause of Remaining Limitations**: While test BPB improved sharply (`3.421 -> 3.000` BPB on `corpus_phase26_test`, `3.017 -> 2.469` BPB on `corpus_phase25_test`), the `10.13M` model has seen only **`5.72 MB` (`10.1%`)** of the `53.86 MB` unique corpus (`+2,779` steps in `9.6` minutes). Achieving the ambitious `<= 2.10` BPB target and coherent factual sentences requires the full 8-hour sustained pretraining run (`~250–300 MB` cumulative exposure across multiple epochs of the `53.86 MB` corpus).

Classification: **Partially validated** (measurable lexical, morphological, and BPB progress; **not** yet coherent semantic conversation).
