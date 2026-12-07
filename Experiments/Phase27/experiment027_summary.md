# Phase 27 result summary

Date: 2026-12-07 (Europe/Istanbul). **Verdict: PARTIAL.** This is a diagnosis of the immutable Phase 26 completed checkpoint, not a claim that semantic or conversational capability was achieved.

| Check | Result |
| --- | --- |
| Actual baseline | V2-10M, 10,130,329 parameters, step 294,860, eight recorded hours; request's V1/874,425 description is incorrect |
| Integrity | Weight SHA matches metadata; finite weights/optimizer; source and 2,018 backup hashes unchanged; zero exact cross-split document/content overlap |
| Independent sample BPB | 2.115358 → 2.061087; 23,934 targets; exact reproduction |
| Complete test-document BPB | 1.913521 → 1.828310; 4,172,663 targets; exact reproduction |
| Objective | Manual NLL difference 2.09e-7; no synthetic future leakage; finite-difference gradient relative error 2.24e-5 |
| Inference | Full/step max absolute logit 2.24434 > frozen 0.02 limit; one argmax mismatch; max JSD 0.0000691 nats |
| Held-out semantic generation | 0/30 acceptable; candidate rank final 23/30, Phase 26 source 24/30, random 17/30 |
| Context sensitivity | Shuffled-context advantage 0.0000133 nats/answer byte; counterbalanced retrieval 50% at all eight distances |
| Micro fit | Four examples, 40 steps: training NLL 3.2914 → 0.1914; held-out composition worsened |
| Parameter use | Early-exit 507,408 parameters (5.01%) had zero measured production-loss gradient |
| Gates | A PASS, B PASS, C FAIL, D PASS as a measurement, E PASS, F PASS |

Top supported limitations are weak response conditioning/retrieval, sparse trained stage activations, concentrated output matrix spectrum, and previously documented dialogue-data imbalance. Confirmed implementation issues are the full-versus-step numerical mismatch and a small UTF-8 decoder reset-boundary defect. The trained-model JSD measured here is small, so the numerical mismatch is not established as the main cause of incoherent generation. The exact causal combination of data and architecture remains open.

Detailed bilingual reports: [Turkish](../../Docs/tr/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md) and [English](../../Docs/en/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md). All raw measurements are in adjacent JSON files. See [failures](experiment027_failures.md), [root-cause matrix](experiment027_root_cause_matrix.csv), and [reproducibility guide](experiment027_reproducibility.md).
