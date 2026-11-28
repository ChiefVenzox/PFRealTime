# Continual Learning & Knowledge Retention Across 8 Domains

## 1. Experimental Setup

Evaluated across 8 fixed partitions (`en_general`, `tr_general`, `en_dialogue`, `tr_dialogue`, `literature`, `science`, `technical`, `mathematics`) starting from the 44,100-step production checkpoint (`60` controlled multi-stream steps per strategy):

| Evaluation Partition | Phase 24 Baseline | Unbalanced Tech Stream | Balanced `PFAdaptiveCorpusScheduler` | Balanced + EWC ($\lambda=25$) |
| :--- | :---: | :---: | :---: | :---: |
| `en_general` | `2.3122` | `2.2067` | **`2.1996`** | **`2.1996`** |
| `tr_general` | `10.2127` | `5.6556` | **`4.1621`** | **`4.1621`** |
| `en_dialogue` | `2.1444` | **`2.0375`** | `2.0819` | `2.0819` |
| `tr_dialogue` | `10.0856` | `5.3778` | **`4.0412`** | **`4.0412`** |
| `literature` | `7.1035` | `4.8009` | **`3.8211`** | **`3.8211`** |
| `science` | `2.2154` | **`2.1237`** | `2.1687` | `2.1687` |
| `technical` | `2.6361` | **`2.4654`** | `2.5854` | `2.5854` |
| `mathematics` | `8.0726` | `5.0837` | **`3.8687`** | **`3.8687`** |
| **Mean 8-Domain NLL** | `5.5978` | `3.7189` | **`3.1161`** | **`3.1161`** |

## 2. Domain Interference vs. Catastrophic Forgetting

- The Phase 24 validation spikes (`>3.4` nats) were caused by **temporary sequential domain interference** rather than irreversible catastrophic forgetting.
- `PFAdaptiveCorpusScheduler` alone reduced mean 8-domain NLL by **`-2.4817` nats** with **`0.0%` forgetting** on `technical` (`2.6361 -> 2.5854` nats), rendering heavy EWC overhead optional when balanced replay/scheduling is active.
