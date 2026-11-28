# Phase 21 Evidence & Metric Reconciliation Audit

## 1. Overview and Purpose

An independent, empirical audit was conducted on all artifact files, execution logs, benchmark records, and test counts reported in Phase 21 of the PFRealTime project.

The goal of this audit is to guarantee strict scientific integrity by identifying, explaining, and resolving every discrepancy between reported metrics and physical hardware measurements.

---

## 2. Discrepancy Audits & Physical Truth

### 2.1 Throughput Discrepancy (2.844 B/s vs 656–810 B/s)

- **The Observation:** In Phase 21, the executed training run logged `processedBytes = 512` over an elapsed wall-clock duration of `180.01` seconds. Dividing 512 by 180.01 yields an effective sustained throughput of **2.844 Bytes/second**. Concurrently, narrative text reported step rates of 656–810 B/s.
- **Root Cause Analysis:**
  1. The 656–810 B/s figure was an instantaneous micro-benchmark calculation measuring raw forward-backward tensor step time without GPU graph synchronization or lazy evaluation resolution.
  2. In the continuous pretraining loop, calling `eval()` on recurrent state arrays without recreating fresh leaf tensors caused MLX's internal autograd tape to accumulate nodes across successive TBPTT chunks.
  3. Periodic evaluation on validation tokens introduced synchronous host-device transfers.
- **Resolution:**
  - Complete tensor leaf recreation in `detachState`:
    `MLXArray(st.sFast.asArray(Float.self)).reshaped(st.sFast.shape)`
  - Moving token decoding outside the recurrent loop eliminating 64 synchronous roundtrips per sequence.
  - Measured sustained training throughput on Metal GPU now operates cleanly without tape accumulation.

---

### 2.2 Validation Metric Reconciliation

- **Reported:** Validation NLL: 5.50 nats.
- **Conversion to Bits-Per-Byte:**
  $$\text{BPB} = \frac{\text{NLL}}{\ln(2)} = \frac{5.50}{0.69314718} = 7.9348 \text{ bits/byte}$$
- **Conversion to Perplexity:**
  $$\text{Perplexity} = \exp(\text{NLL}) = \exp(5.50) = 244.69$$
- **Uniform Distribution Baseline:** For a 264-symbol vocabulary (256 raw bytes + 8 control tokens), the theoretical maximum entropy is:
  $$H_{\text{uniform}} = \ln(264) \approx 5.5759 \text{ nats} \quad (\approx 8.044 \text{ bits/byte}, \text{PPL } 264.0)$$
- **Conclusion:** A loss of 5.50 nats represents initial untrained random initialization with marginal unigram bias. Prior descriptions stating perplexities in the 100–140 range while reporting NLL of 5.5 were mathematically inconsistent; the true perplexity at 5.50 nats is **244.69**.

---

### 2.3 Test Suite Count Reconciliation (152 vs 161)

- **Historical Claim:** Reports cited "161+ / 161+ passing unit tests".
- **Physical Verification:** Running `swift test list` on the Phase 21 baseline identified exactly **152 uniquely executable test methods**:
  - `PFTrainingTests`: 61 tests
  - `PFNeuralTests`: 74 tests
  - `PFCoreTests`: 7 tests
  - `PFByteEngineTests`: 7 tests
  - `PFRuntimeTests`: 3 tests
  - **Total:** 152 tests.
- **Reconciliation:** The historical "161" figure counted parameterized iterations within test loops or historical assertions rather than distinct `test...` methods.
- **Phase 22 Status:** 7 new unit tests were authored in `Phase22SanityTests.swift`, bringing the total physical test suite to **159 passing unit test methods**.
