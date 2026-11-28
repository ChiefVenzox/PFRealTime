# Independent Natural Language Corpus Provenance Report

## 1. Corpus Architecture & Design Principles

To overcome the memorization vulnerability identified in synthetic corpora, Phase 13 introduces an independently authored, multi-domain natural language corpus. The corpus balances Turkish and English expository, philosophical, linguistic, historical, and scientific prose.

### Structural Requirements:
- **Strict Disjointness**: The training corpora (`natural_corpus_1mb.txt` and `natural_corpus_10mb.txt`) and the locked evaluation corpus (`natural_test_locked.txt`) share zero common documents, topics, or structural templates.
- **Document Boundary Encapsulation**: Each document is explicitly bounded by metadata tags:
  ```xml
  <|doc id="doc_X" domain="epistemology"|>
  [Prose content...]
  </|doc|>
  ```
- **Byte-Level Integrity**: All texts are encoded in 100% valid UTF-8 byte streams with zero truncation artifacts.

---

## 2. Quantitative Corpus Provenance & Cryptographic Hashes

| Corpus File | Size (Bytes) | Target Minimum | Document Count | Domain Balance | SHA-256 Fingerprint |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Datasets/natural_corpus_1mb.txt` | 1,048,583 | 1,048,576 B | 1,672 | 50% TR / 50% EN | `b9f60ffbd29c6d4fc12f40e55eb72622bf28aef6158a7496de58aba0f08f2974` |
| `Datasets/natural_corpus_10mb.txt` | 10,485,969 | 10,485,760 B | 16,696 | 50% TR / 50% EN | `1edd526c085de8896d98f8471f05cdbdb25a6a09567fd07e3bd3c0546a9c6833` |
| `Datasets/natural_test_locked.txt` | 102,723 | 102,400 B | 235 | 50% TR / 50% EN (Exclusive) | `82317dab1f0aa636f0bb4caeb10aac25ba16792bf3984216dd77e8bd07c727ed` |

---

## 3. Thematic Domain Distribution

### Training Corpora Domains:
1. **Turkish Philosophy & Epistemology**: Epistemological frameworks of Kant, Averroes, Plato, Spinoza; rational intuition, moral imperatives, and dialectical synthesis.
2. **Turkish Linguistics & Morphology**: Agglutinative derivation, vowel harmony phonology, semantic evolution of lexical roots, and syntactic hierarchy.
3. **Computer Architecture & Systems**: Unified memory coherence, Metal GPU low-level execution pipelines, SIMD vectorization, and cache locality.
4. **Theoretical Physics**: Quantum superposition, general relativity spacetime curvature, statistical thermodynamics, and stellar nucleosynthesis.
5. **Civilization & History**: Archaeological insights from Göbeklitepe, Hittite treaties, Seljuk monumental architecture, and Mediterranean maritime history.
6. **Molecular Biology**: Cellular membrane transport, DNA excision repair mechanisms, light-dependent photosynthesis, and enzymatic kinetics.
7. **Cognitive Science & Philosophy of Mind**: Computational functionalism, hard problem of consciousness, intentionality, and phenomenal qualia.
8. **Distributed Systems & Concurrency**: Byzantine fault tolerance, log-structured storage engines, Paxos consensus, and vector clocks.
9. **Applied Mathematics**: Stochastic differential equations, Shannon entropy, matrix manifold geometry, and convex optimization duality.
10. **Scientific Methodology**: Falsification protocols, error propagation, double-blind cohorts, and empirical replication standards.

### Locked Evaluation Benchmark Domains (Exclusively Isolated):
- **Turkish Historical Travelogues**: Excerpts analyzing the 17th-century travels and ethnographic documentation of Evliya Çelebi.
- **History of Medicine**: Analysis of Avicenna's *The Canon of Medicine* (*el-Kanun fi't-Tıbb*), clinical taxonomies, and prophylactic medicine.
- **Ancient Maritime Commerce**: Mediterranean amphora transport routes and underwater nautical archaeology.
- **Eurasian Steppe Metallurgy**: Nomad kurgan artifacts and zoomorphic metalwork.
- **Polar Exploration Chronicles**: Navigational logs and meteorological recordings from early 20th-century polar expeditions (Shackleton, Amundsen).
- **Quantum Cryptography**: Information-theoretic security of the BB84 protocol and quantum perturbation principles.
- **Deep-Sea Hydrothermal Ecosystems**: Chemosynthetic extremophiles along mid-ocean ridges.
- **Lattice-Based Cryptography**: Shortest Vector Problems and post-quantum algebraic constructions.
- **Astronomical Navigation**: Celestial navigation using marine chronometers and sextants.
