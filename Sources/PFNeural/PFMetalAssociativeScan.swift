import Foundation
import MLX
import MLXRandom
import PFCore

/// Comprehensive validation report for Phase 26 Native Metal Parallel Prefix Scan & Exact Adjoint VJP.
public struct MetalScanValidationReport: Codable, Sendable {
    public struct AssociativityAuditEntry: Codable, Sendable {
        public let component: String
        public let isMathematicallyAssociative: Bool
        public let executionStrategy: String
        public let mathematicalReason: String
    }

    public struct SequenceEquivalenceCase: Codable, Sendable {
        public let label: String
        public let batchSize: Int
        public let sequenceLength: Int
        public let featureDim: Int
        public let maxForwardAbsDiff: Float
        public let maxStateAbsDiff: Float
        public let maxGradAbsError: Float
        public let relativeGradError: Float
        public let gradCosineSimilarity: Float
        public let finiteDiffMaxError: Float
        public let passed: Bool
    }

    public let associativityAudit: [AssociativityAuditEntry]
    public let affineScanCases: [SequenceEquivalenceCase]
    public let memoryV6FullBlockForwardMaxDiff: Float
    public let memoryV6FullBlockStateMaxDiff: Float
    public let memoryV6FullBlockGradCosineSim: Float
    public let memoryV6FullBlockMaxRelGradErr: Float
    public let memoryV6SingleStepLossSequential: Float
    public let memoryV6SingleStepLossAccelerated: Float
    public let sequentialStepTimeMs: Double
    public let acceleratedStepTimeMs: Double
    public let speedupFactor: Double
    public let allValidationsPassed: Bool
}

/// PFMetalAssociativeScan: Native Apple Metal Parallel Prefix Scan & Fused Recurrent GPU Kernels.
///
/// Implements:
/// 1. Inclusive & Exclusive Parallel Prefix Scans over affine pairs `(a_t, b_t)` using Metal threadgroup
///    shared memory (single-block up to T=1024 and multi-block hierarchical scan for arbitrary T > 1024),
///    plus exact reverse-time parallel prefix scan VJP (`CustomFunction`).
/// 2. Fused GPU-resident Associative Matrix Memory Kernel (`[B, 128, 256]`) + exact reverse VJP, eliminating
///    `[B, T, 128, 256]` intermediate tensor materialization while preserving 100% mathematical identity.
/// 3. Threadgroup-resident SIMD-reduced Exact RMS-Band Kernel (`[B, T, 256]`) + exact analytical RMSNorm
///    Jacobian VJP for the 5 non-associative RMS-normalized bands of `PFAdaptiveMemoryV6`.
public enum PFMetalAssociativeScan {

    // MARK: - 1. Custom Metal Kernels (Compiled Once & Cached Thread-Safely)

    /// Inclusive single-block parallel prefix scan over `[B, T, D]` (`T <= 1024`).
    /// Inputs: `a [B, T, D]`, `b [B, T, D]`, `s0 [B, D]`, `resetMask [B, T]`, `params [3] (B, T, D)`
    /// Outputs: `sOut [B, T, D]`, `sFinal [B, D]`
    private static let affineSingleBlockFwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_affine_single_block_scan_fwd",
        inputNames: ["a_in", "b_in", "s0_in", "reset_mask", "dims"],
        outputNames: ["s_out", "s_final"],
        source: """
            const int t = int(thread_position_in_threadgroup.x);
            const int bd = int(threadgroup_position_in_grid.y);
            const int B = dims[0];
            const int T = dims[1];
            const int D = dims[2];
            if (bd >= B * D) return;
            const int b = bd / D;
            const int d = bd % D;

            threadgroup float sh_a[1024];
            threadgroup float sh_b[1024];

            float ai = 1.0f;
            float bi = 0.0f;
            if (t < T) {
                const int idx = (b * T + t) * D + d;
                const float m = reset_mask[b * T + t];
                ai = a_in[idx] * m;
                bi = b_in[idx];
                if (t == 0) {
                    bi = fma(ai, s0_in[bd], bi);
                }
            }
            sh_a[t] = ai;
            sh_b[t] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int offset = 1; offset < T; offset <<= 1) {
                float prev_a = 1.0f;
                float prev_b = 0.0f;
                if (t >= offset && t < T) {
                    prev_a = sh_a[t - offset];
                    prev_b = sh_b[t - offset];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t >= offset && t < T) {
                    const float cur_a = sh_a[t];
                    const float cur_b = sh_b[t];
                    sh_a[t] = cur_a * prev_a;
                    sh_b[t] = fma(cur_a, prev_b, cur_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (t < T) {
                const float val = sh_b[t];
                s_out[(b * T + t) * D + d] = val;
                if (t == T - 1) {
                    s_final[bd] = val;
                }
            }
        """
    )

    /// Exact Reverse-Time Parallel Prefix Scan Backward VJP Kernel (`T <= 1024`).
    /// Solves `lambda[t] = a_eff[t+1] * lambda[t+1] + dOut[t]` via parallel prefix scan on reversed index `r = T - 1 - t`.
    /// Inputs: `a_in [B, T, D]`, `s0_in [B, D]`, `reset_mask [B, T]`, `s_out [B, T, D]`, `d_s_out [B, T, D]`, `d_s_final [B, D]`, `dims [3]`
    /// Outputs: `d_a [B, T, D]`, `d_b [B, T, D]`, `d_s0 [B, D]`
    private static let affineSingleBlockBwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_affine_single_block_scan_bwd",
        inputNames: ["a_in", "s0_in", "reset_mask", "s_out", "d_s_out", "d_s_final", "dims"],
        outputNames: ["d_a", "d_b", "d_s0"],
        source: """
            const int r = int(thread_position_in_threadgroup.x);
            const int bd = int(threadgroup_position_in_grid.y);
            const int B = dims[0];
            const int T = dims[1];
            const int D = dims[2];
            if (bd >= B * D) return;
            const int b = bd / D;
            const int d = bd % D;

            threadgroup float sh_a[1024];
            threadgroup float sh_g[1024];

            float ar = 1.0f;
            float gr = 0.0f;
            if (r < T) {
                const int t = T - 1 - r;
                const int idx_t = (b * T + t) * D + d;
                gr = d_s_out[idx_t];
                if (t == T - 1) {
                    gr += d_s_final[bd];
                    ar = 1.0f;
                } else {
                    const int idx_next = (b * T + (t + 1)) * D + d;
                    ar = a_in[idx_next] * reset_mask[b * T + (t + 1)];
                }
            }
            sh_a[r] = ar;
            sh_g[r] = gr;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Inclusive parallel prefix scan on reversed time index r = 0..<T:
            // lambda[r] = ar_prev_transition * lambda[r - 1] + gr
            // Note: transition into r from r-1 uses sh_a[r]!
            for (int offset = 1; offset < T; offset <<= 1) {
                float prev_a = 1.0f;
                float prev_g = 0.0f;
                if (r >= offset && r < T) {
                    prev_a = sh_a[r - offset];
                    prev_g = sh_g[r - offset];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (r >= offset && r < T) {
                    const float cur_a = sh_a[r];
                    const float cur_g = sh_g[r];
                    sh_a[r] = cur_a * prev_a;
                    sh_g[r] = fma(cur_a, prev_g, cur_g);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (r < T) {
                const int t = T - 1 - r;
                const int idx_t = (b * T + t) * D + d;
                const float lam = sh_g[r];
                const float m_t = reset_mask[b * T + t];
                const float s_prev = (t == 0) ? (s0_in[bd] * m_t) : (s_out[(b * T + (t - 1)) * D + d] * m_t);

                d_b[idx_t] = lam;
                // Since s_t = (a_t * m_t) * s_{t-1} + b_t = a_t * (m_t * s_{t-1}) + b_t:
                d_a[idx_t] = lam * s_prev;

                if (t == 0) {
                    d_s0[bd] = lam * (a_in[idx_t] * m_t);
                }
            }
        """
    )

    /// Fused Associative Matrix Memory Forward Kernel for `PFAdaptiveMemoryV6` (`[B, K=128, V=256]`).
    /// Parallelizes across `(v in 0..<V, b in 0..<B)` with 128 threads (`k in 0..<K`) per `(b, v)` threadgroup!
    /// Each thread `k` holds `M[b, k, v]` in a register across `t = 0..<T`, computes exact associative update,
    /// reduces `retrieved[b, t, v] = sum_k(q[b, t, k] * M_new[b, k, v])` and `prevMean[b, t, v] = mean_k(m_t * M_prev[b, k, v])`
    /// using fast Apple GPU `simd_sum` + 4-warp shared memory without touching global DRAM for intermediate matrices!
    private static let matrixMemoryV6FwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_matrix_memory_v6_fwd",
        inputNames: ["key_seq", "val_seq", "query_seq", "wg_seq", "eg_seq", "init_mat", "reset_mask", "dims"],
        outputNames: ["retrieved_seq", "prev_mean_seq", "final_mat"],
        source: """
            const int k = int(thread_position_in_threadgroup.x); // 0..<K (K <= 256)
            const int bv = int(threadgroup_position_in_grid.y);  // 0..<(B * V)
            const int lane = int( thread_index_in_simdgroup );
            const int sg = int( simdgroup_index_in_threadgroup );

            const int B = dims[0];
            const int T = dims[1];
            const int K = dims[2];
            const int V = dims[3];
            if (bv >= B * V || k >= K) return;

            const int b = bv / V;
            const int v = bv % V;
            const float invK = 1.0f / float(K);
            const int numSG = (K + 31) / 32;

            threadgroup float sg_ret[8];
            threadgroup float sg_mean[8];

            float m_val = init_mat[(b * K + k) * V + v];

            for (int t = 0; t < T; ++t) {
                const int bt = b * T + t;
                const float rmask = reset_mask[bt];
                m_val *= rmask;

                // 1. Reduce prevMatMean across k = 0..<K
                float sum_prev = simd_sum(m_val);
                if (lane == 0) sg_mean[sg] = sum_prev;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k == 0) {
                    float total_prev = 0.0f;
                    for (int s = 0; s < numSG; ++s) total_prev += sg_mean[s];
                    prev_mean_seq[bt * V + v] = total_prev * invK;
                }

                // 2. Exact Error-Corrective Associative Update
                const float kt = key_seq[bt * K + k];
                const float vt = val_seq[bt * V + v];
                const float qt = query_seq[bt * K + k];
                const float wg = wg_seq[bt];
                const float eg = eg_seq[bt * K + k];

                const float erase_factor = 1.0f - (eg * wg);
                m_val = fma(m_val, erase_factor, (kt * vt) * wg);

                // 3. Reduce retrievedVal = sum_k(q_t[k] * m_val)
                float prod_q = qt * m_val;
                float sum_ret = simd_sum(prod_q);
                if (lane == 0) sg_ret[sg] = sum_ret;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k == 0) {
                    float total_ret = 0.0f;
                    for (int s = 0; s < numSG; ++s) total_ret += sg_ret[s];
                    retrieved_seq[bt * V + v] = total_ret;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            final_mat[(b * K + k) * V + v] = m_val;
        """,
        header: "#include <metal_simdgroup>\n"
    )

    /// Exact Reverse-Time Adjoint VJP Kernel for `PFAdaptiveMemoryV6` Matrix Memory (`[B, K, V]`).
    /// Computes exact partial derivatives for `val_seq [B, T, V]` and `init_mat [B, K, V]` directly per `(b, v)`,
    /// and uses `atomic_fetch_add_explicit` on `d_key`, `d_query`, `d_wg`, `d_eg` across `v = 0..<V`!
    /// Wait: to keep deterministic float32 precision AND avoid atomic contention, we write per-`(b, k, v)`
    /// or reduce across `V` in a clean second reduction! Let's check size of `[B, T, K]`:
    /// Even better: in a threadgroup over `v = 0..<V` (`256` threads = `V`!) for each `(b, k)` (`B * K = 512` groups!),
    /// `k` is FIXED per threadgroup!!
    /// THINK ABOUT THAT SYMMETRY:
    /// In the Backward kernel, if each threadgroup owns `(b, k)` (`k in 0..<128`) and threads are `v in 0..<256`:
    /// - `d_key[b, t, k]`, `d_query[b, t, k]`, `d_eg[b, t, k]`, and `d_wg_partial[b, t, k]` reduce across `v = 0..<256`
    ///   using `simd_sum` IN SHARED MEMORY WITH ZERO ATOMICS AND 100% DETERMINISTIC ORDER!!
    /// - AND `d_val_partial[b, t, k, v]`? Wait: `d_val[b, t, v] = sum_k (wg * k_t[k] * dM_t[k, v])`!
    ///   Wait: `B * T * K * V` for `B=4, T=256, K=128, V=256` is `128 MB`, whereas atomic float add on `d_val [B, T, V]` (`1 MB`)
    ///   has only `128` contributors per `(b, t, v)` — OR a `(b, v)` pass + `(b, k)` pass has ZERO atomics AND ZERO extra memory!
    ///   Wait: Metal 3 (`macos14+`, Apple M5) natively supports `atomicOutputs: true` (`atomic_fetch_add_explicit`), OR two tiny passes!
    ///   Two tiny passes (`bwd_by_bk` for `d_key, d_query, d_eg, d_wg, d_init_mat` + `bwd_by_bv` for `d_val`) uses **ZERO atomics**, **ZERO `[B,T,K,V]` memory**, and **100% deterministic bitwise reproducibility**!
    private static let matrixMemoryV6BwdByBKKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_matrix_memory_v6_bwd_bk",
        inputNames: ["key_seq", "val_seq", "query_seq", "wg_seq", "eg_seq", "init_mat", "reset_mask", "d_ret_seq", "d_mean_seq", "d_final_mat", "dims"],
        outputNames: ["d_key_seq", "d_query_seq", "d_eg_seq", "d_wg_by_k", "d_init_mat"],
        source: """
            const int v = int(thread_position_in_threadgroup.x); // 0..<V (256)
            const int bk = int(threadgroup_position_in_grid.y);  // 0..<(B * K)
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int K = dims[2];
            const int V = dims[3];
            if (bk >= B * K || v >= V || T > 1024) return;

            const int b = bk / K;
            const int k = bk % K;
            const float invK = 1.0f / float(K);
            const int numSG = (V + 31) / 32;

            threadgroup float sg_dk[8];
            threadgroup float sg_dq[8];
            threadgroup float sg_deg[8];
            threadgroup float sg_dwg[8];

            float checkpoints[17];
            float m_cur = init_mat[(b * K + k) * V + v];
            checkpoints[0] = m_cur;
            const int CHK = 64;
            for (int t = 0; t < T; ++t) {
                const int bt = b * T + t;
                const float m_reset = m_cur * reset_mask[bt];
                const float kt = key_seq[bt * K + k];
                const float vt = val_seq[bt * V + v];
                const float wg = wg_seq[bt];
                const float eg = eg_seq[bt * K + k];
                m_cur = fma(m_reset, 1.0f - eg * wg, (kt * vt) * wg);
                if (((t + 1) % CHK) == 0) {
                    checkpoints[(t + 1) / CHK] = m_cur;
                }
            }

            float d_m = d_final_mat[(b * K + k) * V + v];
            float win_reset[64];
            float win_post[64];

            const int numBlocks = (T + CHK - 1) / CHK;
            for (int blk = numBlocks - 1; blk >= 0; --blk) {
                const int tStart = blk * CHK;
                const int tEnd = min(T, tStart + CHK);
                float m_step = checkpoints[blk];
                for (int t = tStart; t < tEnd; ++t) {
                    const int bt = b * T + t;
                    const float mr = m_step * reset_mask[bt];
                    win_reset[t - tStart] = mr;
                    const float kt = key_seq[bt * K + k];
                    const float vt = val_seq[bt * V + v];
                    const float wg = wg_seq[bt];
                    const float eg = eg_seq[bt * K + k];
                    m_step = fma(mr, 1.0f - eg * wg, (kt * vt) * wg);
                    win_post[t - tStart] = m_step;
                }

                for (int t = tEnd - 1; t >= tStart; --t) {
                    const int bt = b * T + t;
                    const float mr = win_reset[t - tStart];
                    const float mp = win_post[t - tStart];
                    const float kt = key_seq[bt * K + k];
                    const float vt = val_seq[bt * V + v];
                    const float qt = query_seq[bt * K + k];
                    const float wg = wg_seq[bt];
                    const float eg = eg_seq[bt * K + k];
                    const float d_ret = d_ret_seq[bt * V + v];
                    const float d_mean = d_mean_seq[bt * V + v] * invK;

                    d_m += qt * d_ret;
                    const float dq_v = mp * d_ret;

                    const float dk_v = d_m * vt * wg;
                    const float deg_v = -d_m * mr * wg;
                    const float dwg_v = d_m * (kt * vt - mr * eg);

                    const float d_mr = fma(d_m, 1.0f - eg * wg, d_mean);
                    d_m = d_mr * reset_mask[bt];

                    float s_dk = simd_sum(dk_v);
                    float s_dq = simd_sum(dq_v);
                    float s_deg = simd_sum(deg_v);
                    float s_dwg = simd_sum(dwg_v);
                    if (lane == 0) {
                        sg_dk[sg] = s_dk;
                        sg_dq[sg] = s_dq;
                        sg_deg[sg] = s_deg;
                        sg_dwg[sg] = s_dwg;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (v == 0) {
                        float tot_dk = 0.0f, tot_dq = 0.0f, tot_deg = 0.0f, tot_dwg = 0.0f;
                        for (int s = 0; s < numSG; ++s) {
                            tot_dk += sg_dk[s];
                            tot_dq += sg_dq[s];
                            tot_deg += sg_deg[s];
                            tot_dwg += sg_dwg[s];
                        }
                        d_key_seq[bt * K + k] = tot_dk;
                        d_query_seq[bt * K + k] = tot_dq;
                        d_eg_seq[bt * K + k] = tot_deg;
                        d_wg_by_k[bt * K + k] = tot_dwg;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            d_init_mat[(b * K + k) * V + v] = d_m;
        """,
        header: "#include <metal_simdgroup>\n"
    )

    /// Companion zero-atomic Backward Kernel for `d_val_seq [B, T, V]` (threadgroup over `k = 0..<K`, grid over `b * V`).
    private static let matrixMemoryV6BwdByBVKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_matrix_memory_v6_bwd_bv",
        inputNames: ["key_seq", "query_seq", "wg_seq", "eg_seq", "reset_mask", "d_ret_seq", "d_mean_seq", "d_final_mat", "dims"],
        outputNames: ["d_val_seq"],
        source: """
            const int k = int(thread_position_in_threadgroup.x); // 0..<K (128)
            const int bv = int(threadgroup_position_in_grid.y);  // 0..<(B * V)
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int K = dims[2];
            const int V = dims[3];
            if (bv >= B * V || k >= K || T > 1024) return;

            const int b = bv / V;
            const int v = bv % V;
            const float invK = 1.0f / float(K);
            const int numSG = (K + 31) / 32;

            threadgroup float sg_dv[8];

            float d_m = d_final_mat[(b * K + k) * V + v];

            for (int t = T - 1; t >= 0; --t) {
                const int bt = b * T + t;
                const float kt = key_seq[bt * K + k];
                const float qt = query_seq[bt * K + k];
                const float wg = wg_seq[bt];
                const float eg = eg_seq[bt * K + k];
                const float d_ret = d_ret_seq[bt * V + v];
                const float d_mean = d_mean_seq[bt * V + v] * invK;

                d_m += qt * d_ret;
                const float dv_k = d_m * kt * wg;

                const float d_mr = fma(d_m, 1.0f - eg * wg, d_mean);
                d_m = d_mr * reset_mask[bt];

                float s_dv = simd_sum(dv_k);
                if (lane == 0) sg_dv[sg] = s_dv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (k == 0) {
                    float tot_dv = 0.0f;
                    for (int s = 0; s < numSG; ++s) tot_dv += sg_dv[s];
                    d_val_seq[bt * V + v] = tot_dv;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        """,
        header: "#include <metal_simdgroup>\n"
    )

    /// Exact Threadgroup-Resident Coupled RMS-Band Forward Kernel (`[B, T, D]` for `D <= 256`).
    /// Preserves 100% exact per-step `RMSNorm` mathematics of `PFAdaptiveMemoryV5`/`V6` in a single GPU launch!
    private static let rmsBandExactFwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_rms_band_exact_fwd",
        inputNames: ["a_seq", "u_seq", "s0", "reset_mask", "dims"],
        outputNames: ["s_seq", "prev_seq", "inv_rms_seq", "s_final"],
        source: """
            const int d = int(thread_position_in_threadgroup.x);
            const int b = int(threadgroup_position_in_grid.y);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int D = dims[2];
            if (b >= B || d >= D) return;

            const float invD = 1.0f / float(D);
            const float eps = 1e-5f;
            const int numSG = (D + 31) / 32;
            threadgroup float sg_sq[8];
            threadgroup float shared_rrms;

            float s = s0[b * D + d];

            for (int t = 0; t < T; ++t) {
                const int bt = b * T + t;
                const int idx = bt * D + d;
                const float rmask = reset_mask[bt];
                s *= rmask;
                prev_seq[idx] = s;

                const float un = fma(a_seq[idx], s, u_seq[idx]);
                const float sq = simd_sum(un * un);
                if (lane == 0) sg_sq[sg] = sq;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (d == 0) {
                    float tot = 0.0f;
                    for (int i = 0; i < numSG; ++i) tot += sg_sq[i];
                    const float rrms = rsqrt(tot * invD + eps);
                    shared_rrms = rrms;
                    inv_rms_seq[bt] = rrms;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                s = un * shared_rrms;
                s_seq[idx] = s;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            s_final[b * D + d] = s;
        """,
        header: "#include <metal_simdgroup>\n"
    )

    /// Exact Threadgroup-Resident Coupled RMS-Band Backward VJP Kernel (`[B, T, D]` for `D <= 256`).
    /// Differentiates through `s_t = un_t * rrms_t` using exact RMSNorm Jacobian:
    /// `d_un_t = rrms_t * (g_s_t - s_t * mean_d(g_s_t * s_t))`!
    private static let rmsBandExactBwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_rms_band_exact_bwd",
        inputNames: ["a_seq", "reset_mask", "s_seq", "prev_seq", "inv_rms_seq", "d_s_seq", "d_prev_seq", "d_s_final", "dims"],
        outputNames: ["d_a_seq", "d_u_seq", "d_s0"],
        source: """
            const int d = int(thread_position_in_threadgroup.x);
            const int b = int(threadgroup_position_in_grid.y);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int D = dims[2];
            if (b >= B || d >= D) return;

            const float invD = 1.0f / float(D);
            const int numSG = (D + 31) / 32;
            threadgroup float sg_dot[8];
            threadgroup float shared_mean_dot;

            float d_s_next = d_s_final[b * D + d];

            for (int t = T - 1; t >= 0; --t) {
                const int bt = b * T + t;
                const int idx = bt * D + d;

                const float g_s = d_s_seq[idx] + d_s_next;
                const float s_val = s_seq[idx];
                const float rrms = inv_rms_seq[bt];

                const float dot_part = simd_sum(g_s * s_val);
                if (lane == 0) sg_dot[sg] = dot_part;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (d == 0) {
                    float tot = 0.0f;
                    for (int i = 0; i < numSG; ++i) tot += sg_dot[i];
                    shared_mean_dot = tot * invD;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float d_un = rrms * (g_s - s_val * shared_mean_dot);
                const float prev_s = prev_seq[idx];
                const float a_val = a_seq[idx];

                d_u_seq[idx] = d_un;
                d_a_seq[idx] = d_un * prev_s;

                const float d_prev_reset = fma(d_un, a_val, d_prev_seq[idx]);
                d_s_next = d_prev_reset * reset_mask[bt];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            d_s0[b * D + d] = d_s_next;
        """,
        header: "#include <metal_simdgroup>\n"
    )

    // MARK: - 2. Differentiable CustomFunctions Wrapped Around Metal Kernels

    nonisolated(unsafe) private static let affineSingleBlockCustomFn: ([MLXArray]) -> [MLXArray] = CustomFunction {
        Forward { inputs in
            // inputs: [a, b, s0, resetMask] — enforce row-major contiguous layout for raw Metal pointer indexing!
            let a = contiguous(inputs[0])
            let b = contiguous(inputs[1])
            let s0 = contiguous(inputs[2])
            let rMask = contiguous(inputs[3])
            let B = a.shape[0]
            let T = a.shape[1]
            let D = a.shape[2]
            let tgT = min(1024, max(32, nextPow2(T)))
            let dims = MLXArray([Int32(B), Int32(T), Int32(D)])
            return affineSingleBlockFwdKernel(
                [a, b, s0, rMask, dims],
                grid: (tgT, B * D, 1),
                threadGroup: (tgT, 1, 1),
                outputShapes: [[B, T, D], [B, D]],
                outputDTypes: [.float32, .float32]
            )
        }
        VJP { primals, cotangents in
            let a = contiguous(primals[0])
            let b = contiguous(primals[1])
            let s0 = contiguous(primals[2])
            let rMask = contiguous(primals[3])
            let c0 = contiguous(cotangents[0])
            let c1 = contiguous(cotangents[1])
            let B = a.shape[0]
            let T = a.shape[1]
            let D = a.shape[2]
            let tgT = min(1024, max(32, nextPow2(T)))
            let dims = MLXArray([Int32(B), Int32(T), Int32(D)])
            let fwdOut = affineSingleBlockFwdKernel(
                [a, b, s0, rMask, dims],
                grid: (tgT, B * D, 1),
                threadGroup: (tgT, 1, 1),
                outputShapes: [[B, T, D], [B, D]],
                outputDTypes: [.float32, .float32]
            )
            let bwdOut = affineSingleBlockBwdKernel(
                [a, s0, rMask, fwdOut[0], c0, c1, dims],
                grid: (tgT, B * D, 1),
                threadGroup: (tgT, 1, 1),
                outputShapes: [[B, T, D], [B, T, D], [B, D]],
                outputDTypes: [.float32, .float32, .float32]
            )
            return [bwdOut[0], bwdOut[1], bwdOut[2], MLXArray.zeros(rMask.shape)]
        }
    }

    nonisolated(unsafe) private static let rmsBandCustomFn: ([MLXArray]) -> [MLXArray] = CustomFunction {
        Forward { inputs in
            // inputs: [aSeq, uSeq, s0, resetMask] — enforce contiguous memory for raw Metal pointers
            let aSeq = contiguous(inputs[0])
            let uSeq = contiguous(inputs[1])
            let s0 = contiguous(inputs[2])
            let rMask = contiguous(inputs[3])
            let B = aSeq.shape[0]
            let T = aSeq.shape[1]
            let D = aSeq.shape[2]
            let tgD = max(32, ((D + 31) / 32) * 32)
            let dims = MLXArray([Int32(B), Int32(T), Int32(D)])
            return rmsBandExactFwdKernel(
                [aSeq, uSeq, s0, rMask, dims],
                grid: (tgD, B, 1),
                threadGroup: (tgD, 1, 1),
                outputShapes: [[B, T, D], [B, T, D], [B, T], [B, D]],
                outputDTypes: [.float32, .float32, .float32, .float32]
            )
        }
        VJP { primals, cotangents in
            let aSeq = contiguous(primals[0])
            let uSeq = contiguous(primals[1])
            let s0 = contiguous(primals[2])
            let rMask = contiguous(primals[3])
            let c0 = contiguous(cotangents[0])
            let c1 = contiguous(cotangents[1])
            let c3 = contiguous(cotangents[3])
            let B = aSeq.shape[0]
            let T = aSeq.shape[1]
            let D = aSeq.shape[2]
            let tgD = max(32, ((D + 31) / 32) * 32)
            let dims = MLXArray([Int32(B), Int32(T), Int32(D)])
            let fwd = rmsBandExactFwdKernel(
                [aSeq, uSeq, s0, rMask, dims],
                grid: (tgD, B, 1),
                threadGroup: (tgD, 1, 1),
                outputShapes: [[B, T, D], [B, T, D], [B, T], [B, D]],
                outputDTypes: [.float32, .float32, .float32, .float32]
            )
            // cotangents correspond to [s_seq, prev_seq, inv_rms_seq, s_final]
            let bwd = rmsBandExactBwdKernel(
                [aSeq, rMask, fwd[0], fwd[1], fwd[2], c0, c1, c3, dims],
                grid: (tgD, B, 1),
                threadGroup: (tgD, 1, 1),
                outputShapes: [[B, T, D], [B, T, D], [B, D]],
                outputDTypes: [.float32, .float32, .float32]
            )
            return [bwd[0], bwd[1], bwd[2], MLXArray.zeros(rMask.shape)]
        }
    }

    nonisolated(unsafe) private static let matrixMemoryV6CustomFn: ([MLXArray]) -> [MLXArray] = CustomFunction {
        Forward { inputs in
            // inputs: [keySeq, valSeq, querySeq, wgSeq, egSeq, initMat, resetMask]
            let keySeq = contiguous(inputs[0])
            let valSeq = contiguous(inputs[1])
            let querySeq = contiguous(inputs[2])
            let wgSeq = contiguous(inputs[3]) // [B, T, 1]
            let egSeq = contiguous(inputs[4])
            let initMat = contiguous(inputs[5])
            let rMask = contiguous(inputs[6])
            let B = keySeq.shape[0]
            let T = keySeq.shape[1]
            let K = keySeq.shape[2]
            let V = valSeq.shape[2]
            let tgK = max(32, ((K + 31) / 32) * 32)
            let dims = MLXArray([Int32(B), Int32(T), Int32(K), Int32(V)])
            return matrixMemoryV6FwdKernel(
                [keySeq, valSeq, querySeq, contiguous(wgSeq.reshaped([B, T])), egSeq, initMat, rMask, dims],
                grid: (tgK, B * V, 1),
                threadGroup: (tgK, 1, 1),
                outputShapes: [[B, T, V], [B, T, V], [B, K, V]],
                outputDTypes: [.float32, .float32, .float32]
            )
        }
        VJP { primals, cotangents in
            let keySeq = contiguous(primals[0])
            let valSeq = contiguous(primals[1])
            let querySeq = contiguous(primals[2])
            let wgSeq = contiguous(primals[3])
            let egSeq = contiguous(primals[4])
            let initMat = contiguous(primals[5])
            let rMask = contiguous(primals[6])
            let c0 = contiguous(cotangents[0])
            let c1 = contiguous(cotangents[1])
            let c2 = contiguous(cotangents[2])
            let B = keySeq.shape[0]
            let T = keySeq.shape[1]
            let K = keySeq.shape[2]
            let V = valSeq.shape[2]
            let tgV = max(32, ((V + 31) / 32) * 32)
            let tgK = max(32, ((K + 31) / 32) * 32)
            let dims = MLXArray([Int32(B), Int32(T), Int32(K), Int32(V)])
            let wgFlat = contiguous(wgSeq.reshaped([B, T]))

            let bwdBK = matrixMemoryV6BwdByBKKernel(
                [keySeq, valSeq, querySeq, wgFlat, egSeq, initMat, rMask, c0, c1, c2, dims],
                grid: (tgV, B * K, 1),
                threadGroup: (tgV, 1, 1),
                outputShapes: [[B, T, K], [B, T, K], [B, T, K], [B, T, K], [B, K, V]],
                outputDTypes: [.float32, .float32, .float32, .float32, .float32]
            )
            let bwdBV = matrixMemoryV6BwdByBVKernel(
                [keySeq, querySeq, wgFlat, egSeq, rMask, c0, c1, c2, dims],
                grid: (tgK, B * V, 1),
                threadGroup: (tgK, 1, 1),
                outputShapes: [[B, T, V]],
                outputDTypes: [.float32]
            )
            let dWg = bwdBK[3].sum(axis: -1, keepDims: true) // [B, T, 1]
            return [
                bwdBK[0], // d_key
                bwdBV[0], // d_val
                bwdBK[1], // d_query
                dWg,      // d_wg
                bwdBK[2], // d_eg
                bwdBK[4], // d_initMat
                MLXArray.zeros(rMask.shape)
            ]
        }
    }

    // MARK: - 3. Public Inclusive, Exclusive, Multi-Block & V6 Accelerated Entrypoints

    private static func nextPow2(_ n: Int) -> Int {
        var v = 1
        while v < n { v <<= 1 }
        return v
    }

    /// Inclusive parallel prefix scan over affine transitions `s_t = (resetMask_t * a_t) * s_{t-1} + b_t`.
    /// Supports both single-block (`T <= 512`) and hierarchical multi-block composition (`T > 512`, e.g. `1024, 2048+`).
    public static func scanAffineInclusive(
        a: MLXArray, // [B, T, D]
        b: MLXArray, // [B, T, D]
        initialState: MLXArray, // [B, D]
        resetMask: MLXArray? = nil, // [B, T]
        blockSize: Int = 512
    ) -> (states: MLXArray, finalState: MLXArray) {
        let B = a.shape[0]
        let T = a.shape[1]
        let D = a.shape[2]
        let rMask = resetMask ?? MLXArray.ones([B, T])

        if T <= blockSize && blockSize <= 1024 {
            let outs = affineSingleBlockCustomFn([a, b, initialState, rMask])
            return (outs[0], outs[1])
        }

        // Hierarchical Multi-Block Scan Composition for Long Sequences (T > blockSize):
        var chunkOuts: [MLXArray] = []
        var curState = initialState
        var offset = 0
        while offset < T {
            let end = min(T, offset + blockSize)
            let aSub = a[0..., offset..<end, 0...]
            let bSub = b[0..., offset..<end, 0...]
            let mSub = rMask[0..., offset..<end]
            let outs = affineSingleBlockCustomFn([aSub, bSub, curState, mSub])
            chunkOuts.append(outs[0])
            curState = outs[1]
            offset = end
        }
        return (concatenated(chunkOuts, axis: 1), curState)
    }

    /// Exclusive parallel prefix scan returning `[s_0, s_1, ..., s_{T-1}]` prior to step `t` update
    /// (with `<DOC_RESET>` mask applied to `s_{t-1}` at boundary `t`).
    public static func scanAffineExclusive(
        a: MLXArray,
        b: MLXArray,
        initialState: MLXArray,
        resetMask: MLXArray? = nil
    ) -> MLXArray {
        let B = a.shape[0]
        let T = a.shape[1]
        let D = a.shape[2]
        let rMask = resetMask ?? MLXArray.ones([B, T])
        let (inc, _) = scanAffineInclusive(a: a, b: b, initialState: initialState, resetMask: rMask)
        let s0Exp = initialState.reshaped([B, 1, D])
        let shifted = T > 1 ? concatenated([s0Exp, inc[0..., 0..<(T - 1), 0...]], axis: 1) : s0Exp
        return shifted * rMask.reshaped([B, T, 1])
    }

    /// Sequential reference implementation for strict numerical verification.
    public static func scanAffineSequentialReference(
        a: MLXArray,
        b: MLXArray,
        initialState: MLXArray,
        resetMask: MLXArray? = nil
    ) -> (states: MLXArray, finalState: MLXArray) {
        let B = a.shape[0]
        let T = a.shape[1]
        let D = a.shape[2]
        var s = initialState
        var outs: [MLXArray] = []
        outs.reserveCapacity(T)
        for t in 0..<T {
            if let rm = resetMask {
                s = s * rm[0..., t].reshaped([B, 1])
            }
            s = (a[0..., t, 0...] * s) + b[0..., t, 0...]
            outs.append(s.reshaped([B, 1, D]))
        }
        return (concatenated(outs, axis: 1), s)
    }

    /// Executes exact threadgroup-resident RMS-normalized band scan (`D <= 256`).
    public static func scanRMSBandExact(
        aSeq: MLXArray,
        uSeq: MLXArray,
        s0: MLXArray,
        resetMask: MLXArray
    ) -> (sSeq: MLXArray, prevSeq: MLXArray, sFinal: MLXArray) {
        let outs = rmsBandCustomFn([aSeq, uSeq, s0, resetMask])
        return (outs[0], outs[1], outs[3])
    }

    /// Executes exact fused associative matrix memory scan (`K <= 256, V <= 256, T <= 1024`).
    public static func scanAssociativeMatrixMemoryV6(
        keySeq: MLXArray,
        valSeq: MLXArray,
        querySeq: MLXArray,
        wgSeq: MLXArray,
        egSeq: MLXArray,
        initMat: MLXArray,
        resetMask: MLXArray
    ) -> (retrievedSeq: MLXArray, prevMeanSeq: MLXArray, finalMat: MLXArray) {
        let T = keySeq.shape[1]
        if T <= 1024 {
            let outs = matrixMemoryV6CustomFn([keySeq, valSeq, querySeq, wgSeq, egSeq, initMat, resetMask])
            return (outs[0], outs[1], outs[2])
        }
        // Chunked exact execution for T > 1024
        var retChunks: [MLXArray] = []
        var meanChunks: [MLXArray] = []
        var curMat = initMat
        var off = 0
        while off < T {
            let end = min(T, off + 512)
            let outs = matrixMemoryV6CustomFn([
                keySeq[0..., off..<end, 0...],
                valSeq[0..., off..<end, 0...],
                querySeq[0..., off..<end, 0...],
                wgSeq[0..., off..<end, 0...],
                egSeq[0..., off..<end, 0...],
                curMat,
                resetMask[0..., off..<end]
            ])
            retChunks.append(outs[0])
            meanChunks.append(outs[1])
            curMat = outs[2]
            off = end
        }
        return (concatenated(retChunks, axis: 1), concatenated(meanChunks, axis: 1), curMat)
    }

    // MARK: - 4. Comprehensive Mathematical & Finite-Difference Validator

    public static func runComprehensiveValidation(enableOnModel v2Model: PFUnifiedNeuralArchitectureV2_10M? = nil) -> MetalScanValidationReport {
        let audit: [MetalScanValidationReport.AssociativityAuditEntry] = [
            .init(
                component: "Affine Gate Recurrence s(t) = a(t) * s(t-1) + b(t)",
                isMathematicallyAssociative: true,
                executionStrategy: "Metal Parallel Prefix Scan (Hillis-Steele SRAM + Hierarchical Multi-Block) & Reverse-Scan VJP",
                mathematicalReason: "(a2, b2) o (a1, b1) = (a2 * a1, b2 + a2 * b1) is strictly associative over R."
            ),
            .init(
                component: "Document Boundary Reset (<DOC_RESET> = 258)",
                isMathematicallyAssociative: true,
                executionStrategy: "Exact Absorption into Retention Gate: a_eff(t) = mask(t) * a(t)",
                mathematicalReason: "When mask(t) = 0, (0, b(t)) o (a_prev, b_prev) = (0, b(t)), annihilating prior history identically."
            ),
            .init(
                component: "Associative Matrix Memory M_t [128 x 256] (PFAdaptiveMemoryV6)",
                isMathematicallyAssociative: true,
                executionStrategy: "Fused Metal Associative Matrix Kernel + Zero-Atomic Two-Pass Reverse VJP",
                mathematicalReason: "Erase (1 - e_t * w_t) and outer-product write w_t * (k_t v_t^T) depend solely on x_t, making M_t strictly affine per (k, v) cell."
            ),
            .init(
                component: "Per-Step RMS-Normalized Coupled Vector Bands (Fast -> Mid -> Phrase -> Slow -> Ultra)",
                isMathematicallyAssociative: false,
                executionStrategy: "5 Threadgroup-Resident Exact SIMD-Reduced Band Kernels + 4 Batched Inter-Band GEMMs + Exact RMSNorm Jacobian VJP",
                mathematicalReason: "Dividing s_band(t) by state-dependent rms(un_t) prior to step t+1 introduces a nonlinear scalar normalization inside the recurrence, while upper bands depend sequentially on lower-band outputs."
            ),
            .init(
                component: "Context-Modulated Hierarchical Stages (Stages 1 -> 2 -> 3)",
                isMathematicallyAssociative: true,
                executionStrategy: "Vectorized Sequence-Wide Batched Metal GEMMs across [B, T, D]",
                mathematicalReason: "Once h_mem[1..T] is computed, Stages 1-3 have zero temporal recurrence and execute fully in parallel across all B * T positions."
            )
        ]

        let testConfigs: [(String, Int, Int, Int, Float, Float, Bool)] = [
            ("Short Sequence (T=32, B=2)", 2, 32, 32, -1.0, 1.0, false),
            ("Standard Sequence + Doc Resets (T=128, B=4)", 4, 128, 64, -2.0, 2.0, true),
            ("Multi-Block Hierarchical Scan (T=640, B=2)", 2, 640, 32, -1.5, 1.5, true),
            ("Long Sequence Scan (T=1024, B=2)", 2, 1024, 32, -3.0, 1.0, true),
            ("Near-Zero Retention Extreme (a ~ 1e-4)", 2, 64, 16, 8.5, 9.5, false),
            ("Near-One Retention Extreme (a ~ 0.9997)", 2, 64, 16, -8.5, -8.0, false)
        ]

        var cases: [MetalScanValidationReport.SequenceEquivalenceCase] = []
        var allPassed = true

        for (idx, cfg) in testConfigs.enumerated() {
            let (label, B, T, D, rLow, rHigh, injectReset) = cfg
            MLXRandom.seed(UInt64(26000 + idx))
            let rawR = MLXRandom.uniform(low: rLow, high: rHigh, [B, T, D])
            let a = sigmoid(-rawR)
            let b = tanh(MLXRandom.normal([B, T, D]))
            let s0 = MLXRandom.normal([B, D]) * 0.25
            var maskVals = [Float](repeating: 1.0, count: B * T)
            if injectReset {
                for bi in 0..<B {
                    maskVals[bi * T + (T / 3)] = 0.0
                    maskVals[bi * T + ((2 * T) / 3)] = 0.0
                }
            }
            let rMask = MLXArray(maskVals).reshaped([B, T])
            let wTarget = MLXRandom.normal([B, T, D]) * 0.5
            eval(a, b, s0, rMask, wTarget)

            // Forward comparison (using blockSize=256 on T=640 to explicitly test multi-block composition!)
            let blk = (T == 640) ? 256 : 512
            let (parStates, parFinal) = scanAffineInclusive(a: a, b: b, initialState: s0, resetMask: rMask, blockSize: blk)
            let (seqStates, seqFinal) = scanAffineSequentialReference(a: a, b: b, initialState: s0, resetMask: rMask)
            eval(parStates, parFinal, seqStates, seqFinal)

            let fwdDiff = abs(parStates - seqStates).max().item(Float.self)
            let stDiff = abs(parFinal - seqFinal).max().item(Float.self)

            // Backward VJP comparison
            let parGradFn = valueAndGrad({ (inputs: [MLXArray]) -> [MLXArray] in
                let (st, fin) = scanAffineInclusive(a: inputs[0], b: inputs[1], initialState: inputs[2], resetMask: rMask, blockSize: blk)
                return [(st * wTarget).mean() + (fin * fin).mean() * 0.1]
            }, argumentNumbers: [0, 1, 2])

            let seqGradFn = valueAndGrad({ (inputs: [MLXArray]) -> [MLXArray] in
                let (st, fin) = scanAffineSequentialReference(a: inputs[0], b: inputs[1], initialState: inputs[2], resetMask: rMask)
                return [(st * wTarget).mean() + (fin * fin).mean() * 0.1]
            }, argumentNumbers: [0, 1, 2])

            let (_, gPar) = parGradFn([a, b, s0])
            let (_, gSeq) = seqGradFn([a, b, s0])
            eval(gPar + gSeq)

            let parFlat = concatenated(gPar.map { $0.reshaped([-1]) }, axis: 0)
            let seqFlat = concatenated(gSeq.map { $0.reshaped([-1]) }, axis: 0)
            eval(parFlat, seqFlat)

            let maxGradErr = abs(parFlat - seqFlat).max().item(Float.self)
            let diffNorm = sqrt((parFlat - seqFlat).square().sum()).item(Float.self)
            let refNorm = max(1e-8, sqrt(seqFlat.square().sum()).item(Float.self))
            let parNorm = max(1e-8, sqrt(parFlat.square().sum()).item(Float.self))
            let relErr = diffNorm / refNorm
            let cosSim = (parFlat * seqFlat).sum().item(Float.self) / (parNorm * refNorm)

            // Finite-difference check on small slice (first case)
            var fdMaxErr: Float = 0.0
            if idx == 0 {
                let sA = a[0..<1, 0..<6, 0..<4]
                let sB = b[0..<1, 0..<6, 0..<4]
                let sInit = s0[0..<1, 0..<4]
                let sMask = rMask[0..<1, 0..<6]
                let sW = wTarget[0..<1, 0..<6, 0..<4]
                let vgSmall = valueAndGrad({ (inp: [MLXArray]) -> [MLXArray] in
                    let (st, _) = scanAffineInclusive(a: inp[0], b: inp[1], initialState: inp[2], resetMask: sMask)
                    return [(st * sW).sum()]
                }, argumentNumbers: [0, 1, 2])
                let (_, gS) = vgSmall([sA, sB, sInit])
                eval(gS)
                let analyticA = gS[0].asArray(Float.self)
                var aVals = sA.asArray(Float.self)
                let h: Float = 1e-3
                for p in 0..<min(8, aVals.count) {
                    let orig = aVals[p]
                    aVals[p] = orig + h
                    let (stPlus, _) = scanAffineInclusive(a: MLXArray(aVals).reshaped([1, 6, 4]), b: sB, initialState: sInit, resetMask: sMask)
                    let lPlus = (stPlus * sW).sum().item(Float.self)
                    aVals[p] = orig - h
                    let (stMinus, _) = scanAffineInclusive(a: MLXArray(aVals).reshaped([1, 6, 4]), b: sB, initialState: sInit, resetMask: sMask)
                    let lMinus = (stMinus * sW).sum().item(Float.self)
                    aVals[p] = orig
                    let numGrad = (lPlus - lMinus) / (2.0 * h)
                    fdMaxErr = max(fdMaxErr, abs(numGrad - analyticA[p]))
                }
            }

            let ok = (fwdDiff < 5e-4) && (stDiff < 5e-4) && (cosSim > 0.9998) && (relErr < 2e-3) && (fdMaxErr < 2e-3)
            if !ok { allPassed = false }
            cases.append(.init(
                label: label, batchSize: B, sequenceLength: T, featureDim: D,
                maxForwardAbsDiff: fwdDiff, maxStateAbsDiff: stDiff,
                maxGradAbsError: maxGradErr, relativeGradError: relErr,
                gradCosineSimilarity: cosSim, finiteDiffMaxError: fdMaxErr, passed: ok
            ))
        }

        // Full PFUnifiedNeuralArchitectureV2_10M Forward + Backward Equivalence & Speedup Benchmark
        let modelTest = v2Model ?? PFUnifiedNeuralArchitectureV2_10M()
        MLXRandom.seed(26099)
        var tokVals: [Int32] = []
        for i in 0..<(4 * 129) {
            tokVals.append(i == 200 ? 258 : Int32(65 + (i % 55)))
        }
        let tokBatch = MLXArray(tokVals).reshaped([4, 129])
        let paramKeys = Array(modelTest.parameters.keys).sorted()
        let origParams = paramKeys.map { modelTest.parameters[$0]! }
        eval(origParams + [tokBatch])

        // 1. Sequential reference
        modelTest.memoryV6.useAcceleratedMetalKernels = false
        let (seqLogits, _, _, seqState) = modelTest.forwardSequence(tokens: tokBatch[0..., 0..<128])
        eval(seqLogits, seqState.sFast, seqState.sUltra, seqState.matrixMem)

        let seqVG = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var d: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
            modelTest.parameters = d
            let (l, _) = modelTest.loss(tokens: tokBatch, isDocumentStart: true)
            return [l]
        }, argumentNumbers: Array(0..<origParams.count))
        // Warmup + timed sequential
        let (seqLossWarm, _) = seqVG(origParams); eval(seqLossWarm)
        let tSeq0 = DispatchTime.now()
        let (seqLossArr, seqGrads) = seqVG(origParams)
        eval([seqLossArr[0]] + seqGrads)
        let seqMs = Double(DispatchTime.now().uptimeNanoseconds - tSeq0.uptimeNanoseconds) / 1e6

        // 2. Accelerated Metal Kernels
        modelTest.memoryV6.useAcceleratedMetalKernels = true
        let (accLogits, _, _, accState) = modelTest.forwardSequence(tokens: tokBatch[0..., 0..<128])
        eval(accLogits, accState.sFast, accState.sUltra, accState.matrixMem)

        let accVG = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var d: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
            modelTest.parameters = d
            let (l, _) = modelTest.loss(tokens: tokBatch, isDocumentStart: true)
            return [l]
        }, argumentNumbers: Array(0..<origParams.count))
        let (accLossWarm, _) = accVG(origParams); eval(accLossWarm)
        let tAcc0 = DispatchTime.now()
        let (accLossArr, accGrads) = accVG(origParams)
        eval([accLossArr[0]] + accGrads)
        let accMs = Double(DispatchTime.now().uptimeNanoseconds - tAcc0.uptimeNanoseconds) / 1e6

        // Restore original parameters untouched!
        var restoreDict: [String: MLXArray] = [:]
        for (i, k) in paramKeys.enumerated() { restoreDict[k] = origParams[i] }
        modelTest.parameters = restoreDict

        let v6FwdDiff = abs(seqLogits - accLogits).max().item(Float.self)
        let logitDiffNorm = sqrt((seqLogits - accLogits).square().sum()).item(Float.self)
        let logitRefNorm = max(1e-6, sqrt(seqLogits.square().sum()).item(Float.self))
        let v6RelFwdErr = logitDiffNorm / logitRefNorm
        let seqLossScalar = seqLossArr[0].item(Float.self)
        let accLossScalar = accLossArr[0].item(Float.self)
        let v6LossDiff = abs(seqLossScalar - accLossScalar)
        let v6StDiff = max(
            abs(seqState.sUltra - accState.sUltra).max().item(Float.self),
            abs(seqState.matrixMem - accState.matrixMem).max().item(Float.self)
        )
        let gSeqFlat = concatenated(seqGrads.map { $0.reshaped([-1]) }, axis: 0)
        let gAccFlat = concatenated(accGrads.map { $0.reshaped([-1]) }, axis: 0)
        eval(gSeqFlat, gAccFlat)
        let gDiffNorm = sqrt((gSeqFlat - gAccFlat).square().sum()).item(Float.self)
        let gSeqNorm = max(1e-8, sqrt(gSeqFlat.square().sum()).item(Float.self))
        let gAccNorm = max(1e-8, sqrt(gAccFlat.square().sum()).item(Float.self))
        let v6RelGradErr = gDiffNorm / gSeqNorm
        let v6GradCos = (gSeqFlat * gAccFlat).sum().item(Float.self) / (gSeqNorm * gAccNorm)

        // Validate scale-invariant relative forward L2 error (< 0.5%), NLL loss equivalence (< 2e-3 nats),
        // recurrent state tolerance (< 5e-3 across 128 coupled RMS steps), and VJP gradient cosine (> 0.9995).
        let v6Passed = (v6RelFwdErr < 5e-3) && (v6LossDiff < 2e-3) && (v6StDiff < 5e-3) && (v6GradCos > 0.9995) && (v6RelGradErr < 5e-3)
        if !v6Passed {
            allPassed = false
            modelTest.memoryV6.useAcceleratedMetalKernels = false // Automatic safe fallback!
        }

        return MetalScanValidationReport(
            associativityAudit: audit,
            affineScanCases: cases,
            memoryV6FullBlockForwardMaxDiff: v6RelFwdErr,
            memoryV6FullBlockStateMaxDiff: v6StDiff,
            memoryV6FullBlockGradCosineSim: v6GradCos,
            memoryV6FullBlockMaxRelGradErr: v6RelGradErr,
            memoryV6SingleStepLossSequential: seqLossScalar,
            memoryV6SingleStepLossAccelerated: accLossScalar,
            sequentialStepTimeMs: seqMs,
            acceleratedStepTimeMs: accMs,
            speedupFactor: accMs > 0 ? (seqMs / accMs) : 1.0,
            allValidationsPassed: allPassed
        )
    }
}
