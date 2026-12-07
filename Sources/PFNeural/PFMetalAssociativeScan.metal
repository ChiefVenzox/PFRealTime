// ============================================================================
// PFMetalAssociativeScan.metal
// PFRealTime — Phase 26: Native Apple Metal Associative Parallel Prefix Scan
// & Exact Threadgroup-Resident Coupled Recurrent Kernels (Forward + Adjoint VJP)
//
// Mathematical Foundations:
// 1. Exact Affine Associative Scan:
//      s(t) = a(t) * s(t - 1) + b(t)
//      Composition: (a2, b2) o (a1, b1) = (a2 * a1, b2 + a2 * b1)
//      Document Reset (<DOC_RESET> = 258): a_eff(t) = mask(t) * a(t), exact!
//
// 2. Exact Reverse-Time Adjoint Scan (Backward Propagation):
//      lambda(T) = dL/ds(T)
//      lambda(t) = a_eff(t + 1) * lambda(t + 1) + dL/ds(t)
//      dL/db(t)  = lambda(t)
//      dL/da(t)  = mask(t) * lambda(t) * s(t - 1)
//      dL/ds(0)  = a_eff(1) * lambda(1)
//
// 3. Associative Matrix Memory M_t in R^{B x K x V} (PFAdaptiveMemoryV6):
//      M(t)[k, v] = (mask(t) * (1 - e(t)[k] * w(t))) * M(t - 1)[k, v]
//                   + (w(t) * key(t)[k] * val(t)[v])
//      Strictly affine & independent across all K * V = 32,768 cells per batch!
//
// 4. Non-Associativity Disclosure for Per-Step RMS-Normalized Bands:
//      Because PFAdaptiveMemoryV6 normalizes s_band(t) = u(t) / rms(u(t)) BEFORE
//      multiplying by a(t + 1), the vector bands are nonlinearly norm-coupled
//      within each step and DAG-coupled across the 5 timescale bands.
//      To achieve zero-approximation numerical equivalence with Phase 25
//      checkpoints while eliminating thousands of per-step kernel dispatches,
//      each 256-dim band executes in a single threadgroup-resident Metal kernel
//      using SIMD-group reductions (simd_sum) and exact RMSNorm Jacobian VJP.
// ============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Reference inclusive parallel prefix scan block kernel over affine pairs (a, b)
// Threadgroup size: [BLOCK_T, 1, 1], Grid: [BLOCK_T, B * D, 1]
kernel void pf_affine_block_scan_fwd_ref(
    device const float* a_in       [[buffer(0)]],
    device const float* b_in       [[buffer(1)]],
    device const float* s0_in      [[buffer(2)]],
    device const float* reset_mask [[buffer(3)]],
    constant int& B                [[buffer(4)]],
    constant int& T                [[buffer(5)]],
    constant int& D                [[buffer(6)]],
    device float* s_out            [[buffer(7)]],
    uint3 tid                      [[thread_position_in_threadgroup]],
    uint3 gid                      [[thread_position_in_grid]]
) {
    const int t = int(tid.x);
    const int bd = int(gid.y);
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
            bi = ai * s0_in[bd] + bi;
        }
    }
    sh_a[t] = ai;
    sh_b[t] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hillis-Steele associative parallel prefix composition in shared SRAM
    for (int offset = 1; offset < T; offset <<= 1) {
        float prev_a = 1.0f;
        float prev_b = 0.0f;
        if (t >= offset && t < T) {
            prev_a = sh_a[t - offset];
            prev_b = sh_b[t - offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t >= offset && t < T) {
            float cur_a = sh_a[t];
            float cur_b = sh_b[t];
            sh_a[t] = cur_a * prev_a;
            sh_b[t] = cur_b + cur_a * prev_b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t < T) {
        s_out[(b * T + t) * D + d] = sh_b[t];
    }
}

// ============================================================================
// Phase 27 — Delta-Rule Relational Matrix Memory M_t in R^{B x d_v x d_k}:
//   Prediction: v_hat(t) = (rho(t) * M(t - 1)) * k(t)
//   Error:      e(t)     = v(t) - v_hat(t)
//   Update:     M(t)     = (rho(t) * M(t - 1)) + beta(t) * e(t) * k(t)^T
//                        = rho(t) * M(t - 1) * (I - beta(t) * k(t) * k(t)^T)
//                          + beta(t) * v(t) * k(t)^T
//   Readout:    r(t)     = M(t) * q(t)
//
// Why elementwise diagonal scan does NOT directly apply:
//   (I - beta(t) * k(t) * k(t)^T) is a dense rank-1-perturbed d_k x d_k operator
//   coupling all d_k columns of every row i in [0, d_v).
//   Register-resident SIMD execution keeps M[b, i, j] in GPU registers across T
//   and uses hardware simd_sum() for O(d_k * d_v) per-step evaluation + K=32
//   segmented reverse-time adjoint VJP with zero atomic contention.
// ============================================================================
kernel void pf_delta_rule_memory_fwd_ref(
    device const float* k_seq      [[buffer(0)]],
    device const float* v_seq      [[buffer(1)]],
    device const float* q_seq      [[buffer(2)]],
    device const float* beta_seq   [[buffer(3)]],
    device const float* m0_in      [[buffer(4)]],
    device const float* reset_mask [[buffer(5)]],
    constant int* dims             [[buffer(6)]],
    device float* r_out            [[buffer(7)]],
    device float* e_saved          [[buffer(8)]],
    device float* m_seg            [[buffer(9)]],
    device float* m_final          [[buffer(10)]],
    uint3 tid                      [[thread_position_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    const int j = int(tid.x);
    const int bi = int(tgid.y);
    const int B = dims[0];
    const int T = dims[1];
    const int DV = dims[2];
    const int DK = dims[3];
    const int numSegs = (T + 31) / 32;
    if (bi >= B * DV || j >= DK) return;

    const int b = bi / DV;
    const int i = bi % DV;
    const int numSG = (DK + 31) / 32;
    threadgroup float sg_sum[8];
    threadgroup float sh_scalar;

    float m = m0_in[(b * DV + i) * DK + j];

    for (int t = 0; t < T; ++t) {
        if ((t & 31) == 0) {
            const int segIdx = t >> 5;
            m_seg[(((b * numSegs + segIdx) * DV) + i) * DK + j] = m;
        }
        const int bt = b * T + t;
        m *= reset_mask[bt];

        const float kj = k_seq[bt * DK + j];
        const float prod_k = simd_sum(m * kj);
        if (lane == 0) sg_sum[sg] = prod_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            float acc = 0.0f;
            for (int s = 0; s < numSG; ++s) acc += sg_sum[s];
            const float err = v_seq[bt * DV + i] - acc;
            sh_scalar = err;
            e_saved[bt * DV + i] = err;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float err = sh_scalar;
        const float beta = beta_seq[bt];
        m = fma(beta * err, kj, m);

        const float qj = q_seq[bt * DK + j];
        const float prod_q = simd_sum(m * qj);
        if (lane == 0) sg_sum[sg] = prod_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j == 0) {
            float acc_q = 0.0f;
            for (int s = 0; s < numSG; ++s) acc_q += sg_sum[s];
            r_out[bt * DV + i] = acc_q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    m_final[(b * DV + i) * DK + j] = m;
}
