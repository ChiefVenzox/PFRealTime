import Foundation

/// Unique architectural configuration identifiers to prevent silent checkpoint mismatch.
public enum PFRTConfigID: String, Sendable, CaseIterable, Codable {
    // 1M Architectures
    case pfrt1M_rnn_deep          = "PFRT-1M-RNN-Deep-4L"           // 4 layers, Hidden 240, Emb 160: 1,031,784 params
    case pfrt1M_parallel_wide     = "PFRT-1M-Parallel-Wide-1L"      // 1 layer, State 512, Emb 352: 1,034,248 params
    case pfrt1M_adaptive_state    = "PFRT-1M-Adaptive-State"        // Multi-Timescale (Fast/Mid/Slow): 1,035,307 params
    case pfrt1M_hierarchical_compute = "PFRT-1M-Hierarchical-Compute" // Dual-Rate Hierarchical State: 1,056,011 params
    case pfrt1M_adaptive_v2       = "PFRT-1M-Adaptive-State-V2"     // Softplus Retention & Cross-Scale: 1,093,447 params
    case pfrt1M_adaptive_v3       = "PFRT-1M-Adaptive-State-V3"     // 4-Band Long-Horizon Softplus & Write-Gate: 1,175,692 params
    case pfrt1M_adaptive_v4       = "PFRT-1M-Adaptive-State-V4"     // State-Dependent Retention & Highway: 1,332,108 params
    case pfrt1M_hierarchical_v2   = "PFRT-1M-Hierarchical-Compute-V2" // 3-Level Differentiable Hierarchy: 1,188,489 params
    case pfrt1M_hierarchical_v3   = "PFRT-1M-Hierarchical-Compute-V3" // Uncertainty-Modulated Adaptive Depth: 1,222,545 params
    case pfrt1M_unified_v1        = "PFRT-1M-Unified-V1"            // UnifiedState V1: ~1.15M params
    case pfrt1M_unified_v2        = "PFRT-1M-Unified-V2"            // UnifiedState V2 (Top-1 Sparse MoE + Matrix Memory): 998,119 params
    case pfrt1M_unified_v3        = "PFRT-1M-Unified-V3"            // UnifiedState V3 (Learned Rep + MoE + Matrix V2): ~1.0M params

    // 3M Architectures (Audited Phase 17 Architecture Identity)
    case pfrt3M_parallel_dense    = "PFRT-3M-Parallel-Dense-1L"     // 1 layer, State 1024, Emb 512: 3,033,352 params

    // 10M Architectures
    case pfrt10M_rnn_deep         = "PFRT-10M-RNN-Deep-8L"          // 8 layers, Hidden 560, Emb 384: 10,321,640 params
    case pfrt10M_parallel_single  = "PFRT-10M-Parallel-Single-1L"   // 1 layer, State 1792, Emb 1024: 9,470,728 params
    case pfrt10M_parallel_multi   = "PFRT-10M-Parallel-Multi-4L"    // 4 layers, State 1792, Emb 1024: 10,299,656 params

    // 50M Architectures
    case pfrt50M_parallel_single  = "PFRT-50M-Parallel-Single-1L"   // 1 layer, State 4096, Emb 2304: 46,803,208 params
    case pfrt50M_parallel_multi   = "PFRT-50M-Parallel-Multi-6L"    // 6 layers, State 2048, Input 1024: 50,927,880 params
    case pfrt50M_rnn_deep         = "PFRT-50M-RNN-Deep-14L"         // 14 layers, Hidden 944, Emb 640: 50,407,016 params

    // 124M Architecture
    case pfrt124M_parallel        = "PFRT-124M-Parallel-12L"        // 12 layers, State 1792, Input 768: 126,499,080 params

    // 500M Architecture
    case pfrt500M_parallel        = "PFRT-500M-Parallel-24L"        // 24 layers, State 3456, Input 1536: 510,778,632 params

    // 1B Target Architectures (Phase 15 Verified & Phase 16 Candidates)
    case pfrt1B_parallel_dense    = "PFRT-1B-Parallel-Dense-27L"    // 27 layers, State 4608, Input 2048: 1,020,836,616 params (+2.08% target)
    case pfrt1B_factorized        = "PFRT-1B-Factorized-Rank512"    // 27 layers, Low-Rank Projections: 520,384,104 params
    case pfrt1B_grouped           = "PFRT-1B-Grouped-Transitions"   // 27 layers, 4-Group Transitions: 780,450,216 params
    case pfrt1B_parallel_sparse   = "PFRT-1B-Parallel-Sparse-MoE"   // 16 layers, 8 experts (Top-1 active): ~1,012,000,000 params
    case pfrt1B_multiscale        = "PFRT-1B-Multiscale-Parallel"   // Multi-timescale parallel state: ~1,008,000,000 params
    case pfrt1B_memory_efficient  = "PFRT-1B-Memory-Efficient-28L"  // 28 layers, Shared Projections: ~998,000,000 params

    /// Verified parameter count associated with each configuration.
    public var verifiedParameters: Int {
        switch self {
        case .pfrt1M_rnn_deep:          return 1_031_784
        case .pfrt1M_parallel_wide:     return 1_034_248
        case .pfrt1M_adaptive_state:    return 1_035_307
        case .pfrt1M_hierarchical_compute: return 1_056_011
        case .pfrt1M_adaptive_v2:       return 1_093_447
        case .pfrt1M_adaptive_v3:       return 1_175_692
        case .pfrt1M_adaptive_v4:       return 1_332_108
        case .pfrt1M_hierarchical_v2:   return 1_188_489
        case .pfrt1M_hierarchical_v3:   return 1_222_545
        case .pfrt1M_unified_v1:        return 1_152_360
        case .pfrt1M_unified_v2:        return 998_119
        case .pfrt1M_unified_v3:        return 1_004_520
        case .pfrt3M_parallel_dense:    return 3_033_352
        case .pfrt10M_rnn_deep:         return 10_321_640
        case .pfrt10M_parallel_single:  return 9_470_728
        case .pfrt10M_parallel_multi:   return 10_299_656
        case .pfrt50M_parallel_single:  return 46_803_208
        case .pfrt50M_parallel_multi:   return 50_927_880
        case .pfrt50M_rnn_deep:         return 50_407_016
        case .pfrt124M_parallel:        return 126_499_080
        case .pfrt500M_parallel:        return 510_778_632
        case .pfrt1B_parallel_dense:    return 1_020_836_616
        case .pfrt1B_factorized:        return 520_384_104
        case .pfrt1B_grouped:           return 780_450_216
        case .pfrt1B_parallel_sparse:   return 1_012_450_816
        case .pfrt1B_multiscale:        return 1_008_320_512
        case .pfrt1B_memory_efficient:  return 998_640_800
        }
    }

    /// Primary architectural category.
    public var architectureFamily: String {
        switch self {
        case .pfrt1M_rnn_deep, .pfrt10M_rnn_deep, .pfrt50M_rnn_deep:
            return "Multi-Layer Sequential RNN"
        case .pfrt1M_parallel_wide, .pfrt3M_parallel_dense, .pfrt10M_parallel_single, .pfrt50M_parallel_single:
            return "Single-Layer Wide Associative Parallel Scan"
        case .pfrt1M_adaptive_state, .pfrt1M_adaptive_v2, .pfrt1M_adaptive_v3, .pfrt1M_adaptive_v4:
            return "Multi-Timescale Adaptive State Recurrence"
        case .pfrt1M_hierarchical_compute, .pfrt1M_hierarchical_v2, .pfrt1M_hierarchical_v3:
            return "Dual-Rate Hierarchical State Architecture"
        case .pfrt10M_parallel_multi, .pfrt50M_parallel_multi, .pfrt124M_parallel, .pfrt500M_parallel, .pfrt1B_parallel_dense, .pfrt1B_memory_efficient:
            return "Deep Stacked Associative Parallel Scan"
        case .pfrt1B_factorized, .pfrt1B_grouped:
            return "Accelerated Low-Rank / Grouped Parallel Scan"
        case .pfrt1M_unified_v1, .pfrt1M_unified_v2, .pfrt1M_unified_v3, .pfrt1B_parallel_sparse:
            return "Unified Sparse MoE with Associative Matrix Memory"
        case .pfrt1B_multiscale:
            return "Hierarchical Multi-Timescale Parallel State"
        }
    }
}

/// Registry and validator ensuring checkpoints match declared configurations.
public struct ArchitectureRegistry: Sendable {
    public static func validate(configID: PFRTConfigID, actualParameterCount: Int) -> Bool {
        return actualParameterCount == configID.verifiedParameters
    }

    public static func describeIncompatibility(idA: PFRTConfigID, idB: PFRTConfigID) -> String {
        return "Incompatible configurations: [\(idA.rawValue)] (\(idA.verifiedParameters) params, \(idA.architectureFamily)) vs [\(idB.rawValue)] (\(idB.verifiedParameters) params, \(idB.architectureFamily)). Checkpoints cannot be silently transferred."
    }
}
