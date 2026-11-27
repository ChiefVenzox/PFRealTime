import Foundation
import MLX
import PFCore

/// Mathematical engine for associative parallel scans and rigorous recurrence analysis.
///
/// Theoretical Mathematical Foundation:
/// 1. Linear Recurrence:
///    Given state update: h_t = a_t * h_{t-1} + b_t
///    Define the binary operator ∘ over pairs (a, b):
///      (a_2, b_2) ∘ (a_1, b_1) = (a_2 * a_1, a_2 * b_1 + b_2)
///    Associativity Proof:
///      [(a_3, b_3) ∘ (a_2, b_2)] ∘ (a_1, b_1) = (a_3 * a_2, a_3 * b_2 + b_3) ∘ (a_1, b_1)
///                                              = (a_3 * a_2 * a_1, a_3 * a_2 * b_1 + a_3 * b_2 + b_3)
///      (a_3, b_3) ∘ [(a_2, b_2) ∘ (a_1, b_1)] = (a_3, b_3) ∘ (a_2 * a_1, a_2 * b_1 + b_2)
///                                              = (a_3 * a_2 * a_1, a_3 * (a_2 * b_1 + b_2) + b_3)
///                                              = (a_3 * a_2 * a_1, a_3 * a_2 * b_1 + a_3 * b_2 + b_3)
///    Both groupings produce identical results. Thus, ∘ is associative and can be computed
///    in O(log T) parallel steps using Blelloch prefix scan.
///
/// 2. Non-Linear Recurrence Incompatibility:
///    In PFRealTime's StateTransitionLayer:
///      S_t = (1 - g_t) * S_{t-1} + g_t * tanh(W_in * x_t + W_state * S_{t-1} + b)
///    Because S_{t-1} appears inside non-linear activation functions (tanh, sigmoid),
///    function composition is strictly non-associative:
///      f_2(f_1(S)) ≠ (f_2 ∘ f_1)(S) in any closed linear algebraic form.
///    Therefore, associative parallel scan CANNOT be applied to the non-linear recurrent state
///    without altering the underlying mathematical dynamics.
public struct ParallelScanEngine: Sendable {
    public init() {}

    /// Sequential reference implementation of linear recurrence h_t = a_t * h_{t-1} + b_t
    /// - Parameters:
    ///   - gates: Transition decay factors a_t of shape [Batch, SequenceLength, Dim]
    ///   - inputs: Input candidates b_t of shape [Batch, SequenceLength, Dim]
    ///   - initialState: Optional initial state [Batch, Dim]
    /// - Returns: Sequence of hidden states [Batch, SequenceLength, Dim]
    public static func linearSequentialScan(
        gates: MLXArray,
        inputs: MLXArray,
        initialState: MLXArray? = nil
    ) -> MLXArray {
        let B = gates.dim(0)
        let T = gates.dim(1)
        let D = gates.dim(2)

        var currentState = initialState ?? MLXArray.zeros([B, D])
        var outputs = [MLXArray]()
        outputs.reserveCapacity(T)

        for t in 0..<T {
            let a_t = gates[0..., t, 0...]
            let b_t = inputs[0..., t, 0...]
            currentState = (a_t * currentState) + b_t
            outputs.append(expandedDimensions(currentState, axis: 1))
        }

        return concatenated(outputs, axis: 1)
    }

    /// Parallel associative prefix scan for linear recurrence h_t = a_t * h_{t-1} + b_t.
    /// Uses logarithmic parallel reduction over the sequence dimension.
    public static func linearAssociativeScan(
        gates: MLXArray,
        inputs: MLXArray,
        initialState: MLXArray? = nil
    ) -> MLXArray {
        let B = gates.dim(0)
        let T = gates.dim(1)
        _ = gates.dim(2)

        var a = gates
        var b = inputs

        if let initS = initialState {
            // Incorporate initial state into first step: b_0 = b_0 + a_0 * h_init
            let b0 = b[0..., 0, 0...] + (a[0..., 0, 0...] * initS)
            let bRest = (T > 1) ? b[0..., 1..<T, 0...] : nil
            if let rest = bRest {
                b = concatenated([expandedDimensions(b0, axis: 1), rest], axis: 1)
            } else {
                b = expandedDimensions(b0, axis: 1)
            }
        }

        // Parallel associative scan up-sweep and down-sweep tree
        var step = 1
        while step < T {
            let leftA = a[0..., 0..<(T - step), 0...]
            let rightA = a[0..., step..<T, 0...]
            let leftB = b[0..., 0..<(T - step), 0...]
            let rightB = b[0..., step..<T, 0...]

            let newRightA = rightA * leftA
            let newRightB = (rightA * leftB) + rightB

            // Update slices
            let leftAKeep = a[0..., 0..<step, 0...]
            let leftBKeep = b[0..., 0..<step, 0...]

            a = concatenated([leftAKeep, newRightA], axis: 1)
            b = concatenated([leftBKeep, newRightB], axis: 1)

            step *= 2
        }

        return b
    }

    /// Verifies numerical equivalence between sequential and parallel linear scan.
    public static func verifyEquivalence(
        batchSize: Int = 2,
        sequenceLength: Int = 64,
        dim: Int = 128
    ) -> (maxDifference: Float, isEquivalent: Bool) {
        let gates = sigmoid(MLXRandom.normal([batchSize, sequenceLength, dim]))
        let inputs = MLXRandom.normal([batchSize, sequenceLength, dim])
        let initS = MLXRandom.normal([batchSize, dim])

        let seqOut = linearSequentialScan(gates: gates, inputs: inputs, initialState: initS)
        let parOut = linearAssociativeScan(gates: gates, inputs: inputs, initialState: initS)

        eval(seqOut, parOut)
        let diff = abs(seqOut - parOut)
        eval(diff)
        let maxD = diff.max().item(Float.self)

        return (maxD, maxD < 1e-4)
    }
}
