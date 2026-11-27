import Foundation
import MLX
import PFCore

/// Stacked hierarchical memory cell coordinating multi-layer state transitions.
public final class MemoryCell: @unchecked Sendable {
    public let numLayers: Int
    public let inputDim: Int
    public let hiddenDim: Int
    public let layers: [StateTransitionLayer]

    public init(
        numLayers: Int,
        inputDim: Int,
        hiddenDim: Int,
        temporalConfig: TemporalConfiguration = TemporalConfiguration()
    ) {
        self.numLayers = numLayers
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim

        var createdLayers = [StateTransitionLayer]()
        for i in 0..<numLayers {
            let inD = (i == 0) ? inputDim : hiddenDim
            createdLayers.append(
                StateTransitionLayer(
                    inputDim: inD,
                    hiddenDim: hiddenDim,
                    temporalConfig: temporalConfig
                )
            )
        }
        self.layers = createdLayers
    }

    /// Parameter mapping for optimization.
    public var parameters: [String: MLXArray] {
        get {
            var params = [String: MLXArray]()
            for (i, layer) in layers.enumerated() {
                for (k, v) in layer.parameters {
                    params["layer_\(i)_\(k)"] = v
                }
            }
            return params
        }
        set {
            for (i, layer) in layers.enumerated() {
                var layerParams = [String: MLXArray]()
                let prefix = "layer_\(i)_"
                for (k, v) in newValue where k.hasPrefix(prefix) {
                    let subKey = String(k.dropFirst(prefix.count))
                    layerParams[subKey] = v
                }
                if !layerParams.isEmpty {
                    layer.parameters = layerParams
                }
            }
        }
    }

    /// Single time-step forward pass across all stacked layers:
    /// - Parameters:
    ///   - x: Input tensor of shape [Batch, inputDim]
    ///   - state: In-out persistent NeuralState of shape [numLayers, Batch, hiddenDim]
    ///   - normalizedDeltaTime: Optional delta time of shape [Batch, 1]
    /// - Returns: Final layer output of shape [Batch, hiddenDim]
    public func step(
        x: MLXArray,
        state: inout NeuralState,
        normalizedDeltaTime: MLXArray? = nil
    ) -> MLXArray {
        var layerInput = x
        var newLayerStates = [MLXArray]()
        newLayerStates.reserveCapacity(numLayers)

        for i in 0..<numLayers {
            let prevState = state.state[i] // [Batch, hiddenDim]
            let (nextState, layerOutput) = layers[i].step(
                x: layerInput,
                previousState: prevState,
                normalizedDeltaTime: normalizedDeltaTime
            )
            newLayerStates.append(expandedDimensions(nextState, axis: 0))
            layerInput = layerOutput
        }

        // Update persistent state in-place
        state.state = concatenated(newLayerStates, axis: 0) // [numLayers, Batch, hiddenDim]
        return layerInput
    }

    /// Full-sequence forward pass across all stacked layers:
    /// - Parameters:
    ///   - xSequence: Input sequence tensor [Batch, SequenceLength, inputDim]
    ///   - initialState: NeuralState with initial hidden states [numLayers, Batch, hiddenDim]
    ///   - normalizedDeltaTimes: Optional delta times [Batch, SequenceLength, 1]
    /// - Returns: Final layer sequence output [Batch, SequenceLength, hiddenDim] and updated state.
    public func forwardSequence(
        xSequence: MLXArray,
        initialState: NeuralState,
        normalizedDeltaTimes: MLXArray? = nil
    ) -> (outputs: MLXArray, finalState: NeuralState) {
        var layerInput = xSequence
        var finalLayerStates = [MLXArray]()
        finalLayerStates.reserveCapacity(numLayers)

        for i in 0..<numLayers {
            let layerInitial = initialState.state[i] // [Batch, hiddenDim]
            let (layerSeqOut, layerFinalState) = layers[i].forwardSequence(
                xSequence: layerInput,
                initialState: layerInitial,
                normalizedDeltaTimes: normalizedDeltaTimes
            )
            finalLayerStates.append(expandedDimensions(layerFinalState, axis: 0))
            layerInput = layerSeqOut
        }

        let updatedStateTensor = concatenated(finalLayerStates, axis: 0)
        let updatedState = NeuralState(state: updatedStateTensor, lastTimestamp: initialState.lastTimestamp)
        return (layerInput, updatedState)
    }

    /// Fast forward pass over prompt sequence computing only final step output and final state.
    public func forwardPrompt(
        xSequence: MLXArray,
        initialState: NeuralState
    ) -> (lastOutput: MLXArray, finalState: NeuralState) {
        var layerInput = xSequence
        var finalLayerStates = [MLXArray]()
        finalLayerStates.reserveCapacity(numLayers)
        var lastOut = MLXArray.zeros([1, 1])

        for i in 0..<numLayers {
            let layerInitial = initialState.state[i]
            if i == numLayers - 1 {
                let (out, layerFinalState) = layers[i].forwardPrompt(xSequence: layerInput, initialState: layerInitial)
                finalLayerStates.append(expandedDimensions(layerFinalState, axis: 0))
                lastOut = out
            } else {
                let (layerSeqOut, layerFinalState) = layers[i].forwardSequence(xSequence: layerInput, initialState: layerInitial)
                finalLayerStates.append(expandedDimensions(layerFinalState, axis: 0))
                layerInput = layerSeqOut
            }
        }

        let updatedStateTensor = concatenated(finalLayerStates, axis: 0)
        let updatedState = NeuralState(state: updatedStateTensor, lastTimestamp: initialState.lastTimestamp)
        return (lastOut, updatedState)
    }
}
