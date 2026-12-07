import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine

final class PFByteEngineTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    func testLosslessByteRoundTripASCII() {
        let encoder = ByteEncoder()
        let decoder = ByteDecoder()

        let original = "Hello, PFRealTime Stateful Neural Engine!"
        let tokens = encoder.encode(text: original)
        let recovered = decoder.decodeToString(tokens)

        XCTAssertEqual(original, recovered)
    }

    func testTurkishCharactersLosslessRoundTrip() {
        let encoder = ByteEncoder()
        let decoder = ByteDecoder()

        let turkishText = "Türkçe karakter testi: ğ, ş, ı, ö, ç, ü — Ğ, Ş, İ, Ö, Ç, Ü. Ağaç, ışık, çeşme."
        let tokens = encoder.encode(text: turkishText)
        let recovered = decoder.decodeToString(tokens)

        XCTAssertEqual(turkishText, recovered)
    }

    func testEmojisAndMathSymbolsRoundTrip() {
        let encoder = ByteEncoder()
        let decoder = ByteDecoder()

        let text = "Neural Stream 🚀🔥🧠 | Math: ∑_{i=1}^n x_i = ∫_0^∞ e^{-λt} dt ≈ 3.14159"
        let tokens = encoder.encode(text: text)
        let recovered = decoder.decodeToString(tokens)

        XCTAssertEqual(text, recovered)
    }

    func testStreamingDecoderIncrementalTurkish() {
        let streamingDecoder = StreamingByteDecoder()
        let turkishText = "İlker Şahin ve Çağlar Öztürk"
        let bytes = Array(turkishText.utf8)

        var streamedOutput = ""
        for byte in bytes {
            if let charStr = streamingDecoder.feed(byte) {
                streamedOutput += charStr
            }
        }
        streamedOutput += streamingDecoder.flush()

        XCTAssertEqual(streamedOutput, turkishText)
    }

    func testStreamingDecoderIncrementalEmoji() {
        let streamingDecoder = StreamingByteDecoder()
        let emoji = "🚀" // 4 bytes: 0xF0, 0x9F, 0x99, 0x80
        let bytes = Array(emoji.utf8)
        XCTAssertEqual(bytes.count, 4)

        // First 3 bytes should return nil
        XCTAssertNil(streamingDecoder.feed(bytes[0]))
        XCTAssertNil(streamingDecoder.feed(bytes[1]))
        XCTAssertNil(streamingDecoder.feed(bytes[2]))

        // 4th byte completes the rocket emoji
        let finalChar = streamingDecoder.feed(bytes[3])
        XCTAssertEqual(finalChar, "🚀")
    }

    func testStreamingDecoderCorruptedByteRecovery() {
        let streamingDecoder = StreamingByteDecoder()

        // Send an invalid lead byte (e.g. 0xFF) followed by valid ASCII
        let badRes = streamingDecoder.feed(0xFF)
        XCTAssertEqual(badRes, "\u{FFFD}")

        // Stream should immediately resume valid decoding
        let validRes = streamingDecoder.feed(UInt8(ascii: "A"))
        XCTAssertEqual(validRes, "A")
    }

    func testStreamingDecoderDoesNotMergeUTF8AcrossDocumentReset() {
        let decoder = StreamingByteDecoder()
        let decoded = decoder.feed([0xC3, ByteEncoder.resetTokenId, 0xA9])
        XCTAssertEqual(decoded, "\u{FFFD}\u{FFFD}")
        XCTAssertEqual(decoder.flush(), "")
    }

    func testStreamingDecoderPreservesCompleteScalarsAcrossBoundaries() {
        let decoder = StreamingByteDecoder()
        let tokens = [0xC3, 0xA9, ByteEncoder.resetTokenId, 0x41,
                      0xC3, ByteEncoder.eosTokenId, 0xA9]
        XCTAssertEqual(decoder.feed(tokens), "éA\u{FFFD}\u{FFFD}")
    }

    func testByteEmbeddingShape() {
        let embedding = ByteEmbedding(embeddingDim: 64, includeTemporal: true)
        XCTAssertEqual(embedding.weight.shape, [ByteEncoder.vocabSize, 64])

        let tokens = MLXArray([10, 20, 30, 40]).reshaped([1, 4])
        let deltaTimes = MLXArray([Float]([0.1, 0.2, 0.3, 0.4])).reshaped([1, 4, 1])

        let out = embedding(tokens: tokens, normalizedDeltaTime: deltaTimes)
        eval(out)

        XCTAssertEqual(out.shape, [1, 4, 64])
    }
}
