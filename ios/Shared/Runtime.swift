import Foundation
import CoreML

struct Fixture: Decodable {
    let text: String
    let ids: [Int]
    let logit: Double
}

struct Metadata: Decodable {
    let alphabet: [Int]
    let threshold: Double
    let checkpoint: String
    let fixtures: [Fixture]
}

struct ResultRow {
    let score: Double
    let vector: [Double]
    let extra: Double?
    let threshold: Double
    var verdict: String {
        if score > threshold { return "스팸 후보" }
        if let extra = extra, extra > threshold { return "검토 권장" }
        return "통과"
    }
}

enum CheckError: Error { case assets, output, mismatch }

final class Runtime {
    let metadata: Metadata
    private let ids: [UInt32: Int]
    private let model: MLModel

    init(_ units: MLComputeUnits) throws {
        guard let meta = Bundle.main.url(forResource: "Metadata", withExtension: "json"),
              let url = Bundle.main.url(forResource: "AdaptiveCNN", withExtension: "mlmodelc")
        else { throw CheckError.assets }
        let data = try JSONDecoder().decode(Metadata.self, from: Data(contentsOf: meta))
        metadata = data
        ids = Dictionary(uniqueKeysWithValues: data.alphabet.enumerated().map {
            (UInt32($0.element), $0.offset + 4)
        })
        let config = MLModelConfiguration()
        config.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: config)
    }

    static func normalize(_ raw: String) -> (String, Bool) {
        var text = raw.precomposedStringWithCompatibilityMapping
            .folding(options: .caseInsensitive, locale: Locale(identifier: "en_US_POSIX"))
            .replacingOccurrences(of: #"\p{Cf}"#, with: "", options: .regularExpression)
        let origin = #"[\[【(]\s*국\s*제\s*발\s*신\s*[\]】)]"#
        let international = text.range(of: origin, options: .regularExpression) != nil
        text = text.replacingOccurrences(of: origin, with: " ", options: .regularExpression)
            .replacingOccurrences(of: #"https?://\S+|www\.\S+"#, with: " <url> ", options: .regularExpression)
            .replacingOccurrences(of: #"\d+"#, with: "#", options: .regularExpression)
            .split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        let scalars = text.unicodeScalars.prefix(512).map { $0.value }
        return (String(decoding: scalars, as: UTF32.self), international)
    }

    func encode(_ text: String) -> [Int] {
        [2] + text.unicodeScalars.prefix(512).map { ids[$0.value] ?? 1 } + [3]
    }

    func forward(_ encoded: [Int]) throws -> (Double, [Double]) {
        guard encoded.count <= 514 else { throw CheckError.output }
        let input = try MLMultiArray(shape: [1, 514], dataType: .int32)
        for i in 0..<514 { input[i] = NSNumber(value: i < encoded.count ? encoded[i] : 0) }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["tokens": input])
        let y = try model.prediction(from: provider)
        guard let score = y.featureValue(for: "logit")?.multiArrayValue?[0].doubleValue,
              score.isFinite,
              let vector = y.featureValue(for: "features")?.multiArrayValue, vector.count == 128
        else { throw CheckError.output }
        return (score, (0..<128).map { vector[$0].doubleValue })
    }

    static func compact(_ text: String) -> String {
        text.replacingOccurrences(of: #"[^\p{L}\p{N}_#]"#, with: "", options: .regularExpression)
    }

    func check(_ body: String) throws -> ResultRow {
        let (text, international) = Self.normalize(body)
        let compact = Self.compact(text)
        guard !compact.isEmpty else { throw CheckError.output }
        let (score, vector) = try forward(encode(text))
        let extra: Double? = international ? try forward(encode(compact)).0 : nil
        return ResultRow(score: score, vector: vector, extra: extra, threshold: metadata.threshold)
    }

    func verify() throws -> Double {
        guard !metadata.fixtures.isEmpty else { throw CheckError.assets }
        var maxError = 0.0
        for item in metadata.fixtures {
            let encoded = encode(Self.normalize(item.text).0)
            guard encoded == item.ids else { throw CheckError.mismatch }
            let score = try forward(encoded).0
            maxError = max(maxError, abs(score - item.logit))
            guard maxError < 0.1, (score > metadata.threshold) == (item.logit > metadata.threshold)
            else { throw CheckError.mismatch }
        }
        return maxError
    }
}
