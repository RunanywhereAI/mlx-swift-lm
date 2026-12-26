// Copyright © 2026 RunAnywhere AI.

import Foundation
import MLX
import MLXLMCommon

/// LiquidAI d1-2B: a decision model on LFM3-VL that answers from one forward pass.
///
/// Follows the reference code in `LiquidAI/d1-2B` with each question read alone.
/// Text only: the images and the typed answers (spans, numbers, boxes) are not ported.
public final class LFM3D1 {
    static let maximumPromptTokens = 32768

    let backbone: LFM3VL
    public let tokenizer: any Tokenizer
    public let calibration: D1Calibration
    private let promptFormat: D1Prompt.Format

    init(
        backbone: LFM3VL, tokenizer: any Tokenizer, calibration: D1Calibration,
        promptFormat: D1Prompt.Format
    ) {
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.calibration = calibration
        self.promptFormat = promptFormat
    }

    public static func load(from directory: URL, using tokenizerLoader: any TokenizerLoader)
        async throws -> LFM3D1
    {
        let configuration = try LFM3D1Configuration(directory: directory)
        let calibration = try LFM3D1Calibration.load(from: directory)
        let context = try await VLMModelFactory.shared.load(from: directory, using: tokenizerLoader)
        guard let backbone = context.model as? LFM3VL else {
            throw DecisionError.unsupportedCheckpoint("d1 on LFM3 needs model_type lfm3_vl")
        }
        return LFM3D1(
            backbone: backbone, tokenizer: context.tokenizer, calibration: calibration,
            promptFormat: configuration.promptFormat)
    }

    /// - Parameter temperature: replaces the checkpoint's calibration temperature.
    public func decide(_ request: DecisionRequest, temperature: Double? = nil) throws
        -> DecisionResponse
    {
        guard !request.questions.isEmpty else {
            throw DecisionError.invalidRequest("at least one question is required")
        }
        guard Set(request.questions.map(\.id)).count == request.questions.count else {
            throw DecisionError.invalidRequest("question ids must be unique")
        }
        guard request.images.isEmpty else {
            throw DecisionError.invalidRequest("d1 on LFM3 reads text only")
        }
        let calibration = try temperature.map { try D1Calibration(temperature: $0) }
            ?? self.calibration
        var answers: [DecisionAnswer] = []
        var inputTokens = 0
        for question in request.questions {
            let (answer, tokenCount) = try decide(
                question, state: request.state, calibration: calibration)
            answers.append(answer)
            inputTokens += tokenCount
        }
        return DecisionResponse(
            answers: answers,
            usage: DecisionUsage(inputTokens: inputTokens, sequences: answers.count))
    }

    private func decide(
        _ question: DecisionQuestion, state: String, calibration: D1Calibration
    ) throws -> (answer: DecisionAnswer, tokenCount: Int) {
        let d1Question = try D1Question(question)
        let (prompt, tokens) = try encode(state: state, question: d1Question)
        guard tokens.count <= Self.maximumPromptTokens else {
            throw DecisionError.tooLong(
                "question '\(question.id)' needs \(tokens.count) tokens, the limit is \(Self.maximumPromptTokens)"
            )
        }
        let row = backbone.answerLogits(tokens)
        let readout = try D1Readout.answer(
            logProbabilities: row - logSumExp(row, axis: -1), prompt: prompt,
            question: d1Question, inputTokens: tokens.count, calibration: calibration)
        let byLabel = Dictionary(uniqueKeysWithValues: zip(readout.labels, readout.probabilities))
        let probabilities = question.options.keys.compactMap { byLabel[$0] }
        return (try DecisionAnswer(question: question, probabilities: probabilities), tokens.count)
    }

    func promptTokens(state: String, question: DecisionQuestion) throws -> [Int] {
        try encode(state: state, question: D1Question(question)).tokens
    }

    private func encode(state: String, question: D1Question) throws
        -> (prompt: D1Prompt, tokens: [Int])
    {
        let prompt = try D1Prompt(
            state: state, question: question, tokenizer: tokenizer, format: promptFormat)
        return (prompt, D1TokenEncoding.encode(prompt.text, tokenizer: tokenizer))
    }
}

extension LFM3VL {
    /// Vocabulary logits after the last token, with the whole prompt read both ways on
    /// the full-attention layers. That is how d1 was trained; the other layers stay causal.
    func answerLogits(_ tokens: [Int]) -> MLXArray {
        let hidden = languageModel.model(
            MLXArray(tokens).expandedDimensions(axis: 0),
            masks: .init(fullAttention: MLXFast.ScaledDotProductAttentionMaskMode.none))
        return languageModel.logits(hidden[0..., (-1)..., 0...])[0, 0].asType(.float32)
    }
}

extension D1Question {
    init(_ question: DecisionQuestion) throws {
        guard let instructions = question.instructions,
            !instructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else {
            throw DecisionError.invalidRequest("question '\(question.id)' needs instructions")
        }
        switch question.criteria {
        case .noul(let whenTrue, let whenFalse):
            self = .noul(instructions: instructions, yes: whenTrue, no: whenFalse)
        case .choice(let options):
            guard !options.isEmpty, Set(options.map(\.key)).count == options.count else {
                throw DecisionError.invalidRequest(
                    "question '\(question.id)' needs options with unique keys")
            }
            self = .choice(
                instructions: instructions,
                options: options.map { D1Option($0.key, description: $0.description) })
        case .score(let levels):
            guard (2 ... 10).contains(levels.count) else {
                throw DecisionError.invalidRequest("question '\(question.id)' needs 2 to 10 levels")
            }
            self = .score(instructions: instructions, levels: levels)
        }
    }
}

/// The parts of `config.json` that say how a d1 checkpoint on LFM3 was trained.
struct LFM3D1Configuration: Decodable {
    /// Attention modes in which a lone question reads its whole prompt both ways.
    private static let wholePromptAttention: Set<String> = ["prompt", "set"]

    private struct AutoMap: Decodable {
        let model: String
        enum CodingKeys: String, CodingKey { case model = "AutoModel" }
    }

    let promptFormat: D1Prompt.Format

    enum CodingKeys: String, CodingKey {
        case autoMap = "auto_map"
        case attention = "d1_attention"
        case codes = "d1_codes"
    }

    init(directory: URL) throws {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        self = try JSONDecoder().decode(Self.self, from: data)
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let model = try container.decodeIfPresent(AutoMap.self, forKey: .autoMap)?.model
        guard model?.hasSuffix(".D1Model") == true else {
            throw DecisionError.unsupportedCheckpoint("auto_map does not name D1Model")
        }
        let attention = try container.decodeIfPresent(String.self, forKey: .attention)
        guard let attention, Self.wholePromptAttention.contains(attention) else {
            throw DecisionError.unsupportedCheckpoint(
                "d1_attention '\(attention ?? "causal")' is not supported")
        }
        // An LFM3 reply without reasoning opens and closes the reasoning block at once.
        promptFormat = .init(
            lead: "<think></think>",
            usesLetterPairs: try container.decodeIfPresent(Int.self, forKey: .codes) == 2)
    }
}

/// `calibration.json`: one temperature for every question type.
struct LFM3D1Calibration: Decodable {
    let temperature: Double

    enum CodingKeys: String, CodingKey {
        case temperature = "default"
        case temperatures
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let perType = try container.decodeIfPresent([String: Double].self, forKey: .temperatures)
        guard perType?.isEmpty != false else {
            throw DecisionError.unsupportedCheckpoint("per-type temperatures are not supported")
        }
        temperature = try container.decodeIfPresent(Double.self, forKey: .temperature) ?? 1
    }

    static func load(from directory: URL) throws -> D1Calibration {
        let url = directory.appendingPathComponent("calibration.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return try D1Calibration() }
        let file = try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        return try D1Calibration(temperature: file.temperature)
    }
}
