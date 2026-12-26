// Copyright © 2026 RunAnywhere AI.

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Tokenizers
import XCTest

@testable import MLXVLM

/// Needs downloaded checkpoints; the `LFM3 real models` workflow sets the paths.
final class LFM3RealModelTests: XCTestCase {
    private struct Reference: Decodable {
        struct Option: Decodable {
            let key: String
            let description: String?
        }
        struct Case: Decodable {
            let id: String
            let type: String
            let instructions: String
            let options: [Option]?
            let levels: [String]?
            let whenTrue: String?
            let whenFalse: String?
            let tokens: [Int]
            let probabilities: [Double]

            enum CodingKeys: String, CodingKey {
                case id, type, instructions, options, levels, tokens, probabilities
                case whenTrue = "when_true"
                case whenFalse = "when_false"
            }

            var question: DecisionQuestion {
                let criteria: DecisionCriteria =
                    if let options {
                        .choice(options.map { DecisionOption($0.key, description: $0.description) })
                    } else if let levels {
                        .score(levels: levels)
                    } else {
                        .noul(whenTrue: whenTrue, whenFalse: whenFalse)
                    }
                return DecisionQuestion(id: id, instructions: instructions, criteria: criteria)
            }

            /// The reference lists yes before no; our answers list `false` first.
            var orderedProbabilities: [Double] {
                type == "noul" ? probabilities.reversed() : probabilities
            }
        }
        let state: String
        let cases: [Case]
    }

    private struct HubTokenizer: MLXLMCommon.Tokenizer {
        let inner: any Tokenizers.Tokenizer
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            inner.encode(text: text, addSpecialTokens: addSpecialTokens)
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            inner.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
        }
        func convertTokenToId(_ token: String) -> Int? { inner.convertTokenToId(token) }
        func convertIdToToken(_ id: Int) -> String? { inner.convertIdToToken(id) }
        var bosToken: String? { inner.bosToken }
        var eosToken: String? { inner.eosToken }
        var unknownToken: String? { inner.unknownToken }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try inner.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        }
    }

    private struct HubTokenizerLoader: TokenizerLoader {
        func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
            HubTokenizer(inner: try await Tokenizers.AutoTokenizer.from(modelFolder: directory))
        }
    }

    private func path(_ variable: String) throws -> URL {
        guard let path = ProcessInfo.processInfo.environment[variable] else {
            throw XCTSkip("\(variable) is not set")
        }
        return URL(fileURLWithPath: path)
    }

    func testD1MatchesLiquidAI() async throws {
        let directory = try path("LFM3_D1_MODEL_PATH")
        let reference = try JSONDecoder().decode(
            Reference.self, from: Data(contentsOf: path("LFM3_D1_REFERENCE_PATH")))
        let model = try await LFM3D1.load(from: directory, using: HubTokenizerLoader())

        for item in reference.cases {
            XCTAssertEqual(
                try model.promptTokens(state: reference.state, question: item.question),
                item.tokens, "\(item.id): the prompt differs")
        }
        let response = try model.decide(
            DecisionRequest(state: reference.state, questions: reference.cases.map(\.question)))
        for (item, answer) in zip(reference.cases, response.answers) {
            let expected = item.orderedProbabilities
            print("d1 \(item.id): \(answer.probabilities) reference \(expected)")
            XCTAssertEqual(answer.probabilities.count, expected.count)
            // The checkpoint here is 8-bit and the reference float32: 0.007 apart at most.
            for (value, wanted) in zip(answer.probabilities, expected) {
                XCTAssertEqual(value, wanted, accuracy: 0.02, item.id)
            }
        }

        // Log odds shrink with the temperature.
        func logOdds(temperature: Double) throws -> Double {
            let answer = try model.decide(
                DecisionRequest(state: reference.state, questions: [reference.cases[0].question]),
                temperature: temperature
            ).answers[0]
            return log(answer.probabilities[1] / answer.probabilities[0])
        }
        XCTAssertEqual(
            try logOdds(temperature: 1), 4 * (try logOdds(temperature: 4)), accuracy: 0.01)
    }

    func testOmniAnswersFromTextAndImage() async throws {
        let container = try await VLMModelFactory.shared.loadContainer(
            from: path("LFM3_OMNI_MODEL_PATH"), using: HubTokenizerLoader())
        let capital = try await answer(
            UserInput(prompt: "What is the capital of France? Answer with one word."),
            from: container)
        XCTAssertTrue(capital.lowercased().contains("paris"), capital)

        let red = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 256, height: 256))
        let color = try await answer(
            UserInput(
                prompt: "What color is this image? Answer with one word.",
                images: [.ciImage(red)]),
            from: container)
        XCTAssertTrue(color.lowercased().contains("red"), color)
    }

    private func answer(
        _ input: sending UserInput, from container: ModelContainer
    ) async throws -> String {
        let prepared = try await container.prepare(input: input)
        let stream = try await container.generate(
            input: prepared, parameters: GenerateParameters(maxTokens: 256, temperature: 0))
        var text = ""
        for await event in stream { text += event.chunk ?? "" }
        print("omni: \(text)")
        return text
    }
}
