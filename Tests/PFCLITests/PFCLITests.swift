import XCTest
import ArgumentParser
import PFCore
import PFTraining
@testable import PFCLI

final class PFCLITests: XCTestCase {

    // MARK: - Help Flags & Usage Output

    func testRootHelpFlagsExitWithSuccess() throws {
        for args in [["--help"], ["-h"]] {
            do {
                _ = try PFCLI.parseAsRoot(args)
                XCTFail("Expected help request to throw CleanExit for args: \(args)")
            } catch {
                XCTAssertEqual(
                    PFCLI.exitCode(for: error),
                    .success,
                    "Root help args \(args) must exit with status 0, got error: \(error)"
                )
                let message = PFCLI.fullMessage(for: error)
                XCTAssertTrue(message.contains("USAGE:"), "Expected usage text for args \(args)")
                XCTAssertTrue(message.contains("train-sustained"), "Expected train-sustained in root help")
                XCTAssertTrue(message.contains("chat"), "Expected chat in root help")
                XCTAssertTrue(message.contains("benchmark"), "Expected benchmark in root help")
                XCTAssertTrue(message.contains("overfit"), "Expected overfit in root help")
            }
        }

        // Empty arguments return root PFCLI whose run() throws CleanExit.helpRequest (exit 0).
        var emptyCmd = try PFCLI.parseAsRoot([])
        XCTAssertTrue(emptyCmd is PFCLI)
        do {
            try emptyCmd.run()
            XCTFail("Expected empty-args PFCLI.run() to throw CleanExit.helpRequest")
        } catch {
            XCTAssertEqual(PFCLI.exitCode(for: error), .success)
        }

        // `help` and `help <subcommand>` parse to ArgumentParser's built-in help command and exit 0.
        for helpArgs in [["help"], ["help", "train-sustained"], ["help", "chat"]] {
            var helpCmd = try PFCLI.parseAsRoot(helpArgs)
            do {
                try helpCmd.run()
            } catch {
                XCTAssertEqual(
                    PFCLI.exitCode(for: error),
                    .success,
                    "Help subcommand \(helpArgs) must exit with status 0, got error: \(error)"
                )
            }
        }
    }

    func testSubcommandHelpFlagsExitWithSuccess() {
        let cases: [[String]] = [
            ["train-sustained", "--help"],
            ["train-sustained", "-h"],
            ["chat", "--help"],
            ["chat", "-h"],
            ["benchmark", "--help"],
            ["overfit", "--help"],
            ["train", "--help"],
            ["compare-baseline", "--help"],
            ["interactive", "--help"],
            ["eval-phase28", "--help"],
            ["eval-phase26-completion", "--help"],
            ["eval-post-training", "--help"],
            ["phase28", "--help"],
        ]

        for args in cases {
            do {
                _ = try PFCLI.parseAsRoot(args)
                XCTFail("Expected help request to throw CleanExit for args: \(args)")
            } catch {
                XCTAssertEqual(
                    PFCLI.exitCode(for: error),
                    .success,
                    "Subcommand help args \(args) must exit with status 0"
                )
                XCTAssertTrue(
                    PFCLI.fullMessage(for: error).contains("USAGE:"),
                    "Expected usage text for args \(args)"
                )
            }
        }
    }

    func testGeneratedHelpIncludesActiveFlags() {
        let sustainedHelp = TrainSustainedCommand.helpMessage()
        XCTAssertTrue(sustainedHelp.contains("--max-steps"))
        XCTAssertTrue(sustainedHelp.contains("--duration-seconds"))
        XCTAssertTrue(sustainedHelp.contains("--offline"))
        XCTAssertTrue(sustainedHelp.contains("--initial-checkpoint"))
        XCTAssertTrue(sustainedHelp.contains("--repo-qa-index"))
        XCTAssertTrue(sustainedHelp.contains("--repo-qa-share"))
        XCTAssertTrue(sustainedHelp.contains("--curriculum-stage"))
        XCTAssertTrue(sustainedHelp.contains("--execution-mode"))

        let chatHelp = ChatCommand.helpMessage()
        XCTAssertTrue(chatHelp.contains("--prompt"))
        XCTAssertTrue(chatHelp.contains("--mode"))
        XCTAssertTrue(chatHelp.contains("--lang"))
        XCTAssertTrue(chatHelp.contains("--max-bytes"))
        XCTAssertTrue(chatHelp.contains("--checkpoint-dir"))

        let benchmarkHelp = BenchmarkCommand.helpMessage()
        XCTAssertTrue(benchmarkHelp.contains("--profile"))

        let overfitHelp = OverfitCommand.helpMessage()
        XCTAssertTrue(overfitHelp.contains("--profile"))
        XCTAssertTrue(overfitHelp.contains("--epochs"))
        XCTAssertTrue(overfitHelp.contains("--text"))
    }

    // MARK: - Benchmark & Overfit Profile Wiring

    func testBenchmarkProfileSelection() throws {
        let defaultCmd = try XCTUnwrap(try PFCLI.parseAsRoot(["benchmark"]) as? BenchmarkCommand)
        XCTAssertEqual(defaultCmd.profile, .micro)

        let microCmd = try XCTUnwrap(try PFCLI.parseAsRoot(["benchmark", "--profile", "micro"]) as? BenchmarkCommand)
        XCTAssertEqual(microCmd.profile, .micro)

        let oneMCmd = try XCTUnwrap(try PFCLI.parseAsRoot(["benchmark", "--profile", "1m"]) as? BenchmarkCommand)
        XCTAssertEqual(oneMCmd.profile, .pfrt1M)

        let tenMCmd = try XCTUnwrap(try PFCLI.parseAsRoot(["benchmark", "--profile", "10m"]) as? BenchmarkCommand)
        XCTAssertEqual(tenMCmd.profile, .pfrt10M)
    }

    func testOverfitDocumentedExampleParsesProfileAndEpochs() throws {
        let cmd = try XCTUnwrap(
            try PFCLI.parseAsRoot(["overfit", "--profile", "micro", "--epochs", "150"]) as? OverfitCommand
        )
        XCTAssertEqual(cmd.profile, .micro)
        XCTAssertEqual(cmd.epochs, 150)
        XCTAssertEqual(cmd.text, "PFRealTime Stateful Engine")

        let tenMCmd = try XCTUnwrap(
            try PFCLI.parseAsRoot(["overfit", "--profile", "10m", "--epochs", "25", "--text", "Hello"]) as? OverfitCommand
        )
        XCTAssertEqual(tenMCmd.profile, .pfrt10M)
        XCTAssertEqual(tenMCmd.epochs, 25)
        XCTAssertEqual(tenMCmd.text, "Hello")
    }

    // MARK: - Command & Option Aliases

    func testCommandAliasesResolveToCanonicalSubcommands() throws {
        let chatAlias = try PFCLI.parseAsRoot(["interactive-unified", "--mode", "dialogue", "--lang", "tr"])
        let chatCmd = try XCTUnwrap(chatAlias as? ChatCommand)
        XCTAssertEqual(chatCmd.resolvedUnifiedMode, .experimentalDialogue)
        XCTAssertEqual(chatCmd.lang, .turkish)

        let evalAlias = try PFCLI.parseAsRoot(["evaluate-post-training"])
        XCTAssertTrue(evalAlias is EvalPostTrainingCommand)
    }

    func testChatAliasesAndSpecialModes() throws {
        let qaCmd = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "chat",
                "--checkpoint-dir", "Checkpoints/local_quickstart/latest",
                "--mode", "qa",
                "--temp", "0.7",
                "--topk", "32",
                "--topp", "0.85",
                "--max-bytes", "128",
                "--seed", "99",
                "--prompt", "Hello",
            ]) as? ChatCommand
        )
        XCTAssertEqual(qaCmd.checkpointDir, "Checkpoints/local_quickstart/latest")
        XCTAssertEqual(qaCmd.resolvedUnifiedMode, .experimentalDialogue)
        XCTAssertTrue(qaCmd.effectiveResetEachTurn)
        XCTAssertEqual(qaCmd.temperature, 0.7, accuracy: 1e-6)
        XCTAssertEqual(qaCmd.topK, 32)
        XCTAssertEqual(qaCmd.topP, 0.85, accuracy: 1e-6)
        XCTAssertEqual(qaCmd.maxBytes, 128)
        XCTAssertEqual(qaCmd.seed, 99)
        XCTAssertEqual(qaCmd.prompt, "Hello")

        let isolatedCmd = try XCTUnwrap(
            try PFCLI.parseAsRoot(["chat", "--mode", "dialogue_isolated", "--lang", "none"]) as? ChatCommand
        )
        XCTAssertEqual(isolatedCmd.resolvedUnifiedMode, .experimentalDialogue)
        XCTAssertTrue(isolatedCmd.effectiveResetEachTurn)
        XCTAssertEqual(isolatedCmd.lang, .unconditioned)
    }

    // MARK: - Documented README / Examples Commands

    func testDocumentedQuickstartAndRepoQACommandsParse() throws {
        let quickstart = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "train-sustained",
                "--model", "PFUnifiedNeuralArchitectureV1",
                "--max-steps", "30",
                "--duration-seconds", "30",
                "--corpus-dir", "Datasets/local_quickstart_corpus",
                "--checkpoint-dir", "Checkpoints/local_quickstart",
                "--offline",
            ]) as? TrainSustainedCommand
        )
        XCTAssertEqual(quickstart.model, .v1)
        XCTAssertEqual(quickstart.maxSteps, 30)
        XCTAssertEqual(quickstart.durationSeconds, 30)
        XCTAssertEqual(quickstart.corpusDir, "Datasets/local_quickstart_corpus")
        XCTAssertEqual(quickstart.checkpointDir, "Checkpoints/local_quickstart")
        XCTAssertTrue(quickstart.offline)

        let repoQA = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "train-sustained",
                "--model", "PFUnifiedNeuralArchitectureV3-10M-Delta",
                "--offline",
                "--repo-qa-index", "Datasets/repository_qa/qa_records_phase28.json",
                "--repo-qa-share", "0.75",
                "--replay-ratio", "0.50",
                "--factual-qa-ratio", "0.40",
                "--dialogue-ratio", "0.05",
                "--context-task-ratio", "0.05",
                "--learning-rate", "0.00002",
                "--min-lr", "0.000004",
                "--warmup-steps", "10",
                "--initial-checkpoint", "Checkpoints/phase28_production_delta_10m/best_combined_validation",
                "--checkpoint-dir", "Checkpoints/repository_qa_experiment",
                "--max-steps", "200",
                "--duration-seconds", "600",
            ]) as? TrainSustainedCommand
        )
        XCTAssertEqual(repoQA.model, .v3_10M_Delta)
        XCTAssertEqual(repoQA.repoQAShare, 0.75, accuracy: 1e-9)
        XCTAssertEqual(repoQA.replayRatio ?? -1, 0.50, accuracy: 1e-9)
        XCTAssertEqual(repoQA.factualQARatio ?? -1, 0.40, accuracy: 1e-9)
        XCTAssertEqual(repoQA.dialogueRatio ?? -1, 0.05, accuracy: 1e-9)
        XCTAssertEqual(repoQA.contextTaskRatio ?? -1, 0.05, accuracy: 1e-9)
        XCTAssertEqual(repoQA.warmupSteps, 10)
        XCTAssertEqual(repoQA.maxSteps, 200)
        XCTAssertTrue(repoQA.offline)

        let sustained10M = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "train-sustained",
                "--model", "PFUnifiedNeuralArchitectureV2-10M",
                "--duration-hours", "8.0",
                "--optimizer", "metal-8bit",
                "--learning-rate", "2.5e-4",
                "--batch-size", "2",
                "--chunk-size", "1024",
                "--checkpoint-interval-mins", "15",
                "--corpus-dir", "Datasets/corpus_phase26",
                "--checkpoint-dir", "Checkpoints/phase26_production_10m",
                "--initial-checkpoint", "Checkpoints/phase26_production_10m/best_validation",
                "--curriculum-stage", "stage_a",
                "--execution-mode", "sequential-fallback",
                "--resume",
            ]) as? TrainSustainedCommand
        )
        XCTAssertEqual(sustained10M.model, .v2_10M)
        XCTAssertEqual(sustained10M.optimizer, .metal8Bit)
        XCTAssertEqual(sustained10M.batchSize, 2)
        XCTAssertEqual(sustained10M.chunkSize, 1024)
        XCTAssertEqual(sustained10M.curriculumStage, .stageA)
        XCTAssertEqual(sustained10M.executionMode, .sequentialFallback)
        XCTAssertTrue(sustained10M.resume)

        let chatDoc = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "chat",
                "--checkpoint-dir", "Checkpoints/phase26_production_10m/best_validation",
                "--mode", "dialogue",
                "--lang", "auto",
                "--temperature", "0.72",
                "--top-k", "40",
                "--top-p", "0.90",
                "--max-bytes", "256",
            ]) as? ChatCommand
        )
        XCTAssertEqual(chatDoc.resolvedUnifiedMode, .experimentalDialogue)
        XCTAssertEqual(chatDoc.lang, .autoDetect)
        XCTAssertEqual(chatDoc.maxBytes, 256)
    }

    func testAllPhaseAndUtilitySubcommandsParse() throws {
        let zeroArgCommands = [
            "scaling-report",
            "audit",
            "experiments",
            "verify-generations",
            "eval-post-training",
            "evaluate-post-training",
            "phase5", "phase6", "phase7", "phase8", "phase9", "phase10",
            "phase11", "phase12", "phase13", "phase14", "phase15", "phase16",
            "phase17", "phase18", "phase19", "phase20", "phase21", "phase21-sample",
            "phase22", "phase22-sample", "phase23", "phase23-sample", "phase24",
            "phase25", "phase26", "phase27", "phase28",
        ]
        for name in zeroArgCommands {
            _ = try PFCLI.parseAsRoot([name])
        }

        let interactiveCmd = try XCTUnwrap(
            try PFCLI.parseAsRoot(["interactive", "--profile", "124m", "-c", "my_ckpt"]) as? InteractiveCommand
        )
        XCTAssertEqual(interactiveCmd.profile, .pfrt124M)
        XCTAssertEqual(interactiveCmd.checkpoint, "my_ckpt")

        let eval26 = try XCTUnwrap(
            try PFCLI.parseAsRoot([
                "eval-phase26-completion",
                "--checkpoint-dir", "Checkpoints/phase26_production_10m/best_validation",
                "--max-test-bytes", "4096",
            ]) as? EvalPhase26CompletionCommand
        )
        XCTAssertEqual(eval26.checkpointDir, "Checkpoints/phase26_production_10m/best_validation")
        XCTAssertEqual(eval26.maxTestBytes, 4096)
    }

    // MARK: - Error Handling: Unknown Flags, Missing Values, Invalid Numbers & Enums

    private func assertParseFails(_ args: [String], file: StaticString = #filePath, line: UInt = #line) {
        do {
            _ = try PFCLI.parseAsRoot(args)
            XCTFail("Expected parsing to fail for args: \(args)", file: file, line: line)
        } catch {
            XCTAssertNotEqual(
                PFCLI.exitCode(for: error),
                .success,
                "Expected non-zero exit code for invalid args \(args), got success",
                file: file,
                line: line
            )
            XCTAssertFalse(
                PFCLI.fullMessage(for: error).isEmpty,
                "Expected readable error message for args \(args)",
                file: file,
                line: line
            )
        }
    }

    func testUnknownFlagsAreRejectedAcrossSubcommands() {
        assertParseFails(["unknown-subcommand"])
        assertParseFails(["train-sustained", "--max-step", "100"])
        assertParseFails(["chat", "--unknown-flag"])
        assertParseFails(["benchmark", "--bogus"])
        assertParseFails(["overfit", "--unknown", "1"])
        assertParseFails(["train", "--unknown", "1"])
        assertParseFails(["compare-baseline", "--unknown", "1"])
        assertParseFails(["interactive", "--unknown", "1"])
        assertParseFails(["eval-phase28", "--unknown", "1"])
        assertParseFails(["eval-phase26-completion", "--checkpoint-dir", "x", "--unknown", "1"])
    }

    func testMissingOptionValuesAreRejected() {
        assertParseFails(["train-sustained", "--max-steps"])
        assertParseFails(["chat", "--temperature"])
        assertParseFails(["benchmark", "--profile"])
        assertParseFails(["overfit", "--epochs"])
        assertParseFails(["eval-phase26-completion"]) // required --checkpoint-dir missing
    }

    func testMalformedNumbersAreRejected() {
        assertParseFails(["train-sustained", "--learning-rate", "abc"])
        assertParseFails(["train-sustained", "--max-steps", "ten"])
        assertParseFails(["train-sustained", "--repo-qa-share", "not-a-number"])
        assertParseFails(["chat", "--temperature", "hot"])
        assertParseFails(["chat", "--max-bytes", "many"])
        assertParseFails(["overfit", "--epochs", "abc"])
        assertParseFails(["train", "--lr", "fast"])
        assertParseFails(["eval-phase26-completion", "--checkpoint-dir", "x", "--max-test-bytes", "abc"])
    }

    func testInvalidEnumValuesAreRejected() {
        assertParseFails(["benchmark", "--profile", "999m"])
        assertParseFails(["overfit", "--profile", "invalid"])
        assertParseFails(["interactive", "--profile", "tiny"])
        assertParseFails(["chat", "--mode", "invalid_mode"])
        assertParseFails(["chat", "--lang", "de"])
        assertParseFails(["train-sustained", "--model", "UnknownModelV9"])
        assertParseFails(["train-sustained", "--optimizer", "sgd"])
        assertParseFails(["train-sustained", "--curriculum-stage", "stage_z"])
        assertParseFails(["train-sustained", "--execution-mode", "cuda"])
        assertParseFails(["train-sustained", "--validation-mode", "unknown"])
    }

    // MARK: - Numeric Range Validation

    func testNumericRangeValidationRejectsOutOfBoundsValues() {
        assertParseFails(["train-sustained", "--repo-qa-share", "1.5"])
        assertParseFails(["train-sustained", "--repo-qa-share", "-0.1"])
        assertParseFails(["train-sustained", "--max-steps", "0"])
        assertParseFails(["train-sustained", "--max-steps", "-5"])
        assertParseFails(["train-sustained", "--duration-hours", "0"])
        assertParseFails(["train-sustained", "--duration-seconds", "-10"])
        assertParseFails(["train-sustained", "--learning-rate", "0"])
        assertParseFails(["train-sustained", "--chunk-size", "0"])
        assertParseFails(["train-sustained", "--batch-size", "0"])
        assertParseFails(["train-sustained", "--lang-prefix-prob", "1.2"])
        assertParseFails(["overfit", "--epochs", "0"])
        assertParseFails(["overfit", "--epochs", "-1"])
        assertParseFails(["train", "--epochs", "0"])
        assertParseFails(["train", "--chunk", "0"])
        assertParseFails(["train", "--lr", "-0.01"])
        assertParseFails(["chat", "--max-bytes", "0"])
        assertParseFails(["chat", "--max-bytes", "-10"])
        assertParseFails(["chat", "--top-k", "0"])
        assertParseFails(["chat", "--top-p", "0"])
        assertParseFails(["chat", "--top-p", "1.1"])
        assertParseFails(["chat", "--temperature", "-0.5"])
        assertParseFails(["eval-phase26-completion", "--checkpoint-dir", "x", "--max-test-bytes", "0"])
    }
}
