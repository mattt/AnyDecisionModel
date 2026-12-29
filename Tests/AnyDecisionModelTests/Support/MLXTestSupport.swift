import Foundation

#if MLX
    /// Whether tests that run MLX on the GPU are enabled.
    ///
    /// Set `ENABLE_MLX_TESTS=1` to run them.
    let shouldRunMLXTests = isMLXEnabled(by: "ENABLE_MLX_TESTS")

    /// Whether tests that download and run a model with a decision head are enabled.
    ///
    /// Set `ENABLE_MLX_HEAD_TESTS=1` to run them. They download Clef-flash 4-bit (6.2 GB).
    let shouldRunMLXHeadTests = isMLXEnabled(by: "ENABLE_MLX_HEAD_TESTS")

    /// Whether tests that download and run Liquid AI's d1-3B are enabled.
    ///
    /// Set `ENABLE_MLX_D1_TESTS=1` to run them. They download d1-3B 8-bit (3.72 GB).
    let shouldRunMLXD1Tests = isMLXEnabled(by: "ENABLE_MLX_D1_TESTS")

    /// Whether tests that run NVIDIA's Nemotron 3.5 Decision 8B are enabled.
    ///
    /// Set `ENABLE_MLX_NEMOTRON_TESTS=1` to run them,
    /// and `MLX_NEMOTRON_MODEL_DIRECTORY` to an 8-bit MLX conversion of the model
    /// that has the checkpoint's decision and tokenizer files.
    let shouldRunMLXNemotronTests = isMLXEnabled(by: "ENABLE_MLX_NEMOTRON_TESTS")

    /// Whether tests that run SenseNova Decision 4B are enabled.
    ///
    /// Set `ENABLE_MLX_SENSENOVA_TESTS=1` to run them,
    /// and `MLX_SENSENOVA_MODEL_DIRECTORY` to the 8-bit MLX checkpoint
    /// that `scripts/convert-sensenova-decision.py` writes by default.
    let shouldRunMLXSenseNovaTests = isMLXEnabled(by: "ENABLE_MLX_SENSENOVA_TESTS")

    private func isMLXEnabled(by variable: String) -> Bool {
        #if arch(arm64)
            guard ProcessInfo.processInfo.environment[variable] != nil else { return false }
            // SwiftPM puts MLX's Metal library in a resource bundle inside the test bundle.
            // MLX searches registered bundles only, so register the test bundle.
            _ = Bundle(for: TestBundleMarker.self).resourceURL
            return true
        #else
            return false
        #endif
    }

    private final class TestBundleMarker: NSObject {}
#endif
