# RunAnywhere mlx-swift-lm fork

This fork follows the stable releases of `ml-explore/mlx-swift-lm` and adds the
models the RunAnywhere SDK needs that upstream does not have. It depends on
`RunanywhereAI/mlx-swift`, which is upstream plus faster 1-bit kernels for the
PrismML Bonsai models. The SDK, this package and our `mlx-audio-swift` must all
name that repository, because SwiftPM allows only one URL per package. Tags
`3.33.100` and `3.33.101` used upstream MLX, without those kernels.
Tags `3.33.102` to `3.33.104` pin mlx-swift `0.33.100`, which runs MLX's debug
checks in release apps and halves decoding speed; use `3.33.105` or later.

## What this fork adds on top of upstream 3.33.0

- **Maple** (`maple`): a Swift port of the MIT-licensed reference in
  `deepgrove-ai/mlx-lm-deepgrove`, on stock MLX operations.
- **Decision models**: the shared request and answer types in
  `MLXLMCommon/Decision`, the Clef joint head and the pplx deciders on Qwen3.5,
  D1 3B on LFM2-VL, D1 Omni, and the GLiNER classifier.
- **Qwen3.5-VL hooks for the deciders**: bidirectional attention, hidden states,
  checkpoints saved from the bare `Qwen3_5Model`, and a loader that skips the
  decider's readout tensor.
- **LFM3-VL** (`lfm3_vl`): backport of upstream #781. Drop it when a stable release
  has it.
- **LFM3 Omni** (`lfm3_omni`): text, image and video input on LFM3-VL. Speech input
  and output are not ported.
- **d1-2B** (`LFM3D1`): yes/no, choice and score questions on text. Images and the
  typed answers are not ported. `LFM3 real models` compares it with LiquidAI's code.
- **Faster Qwen3.5 decoding**: a single decode step keeps the custom gated delta
  kernel. Upstream #740 moved it to the MLXFast kernel, which is faster for prefill
  but cost Qwen3.5 0.8B about 6% of its decoding speed on an M5 Max.
- **Recursive Flint** (`flint-int4`) with GLM-style tool calls.

## What was dropped when moving to 3.33.0

- The LFM2-VL image token fix: upstream has the same fix.
- The loader overload that took a list of weight files: upstream's loader picks
  the model's own files, and the backbone skips the decider's readout.
- The first LFM3 Omni and d1-2B port (`siddhesh/lfm3-mlx`, tag `3.31.14`). The one
  above replaces it. The old d1-2B answers were wrong: they read the prompt only
  forwards and left out the empty reasoning block that the model was trained with.

## Tags

Upstream tags and older RunAnywhere tags (`3.31.5` to `3.31.14`) are never moved.
New tags take the upstream minor version and a patch number from 100 up, so
`3.33.100` is the first RunAnywhere tag on upstream 3.33.0. SwiftPM's `exact:`
needs a plain version, and the range cannot meet an upstream patch release.

## Moving to a newer upstream release

1. Branch `runanywhere-<version>` from the upstream tag.
2. Re-apply the additions above and drop anything upstream now has.
3. Wait for the `RunAnywhere tests` workflow on the branch. On 3.33.0 three tests fail
   on the GitHub runner by tiny rounding differences, with or without our changes:
   two bfloat16 tests in `DeepseekV3RoutingTests` and
   `LFM3Tests.testRotaryFactorsAndLongOffsets`. The branch
   `runanywhere-baseline-3.33.0` is plain upstream and shows the same failures.
4. Run a real Bonsai 1-bit model, Maple and one decision model.
5. Tag, then move the pin in `runanywhere-sdks`.
