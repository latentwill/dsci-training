# Model guide

All 8 training targets share one CLI (`dsci-train`), one config resolver, and one export contract producing `.safetensors` artifacts ready for `dsci-comfyui`.

## Conditioning & export contracts

| Model ID | Diffusers checkpoint | Pinned default revision | Bank shape | Export format | Tensors |
| --- | --- | --- | --- | --- | --- |
| `krea2` | `krea/Krea-2-Raw` | `6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603` | `(N, 12, 2560)` | `dsci-krea2-layerwise-v1` | `tokens`, `anchor` |
| `qwen-image` | `Qwen/Qwen-Image` | `75e0b4be04f60ec59a75f475837eced720f823b6` | `(N, 3584)` | `dsci-guidance-v1` | `tokens`, `anchor` |
| `qwen-image-2.1` | `Qwen/Qwen-Image-2.1` | `b3179ad355be050328e483a9dfdd9e60cd62adfa` | `(N, 4096)` | `kef.qwen-image-2.1.dsci.v1` | `tokens`, `anchor` |
| `z-image-base` | `Tongyi-MAI/Z-Image` | `04cc4abb7c5069926f75c9bfde9ef43d49423021` | `(N, 2560)` | `kef-zimage-research-v1` | `anchor`, `delta` |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | `f332072aa78be7aecdf3ee76d5c247082da564a6` | `(N, 2560)` | `kef-zimage-research-v1` | `anchor`, `delta` |
| `anima` | `circlestone-labs/Anima` | `f973fc41ec7545364ac9776c2440285f43ff2a30` | `(N, 1024)` | `dsci-anima-post-adapter-v1` | `tokens`, `anchor` |
| `flux-klein-9b-base` | `black-forest-labs/FLUX.2-klein-base-9B` | `32773329fbe7e81a90ef971740e8ba4b0364ecf3` | `(N, 12288)` | `dsci-flux2-v1` | `anchor`, `residual` |
| `flux-klein-9b-distilled` | `black-forest-labs/FLUX.2-klein-9B` | latest (optional `--revision`) | `(N, 12288)` | `dsci-flux2-v1` | `anchor`, `residual` |

## Notes

- **Krea 2 Raw (`krea2`)**: initializes anchor and scale from masked prompt statistics when training batches are loaded. Default LR `3e-4`, `init_scale=0.01`, `resolution=1024` in `examples/krea2.yaml`.
- **Qwen Image (`qwen-image`)**: trains with `one-cycle` schedule, uniform timestep sampling, and default LR `1.85e-4`.
- **Qwen Image 2.1 (`qwen-image-2.1`)**: standalone adapter directly on `QwenImage21Pipeline` (no external backend package required). Uses resolution-dependent shifted logit-normal timestep sampling, causal `img_mask`, and resolution divisible by 32.
- **Z Image Base / Turbo (`z-image-base`, `z-image-turbo`)**: clean-fraction flow matching (`time_shift=6.0` for Base, `3.0` for Turbo). Turbo also exposes `raw_compatible_tokens` with `raw_gain_adjustment=2.0` for explicit Base-to-Turbo residual transfer.
- **Anima (`anima`)**: loads either from a local subfolder directory (`--model-path`) or directly from Hugging Face (`circlestone-labs/Anima`).
- **FLUX.2 Klein 9B (`flux-klein-9b-base`, `flux-klein-9b-distilled`)**: appends stacked Qwen3-8B hidden states from layers `(9, 18, 27)` (width 12288). `flux-klein-9b` aliases `flux-klein-9b-base`.
