# dsci-training

Direct Semantic Context Injection (DSCI) training for modern image generation models.

DSCI trains compact, reusable concept/style token banks injected directly into a frozen diffusion transformer's conditioning stream. Trained `.safetensors` checkpoints load directly in [`dsci-comfyui`](https://github.com/latentwill/dsci-comfyui) with no conversion step.

- Project page: <https://latentwill.com/dsci>
- License: Apache 2.0

## Supported models & winning defaults

| Model ID | Variant | Tokens | Default LR | Schedule | Time shift / dist | Injection space |
| --- | --- | ---: | ---: | --- | --- | --- |
| `krea2` | Raw | 5 | `3e-4` | `constant` | shifted logit-normal (12 layers x 2560) | `layerwise-pre-fusion` |
| `qwen-image` | Base | 5 | `1.85e-4` | `one-cycle` | uniform (3584) | `qwen2.5-vl-append` |
| `qwen-image-2.1` | Base | 4 | `7.5e-4` | `constant` | shifted logit-normal (4096) | `post_encoder_pre_txt_in` |
| `z-image-base` | Base | 4 | `1e-4` | `constant` | clean fraction, shift `6.0` (2560) | `qwen3-pre-caption-projection-append` |
| `z-image-turbo` | Turbo | 4 | `1.5e-4` | `constant` | clean fraction, shift `3.0` (2560) | `qwen3-pre-caption-projection-append` |
| `anima` | Base v1.0 | 16 | `1e-4` | `constant` | shifted logit-normal, shift `3.0` (1024) | `anima-post-text-adapter` |
| `flux-klein-9b-base` (`flux-klein-9b`) | Base 9B | 16 | `3e-3` | `constant` | dynamic shift, 28 steps (12288) | `qwen3-8b-stacked-layers-9-18-27` |
| `flux-klein-9b-distilled` | Distilled 9B | 16 | `1e-3` | `constant` | dynamic shift, 4 steps (12288) | `qwen3-8b-stacked-layers-9-18-27` |

Krea Turbo is inference-only; train on `krea2` (Raw).

## Install

Requires Python 3.10+.

```bash
pip install -e .
```

Create an isolated backend environment for a model (or install PyTorch + Diffusers directly in your active environment and run with `--in-process` or automatic detection):

```bash
dsci-train setup --model krea2
dsci-train doctor --model krea2
```

Legacy `kef-train`, `kef-install`, and `import kef_training` aliases remain available as compatibility shims.

## Quick start

```bash
# Train from a folder of images + captions (or --caption-mode templates | none)
dsci-train train --config examples/krea2.yaml --data path/to/images --output runs/my-style

# Inspect config, schedule, and dataset without loading model weights
dsci-train train --config examples/qwen-image-2.1.yaml --dry-run

# Resume an interrupted run
dsci-train train --config runs/my-style/resolved-config.json --resume

# Run directly in the active Python environment (e.g. Colab, RunPod, Apple Silicon MPS)
dsci-train train --model z-image-base --data path/to/images --output runs/z-style --in-process
```

## Datasets

`--data` accepts:
- A directory of images paired with `.txt` sidecar captions (`--caption-mode paired`, default)
- A directory of uncaptioned images with `--caption-mode templates` or `--caption-mode none`
- A `.jsonl` manifest (one JSON object per line) or a `.json` array manifest

Pass `--allow-empty-captions` to permit empty caption strings.

## Outputs & ComfyUI loading

Every run writes ComfyUI-compatible `.safetensors` files with clean tensor keys (no trainer-only auxiliary tensors injected into inference exports):
- `initial.safetensors` — initialized bank before step 1
- `checkpoints/step-XXXXXX.safetensors` — exported at every `--save-every` interval and on clean SIGINT/SIGTERM stop
- `final.safetensors` — exported on completion
- `checkpoints/latest.pt` — full optimizer/RNG/scheduler resume state

Load any `.safetensors` output directly in `dsci-comfyui` via **DSCI Load Embedding**.

## Memory modes

- `--memory auto` (default): selects `standard` on CUDA GPUs with >= 36 GiB VRAM, Apple Silicon MPS, and CPU; selects `low` (backward-safe block offload) on CUDA GPUs under 36 GiB VRAM.
- In both modes, frozen VAE and text encoders are staged onto the compute device only during pre-caching and offloaded back to CPU before optimization begins.
- `--offline` (or `HF_HUB_OFFLINE=1`) restricts Hugging Face loading to the local cache.
