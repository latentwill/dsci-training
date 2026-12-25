# Example configurations

Every YAML config uses the winning paper defaults (`optimizer: adamw`, tuned LR, schedule, and token count).

| Config | Model | Tokens | LR | Schedule | Resolution |
| --- | --- | ---: | ---: | --- | ---: |
| `krea2.yaml` | `krea2` | 5 | `3e-4` | `constant` | 1024 |
| `qwen-image.yaml` | `qwen-image` | 5 | `1.85e-4` | `one-cycle` | 512 |
| `qwen-image-2.1.yaml` | `qwen-image-2.1` | 4 | `7.5e-4` | `constant` | 512 |
| `z-image-base.yaml` | `z-image-base` | 4 | `1e-4` | `constant` | 512 |
| `z-image-turbo.yaml` | `z-image-turbo` | 4 | `1.5e-4` | `constant` | 512 |
| `anima.yaml` | `anima` | 16 | `1e-4` | `constant` | 512 |
| `flux-klein-9b-base.yaml` | `flux-klein-9b-base` | 16 | `3e-3` | `constant` | 512 |
| `flux-klein-9b-distilled.yaml` | `flux-klein-9b-distilled` | 16 | `1e-3` | `constant` | 512 |

Dry-run any config without loading model weights:

```bash
dsci-train train --config examples/krea2.yaml --data path/to/images --output runs/krea2-test --dry-run
```

Override fields from the CLI:

```bash
dsci-train train --config examples/qwen-image-2.1.yaml --data path/to/images --output runs/q21 --steps 1000 --caption-mode templates
```
