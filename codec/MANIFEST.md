# Codec asset manifest

The Qwen4 codec binary is distributed as a GitHub release asset, not stored
in git history (161 MiB).

| File | Bytes | SHA-256 |
|---|---:|---|
| `codec_qwen4_r4096.bin` | 167,834,676 | `6eac5d7299b3ef6b5d0f782987130c86f2c9e28844e394b6656c1968fe2a0761` |
| `codec_qwen4_r4096.pt` | 167,846,685 | `a49050f32f12401a77683b6c4e77bcb449e3c8fc0f923b20badb992cc3488e17` |

Configuration: r=4096, code 2,048 B/token, RoPE-mu offset on, per-layer
weights on, extra calibration dump on, W_O metric off. Use with 32 exact
sink tokens and a 128-token exact window for the measured configuration
(see `../docs/PHASE4B.md`).

Verify before use:

```bash
sha256sum codec_qwen4_r4096.bin
```
