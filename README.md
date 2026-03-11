# Qwen3-ASR — Encoder/Decoder Separation & CUDA Graph Capture
### Work Log

**Goal**: understand model internals well enough to plan quantization for Qualcomm QNN deployment (Hexagon / TFLite delegate). ref: [whisper-ax](https://github.com/quic/whisper-ax)

---

## Setup

```
Model   : Qwen/Qwen3-ASR-0.6B
Device  : CUDA (sm_86)
PyTorch : 2.3.x
```

---

## Week 1 — Model Study

### Architecture

pipeline is not just encoder→decoder like whisper. there's a **thinker** block sitting between them:

```
mel → encoder → thinker → decoder → lm_head → tokens
```

thinker is a separate transformer stack (not interleaved in decoder layers). operates on encoder output `(1, 1500, 512)` — fully static shapes. bidirectional attention (confirmed from mask patterns).

key dims:
- d_model = 512, ffn = 2048, heads = 8, head_dim = 64
- encoder seq = 1500 (fixed after conv downsampling)
- decoder max = 448
- vocab ~ 152k  ← lm_head will be a problem for on-device

### CUDA Graph Capture

**Encoder** — captured cleanly. static shapes throughout.
- eager ~18ms → graph ~11ms

**Thinker** — also static `(1, 1500, 512)`, no issues.
- eager ~14ms → graph ~8ms

**Decoder** — not captured yet. autoregressive + growing KV cache = dynamic shapes. need static KV cache impl first. running manual decode loop in eager for now.

### Open questions going into SDK eval

- does HF `StaticCache` work out of the box for this model?
- RoPE or learned pos embeddings in decoder? (affects ONNX export)
- lm_head (512→152k) — skip quantizing or keep fp16?

---

## Next — Porting Evaluation (QNN SDK)

- [ ] export encoder + thinker to ONNX, verify op coverage for QNN
- [ ] set up Qualcomm QNN SDK, run through whisper-ax conversion flow as reference
- [ ] static KV cache for decoder → ONNX export
- [ ] evaluate which components go to Hexagon HTP vs CPU fallback
- [ ] calibration data for int8 PTQ