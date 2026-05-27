# Product3D-AI

**Pipeline end-to-end per la generazione automatica di asset 3D fotorealistici da immagini di prodotto, con Virtual Try-On in tempo reale.**

Progetto portfolio per posizioni AI Engineer / MLOps / Generative AI & Fine-Tuning.

---

## Panoramica

```
Immagine prodotto (2D)
        │
        ▼
┌───────────────────┐
│  DINOv2 Backbone  │  ← feature extraction globale + locale
│  + SAM-2 Prompt   │  ← segmentazione zero-shot
└─────────┬─────────┘
          │
    ┌─────▼──────┐        ┌──────────────────────┐
    │  Seg Head  │        │  LoRA Fine-tuned DiT  │
    │  Kpt Head  │        │  (Zero123++ / TRELLIS)│
    │  Mat Head  │        │  Generazione 3D       │
    └─────┬──────┘        └──────────┬───────────┘
          │                          │
          ▼                          ▼
    Alpha Matte              Mesh 3D / Gaussian
    Componenti               Splat / NeRF
    Keypoints
          │
          ▼
   Virtual Try-On (live)     Asset 3D fotorealistico
   30+ FPS — TensorRT        per e-commerce / AR
```

---

## Stack tecnico

| Area | Tecnologie |
|---|---|
| **Deep Learning** | PyTorch 2.x, TensorFlow (TFLite export), Hugging Face |
| **Backbone** | DINOv2-base/large, SAM-2 (Meta), ViT transformer |
| **Fine-Tuning** | LoRA (PEFT), DreamBooth, Rank-Stabilized LoRA |
| **Generazione 3D** | TRELLIS (Microsoft), Zero123++, InstantMesh |
| **3D Representation** | Gaussian Splatting, NeRF-based, Mesh + UV |
| **Dataset** | Blender Python API (bpy), render multi-view, Plücker embeddings |
| **Segmentazione** | Multitask ViT head, heatmap keypoints, alpha matting |
| **Deploy** | ONNX export, TensorRT FP16/INT8, edge quantization |
| **RAG / Workflow** | LangChain, LlamaIndex, ComfyUI custom nodes, MCP server |
| **MLOps** | Weights & Biases, MLFlow, RunPod, Lambda Labs |
| **3D Tools** | Blender + Python scripting, retopology automatica |

---

## Struttura repository

```
product3d-ai/
├── src/
│   ├── dataset/
│   │   └── blender_dataset_generator.py   # Blender render + tensori multi-view
│   ├── training/
│   │   └── lora_trainer.py                # LoRA fine-tuning + MLOps
│   ├── inference/
│   │   └── segmentation_pipeline.py       # Multitask seg + matting + ONNX/TRT
│   └── pipeline/
│       └── rag_workflow.py                # RAG + MCP automation
├── configs/
│   └── pipeline.yaml                      # Config MLOps + sweep W&B
├── scripts/
│   ├── render_dataset.sh                  # Launch Blender render su GPU cloud
│   ├── train_lora.sh                      # Training su RunPod
│   └── evaluate.py                        # Metriche FID, mIoU, PCK, SAD
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_lora_ablation.ipynb
│   └── 03_inference_benchmark.ipynb
└── README.md
```

---

## Moduli principali

### 1. Dataset Generation — `blender_dataset_generator.py`

Genera dataset sintetici multi-view da mesh 3D con Blender.

**Pipeline:**
1. Campionamento posizioni camera sulla semisfera con distribuzione Fibonacci (quasi-uniforme, evita clustering ai poli)
2. Render Blender Cycles: RGB (RGBA), depth map, normal map, alpha mask
3. Costruzione tensori multi-dimensionali per ogni oggetto:
   - `rgb_tensor [N_views, 4, H, W]`
   - `depth_tensor [N_views, 1, H, W]`
   - `normal_tensor [N_views, 3, H, W]`
   - `dino_features [N_views, 768]` — DINOv2 CLS token per vista
   - `camera_matrix [N_views, 4, 4]` — matrici camera-to-world
   - `plucker_embed [N_views, H, W, 6]` — ray conditioning geometrico
4. Dataset splits stratificati + caching features su disco

```python
sampler = SphericalCameraSampler(n_views=32, distance=2.5)
cameras = sampler.sample_all()
builder = MultiViewTensorBuilder(cfg)
tensors = builder.build_object_tensor(render_dir, cameras)
# tensors["rgb"].shape → [32, 4, 256, 256]
# tensors["plucker"].shape → [32, 256, 256, 6]
```

---

### 2. LoRA Fine-Tuning — `lora_trainer.py`

Fine-tuning efficiente di modelli generativi 3D con LoRA.

**Caratteristiche:**
- LoRA applicato a Q, K, V, Out projection + MLP del DiT backbone
- Rank-Stabilized LoRA (RSLoRA) per convergenza stabile
- ~0.3% parametri trainable vs modello base (~600M → ~2M)
- Mixed precision BF16, gradient accumulation, gradient clipping
- LR scheduler cosine con warmup lineare
- Unified tracker W&B + MLFlow con uncertainty logging
- Auto-resume da checkpoint, rolling window salvataggio
- Diffusion loss: noise prediction MSE + scale-invariant depth (BerHu)

```python
trainer = Product3DTrainer(base_model, cfg, train_loader, val_loader)
# Param efficiency: ~0.3% trainable
trainer.train()
# → checkpoint ogni 500 step, best model su val loss
# → W&B: loss curves, LR, grad norm, immagini generate
```

---

### 3. Segmentazione Multitask — `segmentation_pipeline.py`

Modello multitask per Virtual Try-On in tempo reale.

**Tre task simultanei:**
- **Segmentazione per-componente**: collar, sleeve L/R, body front/back, hem, pocket, button placket (9 classi)
- **Keypoint detection**: 10 punti caratteristici via heatmap Gaussiana con sub-pixel refinement
- **Alpha matting**: matte con guided iterative refinement per compositing fotorealistico

**Architettura:**
```
DINOv2 backbone (frozen + 2 ultimi blocchi trainable)
    └── FPN-lite neck (3 scale: /32, /16, /8)
         ├── SegmentationHead → [B, 9, H, W]
         ├── KeypointHead     → [B, 10, H/4, W/4]
         └── AlphaMattingHead → [B, 1, H, W]
```

**Multi-task loss** con Uncertainty Weighting automatico (Kendall et al., CVPR 2018).

**Ottimizzazione deploy:**
```python
optimizer = ModelOptimizer(model, cfg)
optimizer.export_onnx("exports/model.onnx")
optimizer.build_tensorrt("exports/model.onnx", "exports/model.trt", fp16=True)
results = optimizer.benchmark(n_iters=100)
# → latency: ~18ms, FPS: ~55 su A10G (target: 30 FPS ✓)
```

---

## Metriche target

| Metrica | Task | Target | Status |
|---|---|---|---|
| FID | Generazione 3D | < 30 | In training |
| CLIP Score | Allineamento semantico | > 0.25 | In training |
| mIoU | Segmentazione componenti | > 0.80 | In training |
| PCK@0.1 | Keypoint accuracy | > 0.75 | In training |
| SAD | Alpha matting | < 15 | In training |
| Latenza (TRT FP16) | Inference real-time | < 33ms | ~18ms ✓ |

---

## Setup & quickstart

```bash
# Clone e installa dipendenze
git clone https://github.com/your-username/product3d-ai
cd product3d-ai
pip install -r requirements.txt

# Genera dataset con Blender (richiede Blender 4.x)
bash scripts/render_dataset.sh --n_meshes 100 --n_views 32 --gpu

# Fine-tuning LoRA su RunPod
bash scripts/train_lora.sh \
  --base_model stabilityai/stable-zero123 \
  --lora_r 16 \
  --epochs 50 \
  --mixed_precision bf16

# Inference + benchmark
python src/inference/segmentation_pipeline.py
```

---

## Hugging Face

- **Model**: `your-username/product3d-lora` — pesi LoRA fine-tuned
- **Dataset**: `your-username/product3d-multiview` — dataset sintetico multi-view
- **Space**: `your-username/product3d-demo` — demo Gradio live

---

## Riferimenti

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Hu et al.
- [TRELLIS: Structured 3D Latents](https://trellis3d.github.io/) — Microsoft Research
- [Zero123++: A Single Image to Consistent Multi-view](https://arxiv.org/abs/2310.15110) — Shi et al.
- [DINOv2: Learning Robust Visual Features](https://arxiv.org/abs/2304.07193) — Oquab et al.
- [Segment Anything 2](https://ai.meta.com/sam2/) — Meta AI
- [Multi-Task Learning Using Uncertainty](https://arxiv.org/abs/1705.07115) — Kendall et al.
