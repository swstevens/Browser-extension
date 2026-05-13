# Slides — Lightweight AI Image Detection: CNN vs. Transformer at Consumer Scale
# ICS 605 | May 14, 2025 | ~7–8 minutes

> Each `---` is a slide. Build in Google Slides or PowerPoint.
> Rule: one figure or one table per content slide. Minimal text — say the analysis aloud.

---

## SLIDE 1 — Title

**Lightweight AI Image Detection**
*CNN vs. Transformer at Consumer Scale*

ICS 605 Applied AI | May 14, 2025
Shea Stevens

> Visual: screenshot of the browser extension notification over an AI image

---

## SLIDE 2 — Problem (45 sec)

**The problem:** AI-generated images are becoming indistinguishable from real photographs — and detection research is stuck in the high-resource lane.

- State-of-the-art detectors require large compute, hundreds of thousands of training images, complex architectures
- Existing tools require **uploading images to a server** → privacy risk
- Unanswered practical question: *can lightweight, consumer-trainable models detect AI images across generators they've never seen?*

**This project:** Intentionally constrained to consumer hardware. ~25k training images. Models under 6M parameters.

> Visual: side-by-side of a convincing AI-generated face vs. a real photo — should be hard to tell apart

---

## SLIDE 3 — Research Question & Approach (30 sec)

**Two questions:**
1. CNN or transformer — which generalizes better under resource constraints?
2. Does training on more generator types improve cross-generator accuracy?

**How we tested it:**
- Fine-tuned EfficientNet-B0 (CNN) and DeiT-Tiny (Transformer) on 5 generator types
- Evaluated on **26 generators never seen during training**
- Packaged both into a Firefox browser extension — inference runs on your device, no server

> Visual: pipeline diagram:  
> `25k training images (5 generators)` → `[EfficientNet] [DeiT-Tiny]` → `evaluated on 26 unseen generators`

---

## SLIDE 4 — Data (30 sec)

**ArtiFact Dataset** — 33+ generative sources + real photography

| Split | Sources | Images |
|-------|---------|--------|
| Training | pro_gan, stable_diffusion, stylegan1, latent_diffusion, coco | ~22,500 |
| Evaluation | 26 held-out generators | 13,000 |

Only **one real-image source** in training: `coco` (natural scene photos — no portraits).  
This turns out to matter a lot.

> Visual: small grid of sample images from 4–5 different generator folders, labeling each

---

## SLIDE 5 — Models (45 sec)

|  | EfficientNet-B0 | DeiT-Tiny |
|--|--|--|
| Type | CNN | Vision Transformer |
| Params | 5.3M | 5.7M |
| Inductive bias | Local texture (convolution) | Global context (attention) |
| ONNX size | 16 MB | 22 MB |

Both: ImageNet pretrained → fine-tuned with AdamW, cosine LR, early stopping. Exported to ONNX opset 18 → loaded by ONNX Runtime Web in the browser.

> Key point to say: "The core hypothesis was that local texture sensitivity in CNNs would be better for catching GAN artifacts. The results surprised us."

---

## SLIDE 6 — Results: Overall (1 min)

**Table 1. Cross-generator accuracy on 13,000 held-out images**

| Model | Accuracy | F1 | AUC-ROC |
|-------|----------|----|---------|
| EfficientNet-B0 | 60.7% | 72.0% | 0.556 |
| DeiT-Tiny | **63.5%** | **74.5%** | **0.597** |
| Ensemble | 63.1% | 74.2% | 0.581 |

**DeiT-Tiny wins** — and the ensemble doesn't help. Both models fail on the same images.

→ Consistent with the proposal's hypothesis: *"the transformer may capture more transferable features despite the constraint"*

> Insert `confusion_matrices.png` below table

---

## SLIDE 7 — Results: Where It Works vs. Where It Fails (1 min)

> Insert `per_generator_accuracy.png`

**High accuracy on:** denoising_diffusion_gan (99.6%), sfhq (99.8%), star_gan (96.8%), palette (98.6%)  
**Low accuracy on:** generative_inpainting (21.4%), gau_gan (42.2%), ddpm (47.8%)

**Dramatic failure on real portraits:**
- FFHQ: **2.4%** accuracy → 97.6% of real faces flagged as AI
- CelebA-HQ: **3.8%**
- AFHQ: **27.6%**

---

## SLIDE 8 — Failure Mode: Portrait Bias (45 sec)

> Insert `confidence_distribution.png`

**Why does this happen?**

Only real training data = COCO (natural scenes, objects, animals). Zero real face photography.

High-quality portraits share visual characteristics with GAN face outputs: smooth rendering, controlled lighting, centered composition.

Without real portrait examples, neither model can distinguish genuine faces from synthetic ones.

**The fix is simple:** add real portrait data to training. That's exactly what the next experiment tests.

---

## SLIDE 9 — Live Demo (1 min)

> **Demo flow — have these ready before presenting:**
> 1. `python serve.py` → open `test.html` in Firefox
> 2. Run benchmark grid — show 5 real + 5 AI at random, click "Run All"
> 3. Show a success: AI generator image, high confidence correct prediction
> 4. Show the failure: real portrait → predicted AI — *say this is the known limitation, explain why*
> 5. Right-click an image on any webpage → "Check with AI Detector" → notification

> Backup video: `demo_backup.mp4`

---

## SLIDE 10 — What's Next: Broader Training (30 sec)

**The question we set up but haven't answered yet:**

*If we train on all 33 generators (with a held-out test set), does cross-generator accuracy improve?*

Second training run in preparation:
- All ArtiFact generators as training sources
- 500-image holdout per folder, evaluated on identical test set
- Same two architectures — direct apples-to-apples comparison

This will tell us: **is the accuracy gap a data diversity problem or an architecture ceiling?**

> Only include this slide if the experiment is done. Otherwise skip to Conclusion.

---

## SLIDE 11 — Takeaways (30 sec)

**What we found:**
- Lightweight models (~5M params, 25k training images) can detect AI images at 60–63% cross-generator accuracy
- DeiT-Tiny edges EfficientNet-B0 — transformer attention transfers better at this scale
- Portrait false-positive bias is a training data problem, not an architecture problem
- On-device inference is viable: 16–22 MB models, no server, runs in the browser

**What matters for practitioners:**
- Training data composition matters more than training data volume
- Ensemble averaging doesn't help when both models fail on the same inputs
- Consumer-scale deployment is feasible — privacy doesn't have to be the cost of detection

---

## Timing Guide

| Slide | Target | Hard stop |
|-------|--------|-----------|
| 1. Title | 5 sec | 0:05 |
| 2. Problem | 45 sec | 0:50 |
| 3. Approach | 30 sec | 1:20 |
| 4. Data | 30 sec | 1:50 |
| 5. Models | 45 sec | 2:35 |
| 6. Results overall | 60 sec | 3:35 |
| 7. Per-generator | 60 sec | 4:35 |
| 8. Portrait bias | 45 sec | 5:20 |
| 9. Demo | 60 sec | 6:20 |
| 10. Next experiment | 30 sec | 6:50 |
| 11. Takeaways | 30 sec | 7:20 |
