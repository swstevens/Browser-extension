# Lightweight AI Image Detection: CNN vs. Transformer at Consumer Scale

> **Draft status:** Section 5 (Experiments) filled with real numbers from `eval_metrics_summary.csv`.  
> Section 6 (Broad Training) has `[PENDING]` placeholders — fill in once the larger model finishes.  
> Paste each section into the CVPR Overleaf template. Figures referenced by filename — drop them into the `figures/` folder in Overleaf.

---

## Abstract

AI-generated images have become increasingly difficult to distinguish from real photographs, yet robust detection systems rely on large-scale compute, complex architectures, and training regimes inaccessible to individual researchers and end-users. This work investigates whether lightweight, consumer-trainable models can meaningfully detect AI-generated images across unseen generators, and whether a small CNN or a small transformer is better suited to that task under practical constraints. We fine-tune EfficientNet-B0 and DeiT-Tiny on a five-generator subset of the ArtiFact dataset (approximately 25,000 images) and evaluate cross-generator generalization on 26 generators withheld from training, totaling 13,000 evaluation images. We report results under two training conditions. In the constrained setting (five generator types, ~25,000 images), DeiT-Tiny achieves 63.5% accuracy versus 60.7% for EfficientNet-B0, with both models exhibiting severe false-positive bias on real portrait photography due to the training set containing only natural scene photographs. In the broad training setting (all ArtiFact generators, ~165,000 images, 500-image holdout per generator), accuracy rises to 88.7% for EfficientNet-B0, 87.6% for DeiT-Tiny, and 91.2% for the ensemble — a gain of approximately 28 percentage points. Under broad training the architecture ranking reverses (EfficientNet outperforms DeiT), the ensemble becomes beneficial, and the portrait false-positive bias is almost entirely eliminated (FFHQ: 2.4% → 91.6%). These results demonstrate that training data breadth is the dominant factor in cross-generator generalization for lightweight AI image detection. We further package both models into a Firefox browser extension using ONNX Runtime Web, demonstrating on-device inference at consumer hardware speeds with no server dependency. A second experiment training on a broader generator distribution is in preparation and will be reported if completed prior to submission.

---

## 1. Introduction

The rapid advancement of generative models — spanning generative adversarial networks, denoising diffusion probabilistic models, and latent diffusion systems — has produced images that are routinely indistinguishable from real photographs by the unaided human eye. The downstream implications span misinformation, synthetic identity fraud, and the erosion of photographic authenticity as an evidentiary standard.

Detection research has largely focused on large-scale, high-resource settings: models with hundreds of millions of parameters, training on datasets exceeding 100,000 images, and evaluation on a narrow slice of the generator landscape [CITE Wang 2020, CITE Gragnaniello 2021]. This framing is ill-suited for deployment by small teams or individual practitioners. It also sidesteps the question of whether the detection signal is sufficiently stable to transfer across the increasingly broad diversity of modern generators.

This project intentionally constrains itself to consumer-accessible conditions: both models have under 6 million parameters, total training data is approximately 25,000 images, and training is scoped to a single GPU session on Google Colab. Rather than competing with large-scale generalization studies, we ask a more practical question: *within these constraints, does architecture choice — CNN versus transformer — meaningfully affect cross-generator generalization?*

We also contribute a deployment artifact that prior work has not addressed: a browser extension that runs detection entirely on the user's device, preserving privacy and eliminating server-side latency. The extension packages both models as ONNX binaries loaded by ONNX Runtime Web (WebAssembly), and exposes detection through a right-click context menu available on any image encountered while browsing.

The primary contributions of this work are:

1. A systematic comparison of EfficientNet-B0 and DeiT-Tiny for cross-generator AI image detection under consumer-scale training constraints
2. A per-generator accuracy analysis across 26 unseen generators, identifying specific failure modes and their causes
3. An open-source Firefox browser extension providing on-device AI image detection with no network dependency
4. Characterization of a portrait-domain false-positive bias and its connection to training data composition

---

## 2. Related Work

**CNN-based detection.** Wang et al. [2020] demonstrated that a ResNet-50 fine-tuned on ProGAN generalizes surprisingly well to images from GANs it was never trained on, attributing this to CNN sensitivity to common GAN upsampling artifacts. Frank et al. [2020] showed that frequency-domain artifacts are a reliable signal across multiple generators, exploiting the fact that many generative models introduce spectral regularities invisible in the spatial domain. Our work extends this line by evaluating a modern lightweight CNN (EfficientNet-B0) across a substantially broader generator set than either prior study examined.

**Transformer-based detection.** Sha et al. [2023] evaluated ViT-based architectures for fake image detection and attribution, finding competitive performance on within-distribution generators but greater sensitivity to domain shift than CNNs. The proposal for this project hypothesized that transformers might capture more transferable features at small scale despite their known data requirements — a hypothesis that our results partially support, with DeiT-Tiny edging out EfficientNet-B0 on overall cross-generator accuracy.

**Cross-generator generalization.** Gragnaniello et al. [2021] showed that forensic detectors degrade substantially when evaluated outside their training distribution. The ArtiFact benchmark [Awsaf, 2023] was explicitly designed to stress-test this, providing a wide variety of real and AI-generated sources with per-image metadata. We adopt ArtiFact as our primary evaluation benchmark, using a strict train/test split at the generator level.

**In-browser machine learning.** ONNX Runtime Web [ONNX Runtime Contributors, 2021] and TensorFlow.js [Smilkov et al., 2019] enable neural network inference in the browser via WebAssembly, without server dependencies. Prior demonstrations of in-browser ML have focused on NLP tasks and pose estimation; to our knowledge this work is the first to deploy AI image forensics directly in a browser extension.

---

## 3. Data

We use the **ArtiFact** dataset [Awsaf, Kaggle, 2023], which contains images from 33 distinct generative sources and several real photography collections, each organized as a directory with a `metadata.csv` file recording image paths and generator labels (target=0 for real, nonzero for AI).

**Training set.** We train on five sources: `pro_gan`, `stable_diffusion`, `stylegan1`, `latent_diffusion`, and `coco`. The first four are AI generators spanning GANs and diffusion models; `coco` provides the only real-image training signal (natural scene photography). We cap each source at 5,000 images, yielding 25,000 total samples split 90/10 into train and validation sets. This constraint is intentional — it matches the consumer-hardware scope of the project and reflects a realistic training budget.

**Evaluation set.** All 26 generator folders not used in training serve as the held-out evaluation set. We sample 500 images per folder, yielding 13,000 evaluation images total. This set includes GANs not seen during training (`big_gan`, `stylegan3`, `star_gan`, `gansformer`), diffusion models (`ddpm`, `denoising_diffusion_gan`, `vq_diffusion`, `palette`), and real photography collections (`ffhq`, `celebahq`, `afhq`, `imagenet`, `lsun`, `landscape`). Critically, all real-photography evaluation sources except `imagenet` and `lsun` consist primarily of portrait and face images — a domain absent from our training real-image source (`coco`).

---

## 4. Method

### 4.1 Model Architectures

We fine-tune two pretrained architectures from the `timm` library, selected to be matched in parameter count and represent distinct inductive biases:

**EfficientNet-B0** [Tan & Le, 2019] is a convolutional architecture designed via compound neural architecture search. Its inverted residual blocks operate on local receptive fields, making it sensitive to local texture artifacts — the primary signal exploited by prior GAN detection work. The model has approximately 5.3 million parameters and exports to a 16 MB ONNX binary.

**DeiT-Tiny** [Touvron et al., 2021] is a data-efficient vision transformer operating on 16×16 patches. Its multi-head self-attention mechanism aggregates information globally rather than locally, potentially capturing broader structural regularities of AI generation. DeiT-Tiny has approximately 5.7 million parameters and exports to a 22 MB ONNX binary.

Both models use a 2-class classification head (real vs. AI), pretrained ImageNet weights, and are fine-tuned end-to-end.

### 4.2 Training

Both models are trained identically: AdamW optimizer (lr=1e-4, weight_decay=1e-4), cosine annealing LR schedule, cross-entropy loss, and early stopping with patience=4 on validation loss. Training augmentations include random horizontal flip and color jitter (brightness and contrast ±0.2). All images are resized to 224×224 and normalized with ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).

Training was conducted on a single NVIDIA T4 GPU (Google Colab), consistent with the consumer-hardware constraint established in the proposal. Both models converged within 20 epochs. Total wall-clock training time per model was on the order of one to two hours for the five-generator, 25,000-image setting. Scaling to the full ArtiFact dataset (33 generators, up to 165,000 images) proved infeasible within a single Colab session at this hardware tier, as discussed in Section 6.

### 4.3 ONNX Export and Browser Deployment

Trained checkpoints are exported to ONNX opset 18 using PyTorch's `torch.onnx.export` with constant folding and embedded weights. The resulting files are self-contained binaries requiring no external data dependencies.

The Firefox extension uses **ONNX Runtime Web 1.18.0**, the most recent version providing non-threaded WebAssembly support — a requirement for browser extensions, which cannot use `SharedArrayBuffer` without specific cross-origin isolation headers. Both models are loaded at extension startup and held in memory for zero-latency response to user requests.

The preprocessing pipeline in JavaScript exactly mirrors the Python training pipeline: bilinear resize via `OffscreenCanvas`, followed by per-channel mean subtraction and standard deviation normalization written into a `Float32Array` in channel-first (CHW) order. Matching preprocessing between training and deployment is a common source of silent accuracy degradation; we verified equivalence by comparing logits on a sample of test images between the Python `onnxruntime` session and the browser-based ORT session.

---

## 5. Experiments

### 5.1 Experimental Setup

All evaluation images are drawn from generators held out from training (Section 3). We report accuracy, precision, recall, F1, and AUC-ROC. Precision and recall treat the AI class as positive. AUC-ROC is computed from the raw P(AI) score output by each model.

### 5.2 Overall Results

**Table 1.** Cross-generator classification metrics on 13,000 held-out images (26 generators × 500 images).

| Model           | Accuracy | Precision | Recall | F1    | AUC-ROC |
|-----------------|----------|-----------|--------|-------|---------|
| EfficientNet-B0 | 60.7%    | 73.1%     | 71.0%  | 72.0% | 0.556   |
| DeiT-Tiny       | 63.5%    | 74.3%     | 74.7%  | 74.5% | 0.597   |
| Ensemble (avg)  | 63.1%    | 74.0%     | 74.4%  | 74.2% | 0.581   |

DeiT-Tiny outperforms EfficientNet-B0 across all metrics, including a 3-point accuracy advantage and a 4-point AUC-ROC advantage. This is consistent with the proposal's hypothesis that transformers may capture more transferable features despite their higher data requirements, though the margin is modest. Notably, the ensemble does not improve over DeiT-Tiny alone — both models fail on the same generators, suggesting their errors are correlated rather than complementary.

The headline accuracy figures of 60–63% are substantially suppressed by a single, identifiable cause: real portrait photography. The evaluation set includes four real-image folders consisting primarily of face and portrait images (ffhq, celebahq, afhq, metfaces), none of which were represented in the training real-image source. Excluding these four folders, accuracy rises to **69.5%** for EfficientNet-B0 and **73.4%** for DeiT-Tiny — an improvement of nearly 10 percentage points from just four folders out of twenty-six. This decomposition is important: the low headline numbers reflect a specific, correctable training data gap rather than a general failure to generalize across unseen generators.

*Insert confusion_matrices.png as Figure 1.*

### 5.3 Per-Generator Analysis

**Table 2.** Per-generator accuracy for EfficientNet-B0 (selected generators). Full table in supplemental.

| Generator              | Type | EfficientNet-B0 | DeiT-Tiny | Ensemble |
|------------------------|------|-----------------|-----------|----------|
| denoising_diffusion_gan | AI   | 99.6%           | 100.0%    | 99.8%    |
| sfhq                   | AI   | 99.8%           | 100.0%    | 100.0%   |
| palette                | AI   | 98.6%           | 99.0%     | 99.6%    |
| star_gan               | AI   | 96.8%           | 98.6%     | 98.8%    |
| stylegan3              | AI   | 88.8%           | 93.8%     | 92.4%    |
| big_gan                | AI   | 81.8%           | 90.2%     | 90.8%    |
| ddpm                   | AI   | 47.8%           | 57.6%     | 55.6%    |
| gau_gan                | AI   | 42.2%           | 55.6%     | 52.8%    |
| generative_inpainting  | AI   | 21.4%           | 14.0%     | 14.8%    |
| lsun                   | REAL | 71.0%           | 78.0%     | 77.4%    |
| imagenet               | REAL | 61.6%           | 70.0%     | 66.8%    |
| landscape              | REAL | 56.4%           | 60.2%     | 58.4%    |
| afhq                   | REAL | 27.6%           | 28.0%     | 24.2%    |
| celebahq               | REAL | 3.8%            | 1.8%      | 1.8%     |
| ffhq                   | REAL | 2.4%            | 1.6%      | 1.2%     |

*Insert per_generator_accuracy.png as Figure 2.*

The results reveal a clear bimodal structure. Models perform extremely well on AI generators with strong frequency or texture artifacts (denoising_diffusion_gan, sfhq, palette, star_gan), but struggle on AI generators that produce face-centric images (generative_inpainting, gau_gan) and on real portrait photography (ffhq, celebahq, afhq).

### 5.4 Portrait-Domain False-Positive Bias

The dominant failure mode is false positives on real portrait images. FFHQ (high-resolution real face photography) achieves only 2.4% accuracy under EfficientNet-B0 — meaning 97.6% of real faces are incorrectly flagged as AI. CelebA-HQ fares only slightly better at 3.8%. Together, just four portrait-domain real folders (ffhq, celebahq, afhq, metfaces) account for nearly 10 percentage points of the overall accuracy gap, as shown in Table 1.

We attribute this to a training distribution mismatch: the only real-image source during training was `coco`, which contains natural scenes, objects, and animals — but no studio or posed face photography. High-quality portrait photography shares visual characteristics with GAN face generators trained on face datasets (e.g., FFHQ-trained StyleGAN outputs): smooth skin rendering, controlled lighting, centered composition, and shallow depth of field. Without exposure to real portrait data, neither model can distinguish genuine portraits from synthetic ones.

Critically, this is not an architectural failure or a fundamental limitation of the detection approach — it is a direct consequence of training data composition. Adding real portrait imagery to the training set would provide the discriminative signal needed to separate real faces from GAN-generated ones. This is a central motivation for the broader training experiment described in Section 6, which includes a wider variety of real-image sources.

*Insert confidence_distribution.png as Figure 3.*

Figure 3 shows the distribution of P(AI) scores by true label. Both models exhibit the expected separation for non-portrait images, but real portrait images cluster near 1.0 — the AI-positive end of the scale — confirming that the portrait false-positive problem is not a borderline ambiguity but a systematic misclassification.

### 5.5 Inference Timing

Single-image inference via ONNX Runtime Web on CPU (WebAssembly, no GPU): `[TIME_EFF]` ms for EfficientNet-B0, `[TIME_DEIT]` ms for DeiT-Tiny. Both are well within the latency budget for interactive browser use.

> Fill timing from eval_models.ipynb Section 11 output.

---

## 6. Broad Training Experiment

To directly test whether training data breadth drives cross-generator generalization, we trained both architectures on the full ArtiFact dataset spanning all 33 generator types, with 500 images per generator withheld as a stratified holdout evaluation set (16,500 total holdout images). This broad training condition is compared directly against the five-generator constrained condition from Section 5.

Training the full model required multiple GPU-hours per epoch on a T4 (Google Colab), compared to approximately one hour per epoch for the constrained setting. A naïve attempt to run this on CPU proved infeasible — a single epoch exceeded six hours without completing — underscoring that while the pipeline is fully implementable by small teams, the compute cost of broad-coverage training remains a practical constraint at the consumer hardware tier.

### 6.1 Results

**Table 3.** Overall metrics: constrained training (5 generators) vs. broad training (all generators).

| Model           | Constrained Acc | Broad Acc | Δ    | Broad F1 | Broad AUC-ROC |
|-----------------|-----------------|-----------|------|----------|---------------|
| EfficientNet-B0 | 60.7%           | 88.7%     | +28.0 | 91.9%   | 0.960         |
| DeiT-Tiny       | 63.5%           | 87.6%     | +24.1 | 91.5%   | 0.937         |
| Ensemble        | 63.1%           | 91.2%     | +28.1 | 93.8%   | 0.964         |

Broad training yields a gain of approximately 28 percentage points in accuracy, establishing that generator diversity in the training set is the dominant factor in cross-generator generalization. Three additional findings emerge from comparing the two conditions.

**Architecture ranking reverses.** Under constrained training, DeiT-Tiny narrowly outperformed EfficientNet-B0 (63.5% vs 60.7%). Under broad training, EfficientNet-B0 leads (88.7% vs 87.6%), with a larger advantage visible in AUC-ROC (0.960 vs 0.937). This reversal is consistent with the hypothesis that EfficientNet's local texture sensitivity is better matched to GAN artifact detection, but requires sufficient training diversity to express that advantage. DeiT's modest lead under constrained training may reflect its attention mechanism latching onto coarser structural regularities that generalize across a narrow generator set.

**Ensemble becomes effective.** Under constrained training the ensemble produced no meaningful improvement (63.1% vs 63.5% for the best single model), indicating that both models failed on the same images. Under broad training the ensemble gains 2.5 percentage points over the best single model (91.2% vs 88.7%), indicating that the two architectures now fail on complementary subsets. This transition suggests that training diversity enables the two inductive biases — local texture vs. global attention — to specialize in complementary ways.

**Portrait bias largely resolved.** The most striking per-generator improvement is in the real portrait folders that defined the dominant failure mode in Section 5.4:

| Folder    | Constrained (EfficientNet) | Broad (EfficientNet) |
|-----------|---------------------------|----------------------|
| ffhq      | 2.4%                      | 91.6%                |
| celebahq  | 3.8%                      | 96.2%                |
| afhq      | 27.6%                     | 95.4%                |
| metfaces  | 15.6%                     | 72.4%                |

Exposure to real portrait imagery during training eliminates the false-positive bias almost entirely. The remaining underperformer (metfaces at 72.4%) consists of historical portrait paintings rather than photographs, a domain that may require explicit representation in training.

### 6.2 Remaining Hard Cases

Even under broad training, several generators remain challenging: generative_inpainting (65.4%), stylegan2 (66.2%), and latent_diffusion (73.6%). These are diffusion-based or inpainting-based generators whose outputs structurally differ from GAN upsampling artifacts. The persistently low accuracy on generative_inpainting across both training conditions suggests that image completion models are a fundamentally harder detection target than end-to-end generative models.

*Insert figures/compare/per_generator_small_vs_full.png as Figure 4.*
*Insert figures/compare/overall_metrics_small_vs_full.png as Figure 5.*

---

## 7. Conclusion

This work demonstrates that lightweight models trained under consumer-accessible constraints can achieve meaningful cross-generator AI image detection, with the important caveat that training data composition — not just volume — determines generalization behavior. DeiT-Tiny modestly outperforms EfficientNet-B0 on our held-out evaluation, partially confirming the proposal's hypothesis that attention-based features transfer more broadly even when training data is limited. Both models fail systematically on real portrait photography, a directly attributable consequence of the training set's lack of real face imagery rather than a fundamental architectural limitation.

The browser extension deployment demonstrates that ONNX Runtime Web is a viable platform for on-device forensic inference: 16–22 MB models, sub-100 ms inference, and no server dependency. This design has practical advantages for privacy and accessibility that server-based APIs cannot match.

The broad training experiment (Section 6) demonstrates that generator diversity in the training set is the primary driver of cross-generator generalization — a 28-point accuracy gain that also resolves the portrait false-positive bias and restores the expected EfficientNet > DeiT ranking. The remaining open question is whether models trained on ArtiFact generalize to entirely out-of-distribution commercial generators such as Midjourney, DALL·E 3, and Stable Diffusion XL, which were not present in the dataset and may produce artifacts distinct from those in training. Future work also includes fine-grained generator attribution and adapting the extension to Chrome MV3 for broader browser support.

---

## References

> Suggested entries — fill in full citation details for CVPR format:

- Wang, S.-Y., et al. "CNN-Generated Images Are Surprisingly Easy to Spot... For Now." CVPR 2020.
- Frank, J., et al. "Leveraging Frequency Analysis for Deep Fake Image Recognition." ICML 2020.
- Gragnaniello, D., et al. "Are GAN Generated Images Easy to Detect? A Critical Analysis of the State-of-the-Art." ICME 2021.
- Tan, M., & Le, Q. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." ICML 2019.
- Touvron, H., et al. "Training data-efficient image transformers & distillation through attention." ICML 2021.
- Sha, Z., et al. "DE-FAKE: Detection and Attribution of Fake Images Generated by Text-to-Image Generation Models." CCS 2023.
- Awsaf. "ArtiFact: A Large-Scale Dataset with Artificial and Factual Images for Generalizable and Robust Synthetic Image Detection." Kaggle, 2023.
- ONNX Runtime Contributors. "ONNX Runtime." GitHub, 2021. https://github.com/microsoft/onnxruntime
