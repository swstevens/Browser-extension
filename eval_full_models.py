"""
Evaluate full-dataset ONNX models against holdout manifest.
Outputs figures to figures/full/ and side-by-side comparisons to figures/compare/.
Run with: .venv/bin/python3 eval_full_models.py
"""

import os, json
import numpy as np
import pandas as pd
from PIL import Image
import onnxruntime as ort
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score,
                              confusion_matrix)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
ROOT      = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(ROOT, 'data', 'archive')
MODEL_DIR = os.path.join(ROOT, 'models')
FIG_FULL    = os.path.join(ROOT, 'figures', 'full')
FIG_SMALL   = os.path.join(ROOT, 'figures', 'small')
FIG_CMP     = os.path.join(ROOT, 'figures', 'compare')
RESULTS_DIR = os.path.join(ROOT, 'results')

os.makedirs(FIG_FULL,    exist_ok=True)
os.makedirs(FIG_CMP,     exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

FULL_MODELS = {
    'EfficientNet-B0': os.path.join(MODEL_DIR, 'efficientnet_b0_best_full.onnx'),
    'DeiT-Tiny':       os.path.join(MODEL_DIR, 'deit_tiny_best_full.onnx'),
}

IMG_SIZE = 224
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]
LABELS   = ['REAL', 'AI']

# ── Load sessions ─────────────────────────────────────────────────────────────
print('Loading ONNX sessions...')
sessions = {}
for name, path in FULL_MODELS.items():
    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 4
    opts.intra_op_num_threads = 4
    sessions[name] = ort.InferenceSession(path, sess_options=opts)
    print(f'  {name}: {os.path.getsize(path)/1e6:.1f} MB')

# ── Build filename→path lookup per generator ──────────────────────────────────
print('Building path index...')
path_index = {}   # {generator: {basename: fullpath}}
manifest = pd.read_csv(os.path.join(MODEL_DIR, 'manifest.csv'))
needed_gens = manifest['generator'].unique()

for gen in needed_gens:
    gen_dir = os.path.join(DATA_ROOT, gen)
    index = {}
    for dirpath, _, files in os.walk(gen_dir):
        for f in files:
            index[f] = os.path.join(dirpath, f)
    path_index[gen] = index
    print(f'  {gen:30s}  {len(index):6d} files indexed')

def resolve_path(gen, drive_path):
    basename = os.path.basename(drive_path)
    return path_index.get(gen, {}).get(basename)

# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess(img_path):
    try:
        img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
    except Exception:
        img = Image.new('RGB', (IMG_SIZE, IMG_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    for c in range(3):
        arr[:, :, c] = (arr[:, :, c] - MEAN[c]) / STD[c]
    return arr.transpose(2, 0, 1)[np.newaxis]  # 1CHW

def softmax(logits):
    e = np.exp(logits - logits.max())
    return e / e.sum()

def run_session(session, arr):
    inp = session.get_inputs()[0].name
    return softmax(session.run(None, {inp: arr})[0][0])

# ── Run inference ─────────────────────────────────────────────────────────────
print(f'\nRunning inference on {len(manifest):,} images...')
results = []
missing = 0

for _, row in tqdm(manifest.iterrows(), total=len(manifest)):
    local_path = resolve_path(row['generator'], row['drive_path'])
    if local_path is None:
        missing += 1
        continue

    arr = preprocess(local_path)
    r = {'generator': row['generator'], 'true': int(row['label'])}

    for name, sess in sessions.items():
        probs = run_session(sess, arr)
        r[f'{name}_pred']     = int(np.argmax(probs))
        r[f'{name}_prob_ai']  = float(probs[1])

    ens = np.mean([run_session(s, arr) for s in sessions.values()], axis=0)
    r['Ensemble_pred']    = int(np.argmax(ens))
    r['Ensemble_prob_ai'] = float(ens[1])

    results.append(r)

print(f'Evaluated: {len(results):,}  |  Missing locally: {missing}')
df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, 'eval_full_results.csv'), index=False)

# ── Overall metrics ───────────────────────────────────────────────────────────
model_cols = list(sessions.keys()) + ['Ensemble']
rows = []
for m in model_cols:
    y_true = df['true'].values
    y_pred = df[f'{m}_pred'].values
    y_prob = df[f'{m}_prob_ai'].values
    rows.append({
        'Model':     m,
        'Accuracy':  accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall':    recall_score(y_true, y_pred, zero_division=0),
        'F1':        f1_score(y_true, y_pred, zero_division=0),
        'AUC-ROC':   roc_auc_score(y_true, y_prob),
    })

metrics_df = pd.DataFrame(rows).set_index('Model')
print('\n── Full model metrics ──')
print(metrics_df.round(4).to_string())
metrics_df.round(4).to_csv(os.path.join(RESULTS_DIR, 'eval_full_metrics_summary.csv'))

# ── Per-generator ─────────────────────────────────────────────────────────────
per_gen_rows = []
for folder, sub in df.groupby('generator'):
    gt = 'REAL' if sub['true'].iloc[0] == 0 else 'AI'
    row = {'folder': folder, 'ground_truth': gt, 'n': len(sub)}
    for m in model_cols:
        row[m] = accuracy_score(sub['true'], sub[f'{m}_pred'])
    per_gen_rows.append(row)

per_gen_df = pd.DataFrame(per_gen_rows).sort_values('EfficientNet-B0', ascending=True)
per_gen_df.to_csv(os.path.join(RESULTS_DIR, 'eval_full_per_generator.csv'), index=False)

# ── Helper: load small-model per-generator CSV ────────────────────────────────
small_gen_path = os.path.join(RESULTS_DIR, 'eval_per_generator.csv')
small_metrics_path = os.path.join(RESULTS_DIR, 'eval_metrics_summary.csv')
has_small = os.path.exists(small_gen_path) and os.path.exists(small_metrics_path)
if has_small:
    small_gen_df     = pd.read_csv(small_gen_path)
    small_metrics_df = pd.read_csv(small_metrics_path).set_index('Model')

# ── Figure 1: Confusion matrices (full models) ────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle('Confusion Matrices — Full-Dataset Models (Holdout Set)', fontsize=13)
for ax, m in zip(axes, model_cols):
    cm = confusion_matrix(df['true'], df[f'{m}_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=LABELS, yticklabels=LABELS, cbar=False)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    acc = accuracy_score(df['true'], df[f'{m}_pred'])
    ax.set_title(f'{m}\n(acc={acc:.3f})')
plt.tight_layout()
plt.savefig(os.path.join(FIG_FULL, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/full/confusion_matrices.png')

# ── Figure 2: Per-generator accuracy (full models) ────────────────────────────
fig, ax = plt.subplots(figsize=(8, max(4, len(per_gen_df) * 0.45)))
colors = ['#ef4444' if g == 'REAL' else '#3b82f6' for g in per_gen_df['ground_truth']]
bars = ax.barh(per_gen_df['folder'], per_gen_df['EfficientNet-B0'], color=colors, alpha=0.85)
ax.axvline(0.5, color='gray', linestyle='--', linewidth=0.8)
ax.set_xlim(0, 1.05); ax.set_xlabel('Accuracy')
ax.set_title('EfficientNet-B0 (Full) Per-Generator Accuracy\n(red=REAL, blue=AI)')
for bar, acc in zip(bars, per_gen_df['EfficientNet-B0']):
    ax.text(min(acc + 0.01, 1.0), bar.get_y() + bar.get_height()/2,
            f'{acc:.2f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_FULL, 'per_generator_accuracy.png'), dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/full/per_generator_accuracy.png')

# ── Figure 3: Confidence distribution (full models) ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('P(AI) Distribution by True Label — Full-Dataset Models', fontsize=12)
for ax, m in zip(axes, ['EfficientNet-B0', 'DeiT-Tiny']):
    ax.hist(df.loc[df['true']==0, f'{m}_prob_ai'], bins=40, alpha=0.6,
            label='REAL', color='#ef4444', density=True)
    ax.hist(df.loc[df['true']==1, f'{m}_prob_ai'], bins=40, alpha=0.6,
            label='AI',   color='#3b82f6', density=True)
    ax.axvline(0.5, color='gray', linestyle='--', linewidth=0.8)
    ax.set_xlabel('P(AI)'); ax.set_ylabel('Density')
    ax.set_title(m); ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_FULL, 'confidence_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()
print('Saved figures/full/confidence_distribution.png')

# ── Side-by-side comparisons ──────────────────────────────────────────────────
if has_small:
    # Compare per-generator accuracy: small vs full EfficientNet-B0
    merged = pd.merge(
        small_gen_df[['folder','ground_truth','EfficientNet-B0']].rename(columns={'EfficientNet-B0':'small'}),
        per_gen_df[['folder','EfficientNet-B0']].rename(columns={'EfficientNet-B0':'full'}),
        on='folder'
    ).sort_values('small', ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, len(merged)*0.45)),
                              sharey=True)
    fig.suptitle('EfficientNet-B0: Per-Generator Accuracy\nSmall Training (5 generators) vs. Full Training (all generators)',
                 fontsize=12)
    colors = ['#ef4444' if g == 'REAL' else '#3b82f6'
              for g in merged['ground_truth']]
    for ax, col, title in zip(axes,
                               ['small', 'full'],
                               ['5-Generator Training', 'Full-Dataset Training']):
        bars = ax.barh(merged['folder'], merged[col], color=colors, alpha=0.85)
        ax.axvline(0.5, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xlim(0, 1.05); ax.set_xlabel('Accuracy')
        ax.set_title(title)
        for bar, acc in zip(bars, merged[col]):
            ax.text(min(acc+0.01, 1.0), bar.get_y()+bar.get_height()/2,
                    f'{acc:.2f}', va='center', fontsize=7)
    axes[0].set_ylabel('Generator')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_CMP, 'per_generator_small_vs_full.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved figures/compare/per_generator_small_vs_full.png')

    # Compare overall metrics bar chart
    metrics_to_plot = ['Accuracy', 'F1', 'AUC-ROC']
    model_names     = ['EfficientNet-B0', 'DeiT-Tiny', 'Ensemble']
    x = np.arange(len(metrics_to_plot))
    width = 0.15
    offsets = np.linspace(-(len(model_names)-1)*width, (len(model_names)-1)*width,
                           len(model_names)*2)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle('Overall Metrics: Small vs. Full Training', fontsize=13)
    colors_small = ['#93c5fd', '#6ee7b7', '#fca5a5']
    colors_full  = ['#1d4ed8', '#059669', '#dc2626']

    for i, m in enumerate(model_names):
        small_vals = [small_metrics_df.loc[m, met] for met in metrics_to_plot]
        full_vals  = [metrics_df.loc[m, met]        for met in metrics_to_plot]
        ax.bar(x + offsets[i*2],   small_vals, width, label=f'{m} (small)',
               color=colors_small[i], alpha=0.9)
        ax.bar(x + offsets[i*2+1], full_vals,  width, label=f'{m} (full)',
               color=colors_full[i],  alpha=0.9)

    ax.set_xticks(x); ax.set_xticklabels(metrics_to_plot)
    ax.set_ylim(0, 1.0); ax.set_ylabel('Score')
    ax.legend(fontsize=8, ncol=2)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_CMP, 'overall_metrics_small_vs_full.png'),
                dpi=150, bbox_inches='tight')
    plt.close()
    print('Saved figures/compare/overall_metrics_small_vs_full.png')

print('\nDone. Output files:')
print('  eval_full_results.csv')
print('  eval_full_metrics_summary.csv')
print('  eval_full_per_generator.csv')
print('  figures/full/')
print('  figures/compare/')
