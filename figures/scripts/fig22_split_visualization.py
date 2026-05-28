"""
Fig 2.2: Train/validation/test split visualization (v2)
========================================================

Section 3.7 figure for FireSight-IR.

Shows the temporal-holdout split design:
  * 2018 to 2022: stratified 80/20 train/test
  * 2023: fully held-out validation year

Stacked bar chart, one bar per year, segments coloured by split.
The upper-left summary box reports grand totals across train/test/val
with per-class false-alarm and non-fire counts, derived from:

  * val and test predictions (3-class true labels) from
    data/predictions/{val,test}_predictions.npz
  * train per-class by subtraction from canonical grand totals
    (55,460 non-fire / 1,052,244 wildfire / 42,018 false-alarm)

Per-year totals come from any of the per-year parquet directories
(viirs_fp_srf_v2 is the default; falls back to viirs_fp_v2 or
viirs_fp).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ─── CONFIG ──────────────────────────────────────────────────────────────────
BASE_DIR  = Path('/content/drive/MyDrive/firesight-ir')
PREDS_DIR = BASE_DIR / 'data/predictions'

# Try these in order; first one that exists wins
YEAR_DIR_CANDIDATES = [
    (BASE_DIR / 'data/processed/viirs_fp_srf_v2', 'viirs_fp_srf_v2_*.parquet'),
    (BASE_DIR / 'data/processed/viirs_fp_v2',     'viirs_fp_v2_*.parquet'),
    (BASE_DIR / 'data/processed/viirs_fp',        'viirs_fp_*.parquet'),
    (BASE_DIR / 'data/raw/firms',                 'firms_viirs_snpp_*.parquet'),
]

OUTPUT_DIR = BASE_DIR / 'figures/publication'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VAL_YEAR  = 2023
TRAIN_PCT = 0.80

# Canonical 3-class grand totals from the trained dataset (Section 3.6,
# Table 3.2 of the technical report). Class indices: 0=Non-fire,
# 1=Wildfire, 2=False-alarm.
GRAND_TOTALS = {
    0:    55_460,
    1: 1_052_244,
    2:    42_018,
}
CLASS_NAMES = {0: 'Non-fire', 1: 'Wildfire', 2: 'False-alarm'}

# ─── STYLE ───────────────────────────────────────────────────────────────────
plt.rcdefaults()
plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.sans-serif':   ['Helvetica', 'Arial', 'DejaVu Sans'],
    'font.size':         10,
    'axes.labelsize':    10,
    'axes.titlesize':    11,
    'legend.fontsize':    9,
    'xtick.labelsize':    9,
    'ytick.labelsize':    9,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'pdf.fonttype':      42,
    'ps.fonttype':       42,
    'figure.facecolor':  'white',
    'axes.facecolor':    'white',
    'axes.edgecolor':    '#222222',
    'axes.labelcolor':   '#111111',
    'text.color':        '#111111',
    'xtick.color':       '#111111',
    'ytick.color':       '#111111',
})

PALETTE = {
    'train':       '#3a6ea5',
    'test':        '#7eaad6',
    'val':         '#d65a3a',
    'grid':        '#e0e0e0',
    'annot':       '#333333',
}


# ─── LOADERS ─────────────────────────────────────────────────────────────────
def load_year_totals():
    """Return dict {year: total_pixels} by scanning parquet directories."""
    for d, glob in YEAR_DIR_CANDIDATES:
        if d.exists():
            files = sorted(d.glob(glob))
            if files:
                print(f'[INFO] Using {d} for per-year totals')
                year_counts = {}
                for f in files:
                    # filename like ..._2020.parquet
                    try:
                        year = int(f.stem.split('_')[-1])
                    except ValueError:
                        continue
                    # parquet metadata gives row count without loading the file
                    import pyarrow.parquet as pq
                    n = pq.ParquetFile(f).metadata.num_rows
                    year_counts[year] = n
                print(f'[INFO] Per-year counts: {year_counts}')
                return year_counts
    raise FileNotFoundError(
        f'No per-year parquet directory found in {YEAR_DIR_CANDIDATES}'
    )


def load_pred_class_counts(name):
    """Return dict {class_idx: count} of true labels for the split."""
    p = PREDS_DIR / f'{name}_predictions.npz'
    if not p.exists():
        raise FileNotFoundError(f'Predictions not found: {p}')
    d = np.load(p)
    labels = d['labels']
    counts = {c: int((labels == c).sum()) for c in (0, 1, 2)}
    return counts


def compute_per_class_split():
    """Per-class breakdown for train, test, val using the canonical grand
    totals minus val and test counts from the predictions npz."""
    val_counts  = load_pred_class_counts('val')
    test_counts = load_pred_class_counts('test')
    train_counts = {
        c: GRAND_TOTALS[c] - val_counts[c] - test_counts[c]
        for c in (0, 1, 2)
    }
    return train_counts, test_counts, val_counts


# ─── PLOT ────────────────────────────────────────────────────────────────────
def main():
    year_counts = load_year_totals()
    train_cls, test_cls, val_cls = compute_per_class_split()

    print()
    print(f'[INFO] Per-class breakdown:')
    for split_name, cls_counts in [('train', train_cls),
                                    ('test',  test_cls),
                                    ('val',   val_cls)]:
        total = sum(cls_counts.values())
        print(f'  {split_name:5s}: total={total:>9,d}  '
              f'NF={cls_counts[0]:>6,d}  '
              f'WF={cls_counts[1]:>9,d}  '
              f'FA={cls_counts[2]:>6,d}')

    # Per-year breakdown: 2018 to 2022 split 80/20, 2023 entirely val
    years = sorted(year_counts.keys())
    train_h, test_h, val_h = [], [], []
    for year in years:
        total = year_counts[year]
        if year == VAL_YEAR:
            train_h.append(0); test_h.append(0); val_h.append(total)
        else:
            tr = int(round(total * TRAIN_PCT))
            te = total - tr
            train_h.append(tr); test_h.append(te); val_h.append(0)
    train_h = np.array(train_h); test_h = np.array(test_h); val_h = np.array(val_h)
    totals  = train_h + test_h + val_h

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(years))
    width = 0.7

    ax.bar(x, train_h, width=width, color=PALETTE['train'],
           edgecolor='white', linewidth=0.6,
           label='Train (80% of 2018 to 2022)', zorder=3)
    ax.bar(x, test_h, bottom=train_h, width=width, color=PALETTE['test'],
           edgecolor='white', linewidth=0.6,
           label='Test (20% of 2018 to 2022)', zorder=3)
    ax.bar(x, val_h, bottom=train_h + test_h, width=width,
           color=PALETTE['val'], edgecolor='white', linewidth=0.6,
           label='Validation (2023 holdout)', zorder=3)

    # Total above each bar
    for xi, t in zip(x, totals):
        ax.text(xi, t * 1.02, f'{t:,}', ha='center', va='bottom',
                fontsize=9, color=PALETTE['annot'], fontweight='bold')

    # Per-segment count inside non-trivial segments
    for xi, tr, te, vl in zip(x, train_h, test_h, val_h):
        if tr > 30_000:
            ax.text(xi, tr / 2, f'{tr:,}', ha='center', va='center',
                    fontsize=8, color='white', fontweight='bold')
        if te > 30_000:
            ax.text(xi, tr + te / 2, f'{te:,}', ha='center', va='center',
                    fontsize=8, color='white', fontweight='bold')
        if vl > 30_000:
            ax.text(xi, tr + te + vl / 2, f'{vl:,}', ha='center', va='center',
                    fontsize=8, color='white', fontweight='bold')

    # Summary box (upper-left): grand totals + per-class breakdown
    grand_train = sum(train_cls.values())
    grand_test  = sum(test_cls.values())
    grand_val   = sum(val_cls.values())
    summary = (
        f'Train      :  {grand_train:>9,d}'
        f'  (NF: {train_cls[0]:>5,d}  WF: {train_cls[1]:>7,d}  FA: {train_cls[2]:>5,d})\n'
        f'Test       :  {grand_test:>9,d}'
        f'  (NF: {test_cls[0]:>5,d}  WF: {test_cls[1]:>7,d}  FA: {test_cls[2]:>5,d})\n'
        f'Validation :  {grand_val:>9,d}'
        f'  (NF: {val_cls[0]:>5,d}  WF: {val_cls[1]:>7,d}  FA: {val_cls[2]:>5,d})'
    )
    ax.text(0.018, 0.97, summary, transform=ax.transAxes,
            fontsize=8, family='monospace', va='top', ha='left',
            bbox=dict(facecolor='white', edgecolor='#cccccc',
                      boxstyle='round,pad=0.5'))

    # Cosmetics
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlabel('Fire season year')
    ax.set_ylabel('Fire pixels')
    ax.set_title('Train / test / validation split: strict temporal holdout\n'
                 '2018 to 2022 stratified 80/20  ·  2023 fully held out',
                 loc='left', fontsize=11)
    ax.grid(True, axis='y', alpha=0.3, color=PALETTE['grid'], zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(0, totals.max() * 1.13)

    # Dashed separator between train years and holdout year
    val_ix = years.index(VAL_YEAR) if VAL_YEAR in years else None
    if val_ix is not None and val_ix > 0:
        ax.axvline(val_ix - 0.5, color='#888888', ls='--', lw=0.8,
                   alpha=0.7, zorder=2)
        ax.text(val_ix - 0.5, totals.max() * 1.10,
                ' Held-out year ',
                fontsize=8, color='#666666', ha='left', va='center',
                style='italic')

    ax.legend(loc='upper right', frameon=True, framealpha=0.95,
              edgecolor='#cccccc', ncol=3, bbox_to_anchor=(1.0, 1.0))

    fig.tight_layout()
    fig.set_facecolor('white')

    pdf = OUTPUT_DIR / 'fig22_split_visualization.pdf'
    png = OUTPUT_DIR / 'fig22_split_visualization.png'
    fig.savefig(pdf, facecolor='white')
    fig.savefig(png, dpi=300, facecolor='white')
    print(f'\nSaved to {pdf}')
    print(f'Saved to {png}')


if __name__ == '__main__':
    main()
