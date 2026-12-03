Two separate things are happening — one explains why aug won't budge across all
ohx-color runs, and the other explains why run 00003 blew up FID from 37.7 →
46.4 in 40 kimg.

────────────────────────────────────────────────────────────────────────────────

### 1. Why aug stays pinned at 0.85 (it's a real-vs-fake gap, not D memorization)

Ran a read-only eval of D on GPU 1 across training color pages, held-out color
pages (dupes_excl never seen by 00002, and near_unseen pages never seen by any
color run), B&W pages, and G fakes:

┌────────────────────────────────┬──────────────────────────────┬──────────────────────────┬────────────────────────────────┐
│ Checkpoint │ Eval set │ No aug (p=0) mean / sign │ With aug (p=saved) mean /
sign │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ base_000940 (full 22k, p=0.68) │ bw_pages (61% of full) │ +2.94 ± 0.73 / 1.000
│ +1.26 ± 1.13 / 0.625 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ base_000940 (full 22k, p=0.68) │ train_color │ +3.08 ± 0.36 / 1.000 │ +1.67 ±
0.72 / 1.000 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ base_000940 (full 22k, p=0.68) │ near_unseen │ +3.12 ± 0.45 / 1.000 │ +2.01 ±
0.80 / 1.000 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ 00002_1060 (dedup, p=0.85) │ train_color │ +4.30 ± 1.10 / 1.000 │ +1.61 ± 1.13
/ 0.922 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ 00002_1060 (dedup, p=0.85) │ dupes_excl (unseen by 00002) │ +3.68 ± 1.11 /
1.000 │ +1.59 ± 1.02 / 0.906 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ 00002_1060 (dedup, p=0.85) │ near_unseen │ +3.59 ± 1.23 / 1.000 │ +1.06 ± 1.05
/ 0.688 │
├────────────────────────────────┼──────────────────────────────┼──────────────────────────┼────────────────────────────────┤
│ 00002_1060 (dedup, p=0.85) │ fake_G │ -2.32 ± 0.49 / -1.000 │ -1.37 ± 0.45 /
-1.000 │
└────────────────────────────────┴──────────────────────────────┴──────────────────────────┴────────────────────────────────┘

What this proves:

- Even before fine-tuning (base_000940), color pages already had signR = 1.000.
  The only reason the full-magazine run (ohx/00010) settled at aug = 0.74 /
  signR = 0.68 is that 61% of the full dataset is B&W text pages (signR =
  0.625), which G models much better (FID 12.8 vs 37.5).
- D is not memorizing the 3k–3.8k subset: 00002 scores unseen dupes_excl
  virtually identically to train_color (+1.59 vs +1.61, sign 0.906 vs 0.922),
  while fake_G sits at -1.37 (sign -1.000). Real color pages (crisp artwork,
  photos, dense colored text) are separated by ~6σ from G's fakes.
- Why cranking gamma 40 → 80 couldn't lower aug: R1 shrinks logit scale, not
  accuracy. In 00003, scrR dropped 1.42 → 1.00 and std dropped 1.13 → 0.77,
  leaving mean/std nearly unchanged (1.46 → 1.30). Because ADA's Loss/signs/real
  = E[sign(D(x))] is scale-invariant, signR stayed at 0.85 (above target =
  0.70), keeping p glued to the 0.85 clamp.

────────────────────────────────────────────────────────────────────────────────

### 2. Why FID jumped 37.7 → 46.4 in 00003 (gamma=80 + freezed=19)

Run comparison from the same 00001/network-snapshot-001020.pkl checkpoint:

- 00001 (gamma=40, freezed=16, lr=1e-3): FID 37.49 → 37.99 → 37.74 (stable,
  palette intact)
- 00002 (gamma=40, freezed=16, lr=5e-4, dedup): FID 37.84 → 38.34 (stable,
  palette intact — rules out lr=5e-4)
- 00003 (gamma=80, freezed=19, lr=5e-4): FID 37.70 → 46.35 in 40 kimg

What broke in 00003:

- freezed=19 froze b32 on top of b1024..b64, leaving only b16, b8, b4 trainable
  (16×16 spatial input).
- Simultaneously doubling gamma to 80 (8–12× standard StyleGAN2-1024) spiked
  Loss/D/reg to 0.441 at tick 0 (75% of Dloss). Because ∂h_16/∂x through
  b1024..b32 is frozen, D's only way to reduce ||∇_x D||² was to flatten weights
  in b16..b4 (r1 halved 0.0110 → 0.0052, Dloss rose 0.51 → 0.73).
- That left D too smooth/blind to enforce fine texture or minority colors, while
  still coarsely separating real vs fake (signR = 0.85, signF = -0.95).
- Directly visible in stylegan3/runs/ohx-color/00003-.../fakes001060.png and
  huegrid.py:
  - Green/yellow palette collapse: rose 2.24% → 0.14%, magenta 2.60% → 0.03%,
    violet 1.11% → 0.03%, while chart + green + spring jumped 9× (0.65% →
    6.13%).
  - Blur + mode collapse: fine details turned mushy and repeating blue-box
    two-dot artifacts appeared across unrelated seeds.

────────────────────────────────────────────────────────────────────────────────

### Side note: live processes

- 00003 is still running on GPU 0 (PID 1414605, 98% util).
- There is also an orphaned multiprocessing.spawn process (PID 1408906, PPID 1,
  from 09:45 with 3 <defunct> pt_data_worker children) spinning at ~90% of a CPU
  core.

────────────────────────────────────────────────────────────────────────────────

### Recommendation

Stop 00003 (and kill 1408906), resume from
00001/.../network-snapshot-001020.pkl, and switch off ADA in favor of fixed
moderate aug rather than trying to force signR below 0.7 with gamma/freezed:

```zsh

RESUME="$PWD/stylegan3/runs/ohx-color/00001-stylegan2-ohx-1024x1024-gpus2-batch32-gamma40-augbgfnc-norot-ohx-color/network-snapsho
t-001020.pkl" \
  GAMMA=40 FREEZED=10 GLR=0.001 DLR=0.001 \
  AUG=fixed AUG_P=0.45 AUG_PIPE=bgfnc-norot \
  ./train_ohx_color.sh
```

Why these four values:

- AUG=fixed AUG_P=0.45: At p=0.85 across 8 transforms in bgfnc-norot (cutout +
  noise + imgfilter + 5 geometric ops), essentially zero images reach D
  uncorrupted (0.15^8 ≈ 2.5e-7), which stalled 00001 at FID 37.5. Fixed p=0.45
  keeps plenty of regularization for 3.8k pages while giving G clean gradients
  to close the gap.
- GAMMA=40: Proven stable on this dataset; 80 over-smooths D.
- FREEZED=10 (b1024..b256 frozen, b128..b4 trainable): b1024..b64 in 00001 were
  frozen from base_000940, which trained on 61% B&W pages with 75% random hue
  rotation — unfreezing b128 and b64 lets D adapt mid-res color/layout features
  while keeping pixel-level filters anchored.
- GLR=0.001 DLR=0.001: Matches 00001, which dropped FID 43.8 → 37.5 in 40 kimg
  cleanly.

After 40–80 kimg, re-check D(train) vs D(near_unseen) (and huegrid.py) to
confirm D isn't starting to memorize at p=0.45.
