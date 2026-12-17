# Decisions log

Decisions taken while working autonomously, with the reasoning, so they can be
reviewed and reverted. Newest at the bottom.

## Before the overnight session

- **Repair methods never see f0.** A damaged system has no access to its
  original weights; on surviving connections the damaged weights already equal
  W0. (Restoration mode, added later, is the explicit exception – see below.)
- **Lesion mask fixed for all baselines.** Removed connections stay dead, so
  recovery has to come from surviving parameters.
- **Compute unit = one forward pass over the repair set**; forward+backward = 3.
  Same repair set (1,000 train images, fixed per seed) for every method.
- **Budget = fraction of all 109,386 parameters** (not of the survivors), L0 of
  the change of effective weights.
- **Own NSGA-II implementation** (60 lines, NumPy, tested against brute force)
  instead of pymoo: needed batched GPU evaluation of the population, and the
  pymoo install was not necessary for 2 objectives. pymoo can still be used to
  cross-check.
- **EMIR tuning only on tuning seeds 100–102 and the validation split.** Chosen
  setting: pop 64, σ0 = 4, p_damaged = 0.5, r_add = 16, full-batch fitness.
  σ0 = 4 was the edge of the grid (σ is self-adaptive, differences small).
- **ES refinement off by default**: it lowered validation accuracy at 3k passes
  (it spends evaluations); tested at 30k passes in the scaling study.
- **random_search got an opt-in batched implementation** (`batched: true`) to be
  fast at large budgets. The sequential default is kept so `results/sweep` stays
  bit-reproducible; all random-search arms of the EMIR study use the batched one.
- **Global FT at a 0.1% budget (109 parameters)** added to the EMIR study because
  EMIR ends up using ~100 parameters whatever its budget: this is the
  equal-sparsity comparison.

## Overnight session (2026-12-16/17)

- **First result of the matched study (30 seeds, test): EMIR v1 loses to
  gradient fine-tuning everywhere, including at equal sparsity**, and barely
  moves targeted lesions (12–30% vs 44–67% for 109-parameter global FT). This is
  reported as is; improving EMIR is the top priority.
- **GitHub**: repository created public as `Lawl1et-1/reroute` (explicit
  instruction). Checked before the first push: only small CSV/JSON/PNG/YAML
  results, no checkpoints (`*.pt`, `*.npz`, `checkpoints/`, `data/` ignored), no
  secrets, commit author is the GitHub noreply address.
- **Tuning-grid override bug fixed.** `tune.grid=...` on the command line was
  deep-merged into the EMIR grid (160 combos, EMIR keys silently ignored by
  global FT). Killed that tuning job, added `--grid` (replaces the grid) and made
  every baseline reject unknown hyper-parameters (`allowed_hparams`).
- **Baselines are tuned like EMIR** (tuning seeds 100–102, validation only).
  Global FT at 300 passes: lr 3e-3 (val 93.0%) > 1e-2 (93.0%) > 1e-3 (default,
  89.6%). The default was under-tuned; the final comparisons use the tuned lr
  per compute level. The original sweep (`results/sweep`) keeps lr 1e-3 and is
  labelled as untuned.
- **The method's view of the damaged network has lesioned values zeroed**
  (`RepairContext.__post_init__`). Before, the raw tensors still held W0 at
  masked positions – no method read them, but nothing prevented it. Checked
  that EMIR v1 results are bit-identical after the change (3/3 spot checks).
- **EMIR v2 = forward-only finite-difference sensitivity guidance.** Per-example
  bias finite differences + activations give a gradient estimate for every
  weight from 2×202+1 forward passes (cos > 0.99 vs autograd in tests). This
  is not backprop, but it is a gradient estimate: v2 is reported as a hybrid
  "forward-only memetic" variant, separately from the pure GA (v1).
- **Fair counterparts for EMIR's extra information**: when EMIR gets f0's
  outputs (behaviour objective), global FT gets the same via distillation
  (`kd_weight`); when EMIR may regrow connections, global FT may too
  (`regrow`, top-|grad| over alive ∪ lesioned).
- **Observation**: gradient-based regrowth cannot revive dead neurons (zero
  activation and zero ReLU slope → exactly zero gradient for all their
  connections). Black-box regrowth is not limited this way in principle.
- **EMIR v2 tuning (validation, tuning seeds)**: refresh the sensitivity every
  generation, mini-batch finite differences on 250 repair images (a 4× cheaper,
  noisier estimate – like SGD vs GD), momentum 0.5, 32 guided injections.
  Validation accuracy (mean of 4 lesion conditions): v1 60.0% → v2 76.6%
  (refresh every 5) → 81.2% (every 2) → 90.1% (every gen, FD batch 250,
  momentum 0.5); tuned global FT 92.9%.
- **Extra black-box baseline: separable CMA-ES** on the same forward-only
  sensitivity support, tuned the same way (σ0 0.3, pop 16; val 87.3%). It asks
  whether EMIR's GA/NSGA-II adds anything over a standard ES.
- **Random search σ** tuned: σ = 2 (val 56.0% vs 53.6% at 0.5; 4 and 8 worse).
- **Global FT at a 0.1% budget**: lr 1e-2 ≈ 3e-3 (78.4% vs 78.2%); 1e-2 used.
- **Minimal-intervention selection** (`select: min_cost_within`): among the
  final population, the cheapest repair whose repair-set loss is within a
  tolerance of the best. Evaluated in its own study, not tuned on test.
- **Experiment C design flaw found and corrected.** In `exp_bcd.py` the "unseen"
  lesion B was drawn with a different lesion seed; targeted lesions are
  deterministic, so for them B was identical to A (transferred = direct). Those
  targeted cells of `results/emir_v2/bcd` C-tables are invalid and are not
  reported. `exp_c_transfer.py` re-runs C with explicit, genuinely different
  (A → B) pairs (new random mask, higher severity, magnitude ↔ saliency,
  other dead units) and logs the overlap of the two lesion masks.
- **Statistics for pairwise quantities (Experiment B)** are averaged within
  each seed first, then the CI is taken over seeds (pairs within a seed are not
  independent).
- **Run logs** moved to a git-ignored `logs/` folder: the temporary folder
  holding the first queue logs was cleaned during the night. No results were
  lost (every study writes per-seed CSVs into `results/` and resumes per seed).
- **EMIR v2-lean.** The ablations showed that GA offspring contribute nothing,
  so the 64 offspring evaluated per generation were mostly wasted compute.
  Population 8 with 16 guided injections and FD mini-batches of 100 lets v2
  spend that compute on more guided refreshes. Validation (tuning seeds):
  91.7% vs 90.2% for v2 (pop 64) in the same tuning round; tuned global FT 92.9%.
  It is evaluated in its own 30-seed matched study (`v2_lean_matched`), next to
  (not replacing) the pre-registered v2 headline study.
- **Original scaling study (EMIR v1, 10 seeds, 30k passes) finished** as
  instructed (not interrupted).
- **Correction (my mistake): global FT's learning rate at 3k passes.** I first
  read only the tail of the tuning output and used lr 3e-3 (val 92.9%) as
  "tuned"; the validation optimum is 3e-4 (93.2%; 1e-4 gives 90.9%, so it is
  interior). 300-pass (3e-3), 0.1%-budget (1e-2), Fashion-MNIST and wide-MLP
  (3e-4) choices were checked and are correct. Global FT at 3k passes is re-run
  with 3e-4 on the same 30 seeds / damaged networks (`ft3k_retuned`), as well
  as at 30k passes and for the repair-set-size study. The README uses the
  validation-chosen lr (3e-4) for global FT at 3k passes (no choice on test
  data); results that used 3e-3 (ablations, Experiment A, B–D) are labelled as
  such and kept.
- **Early-stopped fine-tuning** (hold-out part of the repair set) was tuned on
  validation (best: lr 3e-3, 10% hold-out, 92.8%) but does not beat plain
  fine-tuning at lr 3e-4 (93.2%), so it is not used as a main baseline.
- **IHT baseline** (iterative hard thresholding fine-tuning) added to test
  whether EMIR's only remaining advantage – 0.1% budgets, diffuse damage – is
  just support re-selection, which gradient methods can do too. Tuned on
  validation (lr 0.1 at a 0.1% budget, 77.3%; 3e-4 at 5%, 92.9%), it is not
  stronger than plain global FT on validation and does not remove EMIR's edge
  there on test (10 seeds).
- **Second round (after the overnight session): stress-testing EMIR's remaining
  advantages.** EMIR only led (a) on MNIST at a 0.1% budget on diffuse lesions
  and (b) on Fashion-MNIST at 5% on diffuse lesions. The baselines had been
  tuned on the average of all four tuning lesions; I re-tuned them on
  validation for diffuse lesions only (random 30%, neuron 30%; tuning seeds
  100–102): MNIST 0.1% global FT lr 1e-3 (95.40% vs EMIR v2-lean 95.42%),
  IHT lr 3e-3, Fashion 5% global FT lr 3e-5 (87.75% vs EMIR v2 87.53%). EMIR
  v2-lean also gets a diffuse-only validation tuning at 0.1% so both sides are
  tuned per family. All test runs reuse the same seeds / damaged networks.
- **Zeroth-order control (SPSA / MeZO-style)** added as the standard
  black-box baseline (same forward-only support as CMA-ES, Adam on the SPSA
  estimate; tuned on validation: 87.3% at 5%, 76.8% at 0.1%).
- **Round 2 outcome**: with per-family tuned baselines EMIR's remaining
  advantages vanish (paired CIs, `results/emir_v2/diffuse_retuned/paired.md`);
  the README key findings were rewritten accordingly. SPSA (30 seeds) is
  clearly weaker than EMIR v2-lean, so the defensible positive claim is
  "best forward-only method tested", not "better than fine-tuning".

## Project website (2026-12-17)

- **Where**: plain static HTML/CSS in `docs/` (`index.html`, `style.css`,
  `img/`), served by GitHub Pages from `master` /docs (legacy build, enabled
  via `gh api POST repos/Lawl1et-1/reroute/pages`). No framework, no JS
  needed. `docs/.nojekyll` skips Jekyll, so the existing `docs/*.md` notes are
  not rendered by Pages; the site links to their GitHub views instead.
- **Images**: 11 of the 16 figures, converted to WebP (max width 1600 px,
  quality 88, ~0.75 MB in total) and lazy-loaded; each links to the
  full-resolution PNG on GitHub. fig2–fig6 (first sweep / EMIR v1 only) are
  left out because later figures supersede them.
- **fig15 regenerated**: its repair-set panel showed global FT only with the
  earlier, too-large lr (3e-3), which made EMIR look better than the
  validation-chosen setting does. It now also plots global FT with lr 3e-4
  (from `results/emir_v2/repair_size_ft_*`), and the lr 3e-3 line is labelled
  "too large". No new runs were needed.
- **Framing**: the site states up front that EMIR ties or trails tuned
  fine-tuning at equal compute and is the strongest black-box method tested;
  every number on the page is copied from the results files (headline.md,
  exp_a2, bcd, diffuse_retuned/paired.md).
- Repository homepage field and description point to the site.

## Website redesign and French version (2026-12-17)

- **Wide layout**: content container 1360 px max with fluid padding; long
  paragraphs stay at ~70ch. Hero is two columns (summary | key-numbers card),
  findings and limitations are card grids (3 / 2 / 1 columns at desktop /
  tablet / phone), sections alternate background bands.
- **Figures**: near-square figures sit beside their caption (2:1 grid,
  alternating sides); very wide figures span the full container with a
  two-column caption. Clicking opens a lightbox (native `<dialog>`) with a
  larger WebP (`docs/img/full/`, max 2,600 px, ~0.9 MB in total, loaded only
  on click), an "actual size" pan mode and a link to the original PNG.
- **Table**: full width with a header that sticks under the top bar; on
  narrow screens it scrolls inside its own box with a pinned first column.
- **Navigation**: full-width sticky bar, active section highlighted from the
  scroll position, smooth scrolling unless the user prefers reduced motion.
- **English / French**: both languages are in the page (`.en` / `.fr`
  elements), the EN/FR switch at the top right only toggles `<html lang>`;
  the choice is saved in localStorage, and the first visit follows the
  browser language. Figure images stay in English (stated on the page).
  The French text is a translation of the same content, with the same
  numbers and the same framing.
- No framework: `index.html`, `style.css`, `site.js` (~4 KB).
