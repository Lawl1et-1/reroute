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
