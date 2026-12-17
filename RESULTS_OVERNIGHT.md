# Overnight results (2026-12-16 → 12-17)

Autonomous session. Everything below is measured on test data of evaluation
seeds that were never used for tuning; all tuning used the validation split of
tuning seeds 100–102. Decisions and their reasons: [DECISIONS.md](DECISIONS.md).

## What was done

1. **Let the running sweeps finish**: the EMIR v1 matched-compute study (30
   seeds, 7,200 runs) and the compute-scaling study (10 seeds, 30k passes).
2. **Made the baselines strong**: global FT's learning rate was under-tuned
   (validation optimum 3e-3, not 1e-3; 1e-2 at a 0.1% budget; 3e-4 on
   Fashion-MNIST and on the wide MLP); random search σ tuned (2.0); a tuned
   separable CMA-ES on a forward-only support added as a black-box baseline;
   fair counterparts added whenever EMIR gets extra information (distillation
   for f0's outputs, regrowth for regrowth, `restore_w0` for W0).
3. **Improved EMIR**: v2 adds forward-only sensitivity guidance (bias finite
   differences ≈ node perturbation; cosine > 0.99 with autograd), guided
   seeding, per-generation refresh on mini-batches with momentum, and a lean
   variant (small population). Every step tuned on validation only.
4. **Implemented the missing research design**: restoration vs
   reorganisation modes (W0 only in restoration mode; the method's view of the
   damaged network hides lesioned values), topology mutations (regrowth of
   lesioned connections/units, with edge and neuron costs in C_repair),
   behaviour objective (third NSGA-II objective), minimal-intervention
   selection rule, per-generation history and Pareto-front logging.
5. **Experiments A–D, ablations, generalisation** (Fashion-MNIST, a
   784-256-128-64-10 MLP), figures 6–14.
6. **Quality**: ~200 unit tests (contract checks, W0 hiding, FD vs autograd,
   NSGA-II vs brute force, …), all passing; per-seed resumable studies;
   configs + hashes saved with every result; pushed to
   https://github.com/Lawl1et-1/reroute.

## Key numbers (test accuracy, mean over seeds)

**Headline (30 seeds, 3k passes, matched compute, all 12 lesion conditions)** –
full table with CIs in [results/emir_v2/headline.md](results/emir_v2/headline.md):

* At 1–10% budgets, **tuned global fine-tuning ≥ EMIR everywhere**: tie on
  diffuse damage (random 30%: v2-lean 96.5 vs FT 96.3; neuron 30%: 96.2 vs
  96.5), FT clearly better on targeted damage (|w| 10%: 87.2 vs 90.2; |w| 50%:
  69.0 vs 87.1; saliency 30%: 70.9 vs 78.8).
* At a 0.1% budget (109 parameters) EMIR v2-lean is ahead on diffuse damage
  (random 10/30%: 97.2 / 95.5 vs 96.5 / 94.4; neuron 30%: 95.2 vs 94.9) and
  behind on targeted damage (|w| 10%: 64.4 vs 71.6).
* EMIR v1 (pure GA) at 5%: 93.0 (random 30%), 29.7 (|w| 10%) – far behind.
* v2-lean > v2 on targeted damage (|w| 50%: 69.0 vs 31.8).

**Ablations (10 seeds, 5% budget, 3k passes)** – random 30% / neuron 30% /
targeted |w| 10% / targeted saliency 10%:

* EMIR v1 (pure GA): 93.4 / 94.5 / 28.1 / 26.4
* EMIR v2: 96.4 / 96.3 / 85.1 / 82.1
* v2 without the sensitivity refresh: 94.6 / 94.9 / 39.7 / 39.3
* v2 without **any** GA variation: 96.4 / 96.2 / 85.3 / 82.6 (no change)
* tuned global FT: 95.8 / 96.4 / 89.7 / 90.1; with distillation: 96.5 / 96.7 / 90.5 / 91.0

**Experiment A (10 seeds)**: with W0, restoring the 5% largest lost weights
gives 97.2 / 97.1 / 94.3 (random / neuron / targeted |w|), W0-seeded EMIR
97.5 / 97.5 / 97.1; without W0, EMIR v2 96.4 / 96.3 / 85.1 and global FT
95.8 / 96.4 / 89.7. At a 0.1% budget, reorganisation beats restoration:
95.4 / 95.2 / 61.8 vs 89.9 / 92.4 / 21.2.

**Experiment B**: repeated EMIR v2 runs on the same damage share ~47% of their
modified parameters but disagree on only 1.4% of test images (CKA ≈ 0.99).

**Experiment C**: repairs do not transfer to a different lesion of the same
network (random 30% → other random 30%: 88.4% unrepaired, 86.1% with the
transferred EMIR repair, 96.3% repaired directly).

**Experiment D**: a second random 10% lesion costs f0 1.2 points, 5% repairs
4–9 points, 0.1% repairs 7–27 points (EMIR 0.1% repairs less fragile than
global FT 0.1%: 7.2 vs 16.2 on random damage).

**Generalisation (10 seeds)**: Fashion-MNIST – EMIR v2 86.2 / 87.2 / 77.5 /
79.1 vs re-tuned global FT 85.6 / 85.7 / 82.0 / 83.1. Wide MLP – EMIR v2
97.1 / 96.8 / 81.7 / 78.0 vs re-tuned global FT 97.2 / 97.3 / 91.1 / 92.6.

**Compute scaling (EMIR v1, 10 seeds)**: v1 improves with compute (targeted
|w| 10%: 28.1% at 3k → 49.6% at 30k passes) but stays far behind global FT
(89.8%); ES refinement does not help even at 30k.

**Compute scaling (EMIR v2, 10 seeds, 30k passes)**: v2 reaches tuned global
FT's accuracy but needs 10–100× more compute (FT is at its plateau after
300–3k passes). At 30k passes: 96.4 / 94.9 (random 30/50%), 96.6 / 95.2 (neuron 30/50%), 89.8
(targeted |w| 10%), 90.9 (saliency 10%) vs 95.6 / 93.8, 96.2 / 94.9, 89.4,
89.9 for global FT (lr 3e-4) – except on the most severe targeted lesions
(86.4 vs 87.1; 73.8 vs 79.2). Global FT saturates after ~3k passes; the forward-only method keeps
improving.

**Tiny budgets (11–109 parameters)**: GA variation still changes nothing;
v2-lean ≥ global FT on diffuse damage, behind on targeted damage at 109
parameters. An IHT baseline (gradient fine-tuning with continuous support
re-selection) does not remove v2's small edge on diffuse damage at 109
parameters (95.5 vs 93.2 IHT vs 94.7 FT on random 30%) – on MNIST the only
setting where EMIR beat every tuned baseline at matched compute (on
Fashion-MNIST v2 was also ahead on diffuse damage at 5%).

**Repair-set size (10 seeds)**: with its validation-chosen lr, global FT
matches v2-lean on random 30% damage at every size (95.4 vs 95.5 at 250
images, 96.3 vs 96.5 at 1,000, 96.9 vs 96.8 at 4,000). The apparent v2 edge
seen first came from FT's too-large lr. On targeted damage FT leads at every size.

## Second round (after the overnight session)

* **EMIR's remaining advantages were stress-tested and do not survive.** With
  the baselines (and EMIR) re-tuned on validation for diffuse lesions only,
  paired test differences (EMIR − global FT) at a 0.1% budget on MNIST are
  within ±0.4 points (4 of 6 conditions are ties; +0.13 at random 10%, −0.36 at
  neuron 50%), and on Fashion-MNIST at 5% −0.13 and −0.08 (ties).
* **Zeroth-order control added (SPSA / MeZO-style, tuned on validation, 30
  seeds).** EMIR v2-lean beats it on almost every lesion at 5% (targeted |w|
  50%: 69.0 vs 13.8; random 50%: 94.4 vs 93.1) and is close at 0.1%. EMIR v2 is
  the best black-box method tested (vs random search, CMA-ES, SPSA).

## What worked

* Forward-only sensitivity guidance (v1 → v2: +55–57 points on targeted lesions).
* Mini-batch finite differences and momentum (cheap, noisy estimates beat
  expensive exact ones at fixed compute), and a small population (lean v2).
* Fair-baseline discipline: tuning the baselines changed conclusions (the
  untuned lr made global FT look worse on MNIST and much worse on
  Fashion-MNIST). I also mis-read one tuning result (lr at 3k passes) and
  corrected it; with the right lr, EMIR's apparent edge at 1–10% budgets on
  diffuse damage disappeared.

## What did not work (negative results)

* EMIR v1, the pure GA, is not competitive with gradient fine-tuning at
  matched compute, at any budget or lesion.
* The GA operators (crossover, self-adaptation, mutation) contribute nothing
  measurable to v2; ES refinement and CMA-ES do not beat v2's guided steps.
* The behaviour objective (third objective) does not improve accuracy.
* The minimal-cost selection rule does not yield sparser repairs: the fronts
  span all costs, but the loss keeps falling up to the budget limit.
* The behaviour objective is almost collinear with the repair loss (KL to f0
  vs cross-entropy on the repair images), so it is redundant here.
* Neuron regrowth essentially never happens (dead units give no signal).
* On targeted damage EMIR v2 stays 4–14 points behind tuned global FT, and
  the gap grows with network size.
* A design flaw in the first Experiment C (deterministic targeted lesions
  reused as "unseen") was found and corrected; the flawed cells are not reported.

## Recommended next steps

0. (Done in round 2) EMIR does not beat a properly tuned gradient baseline at
   matched compute anywhere; it is the best *forward-only* method tested.
1. Decide what EMIR is for. If the goal is *black-box* repair (no access to
   gradients, e.g. hardware or deployed models), compare against zeroth-order
   baselines only (SPSA/MeZO-style, CMA-ES) and drop backprop from the
   headline; if the goal is *minimal* repair, make sparsity a hard objective
   (small budgets 0.01–0.1%) where search over supports might matter more.
2. Make the support search matter: the GA currently adds nothing because the
   guided candidates dominate. Try support-level mutations (swap blocks of the
   support guided by |ĝ| rank) and evaluate at 0.01–0.1% budgets.
3. Re-check every EMIR "advantage" against a baseline tuned at that exact
   setting (budget, compute, data size) – the one apparent advantage at 1–10%
   budgets disappeared once fine-tuning's lr was tuned properly. The remaining
   one (0.1% budgets, diffuse damage) should get the same treatment (tune FT's
   lr and optimiser at 0.1% for each lesion family).
4. Reduce the cost of forward-only guidance on larger networks (layer-wise or
   unit-subsampled finite differences), then re-run the wide-MLP comparison.
5. Verify the literature (docs/related_work.md is unverified) before any claim.
