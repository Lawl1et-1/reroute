# Reroute: Evolutionary Minimal-Intervention Repair of Damaged Neural Networks

> *Can we recover an intelligence without rebuilding the brain that originally acquired it?*

Reroute damages a trained network (removes connections or neurons) and asks
how well, and how, it can be repaired **with few modifications and without
access to the original weights**. It compares gradient fine-tuning baselines
with **EMIR** (Evolutionary Minimal-Intervention Repair), a black-box,
forward-only, multi-objective (NSGA-II) repair method, under identical repair
data, compute accounting and contract checks.

**Status: research prototype.** All numbers below are measured on the MNIST
test set (plus Fashion-MNIST and a second architecture), as mean [95% CI] over
seeds; nothing was tuned on test data. Novelty has **not** been checked
([related work, unverified](docs/related_work.md)). Overnight log:
[RESULTS_OVERNIGHT.md](RESULTS_OVERNIGHT.md); decision trail:
[DECISIONS.md](DECISIONS.md).

## Key findings

Measured (MNIST, 784-128-64-10 MLP, 1,000 repair images, matched compute):

1. **Diffuse damage is cheap to repair; targeted damage is not.** After 30% of
   connections are removed at random, changing ~1% of the parameters recovers
   most of the lost accuracy. Removing the 10% largest weights sends the network
   to chance level, and recovery then needs thousands of well-chosen changes.
2. **EMIR v1 (pure genetic algorithm) loses to gradient fine-tuning everywhere**,
   including at equal sparsity, and barely moves targeted damage (12–30% vs
   44–67% for 109-parameter fine-tuning).
3. **EMIR v2 (forward-only guided) closes most of the gap.** It estimates
   sensitivities from forward passes only (bias finite differences ≈ node
   perturbation) and uses them to guide the search. <!--HEADLINE_SHORT-->
4. **The evolutionary operators are not what makes v2 work.** Removing
   crossover, self-adaptation or *all* GA variation changes nothing measurable;
   removing the guided refresh costs up to 46 points. v2 is best described as
   forward-only gradient descent with multi-objective elitist selection.
5. **Restoration vs reorganisation (Experiment A).** With W0 available, putting
   back the largest lost weights is the best repair at moderate budgets
   (97.1–97.5% at a 5% budget vs 85–90% without W0 on targeted damage). At a
   tiny budget (0.1%) **reorganising surviving weights beats restoring lost
   ones** (95.4% vs 89.9% on random damage; 61.8% vs 21.2% on targeted).
   Repairs without W0 do not move back towards W0, yet keep representations
   closer to f0 (CKA 0.93–0.95) than an independently trained network is (0.90).
6. **Many different repairs, one function (Experiment B).** Six EMIR v2 runs on
   the same damaged network share only about half of their modified parameters
   (Jaccard 0.47) but agree on 98.6% of test predictions (CKA ≈ 0.99).
7. **Repairs are lesion-specific (Experiment C)** – applying a repair to a
   different lesion of the same network does not help – and **repaired networks
   are fragile (Experiment D)**: a second 10% lesion costs f0 1.2 points, a 5%
   repair 4–9 points and a 0.1% repair 7–27 points.
8. **Generalisation.** On Fashion-MNIST and on a wider/deeper MLP the picture
   is the same: EMIR v2 matches or beats tuned fine-tuning on diffuse damage
   and stays behind on targeted damage; the gap widens with network size,
   consistent with the cost of forward-only sensitivity estimates growing with
   the number of units (hypothesis).

Partly tested hypothesis: EMIR v2's edge on diffuse damage looks like implicit
regularisation rather than better search – it vanishes as the repair set grows
(250 → 4,000 images) and fine-tuning with distillation matches it at every size.

## Results

### 1. Baselines and damage (30 seeds, untuned fine-tuning lr)

![Recovery vs severity](results/figures/fig1_recovery_vs_severity.png)

The first sweep ([`results/sweep/summary.md`](results/sweep/summary.md))
compares global/local fine-tuning, fine-tuning of random parameters, random
search and retraining from scratch at budgets of 1–30% of the parameters and
300 passes of compute. Its fine-tuning learning rate (1e-3) was later found to
be under-tuned (validation optimum 3e-3); all EMIR comparisons below use
tuned baselines.

![Cost vs accuracy](results/figures/fig2_cost_vs_accuracy.png)

### 2. EMIR v1 vs v2 vs tuned baselines (matched compute)

<!--HEADLINE_TABLE-->

![EMIR v2 vs severity](results/figures/fig7_v2_vs_severity.png)

![EMIR v2 cost](results/figures/fig8_v2_cost.png)

EMIR v1 alone (30 seeds, earlier study): [`results/emir/summary.md`](results/emir/summary.md).

### 3. Ablations (10 seeds, budget 5%, 3k passes)

![Ablations](results/figures/fig12_ablations.png)

| component removed / added | random 30% | neuron 30% | targeted \|w\| 10% | targeted sal. 10% |
|---|---|---|---|---|
| **full EMIR v2** | 96.4 | 96.3 | 85.1 | 82.1 |
| no guidance (= v1) | 93.4 | 94.5 | 28.1 | 26.4 |
| no sensitivity refresh | 94.6 | 94.9 | 39.7 | 39.3 |
| full-batch (not mini-batch) finite differences | 96.0 | 96.1 | 76.2 | 68.4 |
| no momentum | 96.3 | 95.9 | 81.4 | 77.4 |
| no guided initial seeding | 96.4 | 96.2 | 84.7 | 80.8 |
| no crossover | 96.3 | 96.2 | 85.0 | 82.9 |
| no self-adaptation | 96.3 | 96.2 | 85.4 | 82.2 |
| **no GA variation at all** | 96.4 | 96.2 | 85.3 | 82.6 |
| + ES refinement | 96.3 | 96.2 | 84.8 | 80.6 |
| + regrowth of lesioned connections | 96.5 | 96.3 | 86.6 | 89.2 |
| + behaviour objective (sees f0's outputs) | 96.4 | 96.2 | 85.0 | 83.3 |
| global FT (tuned) | 95.8 | 96.4 | 89.7 | 90.1 |
| global FT + distillation (sees f0's outputs) | 96.5 | 96.7 | 90.5 | 91.0 |
| global FT + regrowth | 96.1 | 96.4 | 90.6 | 92.3 |

Full table with CIs: [`results/emir_v2/ablations/summary.md`](results/emir_v2/ablations/summary.md).
At a 0.1% budget, removing all GA variation also changes nothing (95.4 vs
95.4; 60.0 vs 61.8), and a tuned separable CMA-ES on the same forward-only
support is on par at 0.1% but clearly worse at 5% (92.6 vs 96.4 on random
damage) – [`results/emir_v2/selection/summary.md`](results/emir_v2/selection/summary.md).
Selecting the cheapest repair within 1–20% of the best repair loss
(a minimal-intervention rule) did **not** reduce the number of modified
parameters noticeably. The fronts (section 6) span the whole cost range, but
the repair loss keeps falling steadily up to the budget limit, so only
near-budget repairs are within a few percent of the best loss. The
behaviour objective is almost perfectly correlated with the repair loss on
the repair images (section 6, right panel), which explains why it adds nothing.

### 4. Experiment A – does repair require recovering W0?

![Restoration vs reorganisation](results/figures/fig11_restoration.png)

`restore_w0` regrows the k largest lost weights with their original values
(it needs W0 and no compute); EMIR v2 in *restoration mode* additionally gets a
distance-to-W0 objective and W0-seeded candidates; *reorganisation* methods
never see W0. Table: [`results/emir_v2/exp_a2/summary.md`](results/emir_v2/exp_a2/summary.md).

### 5. Experiments B, C, D

![B C D](results/figures/fig14_bcd.png)

Tables: [`results/emir_v2/bcd/summary.md`](results/emir_v2/bcd/summary.md).
Note: a first version of C reused deterministic targeted lesions as "unseen"
lesions (identical masks); it was corrected – see DECISIONS.md.

### 6. Pareto fronts and repair paths

![Pareto fronts](results/figures/fig9_pareto_fronts.png)

![Repair path](results/figures/fig10_repair_path.png)

### 7. Generalisation

![Generalisation](results/figures/fig13_generalization.png)

Fashion-MNIST ([summary](results/emir_v2/gen_fashion/summary.md)) and a
784-256-128-64-10 MLP on MNIST ([summary](results/emir_v2/gen_wide/summary.md)),
10 seeds each, hyper-parameters transferred from MNIST. Because the MNIST
learning rate over-fits on Fashion-MNIST, global FT was re-tuned there on
validation data (lr 3e-4): 85.6 / 85.7 / 82.0 / 83.1% on the four lesions vs
EMIR v2 (not re-tuned) 86.2 / 87.2 / 77.5 / 79.1%
([summary](results/emir_v2/gen_fashion_ft_tuned/summary.md)).

### 8. Compute scaling

![All methods vs compute](results/figures/fig16_scaling_all.png)

**EMIR v2 reaches tuned global FT's accuracy, but only with 10–100× more
compute.** Tuned global FT is at its plateau after 300–3k passes; v2 needs
30k passes to match it (10 seeds, budget 5%,
[summary](results/emir_v2/scaling/summary.md)). At 30k passes, v2 vs global FT: random 30% / 50%:
96.4 / 94.9 vs 95.4 / 93.5; neuron 30% / 50%: 96.6 / 95.2 vs 96.0 / 94.7;
targeted |w| 10%: 89.8 vs 89.2; targeted saliency 10%: 90.9 vs 89.7. Only the
most severe targeted lesions remain behind (|w| 30%: 86.4 vs 87.1; saliency
30%: 73.8 vs 79.0). Global FT stops improving after ~3k passes (it starts to
over-fit the 1,000 repair images), while the forward-only method keeps
converging – consistent with v2's gap at 3k passes being a compute-cost gap
(a forward-only sensitivity estimate costs ~2·#units passes vs 3 for backprop).
On diffuse damage v2 at 30k ends slightly above global FT's best compute
level as well (random 30%: 96.4 vs ~96.3–96.5 at 300 passes), i.e. a tie.
EMIR v1 also improves with compute (targeted |w| 10%: 28.1% → 49.6%) but
stays far behind; ES refinement does not help even at 30k.

![Tiny budgets and repair-set size](results/figures/fig15_tiny_budget_repair_size.png)

**Tiny budgets (11–109 parameters, 10 seeds,
[summary](results/emir_v2/tiny_budget/summary.md)).** Removing the GA
variation changes nothing here either. v2-lean is ahead of global FT on
diffuse damage at every tiny budget (random 30%: 93.7 / 94.7 / 95.5 vs
92.5 / 94.2 / 94.7 with 11 / 33 / 109 parameters) and behind on targeted
damage at 109 parameters (65.6 vs 71.0; 53.0 vs 62.1).

**Repair-set size (250 / 1,000 / 4,000 images, 10 seeds, budget 5%, 3k
passes).** On random 30% damage EMIR v2-lean vs global FT vs global FT with
distillation: 95.5 / 94.7 / 95.6 (250), 96.5 / 95.8 / 96.5 (1,000),
96.8 / 96.7 / 97.0 (4,000). v2's edge over plain fine-tuning on diffuse damage
shrinks to nothing as repair data grows, and a regulariser (distillation)
gives fine-tuning the same accuracy at every size – consistent with the
implicit-regularisation hypothesis. On targeted |w| 10% damage fine-tuning's
lead grows with data (82.3 / 85.0, 87.2 / 89.7, 89.1 / 93.2). (Fine-tuning's
lr was tuned at 1,000 images only.) Summaries:
[250](results/emir_v2/repair_size_250/summary.md),
[1000](results/emir_v2/repair_size_1000/summary.md),
[4000](results/emir_v2/repair_size_4000/summary.md).

![Scaling](results/figures/fig6_emir_scaling.png)

## Method

* **Reference network f0**: MLP 784-128-64-10, ReLU, Adam (lr 1e-3, batch
  128, 10 epochs), 109,386 parameters; MNIST train 50k / validation 10k /
  test 10k. Each evaluation seed trains its own f0, so CIs include f0
  variability. Two independently trained f0s disagree on 2.6% of test images
  (CKA 0.92 / 0.90): the reference level for "distance to f0".
* **Lesions** are masks (f0 is never modified): random weights, whole neurons
  of hidden layer 1, or the largest weights by |w| or by saliency |w·∂L/∂w|.
* **Repair protocol**: every method starts from the same frozen damaged
  network, gets the same 1,000 repair images and a compute budget counted in
  repair-set forward passes (forward+backward = 3); budgets k cap the number
  of modified parameters (L0 of the change of effective weights). Methods do
  not see f0 unless a run explicitly provides f0's outputs (behaviour
  objective / distillation) or W0 (restoration mode); the method's view of the
  damaged network has lesioned values zeroed.
* **Contract checks on every run**: damaged network bit-identical afterwards,
  no change outside the declared update mask, L0 ≤ k, compute ≤ budget,
  topology changes only from methods that declare them.
* **EMIR**: design, objectives, operators, guidance and compute accounting in
  [docs/emir.md](docs/emir.md).
* **Hyper-parameters** of every method (EMIR and baselines) were tuned on the
  validation split of separate tuning seeds (100–102); see
  `results/emir_tune/` and `results/baseline_tune/`.

## Limitations

* Small MLPs on MNIST-like data only; one repair-set size (1,000 images); one
  main compute budget (3k passes) plus a scaling study.
* EMIR v2's guidance is a forward-only *gradient estimate*; it is not a
  gradient-free method in the strict sense, and its cost grows with the number
  of units.
* The genetic operators of EMIR contribute nothing measurable in v2; the
  "evolutionary" part reduces to elitist multi-objective selection.
* Neuron regrowth is supported but practically never happens (dead units give
  no sensitivity signal); adding new neurons is not implemented.
* Hyper-parameters were transferred, not re-tuned, for the generalisation
  settings (except global FT on Fashion-MNIST).
* Related work and novelty are unverified.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt && pip install -e .
pytest                                                   # ~200 tests, CPU, ~20 s

# baselines and first sweep
python experiments/milestone.py
python experiments/run_sweep.py && python experiments/f0_reference.py
python experiments/summarize.py && python experiments/make_plots.py

# tuning (validation, tuning seeds 100-102)
python experiments/tune.py --config configs/emir.yaml --grid "{guidance: [fd], refresh_every: [1, 2], fd_batch: [null, 100, 250], guided_beta: [0.0, 0.5]}"
python experiments/tune.py tune.method=global_ft --grid "{lr: [0.0003, 0.001, 0.003, 0.01, 0.03]}"

# EMIR studies
python experiments/run_arms.py --config configs/emir_sweep.yaml --study matched      # EMIR v1
python experiments/run_arms.py --config configs/emir_v2.yaml --study v2_matched      # headline
for s in ablations exp_a2 selection v2_scaling; do python experiments/run_arms.py --config configs/emir_v2.yaml --study $s; done
python experiments/exp_bcd.py --config configs/emir_v2.yaml && python experiments/exp_c_transfer.py
python experiments/run_arms.py --config configs/gen_fashion.yaml --study generalization
python experiments/run_arms.py --config configs/gen_wide.yaml --study generalization

# reports and figures
python experiments/arms_report.py results/emir_v2/v2_matched   # any study directory
python experiments/bcd_report.py && python experiments/emir_report.py && python experiments/v2_figures.py
```

Every study is resumable per seed and writes its resolved config (with hash)
next to its results. Runs are bit-reproducible on the same hardware/software.

## Layout

```
configs/      default / sweep / emir / emir_sweep / emir_v2 / experiments / gen_* (YAML, with inheritance)
src/reroute/
  models/     functional masked MLP (NetState), f0 training
  lesions/    random / neuron / targeted (magnitude, saliency) masks
  repair/     interface + runner (contract checks), gradient baselines, random search,
              EMIR (emir.py), NSGA-II, forward-only sensitivity, sep-CMA-ES, restore_w0
  metrics/    accuracy, KL, disagreement, L0, weight distances, CKA, CIs
  utils/      configs, seeding, MNIST / Fashion-MNIST
experiments/  sweep, arms studies, tuning, experiments A–D, reports, figures
results/      CSV / JSON / Markdown summaries and figures (checkpoints are git-ignored)
docs/         EMIR design notes, related work (unverified)
tests/        masks, lesions, budgets, compute, immutability, W0 hiding, NSGA-II, sensitivity, EMIR
```
