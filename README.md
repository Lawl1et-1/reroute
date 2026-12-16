# Reroute: Evolutionary Minimal-Intervention Repair of Damaged Neural Networks

> *Can we recover an intelligence without rebuilding the brain that originally acquired it?*

Reroute studies whether a damaged, pretrained network can regain its function
through **few, new modifications** – finding new functional pathways among the
surviving connections – rather than by restoring the original weights. The
evolutionary repair algorithm **EMIR** (Evolutionary Minimal-Intervention
Repair: black-box, no backpropagation, NSGA-II multi-objective selection) will be
added in a later stage. This repository is the experimental environment and the
classical baselines EMIR will be compared against. **EMIR is not implemented yet.**

<!-- RESULTS -->

## Setup

| | |
|---|---|
| Task | MNIST; official 60k train split → 50k train / 10k validation (fixed `split_seed`), official 10k test set used only for evaluation |
| Reference network f0 | MLP 784-128-64-10, ReLU, Adam (lr 1e-3, batch 128, 10 epochs); 109,386 parameters |
| Seeds | 30 (0–29). Each seed trains its own f0 and draws its own lesions, repair set and repair randomness, so CIs include f0-to-f0 variability |
| Statistics | mean and Student-t 95% CI over seeds |

### Lesions (masks; f0 is never modified)

A network is `(params, masks)` and computes `f(x; W ⊙ M)`. A lesion returns a new
mask. Removed connections are **permanently dead**: every repair keeps the
lesion mask fixed, so recovery must come from the surviving parameters.

| type | what is removed | severities |
|---|---|---|
| `random` | fraction of all 109,184 weight connections, uniformly (biases kept) | 10, 30, 50% |
| `neuron` ("localized") | fraction of the 128 units of hidden layer 1, each with its incoming weights, bias and outgoing weights. In an MLP unit indices carry no spatial meaning, so "localized" = confined to one layer | 10, 30, 50% |
| `targeted_magnitude` | the fraction of weights with largest \|w\| (global ranking) | 10, 30, 50% |
| `targeted_saliency` | the fraction of weights with largest \|w · ∂L/∂w\| (first-order Taylor importance on 2,000 validation images) | 10, 30, 50% |

### Repairs (shared protocol)

Every method starts from the **same frozen damaged network**, gets the **same
repair set** (1,000 training images, fixed per seed) and the **same compute
budget**: 300 *passes* (one forward pass over the repair set = 1, a
forward+backward = 3; roughly 100 full-batch Adam steps). Methods do **not**
see f0 – a damaged system has no access to its original weights (on surviving
connections the damaged weights already equal W0).

The **repair budget** k = 1, 5, 10, 20, 30% of all 109,386 parameters, or
unconstrained ("all"). Modified parameters are counted as the L0 norm of the
change of effective weights relative to the damaged network.

| method | which parameters change | how |
|---|---|---|
| `global_ft` | the k surviving parameters with largest \|∂L/∂θ\| on the repair set, anywhere (all surviving ones if unconstrained) | Adam, update-masked gradients |
| `local_ft` | incoming weights + bias of the units that lost the largest fraction of their inputs, filled unit by unit up to k. If the damaged units hold fewer than k parameters, the region is exhausted and fewer are modified (e.g. neuron lesions: only the 64 units of hidden layer 2 lose inputs → 3.8–6.8% of parameters depending on severity) | Adam |
| `random_subset_ft` | k surviving parameters chosen uniformly at random (control: *which* vs *how*) | Adam |
| `random_search` | k surviving parameters chosen at random | gradient-free: 300 Gaussian perturbations (σ = 0.5 × layer weight std), keep the one with the lowest repair-set loss; the unmodified network is a candidate, so L0 can be 0 |
| `retrain` | every surviving parameter, re-initialised (lesion topology kept) | Adam, lr 3e-3; ignores k by definition, plotted at its true L0 |

Hyper-parameters are fixed in `configs/default.yaml` and were **not tuned**
(no selection on test data; no validation sweep either).

### Metrics (every run)

* `acc` – test accuracy; `recovery` = (acc − acc_damaged) / (acc_f0 − acc_damaged)
* behaviour distance to f0 on the test set: `kl_to_f0` = mean KL(f0 ‖ f), `disagree_f0` = top-1 disagreement
* `n_modified` / `frac_modified` – L0 of the change
* weight distance to W0: `w0_l2_alive` (on surviving parameters – equals the distance moved by the repair, because damaged = W0 there), `w0_l2_full` (adds the constant lesion term ‖W0[removed]‖), `w0_rel_alive`, `w0_cosine`
* `cka_h1`, `cka_h2` – linear CKA between hidden representations and f0's (restoration vs reorganisation in representation space)
* bookkeeping: seed, config hash, compute used, wall time, steps, region exhaustion, …

The runner enforces the protocol on every run: damaged network bit-identical
afterwards (SHA-256), no change outside the update mask or to dead connections,
L0 ≤ k, compute ≤ budget.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt && pip install -e .

pytest                                              # 122 tests, CPU, ~10 s
python experiments/train_baseline.py                # task 1: f0 for seed 0 (MNIST downloads to data/)
python experiments/milestone.py                     # first milestone
python experiments/run_sweep.py                     # full sweep, 30 seeds (~75 min on a GTX 1660 Ti; resumable)
python experiments/f0_reference.py                  # f0 accuracy table + independent-f0 reference levels
python experiments/summarize.py                     # mean ± 95% CI tables
python experiments/make_plots.py                    # figures
```

Any config value can be overridden from the command line, e.g.
`python experiments/run_sweep.py sweep.seeds=[0,5] repair.compute_budget=600`.
Everything is seeded; the resolved config, its hash and the software/GPU
versions are saved with the results (`results/sweep/config.yaml`,
`environment.json`). Runs are bit-reproducible on the same hardware/software
(checked by unit tests on CPU); across GPUs/driver versions small float
differences are possible.

## Layout

```
configs/            default.yaml (all values), milestone.yaml, sweep.yaml
src/reroute/
  models/           functional masked MLP (NetState), f0 training
  lesions/          random / neuron / targeted (magnitude, saliency) masks
  repair/           RepairMethod interface, registry, runner, baselines
  metrics/          accuracy, KL, disagreement, L0, weight distances, CKA, CIs
  utils/            config (YAML + inheritance), seeding, MNIST
  pipeline.py       get-or-train f0 with saved artifacts
experiments/        scripts listed above
results/            baseline/, milestone/, sweep/ (per-seed CSVs, summaries), figures/
tests/              mask correctness, lesion fractions, budgets, reproducibility, metrics
checkpoints/        (git-ignored) f0 weights, test predictions, activations
```

## Adding EMIR

EMIR plugs in as one more repair method; no other code changes:

```python
# src/reroute/repair/emir.py  (then import it in repair/__init__.py)
from reroute.repair.base import RepairContext, RepairMethod, RepairResult, register_repair

@register_repair("emir")
class EMIR(RepairMethod):
    uses_gradients = False

    def repair(self, ctx: RepairContext) -> RepairResult:
        # ctx.damaged   frozen damaged network (params + lesion mask)
        # ctx.alive     mask of modifiable (surviving) parameters
        # ctx.budget_k  max number of modified parameters (None = unconstrained)
        # ctx.loss(p) / ctx.loss_many([p, ...]) / ctx.accuracy(p)
        #               forward-only oracle on the repair set, 1 pass per candidate,
        #               charged against ctx.compute_budget automatically
        ...
        return RepairResult(params=best, update_mask=genome_mask, info={...})
```

then add `emir` to `sweep.methods` (and its hyper-parameters under
`repair.methods.emir`). The runner checks EMIR against the same contract and logs
the same metrics, so it lands in the same tables and figures. NSGA-II objectives
can be any of the logged quantities (repair loss, L0, distance to the damaged
network, …); pymoo / DEAP will be added to the requirements at that stage.
