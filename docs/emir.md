# EMIR – design notes

EMIR (Evolutionary Minimal-Intervention Repair) repairs a damaged network by
searching for a **sparse intervention** on its parameters with forward passes
only. Code: [`src/reroute/repair/emir.py`](../src/reroute/repair/emir.py),
forward-only sensitivity: [`sensitivity.py`](../src/reroute/repair/sensitivity.py),
NSGA-II: [`nsga2.py`](../src/reroute/repair/nsga2.py).

## What a repair method may see

| | reorganisation (default) | behaviour-informed | restoration |
|---|---|---|---|
| damaged network (lesion mask, surviving weights) | ✓ | ✓ | ✓ |
| repair set (1,000 labelled training images) | ✓ | ✓ | ✓ |
| f0's outputs on the repair images | – | ✓ | – |
| original weights W0 (incl. the lost ones) | – | – | ✓ |

The runner builds the context; lesioned values are zeroed in the method's view
of the damaged network, so W0 cannot leak through masked entries. A unit test
checks that a reorganisation-mode method receives neither W0 nor non-zero
lesioned values. Whenever EMIR gets extra information, the gradient baseline
gets the same (distillation for f0's outputs; `restore_w0` and W0-seeding for
restoration).

## Compute accounting (identical for every method)

* 1 unit = one forward pass over the repair set.
* A forward + backward pass (gradient methods) = 3 units.
* A population of P candidates evaluated on the full repair set = P units; on
  a mini-batch of b of the N repair images = P·b/N units.
* The forward-only sensitivity estimate costs (2·#units + 1)·b/N units
  (central differences on every unit's bias + one activation pass); for the
  784-128-64-10 MLP: 405 units on the full set, ≈ 101 on a 250-image batch.

The meter raises if a method tries to exceed its budget.

## Contract checked on every run

* damaged network bit-identical afterwards (SHA-256 of parameters and masks);
* no parameter outside the method's declared update mask changed;
* L0 of the change ≤ k (the budget), counted on effective weights;
* compute ≤ budget;
* a new topology (regrown connections) only from methods that declare it, and
  only as a superset of the lesion mask (connections cannot be removed).

## EMIR v1 – pure GA (black-box)

* **Genome**: up to K = k genes (parameter index, additive delta, on/off), plus
  a per-individual mutation step σ (log-normal self-adaptation).
* **Objectives (NSGA-II)**: repair-set cross-entropy, C_repair
  (= L0, + costs for regrown edges/units when regrowth is on). Optional third
  objective: KL(f0‖f) on the repair images (behaviour-informed), or
  ‖W − W0‖ (restoration).
* **Variation**: slot-wise uniform crossover; gene perturbation, re-targeting,
  insertion and deletion at expected rates per child; new genes target a
  parameter of a unit that lost inputs with probability 0.5 (structural
  information only), else a uniform surviving parameter.
* **Guarantee**: the empty genome (= damaged network) is in the initial
  population and, as the C_repair = 0 end of the front, is never lost, so the
  returned repair never has a higher repair loss than the damaged network.

## EMIR v2 – forward-only guided ("memetic") variant

v1 plus:

* **Sensitivity**: per-example bias finite differences give the error signal
  δᵢ(n) of every unit; with the presynaptic activations aⱼ(n) this yields
  ĝᵢⱼ = meanₙ δᵢ(n)·aⱼ(n) for every weight (cosine > 0.99 with autograd in the
  tests). This is node perturbation; it is a gradient *estimate*, obtained with
  forward passes only, at ≈135× the cost of a backward pass.
* **Where**: new genes are sampled ∝ |ĝ| (plus a 10% uniform floor).
* **Seeding and refresh**: the initial population contains guided candidates
  (top-m |ĝ| parameters, delta = −η ĝ for a grid of m and η); every generation
  ĝ is re-estimated (on 250 repair images, momentum 0.5) at the current best
  individual, and 32 guided candidates (best − η ĝ on its support ∪ new
  top-|ĝ| parameters) replace the worst members of the population.
* Selection is still NSGA-II on (loss, C_repair[, behaviour | dist_W0]).

**Honest framing.** The ablations show that v2's gain over v1 comes from the
guided steps (removing the refresh: −46 points on targeted lesions); removing
crossover, self-adaptation or *all* GA variation changes nothing measurable at
a 5% budget. v2 is therefore best described as forward-only (zeroth-order)
gradient descent with multi-objective elitist selection, not as a
genetic algorithm that discovers repairs by itself.

## Other black-box methods in the repository

* `random_search` – random subset of k parameters, best of N Gaussian
  perturbations (σ tuned).
* `cmaes` – separable CMA-ES on the top-k |ĝ| support, started from a line
  search along −ĝ (σ0 and population tuned).
* `spsa` – SPSA / MeZO-style zeroth-order optimisation on the same top-k
  |ĝ| support (Adam on the SPSA estimate, best probed point returned).
* `iht_ft` – gradient baseline with continuous support re-selection
  (iterative hard thresholding); not black-box.
* `restore_w0` – restoration reference: regrow the k largest-|W0| lost
  weights with their original values (needs W0, no compute).

## Hyper-parameters

All chosen on the **validation split of tuning seeds 100–102**, never on test
data or on the evaluation seeds 0–29; grids and results are in
`results/emir_tune/` and `results/baseline_tune/`. See `DECISIONS.md` for the
trail.
