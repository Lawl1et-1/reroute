# Related work (short, unverified)

> **Status: not verified.** This list was written from memory, without a
> literature search. Citations (authors, years) may contain mistakes, the list
> is certainly incomplete, and **the novelty of Reroute / EMIR has not been
> checked**. Nothing in this repository should be read as a novelty claim.

**Damage, importance and pruning.** The targeted lesions reuse the classic
importance criteria from pruning: weight magnitude and first-order saliency
|w·∂L/∂w|, in the spirit of Optimal Brain Damage (LeCun, Denker & Solla, 1990)
and Optimal Brain Surgeon (Hassibi & Stork, 1993). Work on sparse subnetworks
(e.g. the lottery-ticket hypothesis, Frankle & Carbin, 2019) shows that a small
fraction of weights can carry a network's function, which is related to why a
1% repair can recover most of the accuracy after diffuse damage here.

**Fault tolerance.** There is a body of work on the resilience of neural
networks to weight/neuron faults (e.g. in hardware accelerators) and on
retraining-based mitigation. Our "lesion then repair with few changes" protocol
is close in spirit; we did not survey it.

**Changing few parameters.** Parameter-efficient fine-tuning updates a small
subset or low-rank part of the weights (e.g. diff pruning, Guo et al., 2021;
BitFit, Ben Zaken et al., 2022; LoRA, Hu et al., 2022), and model editing makes
localised changes to stored knowledge (e.g. ROME, Meng et al., 2022). Our
budgeted global fine-tuning (top-k parameters by gradient magnitude, L0-counted)
is a simple member of this family and the main baseline EMIR is measured against.

**Evolutionary and zeroth-order optimisation.** EMIR uses NSGA-II (Deb et al.,
2002) for multi-objective selection; neuroevolution of weights and topologies
has a long history (e.g. NEAT, Stanley & Miikkulainen, 2002). Evolution
strategies were shown to scale to large networks (Salimans et al., 2017), and
CMA-ES (Hansen & Ostermeier, 2001) is the standard for continuous black-box
search. Zeroth-order gradient estimation (SPSA, Spall, 1992; memory-efficient
zeroth-order fine-tuning such as MeZO, Malladi et al., 2023) and forward-only
gradient estimates (forward gradients, Baydin et al., 2022) are close relatives
of EMIR v2's guidance. The bias finite-difference estimator in
`repair/sensitivity.py` is essentially **node perturbation** (perturb a unit's
input, correlate the loss change with presynaptic activity), an old idea from
the perturbation-learning literature – we do not claim it as new.

**Comparing solutions.** Representation similarity uses linear CKA (Kornblith
et al., 2019). The question of whether different repairs are "structurally
different but functionally equivalent" relates to work on mode connectivity and
the multiplicity of low-loss solutions (e.g. Garipov et al., 2018; Draxler et
al., 2018). Restoration mode's distance-to-W0 term resembles penalties used in
continual learning to stay close to previous weights (e.g. EWC, Kirkpatrick et
al., 2017).

**Biological analogy.** The project is motivated by recovery after brain
lesions through reorganisation rather than regrowth of the original tissue. The
analogy is a motivation only; nothing here models biological plasticity.
