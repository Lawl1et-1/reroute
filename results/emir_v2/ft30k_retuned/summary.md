# results/emir_v2/ft30k_retuned

10 seeds (0–9), 80 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | global_ft_lr3e-4@30k (0.05) |
|---|---|---|---|
| random | 0.3 | 87.0 | 95.6 [95.4, 95.8] |
| random | 0.5 | 61.2 | 93.8 [93.5, 94.0] |
| neuron | 0.3 | 92.0 | 96.2 [96.0, 96.4] |
| neuron | 0.5 | 82.3 | 94.9 [94.5, 95.3] |
| targeted_magnitude | 0.1 | 16.1 | 89.4 [89.0, 89.8] |
| targeted_magnitude | 0.3 | 10.4 | 87.1 [86.6, 87.5] |
| targeted_saliency | 0.1 | 16.3 | 89.9 [89.4, 90.3] |
| targeted_saliency | 0.3 | 8.9 | 79.2 [74.8, 83.7] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | global_ft_lr3e-4@30k | 0.05 | 5469 | 3.9% | 0.955 | 0.899 | 13.561 |
| random | 0.5 | global_ft_lr3e-4@30k | 0.05 | 5469 | 5.8% | 0.901 | 0.820 | 17.931 |
| neuron | 0.3 | global_ft_lr3e-4@30k | 0.05 | 5469 | 3.3% | 0.957 | 0.921 | 12.344 |
| neuron | 0.5 | global_ft_lr3e-4@30k | 0.05 | 5469 | 4.6% | 0.923 | 0.877 | 15.785 |
| targeted_magnitude | 0.1 | global_ft_lr3e-4@30k | 0.05 | 5469 | 10.3% | 0.806 | 0.708 | 21.172 |
| targeted_magnitude | 0.3 | global_ft_lr3e-4@30k | 0.05 | 5469 | 12.6% | 0.718 | 0.608 | 28.160 |
| targeted_saliency | 0.1 | global_ft_lr3e-4@30k | 0.05 | 5469 | 9.8% | 0.761 | 0.626 | 21.926 |
| targeted_saliency | 0.3 | global_ft_lr3e-4@30k | 0.05 | 5469 | 20.6% | 0.573 | 0.496 | 47.458 |
