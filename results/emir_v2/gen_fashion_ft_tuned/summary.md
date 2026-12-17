# results/emir_v2/gen_fashion_ft_tuned

10 seeds (0–9), 40 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | global_ft_fashion_tuned (0.05) |
|---|---|---|---|
| random | 0.3 | 79.2 | 85.6 [85.4, 85.7] |
| neuron | 0.3 | 84.2 | 85.7 [85.3, 86.0] |
| targeted_magnitude | 0.1 | 30.8 | 82.0 [81.7, 82.2] |
| targeted_saliency | 0.1 | 24.9 | 83.1 [82.7, 83.5] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | global_ft_fashion_tuned | 0.05 | 5469 | 9.9% | 0.960 | 0.934 | 13.929 |
| neuron | 0.3 | global_ft_fashion_tuned | 0.05 | 5469 | 9.7% | 0.970 | 0.948 | 13.612 |
| targeted_magnitude | 0.1 | global_ft_fashion_tuned | 0.05 | 5469 | 14.4% | 0.837 | 0.840 | 18.274 |
| targeted_saliency | 0.1 | global_ft_fashion_tuned | 0.05 | 5469 | 13.2% | 0.804 | 0.811 | 15.094 |
