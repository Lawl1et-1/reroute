# results/emir_v2/gen_wide_ft_tuned

10 seeds (0–9), 40 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | global_ft_wide_tuned (0.05) |
|---|---|---|---|
| random | 0.3 | 92.7 | 97.2 [97.1, 97.3] |
| neuron | 0.3 | 95.0 | 97.3 [97.1, 97.5] |
| targeted_magnitude | 0.1 | 21.1 | 91.1 [90.7, 91.4] |
| targeted_saliency | 0.1 | 14.8 | 92.6 [92.3, 92.9] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | global_ft_wide_tuned | 0.05 | 12138 | 2.4% | 0.972 | 0.936 | 16.228 |
| neuron | 0.3 | global_ft_wide_tuned | 0.05 | 12138 | 2.3% | 0.972 | 0.946 | 15.377 |
| targeted_magnitude | 0.1 | global_ft_wide_tuned | 0.05 | 12138 | 8.7% | 0.826 | 0.660 | 23.745 |
| targeted_saliency | 0.1 | global_ft_wide_tuned | 0.05 | 12138 | 7.2% | 0.811 | 0.665 | 21.104 |
