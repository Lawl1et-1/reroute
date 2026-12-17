# results/emir_v2/repair_size_250

10 seeds (0–9), 60 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | v2_lean (0.05) | global_ft (0.05) | global_ft_kd (0.05) |
|---|---|---|---|---|---|
| random | 0.3 | 87.0 | 95.5 [95.2, 95.8] | 94.7 [94.4, 94.9] | 95.6 [95.4, 95.9] |
| targeted_magnitude | 0.1 | 16.1 | 82.3 [81.7, 83.0] | 85.0 [84.4, 85.6] | 86.1 [85.6, 86.7] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | v2_lean | 0.05 | 5469 | 3.8% | 0.984 | 0.946 | 11.900 |
| random | 0.3 | global_ft | 0.05 | 5469 | 4.7% | 0.965 | 0.903 | 12.373 |
| random | 0.3 | global_ft_kd | 0.05 | 5469 | 3.5% | 0.973 | 0.928 | 12.218 |
| targeted_magnitude | 0.1 | v2_lean | 0.05 | 5469 | 17.2% | 0.914 | 0.748 | 16.748 |
| targeted_magnitude | 0.1 | global_ft | 0.05 | 5469 | 14.7% | 0.817 | 0.700 | 18.867 |
| targeted_magnitude | 0.1 | global_ft_kd | 0.05 | 5469 | 13.4% | 0.827 | 0.717 | 18.761 |
