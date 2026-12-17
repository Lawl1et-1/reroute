# results/emir_v2/repair_size_4000

10 seeds (0–9), 60 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | v2_lean (0.05) | global_ft (0.05) | global_ft_kd (0.05) |
|---|---|---|---|---|---|
| random | 0.3 | 87.0 | 96.8 [96.7, 96.8] | 96.7 [96.6, 96.8] | 97.0 [96.9, 97.1] |
| targeted_magnitude | 0.1 | 16.1 | 89.1 [88.8, 89.4] | 93.2 [93.0, 93.3] | 93.8 [93.6, 93.9] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | v2_lean | 0.05 | 5466 | 2.5% | 0.985 | 0.953 | 11.917 |
| random | 0.3 | global_ft | 0.05 | 5469 | 2.8% | 0.967 | 0.922 | 13.561 |
| random | 0.3 | global_ft_kd | 0.05 | 5469 | 1.9% | 0.977 | 0.944 | 13.048 |
| targeted_magnitude | 0.1 | v2_lean | 0.05 | 5469 | 10.4% | 0.915 | 0.776 | 16.889 |
| targeted_magnitude | 0.1 | global_ft | 0.05 | 5469 | 6.5% | 0.816 | 0.739 | 22.474 |
| targeted_magnitude | 0.1 | global_ft_kd | 0.05 | 5469 | 5.7% | 0.830 | 0.763 | 21.981 |
