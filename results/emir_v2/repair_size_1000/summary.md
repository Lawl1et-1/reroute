# results/emir_v2/repair_size_1000

10 seeds (0–9), 60 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | v2_lean (0.05) | global_ft (0.05) | global_ft_kd (0.05) |
|---|---|---|---|---|---|
| random | 0.3 | 87.0 | 96.5 [96.4, 96.6] | 95.8 [95.7, 96.0] | 96.5 [96.4, 96.7] |
| targeted_magnitude | 0.1 | 16.1 | 87.2 [86.7, 87.7] | 89.7 [89.2, 90.1] | 90.5 [90.2, 90.8] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | v2_lean | 0.05 | 5464 | 2.8% | 0.984 | 0.950 | 11.907 |
| random | 0.3 | global_ft | 0.05 | 5469 | 3.6% | 0.964 | 0.910 | 12.876 |
| random | 0.3 | global_ft_kd | 0.05 | 5469 | 2.5% | 0.974 | 0.935 | 12.561 |
| targeted_magnitude | 0.1 | v2_lean | 0.05 | 5469 | 12.3% | 0.914 | 0.770 | 16.808 |
| targeted_magnitude | 0.1 | global_ft | 0.05 | 5469 | 10.0% | 0.811 | 0.718 | 20.340 |
| targeted_magnitude | 0.1 | global_ft_kd | 0.05 | 5469 | 9.0% | 0.826 | 0.741 | 20.127 |
