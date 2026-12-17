# results/emir_v2/scaling

10 seeds (0–9), 160 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | emir_v2@30k (0.05) | global_ft_tuned@30k (0.05) |
|---|---|---|---|---|
| random | 0.3 | 87.0 | 96.4 [96.2, 96.5] | 95.4 [95.2, 95.5] |
| random | 0.5 | 61.2 | 94.9 [94.7, 95.0] | 93.5 [93.2, 93.7] |
| neuron | 0.3 | 92.0 | 96.6 [96.4, 96.7] | 96.0 [95.8, 96.2] |
| neuron | 0.5 | 82.3 | 95.2 [94.8, 95.5] | 94.7 [94.3, 95.1] |
| targeted_magnitude | 0.1 | 16.1 | 89.8 [89.4, 90.2] | 89.2 [88.8, 89.7] |
| targeted_magnitude | 0.3 | 10.4 | 86.4 [85.9, 86.9] | 87.1 [86.7, 87.5] |
| targeted_saliency | 0.1 | 16.3 | 90.9 [90.4, 91.3] | 89.7 [89.2, 90.1] |
| targeted_saliency | 0.3 | 8.9 | 73.8 [64.2, 83.4] | 79.0 [75.7, 82.4] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h1 | cka_h2 | w0_l2_full |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | emir_v2@30k | 0.05 | 5469 | 3.1% | 0.983 | 0.942 | 12.107 |
| random | 0.3 | global_ft_tuned@30k | 0.05 | 5469 | 4.1% | 0.947 | 0.884 | 14.341 |
| random | 0.5 | emir_v2@30k | 0.05 | 5469 | 4.6% | 0.960 | 0.894 | 15.865 |
| random | 0.5 | global_ft_tuned@30k | 0.05 | 5469 | 6.1% | 0.888 | 0.805 | 18.869 |
| neuron | 0.3 | emir_v2@30k | 0.05 | 5469 | 2.8% | 0.966 | 0.937 | 11.642 |
| neuron | 0.3 | global_ft_tuned@30k | 0.05 | 5469 | 3.5% | 0.953 | 0.913 | 12.844 |
| neuron | 0.5 | emir_v2@30k | 0.05 | 5469 | 4.3% | 0.933 | 0.889 | 15.003 |
| neuron | 0.5 | global_ft_tuned@30k | 0.05 | 5469 | 4.8% | 0.915 | 0.870 | 16.277 |
| targeted_magnitude | 0.1 | emir_v2@30k | 0.05 | 5469 | 9.7% | 0.914 | 0.779 | 17.034 |
| targeted_magnitude | 0.1 | global_ft_tuned@30k | 0.05 | 5469 | 10.5% | 0.788 | 0.698 | 22.501 |
| targeted_magnitude | 0.3 | emir_v2@30k | 0.05 | 5469 | 13.2% | 0.789 | 0.676 | 20.963 |
| targeted_magnitude | 0.3 | global_ft_tuned@30k | 0.05 | 5469 | 12.6% | 0.717 | 0.585 | 30.292 |
| targeted_saliency | 0.1 | emir_v2@30k | 0.05 | 5469 | 8.8% | 0.927 | 0.770 | 14.699 |
| targeted_saliency | 0.1 | global_ft_tuned@30k | 0.05 | 5469 | 10.0% | 0.746 | 0.601 | 23.727 |
| targeted_saliency | 0.3 | emir_v2@30k | 0.05 | 5469 | 26.0% | 0.810 | 0.585 | 19.701 |
| targeted_saliency | 0.3 | global_ft_tuned@30k | 0.05 | 5469 | 20.8% | 0.492 | 0.376 | 141.945 |
