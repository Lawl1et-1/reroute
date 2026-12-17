# results/emir_v2/ablations

10 seeds (0–9), 600 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | v2_full (0.05) | v1_no_guidance (0.05) | no_refresh (0.05) | no_guided_seeding (0.05) | no_momentum (0.05) | full_batch_fd (0.05) | no_crossover (0.05) | no_self_adaptation (0.05) | no_ga_variation (0.05) | plus_es (0.05) | plus_regrow (0.05) | plus_behavior_obj (0.05) | global_ft (0.05) | global_ft_kd (0.05) | global_ft_regrow (0.05) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.3 | 87.0 | 96.4 [96.2, 96.5] | 93.4 [92.5, 94.3] | 94.6 [94.2, 95.0] | 96.4 [96.2, 96.5] | 96.3 [96.2, 96.5] | 96.0 [95.7, 96.3] | 96.3 [96.1, 96.5] | 96.3 [96.2, 96.5] | 96.4 [96.2, 96.5] | 96.3 [96.2, 96.5] | 96.5 [96.4, 96.6] | 96.4 [96.2, 96.5] | 95.8 [95.7, 96.0] | 96.5 [96.4, 96.7] | 96.1 [96.0, 96.2] |
| neuron | 0.3 | 92.0 | 96.3 [96.0, 96.6] | 94.5 [94.0, 95.0] | 94.9 [94.5, 95.3] | 96.2 [96.0, 96.5] | 95.9 [95.6, 96.3] | 96.1 [95.8, 96.3] | 96.2 [95.9, 96.4] | 96.2 [95.9, 96.5] | 96.2 [95.9, 96.5] | 96.2 [95.9, 96.5] | 96.3 [96.0, 96.5] | 96.2 [95.9, 96.5] | 96.4 [96.2, 96.6] | 96.7 [96.5, 96.9] | 96.4 [96.2, 96.6] |
| targeted_magnitude | 0.1 | 16.1 | 85.1 [84.2, 86.1] | 28.1 [25.3, 30.9] | 39.7 [35.3, 44.1] | 84.7 [83.7, 85.6] | 81.4 [79.9, 82.9] | 76.2 [72.6, 79.8] | 85.0 [84.4, 85.6] | 85.4 [84.7, 86.2] | 85.3 [84.3, 86.3] | 84.8 [83.7, 85.9] | 86.6 [86.1, 87.2] | 85.0 [83.9, 86.2] | 89.7 [89.2, 90.1] | 90.5 [90.2, 90.8] | 90.6 [90.3, 90.9] |
| targeted_saliency | 0.1 | 16.3 | 82.1 [79.0, 85.1] | 26.4 [22.7, 30.1] | 39.3 [33.8, 44.8] | 80.8 [77.5, 84.1] | 77.4 [73.0, 81.8] | 68.4 [63.0, 73.9] | 82.9 [80.8, 85.1] | 82.2 [79.6, 84.7] | 82.6 [80.3, 84.9] | 80.6 [77.1, 84.2] | 89.2 [88.4, 90.0] | 83.3 [80.8, 85.7] | 90.1 [89.7, 90.5] | 91.0 [90.5, 91.5] | 92.3 [92.1, 92.5] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified | disagree_f0 | cka_h2 |
|---|---|---|---|---|---|---|
| random | 0.3 | v2_full | 0.05 | 5469 | 2.9% | 0.950 |
| random | 0.3 | v1_no_guidance | 0.05 | 102 | 5.9% | 0.912 |
| random | 0.3 | no_refresh | 0.05 | 702 | 4.7% | 0.936 |
| random | 0.3 | no_guided_seeding | 0.05 | 5468 | 2.9% | 0.949 |
| random | 0.3 | no_momentum | 0.05 | 5469 | 3.0% | 0.951 |
| random | 0.3 | full_batch_fd | 0.05 | 5469 | 3.3% | 0.950 |
| random | 0.3 | no_crossover | 0.05 | 5468 | 3.1% | 0.949 |
| random | 0.3 | no_self_adaptation | 0.05 | 5469 | 3.0% | 0.950 |
| random | 0.3 | no_ga_variation | 0.05 | 5469 | 2.9% | 0.951 |
| random | 0.3 | plus_es | 0.05 | 5469 | 3.0% | 0.950 |
| random | 0.3 | plus_regrow | 0.05 | 5469 | 2.8% | 0.953 |
| random | 0.3 | plus_behavior_obj | 0.05 | 5468 | 3.0% | 0.950 |
| random | 0.3 | global_ft | 0.05 | 5469 | 3.6% | 0.910 |
| random | 0.3 | global_ft_kd | 0.05 | 5469 | 2.5% | 0.935 |
| random | 0.3 | global_ft_regrow | 0.05 | 5469 | 3.4% | 0.921 |
| neuron | 0.3 | v2_full | 0.05 | 5469 | 3.1% | 0.931 |
| neuron | 0.3 | v1_no_guidance | 0.05 | 102 | 4.7% | 0.903 |
| neuron | 0.3 | no_refresh | 0.05 | 564 | 4.3% | 0.914 |
| neuron | 0.3 | no_guided_seeding | 0.05 | 5469 | 3.1% | 0.930 |
| neuron | 0.3 | no_momentum | 0.05 | 5469 | 3.4% | 0.927 |
| neuron | 0.3 | full_batch_fd | 0.05 | 5469 | 3.2% | 0.930 |
| neuron | 0.3 | no_crossover | 0.05 | 5468 | 3.2% | 0.929 |
| neuron | 0.3 | no_self_adaptation | 0.05 | 5469 | 3.2% | 0.930 |
| neuron | 0.3 | no_ga_variation | 0.05 | 5469 | 3.1% | 0.930 |
| neuron | 0.3 | plus_es | 0.05 | 5469 | 3.1% | 0.931 |
| neuron | 0.3 | plus_regrow | 0.05 | 5469 | 3.1% | 0.931 |
| neuron | 0.3 | plus_behavior_obj | 0.05 | 5469 | 3.2% | 0.929 |
| neuron | 0.3 | global_ft | 0.05 | 5469 | 3.1% | 0.928 |
| neuron | 0.3 | global_ft_kd | 0.05 | 5469 | 2.2% | 0.948 |
| neuron | 0.3 | global_ft_regrow | 0.05 | 5469 | 3.1% | 0.928 |
| targeted_magnitude | 0.1 | v2_full | 0.05 | 5469 | 14.5% | 0.759 |
| targeted_magnitude | 0.1 | v1_no_guidance | 0.05 | 115 | 71.9% | 0.652 |
| targeted_magnitude | 0.1 | no_refresh | 0.05 | 220 | 60.1% | 0.687 |
| targeted_magnitude | 0.1 | no_guided_seeding | 0.05 | 5468 | 14.9% | 0.761 |
| targeted_magnitude | 0.1 | no_momentum | 0.05 | 5469 | 18.2% | 0.747 |
| targeted_magnitude | 0.1 | full_batch_fd | 0.05 | 5468 | 23.5% | 0.744 |
| targeted_magnitude | 0.1 | no_crossover | 0.05 | 5468 | 14.5% | 0.761 |
| targeted_magnitude | 0.1 | no_self_adaptation | 0.05 | 5469 | 14.1% | 0.761 |
| targeted_magnitude | 0.1 | no_ga_variation | 0.05 | 5469 | 14.3% | 0.762 |
| targeted_magnitude | 0.1 | plus_es | 0.05 | 5469 | 14.7% | 0.760 |
| targeted_magnitude | 0.1 | plus_regrow | 0.05 | 5469 | 12.9% | 0.771 |
| targeted_magnitude | 0.1 | plus_behavior_obj | 0.05 | 5469 | 14.5% | 0.758 |
| targeted_magnitude | 0.1 | global_ft | 0.05 | 5469 | 10.0% | 0.718 |
| targeted_magnitude | 0.1 | global_ft_kd | 0.05 | 5469 | 9.0% | 0.741 |
| targeted_magnitude | 0.1 | global_ft_regrow | 0.05 | 5469 | 9.1% | 0.755 |
| targeted_saliency | 0.1 | v2_full | 0.05 | 5469 | 17.6% | 0.749 |
| targeted_saliency | 0.1 | v1_no_guidance | 0.05 | 104 | 73.6% | 0.591 |
| targeted_saliency | 0.1 | no_refresh | 0.05 | 321 | 60.5% | 0.624 |
| targeted_saliency | 0.1 | no_guided_seeding | 0.05 | 5469 | 18.7% | 0.751 |
| targeted_saliency | 0.1 | no_momentum | 0.05 | 5469 | 22.2% | 0.751 |
| targeted_saliency | 0.1 | full_batch_fd | 0.05 | 5469 | 31.2% | 0.724 |
| targeted_saliency | 0.1 | no_crossover | 0.05 | 5468 | 16.7% | 0.753 |
| targeted_saliency | 0.1 | no_self_adaptation | 0.05 | 5469 | 17.4% | 0.753 |
| targeted_saliency | 0.1 | no_ga_variation | 0.05 | 5469 | 17.1% | 0.753 |
| targeted_saliency | 0.1 | plus_es | 0.05 | 5469 | 19.0% | 0.746 |
| targeted_saliency | 0.1 | plus_regrow | 0.05 | 5468 | 10.3% | 0.799 |
| targeted_saliency | 0.1 | plus_behavior_obj | 0.05 | 5469 | 16.3% | 0.753 |
| targeted_saliency | 0.1 | global_ft | 0.05 | 5469 | 9.5% | 0.628 |
| targeted_saliency | 0.1 | global_ft_kd | 0.05 | 5469 | 8.4% | 0.632 |
| targeted_saliency | 0.1 | global_ft_regrow | 0.05 | 5469 | 7.3% | 0.768 |
