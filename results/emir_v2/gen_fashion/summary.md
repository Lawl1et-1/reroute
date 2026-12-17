# results/emir_v2/gen_fashion

10 seeds (0–9), 240 runs. Test accuracy (%), mean [95% CI].

| lesion | sev | damaged | emir_v1 (0.05) | emir_v2 (0.001) | emir_v2 (0.05) | global_ft (0.001) | global_ft (0.05) | random_search (0.05) |
|---|---|---|---|---|---|---|---|---|
| random | 0.3 | 79.2 | 83.1 [82.4, 83.8] | 85.0 [84.7, 85.3] | 86.2 [85.9, 86.4] | 84.0 [83.8, 84.2] | 84.1 [83.8, 84.4] | 79.0 [77.4, 80.6] |
| neuron | 0.3 | 84.2 | 86.1 [85.7, 86.6] | 86.7 [86.4, 87.1] | 87.2 [86.9, 87.4] | 85.7 [85.3, 86.1] | 84.8 [84.4, 85.2] | 84.4 [83.6, 85.2] |
| targeted_magnitude | 0.1 | 30.8 | 41.7 [38.3, 45.2] | 67.8 [66.1, 69.6] | 77.5 [76.7, 78.2] | 73.7 [72.7, 74.7] | 80.0 [79.6, 80.4] | 36.6 [32.1, 41.1] |
| targeted_saliency | 0.1 | 24.9 | 36.7 [31.8, 41.6] | 53.6 [47.1, 60.1] | 79.1 [77.4, 80.9] | 62.4 [58.8, 66.0] | 80.9 [80.4, 81.3] | 28.9 [23.6, 34.2] |

## Other metrics (means)

| lesion | sev | arm | budget | n_modified |
|---|---|---|---|---|
| random | 0.3 | emir_v1 | 0.05 | 112 |
| random | 0.3 | emir_v2 | 0.001 | 109 |
| random | 0.3 | emir_v2 | 0.05 | 5469 |
| random | 0.3 | global_ft | 0.001 | 109 |
| random | 0.3 | global_ft | 0.05 | 5469 |
| random | 0.3 | random_search | 0.05 | 2734 |
| neuron | 0.3 | emir_v1 | 0.05 | 95 |
| neuron | 0.3 | emir_v2 | 0.001 | 109 |
| neuron | 0.3 | emir_v2 | 0.05 | 5469 |
| neuron | 0.3 | global_ft | 0.001 | 109 |
| neuron | 0.3 | global_ft | 0.05 | 5469 |
| neuron | 0.3 | random_search | 0.05 | 547 |
| targeted_magnitude | 0.1 | emir_v1 | 0.05 | 127 |
| targeted_magnitude | 0.1 | emir_v2 | 0.001 | 109 |
| targeted_magnitude | 0.1 | emir_v2 | 0.05 | 5469 |
| targeted_magnitude | 0.1 | global_ft | 0.001 | 109 |
| targeted_magnitude | 0.1 | global_ft | 0.05 | 5469 |
| targeted_magnitude | 0.1 | random_search | 0.05 | 5469 |
| targeted_saliency | 0.1 | emir_v1 | 0.05 | 124 |
| targeted_saliency | 0.1 | emir_v2 | 0.001 | 109 |
| targeted_saliency | 0.1 | emir_v2 | 0.05 | 5469 |
| targeted_saliency | 0.1 | global_ft | 0.001 | 109 |
| targeted_saliency | 0.1 | global_ft | 0.05 | 5469 |
| targeted_saliency | 0.1 | random_search | 0.05 | 5469 |
