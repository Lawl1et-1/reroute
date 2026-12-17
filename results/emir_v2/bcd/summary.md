# Experiments B, C, D (test set, 95% CI over seeds)

## B – several repairs of the same damaged network (10 seeds)

Pairs of runs of the same method on the same damaged network (6 runs → 15 pairs per seed).

| method | lesion | Jaccard of modified sets | prediction disagreement (%) | CKA h1 | CKA h2 |
|---|---|---|---|---|---|
| emir_v2 | random | 0.466 [0.440, 0.492] | 1.4 [1.3, 1.5] | 0.999 [0.999, 0.999] | 0.994 [0.993, 0.996] |
| emir_v2_0.1pct | random | 0.438 [0.389, 0.486] | 2.0 [1.8, 2.3] | 1.000 [1.000, 1.000] | 0.997 [0.996, 0.998] |
| random_subset_ft_0.1pct | random | 0.001 [0.000, 0.001] | 5.5 [4.2, 6.7] | 0.922 [0.905, 0.939] | 0.926 [0.912, 0.940] |
| emir_v2 | targeted_magnitude | 0.518 [0.485, 0.550] | 7.2 [6.6, 7.9] | 0.997 [0.996, 0.998] | 0.987 [0.984, 0.989] |
| emir_v2_0.1pct | targeted_magnitude | 0.314 [0.269, 0.358] | 32.8 [29.9, 35.7] | 1.000 [0.999, 1.000] | 0.933 [0.913, 0.952] |
| random_subset_ft_0.1pct | targeted_magnitude | 0.000 [0.000, 0.001] | 60.4 [55.4, 65.5] | 0.484 [0.467, 0.500] | 0.378 [0.316, 0.440] |

Reference: two independently trained f0s disagree on 2.6% of test images (CKA 0.92 / 0.90).

| method | lesion | accuracy (%) | modified params | disagreement with f0 (%) |
|---|---|---|---|---|
| emir_v2 | random | 96.3 [96.2, 96.5] | 5469 | 3.0 [2.8, 3.2] |
| global_ft_0.1pct | random | 94.7 [94.4, 95.1] | 109 | 4.6 [4.3, 5.0] |
| global_ft_5pct | random | 95.8 [95.7, 96.0] | 5469 | 3.6 [3.4, 3.9] |
| emir_v2_0.1pct | random | 95.4 [95.1, 95.6] | 109 | 3.9 [3.5, 4.2] |
| random_subset_ft_0.1pct | random | 93.7 [92.7, 94.8] | 103 | 5.6 [4.6, 6.7] |
| emir_v2 | targeted_magnitude | 85.2 [84.6, 85.8] | 5469 | 14.4 [13.7, 15.0] |
| global_ft_0.1pct | targeted_magnitude | 71.0 [68.4, 73.6] | 109 | 28.8 [26.1, 31.4] |
| global_ft_5pct | targeted_magnitude | 89.7 [89.2, 90.1] | 5469 | 10.0 [9.5, 10.5] |
| emir_v2_0.1pct | targeted_magnitude | 60.5 [58.0, 63.1] | 109 | 39.2 [36.7, 41.8] |
| random_subset_ft_0.1pct | targeted_magnitude | 35.5 [32.4, 38.5] | 102 | 64.4 [61.3, 67.5] |

## D – a second random 10% lesion after repair (10 seeds × 5 second lesions)

| first lesion | network | accuracy before (%) | after (%) | drop (points) |
|---|---|---|---|---|
| random | f0 | 97.5 [97.3, 97.6] | 96.3 [96.1, 96.5] | 1.2 [1.1, 1.3] |
| random | damaged | 87.0 [83.3, 90.6] | 76.6 [72.4, 80.8] | 10.4 [8.7, 12.1] |
| random | emir_v2 | 96.3 [96.2, 96.5] | 91.8 [91.1, 92.4] | 4.6 [3.8, 5.3] |
| random | global_ft_0.1pct | 94.7 [94.4, 95.1] | 78.6 [76.3, 80.8] | 16.2 [14.1, 18.2] |
| random | global_ft_5pct | 95.8 [95.7, 96.0] | 91.6 [90.8, 92.4] | 4.2 [3.5, 5.0] |
| random | emir_v2_0.1pct | 95.4 [95.1, 95.7] | 88.2 [87.3, 89.2] | 7.2 [6.3, 8.0] |
| random | random_subset_ft_0.1pct | 93.7 [92.5, 94.8] | 82.7 [79.8, 85.6] | 11.0 [8.9, 13.0] |
| targeted_magnitude | f0 | 97.5 [97.3, 97.6] | 96.2 [95.9, 96.5] | 1.3 [1.0, 1.5] |
| targeted_magnitude | damaged | 16.1 [12.6, 19.7] | 15.1 [12.4, 17.7] | 1.1 [-0.2, 2.4] |
| targeted_magnitude | emir_v2 | 85.4 [84.5, 86.3] | 76.4 [74.8, 77.9] | 9.0 [7.3, 10.7] |
| targeted_magnitude | global_ft_0.1pct | 71.0 [68.4, 73.6] | 43.9 [39.1, 48.7] | 27.1 [23.9, 30.2] |
| targeted_magnitude | global_ft_5pct | 89.7 [89.2, 90.1] | 81.9 [80.6, 83.1] | 7.8 [6.7, 8.9] |
| targeted_magnitude | emir_v2_0.1pct | 59.7 [56.0, 63.4] | 46.9 [42.7, 51.1] | 12.8 [10.8, 14.8] |
| targeted_magnitude | random_subset_ft_0.1pct | 35.8 [33.2, 38.4] | 27.1 [25.5, 28.7] | 8.7 [6.7, 10.7] |
