| panel | estimator | pairs | share G_res > 0 | above line | balanced accuracy | G_res above / below | mean (sd) | clipped at 0 / 1 | above 1 |
|---|---|---|---|---|---|---|---|---|---|
| CIFAR-100, reweighting (Fig. 4) | threshold mean (paper) | 50 | 0.060 | 1 | 0.489 | -0.0556 / -0.0937 | 0.717 (0.024) |  |  |
| CIFAR-100, reweighting (Fig. 4) | mean cc / alpha | 50 | 0.060 | 1 | 0.489 | -0.0556 / -0.0937 | 1.093 (0.083) |  | 90.0% |
| CIFAR-100, reweighting (Fig. 4) | sqrt(S / alpha) | 50 | 0.060 | 1 | 0.489 | -0.0556 / -0.0937 | 0.893 (0.051) |  | 0.0% |
| CIFAR-100, reweighting (Fig. 4) | sqrt(S_c / alpha) | 50 | 0.060 | 1 | 0.489 | -0.0556 / -0.0937 | 0.875 (0.054) | 0.0% / 0.0% |  |
| CIFAR-100, reweighting (Fig. 4) | Gaussian inversion | 50 | 0.060 | 1 | 0.489 | -0.0556 / -0.0937 | 0.882 (0.054) | 0.0% / 0.0% |  |
| CIFAR-100, hard selection B = 0.7 (Fig. 4) | threshold mean (paper) | 50 | 0.020 | 1 | 0.490 | -0.0463 / -0.1242 | 0.717 (0.024) |  |  |
| CIFAR-100, hard selection B = 0.7 (Fig. 4) | mean cc / alpha | 50 | 0.020 | 1 | 0.490 | -0.0463 / -0.1242 | 1.093 (0.083) |  | 90.0% |
| CIFAR-100, hard selection B = 0.7 (Fig. 4) | sqrt(S / alpha) | 50 | 0.020 | 1 | 0.490 | -0.0463 / -0.1242 | 0.893 (0.051) |  | 0.0% |
| CIFAR-100, hard selection B = 0.7 (Fig. 4) | sqrt(S_c / alpha) | 50 | 0.020 | 1 | 0.490 | -0.0463 / -0.1242 | 0.875 (0.054) | 0.0% / 0.0% |  |
| CIFAR-100, hard selection B = 0.7 (Fig. 4) | Gaussian inversion | 50 | 0.020 | 1 | 0.490 | -0.0463 / -0.1242 | 0.882 (0.054) | 0.0% / 0.0% |  |
| CUB-200, 8 outputs (Fig. 5b) | threshold mean (paper) | 3000 | 0.159 | 81 | 0.491 | -0.1134 / -0.1054 | 0.817 (0.014) |  |  |
| CUB-200, 8 outputs (Fig. 5b) | mean cc / alpha | 3000 | 0.159 | 1 | 0.500 | -0.2460 / -0.1056 | 1.447 (0.038) |  | 100.0% |
| CUB-200, 8 outputs (Fig. 5b) | sqrt(S / alpha) | 3000 | 0.159 | 13 | 0.499 | -0.1291 / -0.1055 | 1.107 (0.021) |  | 100.0% |
| CUB-200, 8 outputs (Fig. 5b) | sqrt(S_c / alpha) | 3000 | 0.159 | 190 | 0.491 | -0.1088 / -0.1054 | 0.668 (0.071) | 0.0% / 0.0% |  |
| CUB-200, 8 outputs (Fig. 5b) | Gaussian inversion | 3000 | 0.159 | 68 | 0.493 | -0.1140 / -0.1054 | 0.852 (0.073) | 0.0% / 2.0% |  |
| CUB-200, 15 outputs (Fig. 18a) | threshold mean (paper) | 3000 | 0.149 | 488 | 0.453 | -0.1212 / -0.0895 | 0.817 (0.014) |  |  |
| CUB-200, 15 outputs (Fig. 18a) | mean cc / alpha | 3000 | 0.149 | 3 | 0.499 | -0.1661 / -0.0946 | 1.447 (0.038) |  | 100.0% |
| CUB-200, 15 outputs (Fig. 18a) | sqrt(S / alpha) | 3000 | 0.149 | 81 | 0.488 | -0.1609 / -0.0928 | 1.107 (0.021) |  | 100.0% |
| CUB-200, 15 outputs (Fig. 18a) | sqrt(S_c / alpha) | 3000 | 0.149 | 933 | 0.442 | -0.1117 / -0.0870 | 0.668 (0.071) | 0.0% / 0.0% |  |
| CUB-200, 15 outputs (Fig. 18a) | Gaussian inversion | 3000 | 0.149 | 378 | 0.459 | -0.1240 / -0.0904 | 0.852 (0.073) | 0.0% / 2.0% |  |
| AwA2, 8 outputs (Fig. 5c) | threshold mean (paper) | 3000 | 0.634 | 1199 | 0.483 | +0.0178 / +0.0237 | 0.769 (0.038) |  |  |
| AwA2, 8 outputs (Fig. 5c) | mean cc / alpha | 3000 | 0.634 | 425 | 0.508 | +0.0179 / +0.0219 | 1.295 (0.114) |  | 99.3% |
| AwA2, 8 outputs (Fig. 5c) | sqrt(S / alpha) | 3000 | 0.634 | 726 | 0.507 | +0.0191 / +0.0220 | 1.017 (0.069) |  | 62.9% |
| AwA2, 8 outputs (Fig. 5c) | sqrt(S_c / alpha) | 3000 | 0.634 | 2438 | 0.597 | +0.0300 / -0.0162 | 0.287 (0.265) | 37.1% / 0.0% |  |
| AwA2, 8 outputs (Fig. 5c) | Gaussian inversion | 3000 | 0.634 | 2256 | 0.629 | +0.0324 / -0.0121 | 0.379 (0.342) | 37.1% / 0.0% |  |
| AwA2, 85 outputs (Fig. 18b) | threshold mean (paper) | 5000 | 0.779 | 1001 | 0.499 | +0.0233 / +0.0211 | 0.769 (0.037) |  |  |
| AwA2, 85 outputs (Fig. 18b) | mean cc / alpha | 5000 | 0.779 | 27 | 0.497 | +0.0110 / +0.0216 | 1.295 (0.113) |  | 99.3% |
| AwA2, 85 outputs (Fig. 18b) | sqrt(S / alpha) | 5000 | 0.779 | 281 | 0.505 | +0.0281 / +0.0211 | 1.017 (0.068) |  | 63.1% |
| AwA2, 85 outputs (Fig. 18b) | sqrt(S_c / alpha) | 5000 | 0.779 | 4120 | 0.644 | +0.0268 / -0.0029 | 0.288 (0.264) | 36.9% / 0.0% |  |
| AwA2, 85 outputs (Fig. 18b) | Gaussian inversion | 5000 | 0.779 | 3508 | 0.693 | +0.0291 / +0.0037 | 0.379 (0.341) | 36.9% / 0.0% |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | threshold mean (paper) | 3000 | 0.475 | 1199 | 0.516 | -0.0511 / -0.0773 | 0.769 (0.038) |  |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | mean cc / alpha | 3000 | 0.475 | 425 | 0.524 | -0.0087 / -0.0764 | 1.295 (0.114) |  | 99.3% |
| AwA2, hard selection B = 0.3 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.475 | 726 | 0.537 | -0.0247 / -0.0803 | 1.017 (0.069) |  | 62.9% |
| AwA2, hard selection B = 0.3 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.475 | 2438 | 0.599 | -0.0357 / -0.2020 | 0.287 (0.265) | 37.1% / 0.0% |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | Gaussian inversion | 3000 | 0.475 | 2256 | 0.627 | -0.0251 / -0.1933 | 0.379 (0.342) | 37.1% / 0.0% |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | threshold mean (paper) | 3000 | 0.507 | 1199 | 0.482 | -0.0176 / -0.0113 | 0.769 (0.038) |  |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | mean cc / alpha | 3000 | 0.507 | 425 | 0.502 | -0.0097 / -0.0145 | 1.295 (0.114) |  | 99.3% |
| AwA2, hard selection B = 0.5 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.507 | 726 | 0.503 | -0.0140 / -0.0137 | 1.017 (0.069) |  | 62.9% |
| AwA2, hard selection B = 0.5 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.507 | 2438 | 0.589 | +0.0039 / -0.0905 | 0.287 (0.265) | 37.1% / 0.0% |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | Gaussian inversion | 3000 | 0.507 | 2256 | 0.616 | +0.0102 / -0.0867 | 0.379 (0.342) | 37.1% / 0.0% |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | threshold mean (paper) | 3000 | 0.533 | 1199 | 0.429 | -0.0078 / +0.0099 | 0.769 (0.038) |  |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | mean cc / alpha | 3000 | 0.533 | 425 | 0.466 | -0.0109 / +0.0051 | 1.295 (0.114) |  | 99.3% |
| AwA2, hard selection B = 0.7 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.533 | 726 | 0.449 | -0.0113 / +0.0074 | 1.017 (0.069) |  | 62.9% |
| AwA2, hard selection B = 0.7 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.533 | 2438 | 0.573 | +0.0105 / -0.0302 | 0.287 (0.265) | 37.1% / 0.0% |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | Gaussian inversion | 3000 | 0.533 | 2256 | 0.591 | +0.0132 / -0.0286 | 0.379 (0.342) | 37.1% / 0.0% |  |
