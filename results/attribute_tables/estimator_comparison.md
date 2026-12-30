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
| CUB-200, 8 outputs (Fig. 5b) | threshold mean (paper) | 3000 | 0.159 | 333 | 0.486 | -0.1076 / -0.1053 | 0.701 (0.032) |  |  |
| CUB-200, 8 outputs (Fig. 5b) | mean cc / alpha | 3000 | 0.159 | 72 | 0.496 | -0.1062 / -0.1056 | 1.115 (0.074) |  | 94.9% |
| CUB-200, 8 outputs (Fig. 5b) | sqrt(S / alpha) | 3000 | 0.159 | 179 | 0.492 | -0.1172 / -0.1049 | 0.897 (0.049) |  | 2.1% |
| CUB-200, 8 outputs (Fig. 5b) | sqrt(S_c / alpha) | 3000 | 0.159 | 340 | 0.486 | -0.1063 / -0.1055 | 0.709 (0.077) | 0.0% / 0.0% |  |
| CUB-200, 8 outputs (Fig. 5b) | Gaussian inversion | 3000 | 0.159 | 282 | 0.489 | -0.1110 / -0.1050 | 0.768 (0.079) | 0.0% / 0.2% |  |
| CUB-200, 15 outputs (Fig. 18a) | threshold mean (paper) | 3000 | 0.149 | 1481 | 0.452 | -0.1050 / -0.0846 | 0.701 (0.032) |  |  |
| CUB-200, 15 outputs (Fig. 18a) | mean cc / alpha | 3000 | 0.149 | 433 | 0.457 | -0.1213 / -0.0902 | 1.115 (0.074) |  | 94.9% |
| CUB-200, 15 outputs (Fig. 18a) | sqrt(S / alpha) | 3000 | 0.149 | 938 | 0.440 | -0.1102 / -0.0876 | 0.897 (0.049) |  | 2.1% |
| CUB-200, 15 outputs (Fig. 18a) | sqrt(S_c / alpha) | 3000 | 0.149 | 1481 | 0.452 | -0.1042 / -0.0854 | 0.709 (0.077) | 0.0% / 0.0% |  |
| CUB-200, 15 outputs (Fig. 18a) | Gaussian inversion | 3000 | 0.149 | 1317 | 0.449 | -0.1063 / -0.0856 | 0.768 (0.079) | 0.0% / 0.2% |  |
| AwA2, 8 outputs (Fig. 5c) | threshold mean (paper) | 3000 | 0.634 | 1024 | 0.480 | +0.0169 / +0.0236 | 0.649 (0.064) |  |  |
| AwA2, 8 outputs (Fig. 5c) | mean cc / alpha | 3000 | 0.634 | 478 | 0.505 | +0.0184 / +0.0219 | 0.987 (0.168) |  | 44.5% |
| AwA2, 8 outputs (Fig. 5c) | sqrt(S / alpha) | 3000 | 0.634 | 760 | 0.488 | +0.0160 / +0.0231 | 0.803 (0.115) |  | 4.2% |
| AwA2, 8 outputs (Fig. 5c) | sqrt(S_c / alpha) | 3000 | 0.634 | 1386 | 0.564 | +0.0254 / +0.0179 | 0.525 (0.233) | 9.1% / 0.0% |  |
| AwA2, 8 outputs (Fig. 5c) | Gaussian inversion | 3000 | 0.634 | 1281 | 0.561 | +0.0254 / +0.0183 | 0.572 (0.249) | 9.1% / 0.1% |  |
| AwA2, 85 outputs (Fig. 18b) | threshold mean (paper) | 5000 | 0.779 | 649 | 0.500 | +0.0244 / +0.0211 | 0.649 (0.063) |  |  |
| AwA2, 85 outputs (Fig. 18b) | mean cc / alpha | 5000 | 0.779 | 90 | 0.501 | +0.0288 / +0.0214 | 0.988 (0.166) |  | 44.5% |
| AwA2, 85 outputs (Fig. 18b) | sqrt(S / alpha) | 5000 | 0.779 | 298 | 0.498 | +0.0262 / +0.0212 | 0.803 (0.114) |  | 3.8% |
| AwA2, 85 outputs (Fig. 18b) | sqrt(S_c / alpha) | 5000 | 0.779 | 1206 | 0.559 | +0.0278 / +0.0195 | 0.526 (0.230) | 8.8% / 0.0% |  |
| AwA2, 85 outputs (Fig. 18b) | Gaussian inversion | 5000 | 0.779 | 1028 | 0.554 | +0.0271 / +0.0201 | 0.574 (0.246) | 8.8% / 0.1% |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | threshold mean (paper) | 3000 | 0.475 | 1024 | 0.504 | -0.0586 / -0.0711 | 0.649 (0.064) |  |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | mean cc / alpha | 3000 | 0.475 | 478 | 0.515 | -0.0339 / -0.0731 | 0.987 (0.168) |  | 44.5% |
| AwA2, hard selection B = 0.3 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.475 | 760 | 0.510 | -0.0483 / -0.0731 | 0.803 (0.115) |  | 4.2% |
| AwA2, hard selection B = 0.3 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.475 | 1386 | 0.584 | -0.0297 / -0.0987 | 0.525 (0.233) | 9.1% / 0.0% |  |
| AwA2, hard selection B = 0.3 (Fig. 17) | Gaussian inversion | 3000 | 0.475 | 1281 | 0.582 | -0.0252 / -0.0978 | 0.572 (0.249) | 9.1% / 0.1% |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | threshold mean (paper) | 3000 | 0.507 | 1024 | 0.488 | -0.0155 / -0.0129 | 0.649 (0.064) |  |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | mean cc / alpha | 3000 | 0.507 | 478 | 0.512 | -0.0054 / -0.0154 | 0.987 (0.168) |  | 44.5% |
| AwA2, hard selection B = 0.5 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.507 | 760 | 0.502 | -0.0134 / -0.0139 | 0.803 (0.115) |  | 4.2% |
| AwA2, hard selection B = 0.5 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.507 | 1386 | 0.570 | +0.0047 / -0.0296 | 0.525 (0.233) | 9.1% / 0.0% |  |
| AwA2, hard selection B = 0.5 (Fig. 17) | Gaussian inversion | 3000 | 0.507 | 1281 | 0.571 | +0.0064 / -0.0288 | 0.572 (0.249) | 9.1% / 0.1% |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | threshold mean (paper) | 3000 | 0.533 | 1024 | 0.456 | -0.0048 / +0.0068 | 0.649 (0.064) |  |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | mean cc / alpha | 3000 | 0.533 | 478 | 0.490 | -0.0019 / +0.0037 | 0.987 (0.168) |  | 44.5% |
| AwA2, hard selection B = 0.7 (Fig. 17) | sqrt(S / alpha) | 3000 | 0.533 | 760 | 0.468 | -0.0047 / +0.0054 | 0.803 (0.115) |  | 4.2% |
| AwA2, hard selection B = 0.7 (Fig. 17) | sqrt(S_c / alpha) | 3000 | 0.533 | 1386 | 0.543 | +0.0087 / -0.0022 | 0.525 (0.233) | 9.1% / 0.0% |  |
| AwA2, hard selection B = 0.7 (Fig. 17) | Gaussian inversion | 3000 | 0.533 | 1281 | 0.544 | +0.0098 / -0.0023 | 0.572 (0.249) | 9.1% / 0.1% |  |
