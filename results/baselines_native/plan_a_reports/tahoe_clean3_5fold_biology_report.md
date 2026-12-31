# Plan A Biological Stratification: `tahoe_clean3:5fold (split+split2+split3+split4+split5, 5 folds)` (seed=1327)

## 1. Fine-MOA Stratification (CellDrift v2 vs Best Learned Baseline)

| MOA (Fine) | Groups | CD R²_de50 | BestBase R² | ΔR² | CD MSE | BestBase MSE | CD PrΔ | BestBase PrΔ | ΔPrΔ | Naive PrΔ | BestBase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DNA synthesis/repair inhibitor | 638 | 0.6606 | 0.5733 | +0.0873 | 0.0731 | 0.0907 | 0.6570 | 0.5656 | +0.0914 | 0.6572 | scgen |
| Other MAPK inhibitor | 457 | 0.7447 | 0.6319 | +0.1128 | 0.0812 | 0.1475 | 0.6748 | 0.4143 | +0.2605 | 0.6551 | scgen |
| Cyclooxygenase inhibitor | 425 | 0.7391 | 0.6232 | +0.1159 | 0.0248 | 0.0552 | 0.6607 | 0.4624 | +0.1983 | 0.6534 | scgen |
| Other TK inhibitor | 420 | 0.7288 | 0.6255 | +0.1033 | 0.0439 | 0.0833 | 0.6376 | 0.4344 | +0.2031 | 0.6551 | scgen |
| EGFR/ERBB inhibitor | 387 | 0.6924 | 0.5870 | +0.1054 | 0.0592 | 0.1077 | 0.6522 | 0.4828 | +0.1695 | 0.6421 | scgen |
| Multi-TK inhibitor | 298 | 0.5989 | 0.5353 | +0.0636 | 0.0634 | 0.0785 | 0.6671 | 0.6346 | +0.0325 | 0.6853 | scgen |
| MTOR inhibitor | 287 | 0.7455 | 0.6312 | +0.1143 | 0.0628 | 0.1355 | 0.6859 | 0.5227 | +0.1632 | 0.6580 | scgen |
| JAK/STAT inhibitor | 261 | 0.6155 | 0.4961 | +0.1193 | 0.0538 | 0.0967 | 0.6668 | 0.5229 | +0.1439 | 0.6670 | scgen |
| Adrenoceptor agonist | 258 | 0.6598 | 0.5266 | +0.1332 | 0.0369 | 0.0829 | 0.6969 | 0.4740 | +0.2230 | 0.6995 | scgen |
| PI3K/AKT inhibitor | 255 | 0.7060 | 0.5582 | +0.1478 | 0.1230 | 0.2436 | 0.6711 | 0.4988 | +0.1723 | 0.6483 | scgen |
| MEK inhibitor | 214 | 0.5765 | 0.5191 | +0.0574 | 0.1303 | 0.1626 | 0.7034 | 0.7201 | -0.0167 | 0.6996 | cellot |
| Microtubule inhibitor | 209 | 0.7471 | 0.6586 | +0.0886 | 0.0767 | 0.1289 | 0.6909 | 0.5558 | +0.1351 | 0.6863 | scgen |
| Protein synthesis inhibitor | 205 | 0.6781 | 0.6702 | +0.0079 | 0.1565 | 0.1076 | 0.6745 | 0.5945 | +0.0800 | 0.6612 | cellot |
| HDAC inhibitor | 169 | 0.6068 | 0.6123 | -0.0055 | 0.1870 | 0.1535 | 0.7664 | 0.7361 | +0.0303 | 0.7705 | crisp |
| GSK3 inhibitor | 168 | 0.7534 | 0.5792 | +0.1742 | 0.0378 | 0.1038 | 0.6180 | 0.2388 | +0.3792 | 0.6128 | scgen |
| Glucocorticoid receptor agonist | 168 | 0.7289 | 0.6353 | +0.0936 | 0.0877 | 0.1399 | 0.6768 | 0.5563 | +0.1205 | 0.6789 | scgen |
| RAF inhibitor | 132 | 0.7386 | 0.5155 | +0.2231 | 0.1221 | 0.2701 | 0.6114 | 0.2808 | +0.3305 | 0.6041 | cellflow |
| Retinoic receptor agonist | 130 | 0.7823 | 0.6529 | +0.1294 | 0.0439 | 0.0843 | 0.6609 | 0.4481 | +0.2127 | 0.6904 | scgen |
| Androgen receptor antagonist | 130 | 0.6101 | 0.4687 | +0.1413 | 0.0240 | 0.0652 | 0.6583 | 0.4054 | +0.2528 | 0.6679 | scgen |
| CDK inhibitor | 126 | 0.7299 | 0.6682 | +0.0617 | 0.0839 | 0.1219 | 0.6270 | 0.4650 | +0.1620 | 0.6404 | cellot |
| Proteasome inhibitor | 118 | 0.7617 | 0.7360 | +0.0257 | 0.1672 | 0.1684 | 0.8159 | 0.7722 | +0.0437 | 0.8081 | cellot |
| RAS inhibitor | 108 | 0.8133 | 0.7622 | +0.0511 | 0.1598 | 0.2414 | 0.7723 | 0.7015 | +0.0708 | 0.7255 | crisp |
| Glucose transporter inhibitor | 87 | 0.5174 | 0.3633 | +0.1542 | 0.0172 | 0.0385 | 0.6644 | 0.4910 | +0.1734 | 0.6883 | scgen |
| DNA methyltransferase inhibitor | 86 | 0.4612 | 0.4032 | +0.0580 | 0.0338 | 0.0434 | 0.6171 | 0.6640 | -0.0469 | 0.6084 | scgen |
| Sonic inhibitor | 80 | 0.6773 | 0.5654 | +0.1119 | 0.0284 | 0.0540 | 0.6204 | 0.5134 | +0.1070 | 0.6023 | scgen |

## 2. Driver-Mutation Stratification (Mutant vs Wild-Type OOD Cell Lines)

### KRAS-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 6346 | 0.6853 | 0.0572 | 0.6622 | 0.3355 | 2.229 |
| CellFlow (inverse PCA) | 6346 | 0.5523 | 0.1045 | 0.4354 | 0.7491 | 2.554 |
| CRISP (Trainer, per-cell FM) | 6346 | 0.4985 | 0.1245 | 0.4863 | 0.9622 | 3.605 |
| chemCPA (Lightning, decoder mean) | 6346 | 0.4642 | 0.1499 | 0.3508 | 1.3893 | 3.011 |
| PRnet (SciPlex, Gaussian) | 6346 | 0.4650 | 0.1496 | 0.3584 | 0.8301 | 3.151 |
| Squidiff (pca, DDIM-50) | 6346 | 0.3588 | 0.2008 | 0.3325 | 1.2920 | 2.660 |
| CellOT (AE-50, official ICNN) | 6346 | 0.5748 | 0.0944 | 0.4832 | 0.7806 | 2.628 |
| scGen (official VAE) | 6346 | 0.5805 | 0.0970 | 0.4839 | 0.8189 | 2.643 |
| Naive Additive | 6346 | 0.6132 | 0.0878 | 0.6698 | 0.5072 | 2.860 |
| No-Change Control | 6346 | 0.5503 | 0.1283 | 0.0000 | 0.6486 | 3.051 |
| Drug-Blind 0.5x | 6346 | 0.5474 | 0.1840 | 0.2058 | 1.0617 | 2.454 |

### KRAS-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 5412 | 0.6882 | 0.0601 | 0.6740 | 0.3423 | 2.429 |
| CellFlow (inverse PCA) | 5412 | 0.5280 | 0.1199 | 0.4343 | 0.8294 | 2.851 |
| CRISP (Trainer, per-cell FM) | 5412 | 0.4787 | 0.1449 | 0.4931 | 1.0661 | 3.874 |
| chemCPA (Lightning, decoder mean) | 5412 | 0.4499 | 0.1626 | 0.3721 | 1.4806 | 3.293 |
| PRnet (SciPlex, Gaussian) | 5412 | 0.4494 | 0.1623 | 0.3791 | 0.8605 | 3.526 |
| Squidiff (pca, DDIM-50) | 5412 | 0.3498 | 0.2156 | 0.3366 | 1.3352 | 2.946 |
| CellOT (AE-50, official ICNN) | 5412 | 0.5379 | 0.1135 | 0.4598 | 0.8785 | 2.887 |
| scGen (official VAE) | 5412 | 0.5633 | 0.1072 | 0.4810 | 0.8609 | 2.903 |
| Naive Additive | 5412 | 0.5977 | 0.0995 | 0.6605 | 0.5425 | 3.191 |
| No-Change Control | 5412 | 0.5358 | 0.1412 | 0.0000 | 0.6821 | 3.397 |
| Drug-Blind 0.5x | 5412 | 0.5510 | 0.1918 | 0.2267 | 1.0685 | 2.679 |

### TP53-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 7631 | 0.6870 | 0.0533 | 0.6781 | 0.3221 | 2.257 |
| CellFlow (inverse PCA) | 7631 | 0.5414 | 0.1043 | 0.4401 | 0.7439 | 2.615 |
| CRISP (Trainer, per-cell FM) | 7631 | 0.4916 | 0.1273 | 0.4878 | 0.9938 | 3.639 |
| chemCPA (Lightning, decoder mean) | 7631 | 0.4600 | 0.1477 | 0.3532 | 1.3732 | 3.080 |
| PRnet (SciPlex, Gaussian) | 7631 | 0.4589 | 0.1478 | 0.3601 | 0.8190 | 3.253 |
| Squidiff (pca, DDIM-50) | 7631 | 0.3530 | 0.1993 | 0.3281 | 1.2757 | 2.718 |
| CellOT (AE-50, official ICNN) | 7631 | 0.5571 | 0.0965 | 0.4722 | 0.7850 | 2.684 |
| scGen (official VAE) | 7631 | 0.5618 | 0.0982 | 0.4731 | 0.8224 | 2.694 |
| Naive Additive | 7631 | 0.6042 | 0.0854 | 0.6778 | 0.5022 | 2.910 |
| No-Change Control | 7631 | 0.5364 | 0.1274 | 0.0000 | 0.6485 | 3.111 |
| Drug-Blind 0.5x | 7631 | 0.5392 | 0.1859 | 0.2198 | 1.0567 | 2.524 |

### TP53-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 4127 | 0.6859 | 0.0682 | 0.6483 | 0.3693 | 2.441 |
| CellFlow (inverse PCA) | 4127 | 0.5406 | 0.1251 | 0.4253 | 0.8641 | 2.831 |
| CRISP (Trainer, per-cell FM) | 4127 | 0.4852 | 0.1461 | 0.4925 | 1.0400 | 3.896 |
| chemCPA (Lightning, decoder mean) | 4127 | 0.4534 | 0.1707 | 0.3744 | 1.5387 | 3.252 |
| PRnet (SciPlex, Gaussian) | 4127 | 0.4558 | 0.1694 | 0.3823 | 0.8905 | 3.455 |
| Squidiff (pca, DDIM-50) | 4127 | 0.3576 | 0.2231 | 0.3461 | 1.3788 | 2.928 |
| CellOT (AE-50, official ICNN) | 4127 | 0.5593 | 0.1155 | 0.4728 | 0.9008 | 2.864 |
| scGen (official VAE) | 4127 | 0.5926 | 0.1082 | 0.4999 | 0.8675 | 2.890 |
| Naive Additive | 4127 | 0.6095 | 0.1075 | 0.6428 | 0.5628 | 3.201 |
| No-Change Control | 4127 | 0.5571 | 0.1469 | 0.0000 | 0.6927 | 3.395 |
| Drug-Blind 0.5x | 4127 | 0.5673 | 0.1908 | 0.2072 | 1.0799 | 2.621 |

### BRAF-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2483 | 0.6716 | 0.0613 | 0.6736 | 0.3470 | 2.282 |
| CellFlow (inverse PCA) | 2483 | 0.5256 | 0.1078 | 0.4569 | 0.7871 | 2.671 |
| CRISP (Trainer, per-cell FM) | 2483 | 0.4530 | 0.1511 | 0.4849 | 1.1759 | 3.668 |
| chemCPA (Lightning, decoder mean) | 2483 | 0.4522 | 0.1451 | 0.4051 | 1.3868 | 3.069 |
| PRnet (SciPlex, Gaussian) | 2483 | 0.4409 | 0.1479 | 0.4092 | 0.8186 | 3.326 |
| Squidiff (pca, DDIM-50) | 2483 | 0.3461 | 0.1971 | 0.3788 | 1.2786 | 2.767 |
| CellOT (AE-50, official ICNN) | 2483 | 0.5526 | 0.0944 | 0.5019 | 0.7928 | 2.700 |
| scGen (official VAE) | 2483 | 0.5612 | 0.0935 | 0.5076 | 0.8190 | 2.717 |
| Naive Additive | 2483 | 0.5817 | 0.0982 | 0.6606 | 0.5417 | 3.035 |
| No-Change Control | 2483 | 0.5203 | 0.1367 | 0.0000 | 0.6779 | 3.243 |
| Drug-Blind 0.5x | 2483 | 0.5640 | 0.1756 | 0.2560 | 1.0130 | 2.462 |

### BRAF-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 9275 | 0.6906 | 0.0578 | 0.6660 | 0.3364 | 2.332 |
| CellFlow (inverse PCA) | 9275 | 0.5453 | 0.1126 | 0.4290 | 0.7858 | 2.696 |
| CRISP (Trainer, per-cell FM) | 9275 | 0.4991 | 0.1293 | 0.4907 | 0.9656 | 3.745 |
| chemCPA (Lightning, decoder mean) | 9275 | 0.4591 | 0.1586 | 0.3487 | 1.4432 | 3.160 |
| PRnet (SciPlex, Gaussian) | 9275 | 0.4623 | 0.1574 | 0.3568 | 0.8509 | 3.323 |
| Squidiff (pca, DDIM-50) | 9275 | 0.3569 | 0.2104 | 0.3225 | 1.3208 | 2.798 |
| CellOT (AE-50, official ICNN) | 9275 | 0.5593 | 0.1056 | 0.4645 | 0.8344 | 2.760 |
| scGen (official VAE) | 9275 | 0.5756 | 0.1039 | 0.4758 | 0.8434 | 2.775 |
| Naive Additive | 9275 | 0.6126 | 0.0918 | 0.6668 | 0.5186 | 3.006 |
| No-Change Control | 9275 | 0.5499 | 0.1336 | 0.0000 | 0.6603 | 3.202 |
| Drug-Blind 0.5x | 9275 | 0.5451 | 0.1908 | 0.2045 | 1.0787 | 2.584 |

### PIK3CA-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2203 | 0.6523 | 0.0590 | 0.6489 | 0.3452 | 2.212 |
| CellFlow (inverse PCA) | 2203 | 0.5156 | 0.1015 | 0.4354 | 0.7533 | 2.557 |
| CRISP (Trainer, per-cell FM) | 2203 | 0.4364 | 0.1396 | 0.4581 | 1.1067 | 3.657 |
| chemCPA (Lightning, decoder mean) | 2203 | 0.4352 | 0.1388 | 0.3775 | 1.3258 | 2.931 |
| PRnet (SciPlex, Gaussian) | 2203 | 0.4213 | 0.1426 | 0.3772 | 0.8418 | 3.283 |
| Squidiff (pca, DDIM-50) | 2203 | 0.3263 | 0.1980 | 0.3484 | 1.3216 | 2.667 |
| CellOT (AE-50, official ICNN) | 2203 | 0.5319 | 0.0913 | 0.4794 | 0.7800 | 2.595 |
| scGen (official VAE) | 2203 | 0.5388 | 0.0926 | 0.4868 | 0.8177 | 2.623 |
| Naive Additive | 2203 | 0.5754 | 0.0897 | 0.6446 | 0.5234 | 2.891 |
| No-Change Control | 2203 | 0.5178 | 0.1249 | 0.0000 | 0.6512 | 3.079 |
| Drug-Blind 0.5x | 2203 | 0.5546 | 0.1670 | 0.2559 | 0.9957 | 2.373 |

### PIK3CA-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 9555 | 0.6945 | 0.0584 | 0.6719 | 0.3371 | 2.347 |
| CellFlow (inverse PCA) | 9555 | 0.5470 | 0.1139 | 0.4348 | 0.7936 | 2.721 |
| CRISP (Trainer, per-cell FM) | 9555 | 0.5016 | 0.1326 | 0.4967 | 0.9877 | 3.746 |
| chemCPA (Lightning, decoder mean) | 9555 | 0.4628 | 0.1597 | 0.3567 | 1.4556 | 3.189 |
| PRnet (SciPlex, Gaussian) | 9555 | 0.4662 | 0.1583 | 0.3657 | 0.8446 | 3.333 |
| Squidiff (pca, DDIM-50) | 9555 | 0.3612 | 0.2098 | 0.3312 | 1.3097 | 2.820 |
| CellOT (AE-50, official ICNN) | 9555 | 0.5638 | 0.1060 | 0.4708 | 0.8362 | 2.782 |
| scGen (official VAE) | 9555 | 0.5804 | 0.1038 | 0.4816 | 0.8430 | 2.795 |
| Naive Additive | 9555 | 0.6132 | 0.0940 | 0.6704 | 0.5235 | 3.040 |
| No-Change Control | 9555 | 0.5496 | 0.1364 | 0.0000 | 0.6670 | 3.241 |
| Drug-Blind 0.5x | 9555 | 0.5478 | 0.1923 | 0.2060 | 1.0808 | 2.601 |

### CDKN2A-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 5152 | 0.7027 | 0.0627 | 0.6735 | 0.3434 | 2.429 |
| CellFlow (inverse PCA) | 5152 | 0.5549 | 0.1201 | 0.4176 | 0.8098 | 2.810 |
| CRISP (Trainer, per-cell FM) | 5152 | 0.5131 | 0.1345 | 0.4904 | 0.9569 | 3.761 |
| chemCPA (Lightning, decoder mean) | 5152 | 0.4675 | 0.1694 | 0.3461 | 1.4860 | 3.290 |
| PRnet (SciPlex, Gaussian) | 5152 | 0.4753 | 0.1661 | 0.3571 | 0.8487 | 3.349 |
| Squidiff (pca, DDIM-50) | 5152 | 0.3731 | 0.2120 | 0.3140 | 1.2955 | 2.896 |
| CellOT (AE-50, official ICNN) | 5152 | 0.5725 | 0.1111 | 0.4596 | 0.8510 | 2.873 |
| scGen (official VAE) | 5152 | 0.5806 | 0.1144 | 0.4644 | 0.8830 | 2.902 |
| Naive Additive | 5152 | 0.6190 | 0.1000 | 0.6743 | 0.5321 | 3.133 |
| No-Change Control | 5152 | 0.5558 | 0.1444 | 0.0000 | 0.6789 | 3.336 |
| Drug-Blind 0.5x | 5152 | 0.5534 | 0.2015 | 0.2035 | 1.1082 | 2.695 |

### CDKN2A-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 6606 | 0.6741 | 0.0553 | 0.6631 | 0.3349 | 2.237 |
| CellFlow (inverse PCA) | 6606 | 0.5304 | 0.1050 | 0.4484 | 0.7675 | 2.598 |
| CRISP (Trainer, per-cell FM) | 6606 | 0.4708 | 0.1334 | 0.4887 | 1.0515 | 3.704 |
| chemCPA (Lightning, decoder mean) | 6606 | 0.4500 | 0.1452 | 0.3719 | 1.3886 | 3.024 |
| PRnet (SciPlex, Gaussian) | 6606 | 0.4442 | 0.1471 | 0.3763 | 0.8405 | 3.304 |
| Squidiff (pca, DDIM-50) | 6606 | 0.3402 | 0.2042 | 0.3503 | 1.3247 | 2.710 |
| CellOT (AE-50, official ICNN) | 6606 | 0.5464 | 0.0971 | 0.4824 | 0.8059 | 2.649 |
| scGen (official VAE) | 6606 | 0.5663 | 0.0917 | 0.4967 | 0.8033 | 2.654 |
| Naive Additive | 6606 | 0.5961 | 0.0878 | 0.6587 | 0.5167 | 2.919 |
| No-Change Control | 6606 | 0.5341 | 0.1263 | 0.0000 | 0.6524 | 3.113 |
| Drug-Blind 0.5x | 6606 | 0.5457 | 0.1768 | 0.2246 | 1.0310 | 2.451 |

### EGFR-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1102 | 0.6397 | 0.0762 | 0.5765 | 0.4203 | 2.379 |
| CellFlow (inverse PCA) | 1102 | 0.4760 | 0.1398 | 0.4282 | 0.9773 | 2.750 |
| CRISP (Trainer, per-cell FM) | 1102 | 0.4136 | 0.1757 | 0.4547 | 1.1966 | 3.783 |
| chemCPA (Lightning, decoder mean) | 1102 | 0.3930 | 0.1851 | 0.3699 | 1.6793 | 3.117 |
| PRnet (SciPlex, Gaussian) | 1102 | 0.3880 | 0.1883 | 0.3752 | 0.9893 | 3.381 |
| Squidiff (pca, DDIM-50) | 1102 | 0.3057 | 0.2485 | 0.3639 | 1.5322 | 2.887 |
| CellOT (AE-50, official ICNN) | 1102 | 0.5320 | 0.1181 | 0.4982 | 0.9600 | 2.801 |
| scGen (official VAE) | 1102 | 0.6223 | 0.0857 | 0.5750 | 0.7701 | 2.755 |
| Naive Additive | 1102 | 0.5824 | 0.1052 | 0.6067 | 0.5805 | 3.011 |
| No-Change Control | 1102 | 0.5351 | 0.1406 | 0.0000 | 0.7029 | 3.199 |
| Drug-Blind 0.5x | 1102 | 0.5712 | 0.1782 | 0.2562 | 1.0433 | 2.479 |

### EGFR-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 10656 | 0.6915 | 0.0567 | 0.6770 | 0.3302 | 2.316 |
| CellFlow (inverse PCA) | 10656 | 0.5479 | 0.1087 | 0.4356 | 0.7663 | 2.684 |
| CRISP (Trainer, per-cell FM) | 10656 | 0.4972 | 0.1296 | 0.4930 | 0.9907 | 3.723 |
| chemCPA (Lightning, decoder mean) | 10656 | 0.4643 | 0.1527 | 0.3597 | 1.4057 | 3.143 |
| PRnet (SciPlex, Gaussian) | 10656 | 0.4650 | 0.1520 | 0.3671 | 0.8290 | 3.318 |
| Squidiff (pca, DDIM-50) | 10656 | 0.3597 | 0.2034 | 0.3313 | 1.2891 | 2.782 |
| CellOT (AE-50, official ICNN) | 10656 | 0.5605 | 0.1017 | 0.4697 | 0.8118 | 2.742 |
| scGen (official VAE) | 10656 | 0.5674 | 0.1034 | 0.4730 | 0.8453 | 2.764 |
| Naive Additive | 10656 | 0.6085 | 0.0919 | 0.6716 | 0.5176 | 3.012 |
| No-Change Control | 10656 | 0.5445 | 0.1336 | 0.0000 | 0.6600 | 3.212 |
| Drug-Blind 0.5x | 10656 | 0.5468 | 0.1886 | 0.2112 | 1.0671 | 2.566 |

## 3. Per-Organ Breakdown

### Organ: `Bowel`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2480 | 0.6591 | 0.0541 | 0.6526 | 0.3347 |
| CellFlow (inverse PCA) | 2480 | 0.5250 | 0.0958 | 0.4401 | 0.7329 |
| CRISP (Trainer, per-cell FM) | 2480 | 0.4514 | 0.1395 | 0.4536 | 1.1439 |
| chemCPA (Lightning, decoder mean) | 2480 | 0.4579 | 0.1273 | 0.3727 | 1.2715 |
| PRnet (SciPlex, Gaussian) | 2480 | 0.4356 | 0.1341 | 0.3747 | 0.8130 |
| Squidiff (pca, DDIM-50) | 2480 | 0.3352 | 0.1942 | 0.3658 | 1.3091 |
| CellOT (AE-50, official ICNN) | 2480 | 0.5497 | 0.0855 | 0.4918 | 0.7436 |
| scGen (official VAE) | 2480 | 0.5549 | 0.0835 | 0.4958 | 0.7810 |
| Naive Additive | 2480 | 0.5858 | 0.0851 | 0.6470 | 0.5183 |
| No-Change Control | 2480 | 0.5277 | 0.1191 | 0.0000 | 0.6445 |
| Drug-Blind 0.5x | 2480 | 0.5509 | 0.1661 | 0.2383 | 0.9970 |

### Organ: `Breast`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 552 | 0.7176 | 0.0543 | 0.7254 | 0.3178 |
| CellFlow (inverse PCA) | 552 | 0.5427 | 0.1186 | 0.4382 | 0.8093 |
| CRISP (Trainer, per-cell FM) | 552 | 0.5340 | 0.1151 | 0.5408 | 0.9167 |
| chemCPA (Lightning, decoder mean) | 552 | 0.4768 | 0.1638 | 0.3678 | 1.4481 |
| PRnet (SciPlex, Gaussian) | 552 | 0.4780 | 0.1609 | 0.3614 | 0.8386 |
| Squidiff (pca, DDIM-50) | 552 | 0.3757 | 0.2049 | 0.3057 | 1.2656 |
| CellOT (AE-50, official ICNN) | 552 | 0.5509 | 0.1124 | 0.4499 | 0.8500 |
| scGen (official VAE) | 552 | 0.5543 | 0.1178 | 0.4630 | 0.9013 |
| Naive Additive | 552 | 0.6085 | 0.0988 | 0.7059 | 0.5239 |
| No-Change Control | 552 | 0.5322 | 0.1506 | 0.0000 | 0.6947 |
| Drug-Blind 0.5x | 552 | 0.5446 | 0.2147 | 0.2310 | 1.1670 |

### Organ: `CNS/Brain`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 675 | 0.7478 | 0.0625 | 0.6998 | 0.3451 |
| CellFlow (inverse PCA) | 675 | 0.6123 | 0.1304 | 0.4088 | 0.8393 |
| CRISP (Trainer, per-cell FM) | 675 | 0.5972 | 0.1273 | 0.5328 | 0.9613 |
| chemCPA (Lightning, decoder mean) | 675 | 0.5531 | 0.1705 | 0.3600 | 1.4745 |
| PRnet (SciPlex, Gaussian) | 675 | 0.5536 | 0.1681 | 0.3634 | 0.8410 |
| Squidiff (pca, DDIM-50) | 675 | 0.4496 | 0.2236 | 0.2622 | 1.2977 |
| CellOT (AE-50, official ICNN) | 675 | 0.6045 | 0.1319 | 0.4432 | 0.9167 |
| scGen (official VAE) | 675 | 0.6104 | 0.1334 | 0.4416 | 0.9497 |
| Naive Additive | 675 | 0.6590 | 0.1103 | 0.6783 | 0.5755 |
| No-Change Control | 675 | 0.6026 | 0.1596 | 0.0000 | 0.7281 |
| Drug-Blind 0.5x | 675 | 0.5367 | 0.2409 | 0.1255 | 1.2742 |

### Organ: `Esophagus/Stomach`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 547 | 0.7552 | 0.0545 | 0.6826 | 0.3241 |
| CellFlow (inverse PCA) | 547 | 0.5982 | 0.1203 | 0.3943 | 0.8528 |
| CRISP (Trainer, per-cell FM) | 547 | 0.5528 | 0.1413 | 0.4701 | 1.0214 |
| chemCPA (Lightning, decoder mean) | 547 | 0.5158 | 0.1661 | 0.3400 | 1.5970 |
| PRnet (SciPlex, Gaussian) | 547 | 0.5263 | 0.1601 | 0.3550 | 0.9064 |
| Squidiff (pca, DDIM-50) | 547 | 0.3674 | 0.2648 | 0.2865 | 1.5891 |
| CellOT (AE-50, official ICNN) | 547 | 0.5942 | 0.1211 | 0.4159 | 0.9455 |
| scGen (official VAE) | 547 | 0.6112 | 0.1138 | 0.4220 | 0.9481 |
| Naive Additive | 547 | 0.6871 | 0.0864 | 0.6695 | 0.4957 |
| No-Change Control | 547 | 0.6329 | 0.1227 | 0.0000 | 0.6290 |
| Drug-Blind 0.5x | 547 | 0.5656 | 0.2183 | 0.0855 | 1.2544 |

### Organ: `Liver`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 552 | 0.7077 | 0.0636 | 0.6734 | 0.3447 |
| CellFlow (inverse PCA) | 552 | 0.4932 | 0.1610 | 0.4334 | 1.0442 |
| CRISP (Trainer, per-cell FM) | 552 | 0.4547 | 0.1810 | 0.4982 | 1.1482 |
| chemCPA (Lightning, decoder mean) | 552 | 0.3910 | 0.2185 | 0.3518 | 1.8347 |
| PRnet (SciPlex, Gaussian) | 552 | 0.4024 | 0.2160 | 0.3649 | 1.0136 |
| Squidiff (pca, DDIM-50) | 552 | 0.3264 | 0.2648 | 0.3277 | 1.5082 |
| CellOT (AE-50, official ICNN) | 552 | 0.4779 | 0.1639 | 0.4369 | 1.1594 |
| scGen (official VAE) | 552 | 0.6454 | 0.0974 | 0.5326 | 0.7877 |
| Naive Additive | 552 | 0.6137 | 0.1072 | 0.6566 | 0.5402 |
| No-Change Control | 552 | 0.5496 | 0.1547 | 0.0000 | 0.6946 |
| Drug-Blind 0.5x | 552 | 0.5842 | 0.1985 | 0.2913 | 1.0862 |

### Organ: `Lung`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 3377 | 0.6792 | 0.0620 | 0.6594 | 0.3444 |
| CellFlow (inverse PCA) | 3377 | 0.5350 | 0.1153 | 0.4321 | 0.7869 |
| CRISP (Trainer, per-cell FM) | 3377 | 0.4811 | 0.1352 | 0.4945 | 0.9734 |
| chemCPA (Lightning, decoder mean) | 3377 | 0.4430 | 0.1639 | 0.3537 | 1.4575 |
| PRnet (SciPlex, Gaussian) | 3377 | 0.4479 | 0.1632 | 0.3617 | 0.8464 |
| Squidiff (pca, DDIM-50) | 3377 | 0.3482 | 0.2035 | 0.3560 | 1.2762 |
| CellOT (AE-50, official ICNN) | 3377 | 0.5663 | 0.1021 | 0.4885 | 0.8134 |
| scGen (official VAE) | 3377 | 0.5692 | 0.1078 | 0.4865 | 0.8501 |
| Naive Additive | 3377 | 0.6041 | 0.0944 | 0.6669 | 0.5171 |
| No-Change Control | 3377 | 0.5390 | 0.1370 | 0.0000 | 0.6608 |
| Drug-Blind 0.5x | 3377 | 0.5406 | 0.1883 | 0.2113 | 1.0534 |

### Organ: `Pancreas`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1933 | 0.7195 | 0.0580 | 0.6718 | 0.3297 |
| CellFlow (inverse PCA) | 1933 | 0.5863 | 0.1081 | 0.4270 | 0.7430 |
| CRISP (Trainer, per-cell FM) | 1933 | 0.5393 | 0.1229 | 0.4878 | 0.9623 |
| chemCPA (Lightning, decoder mean) | 1933 | 0.4849 | 0.1625 | 0.3231 | 1.4449 |
| PRnet (SciPlex, Gaussian) | 1933 | 0.4946 | 0.1590 | 0.3343 | 0.8230 |
| Squidiff (pca, DDIM-50) | 1933 | 0.3836 | 0.2095 | 0.2925 | 1.2916 |
| CellOT (AE-50, official ICNN) | 1933 | 0.5870 | 0.1044 | 0.4474 | 0.8123 |
| scGen (official VAE) | 1933 | 0.5995 | 0.1070 | 0.4528 | 0.8503 |
| Naive Additive | 1933 | 0.6367 | 0.0924 | 0.6855 | 0.5023 |
| No-Change Control | 1933 | 0.5696 | 0.1372 | 0.0000 | 0.6527 |
| Drug-Blind 0.5x | 1933 | 0.5550 | 0.2021 | 0.1842 | 1.1149 |

### Organ: `Skin`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1102 | 0.6602 | 0.0680 | 0.6822 | 0.3720 |
| CellFlow (inverse PCA) | 1102 | 0.5162 | 0.1161 | 0.4770 | 0.8266 |
| CRISP (Trainer, per-cell FM) | 1102 | 0.4782 | 0.1317 | 0.5280 | 0.9194 |
| chemCPA (Lightning, decoder mean) | 1102 | 0.4321 | 0.1589 | 0.4197 | 1.5300 |
| PRnet (SciPlex, Gaussian) | 1102 | 0.4434 | 0.1535 | 0.4397 | 0.8288 |
| Squidiff (pca, DDIM-50) | 1102 | 0.3484 | 0.1973 | 0.3777 | 1.2600 |
| CellOT (AE-50, official ICNN) | 1102 | 0.5571 | 0.0966 | 0.5084 | 0.8117 |
| scGen (official VAE) | 1102 | 0.5731 | 0.0970 | 0.5446 | 0.8078 |
| Naive Additive | 1102 | 0.5674 | 0.1097 | 0.6665 | 0.5923 |
| No-Change Control | 1102 | 0.5080 | 0.1517 | 0.0000 | 0.7305 |
| Drug-Blind 0.5x | 1102 | 0.5448 | 0.1791 | 0.2542 | 1.0124 |

### Organ: `Uterus`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 540 | 0.5966 | 0.0387 | 0.6232 | 0.3064 |
| CellFlow (inverse PCA) | 540 | 0.4434 | 0.0748 | 0.4429 | 0.6749 |
| CRISP (Trainer, per-cell FM) | 540 | 0.3507 | 0.1161 | 0.4535 | 0.9834 |
| chemCPA (Lightning, decoder mean) | 540 | 0.3730 | 0.1042 | 0.3857 | 1.1003 |
| PRnet (SciPlex, Gaussian) | 540 | 0.3661 | 0.1076 | 0.3772 | 0.8516 |
| Squidiff (pca, DDIM-50) | 540 | 0.2685 | 0.1755 | 0.2916 | 1.3103 |
| CellOT (AE-50, official ICNN) | 540 | 0.4330 | 0.0752 | 0.4519 | 0.7539 |
| scGen (official VAE) | 540 | 0.4352 | 0.0740 | 0.4580 | 0.7822 |
| Naive Additive | 540 | 0.5229 | 0.0572 | 0.6163 | 0.4676 |
| No-Change Control | 540 | 0.4674 | 0.0827 | 0.0000 | 0.5712 |
| Drug-Blind 0.5x | 540 | 0.5488 | 0.1110 | 0.3182 | 0.7952 |

## 4. Targeted-Therapy x Driver-Mutation Contexts

### MEK/ERK/RAF on KRAS-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 436 | 0.7059 | 0.0975 | 0.6731 | 0.4592 | 3.496 |
| CellFlow (inverse PCA) | 436 | 0.5674 | 0.1731 | 0.3567 | 0.9436 | 3.895 |
| CRISP (Trainer, per-cell FM) | 436 | 0.5348 | 0.1941 | 0.4736 | 1.2168 | 4.908 |
| chemCPA (Lightning, decoder mean) | 436 | 0.4435 | 0.2516 | 0.2312 | 1.8686 | 4.526 |
| PRnet (SciPlex, Gaussian) | 436 | 0.4425 | 0.2543 | 0.2327 | 1.0652 | 4.337 |
| Squidiff (pca, DDIM-50) | 436 | 0.3350 | 0.3140 | 0.2656 | 1.5986 | 3.995 |
| CellOT (AE-50, official ICNN) | 436 | 0.6094 | 0.1589 | 0.4312 | 0.9926 | 4.005 |
| scGen (official VAE) | 436 | 0.5940 | 0.1657 | 0.4081 | 1.0337 | 3.981 |
| Naive Additive | 436 | 0.6130 | 0.1469 | 0.6709 | 0.6542 | 4.252 |
| No-Change Control | 436 | 0.5225 | 0.2073 | 0.0000 | 0.8477 | 4.564 |
| Drug-Blind 0.5x | 436 | 0.4988 | 0.2652 | 0.1902 | 1.2893 | 3.804 |

### MEK/ERK/RAF on BRAF-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 171 | 0.6380 | 0.1145 | 0.6564 | 0.5153 | 3.515 |
| CellFlow (inverse PCA) | 171 | 0.5402 | 0.1710 | 0.3821 | 0.9626 | 3.733 |
| CRISP (Trainer, per-cell FM) | 171 | 0.5318 | 0.1756 | 0.5246 | 1.2098 | 4.641 |
| chemCPA (Lightning, decoder mean) | 171 | 0.4562 | 0.2240 | 0.2960 | 1.7565 | 4.213 |
| PRnet (SciPlex, Gaussian) | 171 | 0.4473 | 0.2320 | 0.3001 | 1.0099 | 4.280 |
| Squidiff (pca, DDIM-50) | 171 | 0.3479 | 0.2915 | 0.3207 | 1.5318 | 3.820 |
| CellOT (AE-50, official ICNN) | 171 | 0.6025 | 0.1402 | 0.4788 | 0.9207 | 3.777 |
| scGen (official VAE) | 171 | 0.5887 | 0.1459 | 0.4587 | 0.9748 | 3.766 |
| Naive Additive | 171 | 0.5460 | 0.1713 | 0.6250 | 0.7485 | 4.485 |
| No-Change Control | 171 | 0.4795 | 0.2234 | 0.0000 | 0.9177 | 4.821 |
| Drug-Blind 0.5x | 171 | 0.5209 | 0.2500 | 0.2589 | 1.2320 | 3.491 |

### PI3K/AKT/mTOR on PIK3CA-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 101 | 0.7442 | 0.0873 | 0.6548 | 0.4289 | 3.148 |
| CellFlow (inverse PCA) | 101 | 0.6188 | 0.1641 | 0.4136 | 0.9110 | 3.619 |
| CRISP (Trainer, per-cell FM) | 101 | 0.5587 | 0.2130 | 0.4887 | 1.3025 | 4.632 |
| chemCPA (Lightning, decoder mean) | 101 | 0.5154 | 0.2309 | 0.3113 | 1.6998 | 4.086 |
| PRnet (SciPlex, Gaussian) | 101 | 0.5010 | 0.2398 | 0.3083 | 1.0267 | 4.220 |
| Squidiff (pca, DDIM-50) | 101 | 0.4110 | 0.2949 | 0.3284 | 1.5356 | 3.690 |
| CellOT (AE-50, official ICNN) | 101 | 0.6284 | 0.1573 | 0.5078 | 0.9488 | 3.651 |
| scGen (official VAE) | 101 | 0.6345 | 0.1559 | 0.4928 | 0.9809 | 3.623 |
| Naive Additive | 101 | 0.6503 | 0.1275 | 0.6251 | 0.6250 | 3.923 |
| No-Change Control | 101 | 0.5845 | 0.1703 | 0.0000 | 0.7711 | 4.143 |
| Drug-Blind 0.5x | 101 | 0.5642 | 0.2806 | 0.2352 | 1.3598 | 3.387 |

### EGFR/HER2 on EGFR-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 36 | 0.5979 | 0.0830 | 0.5448 | 0.4272 | 2.703 |
| CellFlow (inverse PCA) | 36 | 0.4385 | 0.1582 | 0.3951 | 1.0250 | 3.303 |
| CRISP (Trainer, per-cell FM) | 36 | 0.3611 | 0.2029 | 0.4435 | 1.2645 | 4.251 |
| chemCPA (Lightning, decoder mean) | 36 | 0.3496 | 0.1999 | 0.3539 | 1.7150 | 3.643 |
| PRnet (SciPlex, Gaussian) | 36 | 0.3339 | 0.2098 | 0.3566 | 1.0119 | 3.853 |
| Squidiff (pca, DDIM-50) | 36 | 0.2464 | 0.2906 | 0.3221 | 1.6462 | 3.434 |
| CellOT (AE-50, official ICNN) | 36 | 0.5234 | 0.1286 | 0.5051 | 0.9953 | 3.319 |
| scGen (official VAE) | 36 | 0.6017 | 0.0872 | 0.5669 | 0.7784 | 3.170 |
| Naive Additive | 36 | 0.5569 | 0.1098 | 0.5727 | 0.5691 | 3.337 |
| No-Change Control | 36 | 0.5221 | 0.1343 | 0.0000 | 0.6596 | 3.523 |
| Drug-Blind 0.5x | 36 | 0.5253 | 0.1761 | 0.2197 | 1.0417 | 2.914 |

### CDK/CellCycle on CDKN2A-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 55 | 0.7540 | 0.0924 | 0.6253 | 0.4395 | 3.509 |
| CellFlow (inverse PCA) | 55 | 0.6264 | 0.1604 | 0.2788 | 0.9545 | 3.806 |
| CRISP (Trainer, per-cell FM) | 55 | 0.6252 | 0.1565 | 0.4631 | 1.0780 | 4.560 |
| chemCPA (Lightning, decoder mean) | 55 | 0.5554 | 0.1992 | 0.2324 | 1.6579 | 4.318 |
| PRnet (SciPlex, Gaussian) | 55 | 0.5657 | 0.1936 | 0.2567 | 0.9072 | 4.190 |
| Squidiff (pca, DDIM-50) | 55 | 0.4650 | 0.2528 | 0.2398 | 1.4106 | 3.814 |
| CellOT (AE-50, official ICNN) | 55 | 0.6829 | 0.1359 | 0.4280 | 0.9336 | 3.873 |
| scGen (official VAE) | 55 | 0.6753 | 0.1494 | 0.4135 | 1.0011 | 3.942 |
| Naive Additive | 55 | 0.6713 | 0.1340 | 0.6268 | 0.6255 | 4.398 |
| No-Change Control | 55 | 0.6046 | 0.1716 | 0.0000 | 0.7464 | 4.583 |
| Drug-Blind 0.5x | 55 | 0.5170 | 0.2624 | 0.0284 | 1.4184 | 3.632 |

### HDAC/DNA-Damage on TP53-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 311 | 0.5904 | 0.1148 | 0.6551 | 0.5075 | 2.974 |
| CellFlow (inverse PCA) | 311 | 0.4824 | 0.1363 | 0.5335 | 0.8973 | 3.229 |
| CRISP (Trainer, per-cell FM) | 311 | 0.4603 | 0.1325 | 0.6055 | 1.0268 | 3.997 |
| chemCPA (Lightning, decoder mean) | 311 | 0.4253 | 0.1570 | 0.5183 | 1.4946 | 3.611 |
| PRnet (SciPlex, Gaussian) | 311 | 0.4305 | 0.1542 | 0.5315 | 0.7951 | 3.666 |
| Squidiff (pca, DDIM-50) | 311 | 0.3428 | 0.2052 | 0.4607 | 1.2834 | 3.239 |
| CellOT (AE-50, official ICNN) | 311 | 0.5138 | 0.1158 | 0.5883 | 0.9020 | 3.236 |
| scGen (official VAE) | 311 | 0.5276 | 0.1377 | 0.5967 | 0.9537 | 3.427 |
| Naive Additive | 311 | 0.5067 | 0.2115 | 0.6535 | 0.8218 | 4.061 |
| No-Change Control | 311 | 0.4574 | 0.2709 | 0.0000 | 0.9871 | 4.355 |
| Drug-Blind 0.5x | 311 | 0.5210 | 0.1915 | 0.3570 | 1.0455 | 3.003 |

### HDAC/DNA-Damage on TP53-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 582 | 0.6531 | 0.0781 | 0.6839 | 0.4018 | 2.641 |
| CellFlow (inverse PCA) | 582 | 0.5397 | 0.1101 | 0.5342 | 0.7612 | 2.927 |
| CRISP (Trainer, per-cell FM) | 582 | 0.5251 | 0.1119 | 0.5968 | 0.9557 | 3.774 |
| chemCPA (Lightning, decoder mean) | 582 | 0.4621 | 0.1426 | 0.4682 | 1.3689 | 3.378 |
| PRnet (SciPlex, Gaussian) | 582 | 0.4737 | 0.1357 | 0.4879 | 0.7447 | 3.508 |
| Squidiff (pca, DDIM-50) | 582 | 0.3457 | 0.1953 | 0.4220 | 1.2393 | 2.993 |
| CellOT (AE-50, official ICNN) | 582 | 0.5696 | 0.0950 | 0.5747 | 0.7932 | 3.005 |
| scGen (official VAE) | 582 | 0.5660 | 0.1038 | 0.5696 | 0.8465 | 3.045 |
| Naive Additive | 582 | 0.5476 | 0.1500 | 0.6849 | 0.6682 | 3.510 |
| No-Change Control | 582 | 0.4807 | 0.2105 | 0.0000 | 0.8534 | 3.803 |
| Drug-Blind 0.5x | 582 | 0.5330 | 0.1829 | 0.3274 | 1.0380 | 2.825 |
