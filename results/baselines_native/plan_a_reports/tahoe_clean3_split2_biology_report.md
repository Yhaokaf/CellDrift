# Plan A Biological Stratification: `tahoe_clean3:split2` (seed=1327)

## 1. Fine-MOA Stratification (CellDrift v2 vs Best Learned Baseline)

| MOA (Fine) | Groups | CD R²_de50 | BestBase R² | ΔR² | CD MSE | BestBase MSE | CD PrΔ | BestBase PrΔ | ΔPrΔ | Naive PrΔ | BestBase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DNA synthesis/repair inhibitor | 135 | 0.6743 | 0.5428 | +0.1315 | 0.0743 | 0.1138 | 0.6724 | 0.5380 | +0.1344 | 0.6821 | cellflow |
| Other MAPK inhibitor | 99 | 0.7665 | 0.6175 | +0.1489 | 0.0679 | 0.1551 | 0.6825 | 0.4430 | +0.2395 | 0.6795 | cellflow |
| Cyclooxygenase inhibitor | 90 | 0.7586 | 0.5827 | +0.1759 | 0.0277 | 0.0806 | 0.6443 | 0.4529 | +0.1914 | 0.6620 | cellflow |
| Other TK inhibitor | 90 | 0.7759 | 0.6137 | +0.1622 | 0.0490 | 0.1182 | 0.6232 | 0.4262 | +0.1970 | 0.6795 | cellflow |
| EGFR/ERBB inhibitor | 81 | 0.7226 | 0.5957 | +0.1270 | 0.0616 | 0.1279 | 0.6471 | 0.4582 | +0.1888 | 0.6574 | cellflow |
| Multi-TK inhibitor | 63 | 0.6689 | 0.5503 | +0.1185 | 0.0615 | 0.0905 | 0.6772 | 0.5900 | +0.0872 | 0.6854 | cellflow |
| MTOR inhibitor | 60 | 0.7117 | 0.5925 | +0.1192 | 0.0711 | 0.1545 | 0.6795 | 0.5066 | +0.1729 | 0.6747 | cellflow |
| Adrenoceptor agonist | 54 | 0.7167 | 0.5776 | +0.1391 | 0.0423 | 0.0920 | 0.7002 | 0.4893 | +0.2109 | 0.7006 | cellflow |
| PI3K/AKT inhibitor | 54 | 0.7366 | 0.5733 | +0.1633 | 0.1478 | 0.2801 | 0.6948 | 0.5438 | +0.1510 | 0.6671 | crisp |
| JAK/STAT inhibitor | 54 | 0.5839 | 0.4264 | +0.1575 | 0.0602 | 0.1171 | 0.7068 | 0.5427 | +0.1641 | 0.7011 | cellflow |
| MEK inhibitor | 45 | 0.6604 | 0.5880 | +0.0724 | 0.1338 | 0.1660 | 0.7246 | 0.7230 | +0.0016 | 0.7435 | crisp |
| Protein synthesis inhibitor | 45 | 0.6641 | 0.6422 | +0.0219 | 0.1705 | 0.1130 | 0.6826 | 0.6077 | +0.0749 | 0.6675 | crisp |
| Microtubule inhibitor | 45 | 0.7919 | 0.6764 | +0.1155 | 0.0668 | 0.1275 | 0.7195 | 0.6192 | +0.1003 | 0.7102 | cellflow |
| GSK3 inhibitor | 36 | 0.6656 | 0.4700 | +0.1956 | 0.0370 | 0.1114 | 0.5860 | 0.3300 | +0.2559 | 0.6268 | cellflow |
| Glucocorticoid receptor agonist | 36 | 0.7462 | 0.6184 | +0.1277 | 0.1090 | 0.2020 | 0.7214 | 0.5906 | +0.1309 | 0.7042 | crisp |
| HDAC inhibitor | 36 | 0.7048 | 0.6746 | +0.0302 | 0.1454 | 0.1583 | 0.8122 | 0.6689 | +0.1433 | 0.8133 | crisp |
| Retinoic receptor agonist | 27 | 0.7208 | 0.5742 | +0.1465 | 0.0439 | 0.0989 | 0.6400 | 0.4515 | +0.1886 | 0.6921 | cellflow |
| Androgen receptor antagonist | 27 | 0.7075 | 0.4979 | +0.2095 | 0.0207 | 0.0829 | 0.6955 | 0.2712 | +0.4243 | 0.7264 | cellflow |
| RAF inhibitor | 27 | 0.7395 | 0.6002 | +0.1393 | 0.1301 | 0.2451 | 0.6137 | 0.4555 | +0.1582 | 0.6337 | cellflow |
| Proteasome inhibitor | 27 | 0.8052 | 0.7734 | +0.0319 | 0.1523 | 0.1445 | 0.8399 | 0.8050 | +0.0350 | 0.8504 | crisp |
| CDK inhibitor | 27 | 0.7093 | 0.6113 | +0.0981 | 0.0831 | 0.1503 | 0.6455 | 0.5298 | +0.1157 | 0.6484 | crisp |
| RAS inhibitor | 22 | 0.8570 | 0.7826 | +0.0744 | 0.1554 | 0.2433 | 0.7923 | 0.7120 | +0.0803 | 0.7360 | crisp |

## 2. Driver-Mutation Stratification (Mutant vs Wild-Type OOD Cell Lines)

### KRAS-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1658 | 0.7234 | 0.0567 | 0.6677 | 0.3249 | 2.306 |
| CellFlow (inverse PCA) | 1658 | 0.5835 | 0.1099 | 0.4090 | 0.7519 | 2.726 |
| CRISP (Trainer, per-cell FM) | 1658 | 0.5414 | 0.1249 | 0.4714 | 0.9616 | 3.726 |
| chemCPA (Lightning, decoder mean) | 1658 | 0.4818 | 0.1652 | 0.3000 | 1.4479 | 3.255 |
| PRnet (SciPlex, Gaussian) | 1658 | 0.4908 | 0.1611 | 0.3135 | 0.8352 | 3.210 |
| Squidiff (pca, DDIM-50) | 1658 | 0.3836 | 0.2121 | 0.2679 | 1.3061 | 2.848 |
| Naive Additive | 1658 | 0.6505 | 0.0850 | 0.6932 | 0.4788 | 2.905 |
| No-Change Control | 1658 | 0.5808 | 0.1292 | 0.0000 | 0.6325 | 3.102 |
| Drug-Blind 0.5x | 1658 | 0.5523 | 0.2040 | 0.1651 | 1.1361 | 2.676 |

### KRAS-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 827 | 0.7037 | 0.0643 | 0.6810 | 0.3494 | 2.587 |
| CellFlow (inverse PCA) | 827 | 0.5297 | 0.1398 | 0.4674 | 0.9263 | 3.119 |
| CRISP (Trainer, per-cell FM) | 827 | 0.4786 | 0.1576 | 0.5278 | 1.0878 | 3.885 |
| chemCPA (Lightning, decoder mean) | 827 | 0.4284 | 0.1945 | 0.3886 | 1.6989 | 3.636 |
| PRnet (SciPlex, Gaussian) | 827 | 0.4408 | 0.1927 | 0.3963 | 0.9257 | 3.559 |
| Squidiff (pca, DDIM-50) | 827 | 0.3455 | 0.2413 | 0.3654 | 1.4069 | 3.204 |
| Naive Additive | 827 | 0.5938 | 0.1170 | 0.6508 | 0.5747 | 3.443 |
| No-Change Control | 827 | 0.5339 | 0.1650 | 0.0000 | 0.7213 | 3.661 |
| Drug-Blind 0.5x | 827 | 0.5799 | 0.1957 | 0.2941 | 1.0532 | 2.969 |

### TP53-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1660 | 0.7482 | 0.0549 | 0.6962 | 0.3086 | 2.320 |
| CellFlow (inverse PCA) | 1660 | 0.5989 | 0.1137 | 0.4061 | 0.7586 | 2.793 |
| CRISP (Trainer, per-cell FM) | 1660 | 0.5619 | 0.1264 | 0.4695 | 0.9567 | 3.766 |
| chemCPA (Lightning, decoder mean) | 1660 | 0.4938 | 0.1740 | 0.2852 | 1.4819 | 3.343 |
| PRnet (SciPlex, Gaussian) | 1660 | 0.5050 | 0.1691 | 0.3014 | 0.8415 | 3.246 |
| Squidiff (pca, DDIM-50) | 1660 | 0.3963 | 0.2154 | 0.2681 | 1.2919 | 2.901 |
| Naive Additive | 1660 | 0.6677 | 0.0865 | 0.7060 | 0.4668 | 2.871 |
| No-Change Control | 1660 | 0.5936 | 0.1355 | 0.0000 | 0.6333 | 3.069 |
| Drug-Blind 0.5x | 1660 | 0.5542 | 0.2159 | 0.1617 | 1.1765 | 2.766 |

### TP53-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 825 | 0.6539 | 0.0679 | 0.6238 | 0.3823 | 2.559 |
| CellFlow (inverse PCA) | 825 | 0.4986 | 0.1322 | 0.4733 | 0.9131 | 2.986 |
| CRISP (Trainer, per-cell FM) | 825 | 0.4372 | 0.1546 | 0.5317 | 1.0981 | 3.805 |
| chemCPA (Lightning, decoder mean) | 825 | 0.4043 | 0.1769 | 0.4185 | 1.6312 | 3.460 |
| PRnet (SciPlex, Gaussian) | 825 | 0.4121 | 0.1767 | 0.4209 | 0.9133 | 3.487 |
| Squidiff (pca, DDIM-50) | 825 | 0.3198 | 0.2347 | 0.3652 | 1.4358 | 3.098 |
| Naive Additive | 825 | 0.5589 | 0.1141 | 0.6250 | 0.5990 | 3.512 |
| No-Change Control | 825 | 0.5080 | 0.1524 | 0.0000 | 0.7199 | 3.729 |
| Drug-Blind 0.5x | 825 | 0.5761 | 0.1717 | 0.3013 | 0.9717 | 2.790 |

### BRAF-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2485 | 0.7169 | 0.0592 | 0.6721 | 0.3330 | 2.399 |
| CellFlow (inverse PCA) | 2485 | 0.5656 | 0.1198 | 0.4284 | 0.8099 | 2.857 |
| CRISP (Trainer, per-cell FM) | 2485 | 0.5205 | 0.1358 | 0.4901 | 1.0036 | 3.779 |
| chemCPA (Lightning, decoder mean) | 2485 | 0.4641 | 0.1750 | 0.3295 | 1.5315 | 3.381 |
| PRnet (SciPlex, Gaussian) | 2485 | 0.4741 | 0.1716 | 0.3411 | 0.8653 | 3.326 |
| Squidiff (pca, DDIM-50) | 2485 | 0.3709 | 0.2218 | 0.3004 | 1.3397 | 2.966 |
| Naive Additive | 2485 | 0.6316 | 0.0957 | 0.6791 | 0.5107 | 3.084 |
| No-Change Control | 2485 | 0.5652 | 0.1411 | 0.0000 | 0.6620 | 3.288 |
| Drug-Blind 0.5x | 2485 | 0.5615 | 0.2013 | 0.2080 | 1.1085 | 2.774 |

### PIK3CA-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2485 | 0.7169 | 0.0592 | 0.6721 | 0.3330 | 2.399 |
| CellFlow (inverse PCA) | 2485 | 0.5656 | 0.1198 | 0.4284 | 0.8099 | 2.857 |
| CRISP (Trainer, per-cell FM) | 2485 | 0.5205 | 0.1358 | 0.4901 | 1.0036 | 3.779 |
| chemCPA (Lightning, decoder mean) | 2485 | 0.4641 | 0.1750 | 0.3295 | 1.5315 | 3.381 |
| PRnet (SciPlex, Gaussian) | 2485 | 0.4741 | 0.1716 | 0.3411 | 0.8653 | 3.326 |
| Squidiff (pca, DDIM-50) | 2485 | 0.3709 | 0.2218 | 0.3004 | 1.3397 | 2.966 |
| Naive Additive | 2485 | 0.6316 | 0.0957 | 0.6791 | 0.5107 | 3.084 |
| No-Change Control | 2485 | 0.5652 | 0.1411 | 0.0000 | 0.6620 | 3.288 |
| Drug-Blind 0.5x | 2485 | 0.5615 | 0.2013 | 0.2080 | 1.1085 | 2.774 |

### CDKN2A-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1381 | 0.7286 | 0.0564 | 0.6601 | 0.3253 | 2.262 |
| CellFlow (inverse PCA) | 1381 | 0.5886 | 0.1100 | 0.4008 | 0.7596 | 2.676 |
| CRISP (Trainer, per-cell FM) | 1381 | 0.5396 | 0.1297 | 0.4583 | 0.9502 | 3.752 |
| chemCPA (Lightning, decoder mean) | 1381 | 0.4886 | 0.1662 | 0.3036 | 1.4489 | 3.188 |
| PRnet (SciPlex, Gaussian) | 1381 | 0.4958 | 0.1621 | 0.3156 | 0.8501 | 3.224 |
| Squidiff (pca, DDIM-50) | 1381 | 0.3825 | 0.2192 | 0.2594 | 1.3425 | 2.799 |
| Naive Additive | 1381 | 0.6608 | 0.0834 | 0.6869 | 0.4741 | 2.833 |
| No-Change Control | 1381 | 0.5947 | 0.1263 | 0.0000 | 0.6258 | 3.031 |
| Drug-Blind 0.5x | 1381 | 0.5628 | 0.2057 | 0.1668 | 1.1562 | 2.622 |

### CDKN2A-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1104 | 0.7022 | 0.0627 | 0.6871 | 0.3427 | 2.572 |
| CellFlow (inverse PCA) | 1104 | 0.5368 | 0.1321 | 0.4630 | 0.8729 | 3.083 |
| CRISP (Trainer, per-cell FM) | 1104 | 0.4966 | 0.1433 | 0.5300 | 1.0704 | 3.811 |
| chemCPA (Lightning, decoder mean) | 1104 | 0.4333 | 0.1860 | 0.3618 | 1.6347 | 3.624 |
| PRnet (SciPlex, Gaussian) | 1104 | 0.4470 | 0.1836 | 0.3729 | 0.8844 | 3.454 |
| Squidiff (pca, DDIM-50) | 1104 | 0.3564 | 0.2250 | 0.3516 | 1.3362 | 3.175 |
| Naive Additive | 1104 | 0.5951 | 0.1110 | 0.6694 | 0.5565 | 3.399 |
| No-Change Control | 1104 | 0.5283 | 0.1596 | 0.0000 | 0.7074 | 3.611 |
| Drug-Blind 0.5x | 1104 | 0.5598 | 0.1957 | 0.2596 | 1.0488 | 2.964 |

### EGFR-Mut

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 275 | 0.6709 | 0.0808 | 0.5776 | 0.4188 | 2.529 |
| CellFlow (inverse PCA) | 275 | 0.3993 | 0.2156 | 0.4151 | 1.3496 | 3.118 |
| CRISP (Trainer, per-cell FM) | 275 | 0.3109 | 0.2668 | 0.4558 | 1.5859 | 3.956 |
| chemCPA (Lightning, decoder mean) | 275 | 0.2898 | 0.2738 | 0.3910 | 2.2344 | 3.516 |
| PRnet (SciPlex, Gaussian) | 275 | 0.2869 | 0.2799 | 0.3858 | 1.2989 | 3.736 |
| Squidiff (pca, DDIM-50) | 275 | 0.2341 | 0.3464 | 0.3303 | 1.9140 | 3.221 |
| Naive Additive | 275 | 0.6025 | 0.1186 | 0.6027 | 0.5922 | 3.225 |
| No-Change Control | 275 | 0.5571 | 0.1547 | 0.0000 | 0.7120 | 3.450 |
| Drug-Blind 0.5x | 275 | 0.6375 | 0.1787 | 0.3327 | 1.0314 | 2.786 |

### EGFR-WT

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ | CovFrob ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 2210 | 0.7226 | 0.0565 | 0.6839 | 0.3224 | 2.383 |
| CellFlow (inverse PCA) | 2210 | 0.5863 | 0.1079 | 0.4301 | 0.7428 | 2.824 |
| CRISP (Trainer, per-cell FM) | 2210 | 0.5466 | 0.1195 | 0.4944 | 0.9312 | 3.757 |
| chemCPA (Lightning, decoder mean) | 2210 | 0.4858 | 0.1627 | 0.3218 | 1.4440 | 3.365 |
| PRnet (SciPlex, Gaussian) | 2210 | 0.4974 | 0.1582 | 0.3355 | 0.8114 | 3.275 |
| Squidiff (pca, DDIM-50) | 2210 | 0.3879 | 0.2063 | 0.2966 | 1.2682 | 2.934 |
| Naive Additive | 2210 | 0.6352 | 0.0928 | 0.6886 | 0.5005 | 3.066 |
| No-Change Control | 2210 | 0.5662 | 0.1394 | 0.0000 | 0.6558 | 3.268 |
| Drug-Blind 0.5x | 2210 | 0.5520 | 0.2041 | 0.1925 | 1.1181 | 2.772 |

## 3. Per-Organ Breakdown

### Organ: `Liver`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 552 | 0.7077 | 0.0636 | 0.6734 | 0.3447 |
| CellFlow (inverse PCA) | 552 | 0.4932 | 0.1610 | 0.4334 | 1.0442 |
| CRISP (Trainer, per-cell FM) | 552 | 0.4547 | 0.1810 | 0.4982 | 1.1482 |
| chemCPA (Lightning, decoder mean) | 552 | 0.3910 | 0.2185 | 0.3518 | 1.8347 |
| PRnet (SciPlex, Gaussian) | 552 | 0.4024 | 0.2160 | 0.3649 | 1.0136 |
| Squidiff (pca, DDIM-50) | 552 | 0.3264 | 0.2648 | 0.3277 | 1.5082 |
| Naive Additive | 552 | 0.6137 | 0.1072 | 0.6566 | 0.5402 |
| No-Change Control | 552 | 0.5496 | 0.1547 | 0.0000 | 0.6946 |
| Drug-Blind 0.5x | 552 | 0.5842 | 0.1985 | 0.2913 | 1.0862 |

### Organ: `Pancreas`

| Method | Groups | R²_de50 ↑ | MSE_de ↓ | PrΔ_de50 ↑ | Energy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| CellDrift (Full) | 1933 | 0.7195 | 0.0580 | 0.6718 | 0.3297 |
| CellFlow (inverse PCA) | 1933 | 0.5863 | 0.1081 | 0.4270 | 0.7430 |
| CRISP (Trainer, per-cell FM) | 1933 | 0.5393 | 0.1229 | 0.4878 | 0.9623 |
| chemCPA (Lightning, decoder mean) | 1933 | 0.4849 | 0.1625 | 0.3231 | 1.4449 |
| PRnet (SciPlex, Gaussian) | 1933 | 0.4946 | 0.1590 | 0.3343 | 0.8230 |
| Squidiff (pca, DDIM-50) | 1933 | 0.3836 | 0.2095 | 0.2925 | 1.2916 |
| Naive Additive | 1933 | 0.6367 | 0.0924 | 0.6855 | 0.5023 |
| No-Change Control | 1933 | 0.5696 | 0.1372 | 0.0000 | 0.6527 |
| Drug-Blind 0.5x | 1933 | 0.5550 | 0.2021 | 0.1842 | 1.1149 |
