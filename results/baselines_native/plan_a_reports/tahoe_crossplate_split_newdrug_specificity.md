# Plan A Unseen-Drug Chemical Specificity & Mode-Collapse Audit (`tahoe_crossplate:split_newdrug`)

## Gene Set: `Top500-PertGenes` (P6 & P14 Mean)

### All 92 Unseen Drugs

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.306 | 0.306 | 19.81% | 37.85% | 0.2981 | 0.1709 |
| Drug-Blind Cell-Line Mean | 0.306 | 1.000 | 1.11% | 5.57% | 0.0564 | 0.0000 |
| CellDrift v2 (Full) | 0.306 | 0.537 | 3.40% | 8.45% | 0.0829 | 0.0341 |
| CellFlow (inverse PCA) | 0.306 | 0.913 | 2.48% | 7.61% | 0.0730 | 0.0328 |
| CRISP (per-cell FM) | 0.306 | 0.653 | 3.84% | 8.92% | 0.0879 | 0.0519 |
| chemCPA (Lightning) | 0.306 | 1.000 | 1.29% | 5.30% | 0.0564 | -0.0013 |
| PRnet (SciPlex, Gaussian) | 0.306 | 0.971 | 1.96% | 7.05% | 0.0677 | 0.0078 |
| Squidiff (PCA DDIM-50) | 0.306 | 0.994 | 3.69% | 9.27% | 0.0857 | 0.0229 |

### Shared Scaffold (29)

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.323 | 0.323 | 31.15% | 59.54% | 0.4526 | 0.2228 |
| Drug-Blind Cell-Line Mean | 0.322 | 1.000 | 3.49% | 17.45% | 0.1378 | 0.0000 |
| CellDrift v2 (Full) | 0.322 | 0.441 | 10.69% | 27.08% | 0.2124 | 0.0768 |
| CellFlow (inverse PCA) | 0.322 | 0.887 | 8.50% | 26.11% | 0.1998 | 0.1055 |
| CRISP (per-cell FM) | 0.322 | 0.564 | 12.48% | 26.61% | 0.2235 | 0.1129 |
| chemCPA (Lightning) | 0.322 | 1.000 | 2.97% | 15.70% | 0.1285 | -0.0054 |
| PRnet (SciPlex, Gaussian) | 0.322 | 0.969 | 6.68% | 22.90% | 0.1803 | 0.0290 |
| Squidiff (PCA DDIM-50) | 0.322 | 0.993 | 11.88% | 29.18% | 0.2289 | 0.0791 |

### Novel Scaffold (60)

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.299 | 0.299 | 21.88% | 44.70% | 0.3392 | 0.1576 |
| Drug-Blind Cell-Line Mean | 0.298 | 1.000 | 1.69% | 8.45% | 0.0788 | 0.0000 |
| CellDrift v2 (Full) | 0.298 | 0.593 | 1.74% | 8.92% | 0.0825 | 0.0163 |
| CellFlow (inverse PCA) | 0.298 | 0.922 | 1.51% | 8.95% | 0.0804 | 0.0158 |
| CRISP (per-cell FM) | 0.298 | 0.692 | 1.90% | 9.64% | 0.0869 | 0.0243 |
| chemCPA (Lightning) | 0.298 | 1.000 | 1.81% | 8.47% | 0.0794 | -0.0000 |
| PRnet (SciPlex, Gaussian) | 0.298 | 0.972 | 1.51% | 8.17% | 0.0767 | -0.0009 |
| Squidiff (PCA DDIM-50) | 0.298 | 0.995 | 2.31% | 9.79% | 0.0878 | 0.0032 |

## Gene Set: `All-5000-HVGs` (P6 & P14 Mean)

### All 92 Unseen Drugs

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.296 | 0.296 | 19.97% | 38.16% | 0.2993 | 0.1579 |
| Drug-Blind Cell-Line Mean | 0.297 | 1.000 | 1.11% | 5.57% | 0.0564 | 0.0000 |
| CellDrift v2 (Full) | 0.297 | 0.583 | 3.47% | 8.62% | 0.0833 | 0.0301 |
| CellFlow (inverse PCA) | 0.297 | 0.937 | 2.52% | 7.74% | 0.0734 | 0.0310 |
| CRISP (per-cell FM) | 0.297 | 0.655 | 3.97% | 9.36% | 0.0904 | 0.0537 |
| chemCPA (Lightning) | 0.297 | 1.000 | 1.23% | 5.17% | 0.0556 | -0.0049 |
| PRnet (SciPlex, Gaussian) | 0.297 | 0.971 | 2.05% | 7.08% | 0.0684 | 0.0066 |
| Squidiff (PCA DDIM-50) | 0.297 | 0.995 | 3.56% | 9.07% | 0.0850 | 0.0241 |

### Shared Scaffold (29)

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.315 | 0.315 | 31.34% | 59.24% | 0.4511 | 0.2044 |
| Drug-Blind Cell-Line Mean | 0.314 | 1.000 | 3.49% | 17.45% | 0.1378 | 0.0000 |
| CellDrift v2 (Full) | 0.314 | 0.498 | 11.35% | 27.41% | 0.2183 | 0.0759 |
| CellFlow (inverse PCA) | 0.314 | 0.915 | 8.65% | 26.78% | 0.2015 | 0.1023 |
| CRISP (per-cell FM) | 0.314 | 0.566 | 12.78% | 27.54% | 0.2275 | 0.1121 |
| chemCPA (Lightning) | 0.314 | 1.000 | 3.23% | 15.33% | 0.1300 | -0.0082 |
| PRnet (SciPlex, Gaussian) | 0.314 | 0.969 | 6.68% | 22.41% | 0.1806 | 0.0273 |
| Squidiff (PCA DDIM-50) | 0.314 | 0.994 | 11.95% | 29.47% | 0.2311 | 0.0800 |

### Novel Scaffold (60)

| Method | GT Drug-Cos | Pred Drug-Cos (≈1 = Collapse!) | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug-Spec Dev PCC ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Experimental Replicate (P6<->P14 Ceiling) | 0.289 | 0.289 | 21.92% | 45.23% | 0.3386 | 0.1469 |
| Drug-Blind Cell-Line Mean | 0.287 | 1.000 | 1.69% | 8.45% | 0.0788 | 0.0000 |
| CellDrift v2 (Full) | 0.287 | 0.632 | 1.87% | 8.86% | 0.0830 | 0.0105 |
| CellFlow (inverse PCA) | 0.287 | 0.944 | 1.60% | 9.22% | 0.0811 | 0.0140 |
| CRISP (per-cell FM) | 0.287 | 0.693 | 2.12% | 10.18% | 0.0903 | 0.0270 |
| chemCPA (Lightning) | 0.287 | 1.000 | 1.78% | 7.95% | 0.0778 | -0.0040 |
| PRnet (SciPlex, Gaussian) | 0.287 | 0.971 | 1.51% | 8.31% | 0.0765 | -0.0015 |
| Squidiff (PCA DDIM-50) | 0.287 | 0.995 | 2.29% | 9.63% | 0.0872 | 0.0042 |
