# Plan A Cross-Plate Mechanistic Validation: `tahoe_rep:split2` (P6 -> P14)

## Gene Set: `Top500-PertGenes`

### P6->P14 Seen Organs (39 lines)

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 39 | 3428 | 22.0% | 41.0% | 0.3236 | 0.1037 | 0.6856 | 0.6688 |
| Naive Additive (P6 Train Mean) | 39 | 3491 | 27.4% | 52.3% | 0.3968 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 39 | 3491 | 16.5% | 36.4% | 0.2712 | 0.0671 | 0.7067 | 0.6835 |
| CellFlow (inverse PCA) | 39 | 3491 | 4.5% | 15.7% | 0.1202 | 0.0630 | 0.6112 | 0.6189 |
| CRISP (per-cell FM) | 39 | 3491 | 11.9% | 26.6% | 0.2068 | 0.0743 | 0.4076 | 0.3933 |
| chemCPA (Lightning) | 39 | 3491 | 1.3% | 5.5% | 0.0577 | 0.0051 | 0.3344 | 0.3403 |
| PRnet (SciPlex, Gaussian) | 39 | 3491 | 2.3% | 8.5% | 0.0769 | 0.0128 | 0.4454 | 0.4262 |
| Squidiff (PCA DDIM-50) | 39 | 3491 | 9.7% | 25.4% | 0.1895 | 0.0389 | 0.1503 | 0.0894 |

### P6->P14 Unseen Organs (9 lines)

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 9 | 828 | 23.8% | 44.7% | 0.3455 | 0.1038 | 0.6304 | 0.6561 |
| Naive Additive (P6 Train Mean) | 9 | 828 | 27.5% | 55.8% | 0.4095 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 9 | 828 | 17.4% | 37.1% | 0.2821 | 0.0620 | 0.6920 | 0.7034 |
| CellFlow (inverse PCA) | 9 | 828 | 6.4% | 17.6% | 0.1423 | 0.0334 | -0.0951 | -0.1163 |
| CRISP (per-cell FM) | 9 | 828 | 13.9% | 29.6% | 0.2320 | 0.0318 | 0.0500 | 0.0039 |
| chemCPA (Lightning) | 9 | 828 | 1.2% | 5.9% | 0.0564 | -0.0029 | -0.1819 | -0.1557 |
| PRnet (SciPlex, Gaussian) | 9 | 828 | 1.8% | 7.7% | 0.0731 | 0.0058 | -0.0380 | -0.0528 |
| Squidiff (PCA DDIM-50) | 9 | 828 | 10.9% | 27.7% | 0.2088 | 0.0096 | -0.0696 | -0.0152 |

### P6->P14 All 48 Lines

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 48 | 4256 | 22.3% | 41.7% | 0.3278 | 0.1040 | 0.6781 | 0.6594 |
| Naive Additive (P6 Train Mean) | 48 | 4319 | 27.4% | 53.0% | 0.3992 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 48 | 4319 | 16.7% | 36.5% | 0.2733 | 0.0663 | 0.7060 | 0.6812 |
| CellFlow (inverse PCA) | 48 | 4319 | 4.8% | 16.0% | 0.1244 | 0.0565 | 0.4146 | 0.1649 |
| CRISP (per-cell FM) | 48 | 4319 | 12.3% | 27.2% | 0.2116 | 0.0656 | 0.2820 | 0.1716 |
| chemCPA (Lightning) | 48 | 4319 | 1.3% | 5.6% | 0.0575 | 0.0040 | 0.2334 | 0.1793 |
| PRnet (SciPlex, Gaussian) | 48 | 4319 | 2.2% | 8.3% | 0.0761 | 0.0110 | 0.3081 | 0.1735 |
| Squidiff (PCA DDIM-50) | 48 | 4319 | 9.9% | 25.8% | 0.1932 | 0.0331 | 0.1032 | 0.0610 |

## Gene Set: `All-5000-HVGs`

### P6->P14 Seen Organs (39 lines)

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 39 | 3428 | 21.5% | 40.6% | 0.3168 | 0.0983 | 0.7600 | 0.7431 |
| Naive Additive (P6 Train Mean) | 39 | 3491 | 27.1% | 51.4% | 0.3922 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 39 | 3491 | 16.1% | 35.5% | 0.2664 | 0.0576 | 0.7440 | 0.7113 |
| CellFlow (inverse PCA) | 39 | 3491 | 4.1% | 15.0% | 0.1149 | 0.0608 | 0.6204 | 0.6028 |
| CRISP (per-cell FM) | 39 | 3491 | 11.6% | 25.9% | 0.2017 | 0.0701 | 0.3651 | 0.3546 |
| chemCPA (Lightning) | 39 | 3491 | 1.2% | 6.0% | 0.0582 | 0.0060 | 0.3826 | 0.3546 |
| PRnet (SciPlex, Gaussian) | 39 | 3491 | 2.6% | 9.1% | 0.0797 | 0.0135 | 0.4789 | 0.4677 |
| Squidiff (PCA DDIM-50) | 39 | 3491 | 9.2% | 24.0% | 0.1825 | 0.0376 | 0.3063 | 0.2735 |

### P6->P14 Unseen Organs (9 lines)

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 9 | 828 | 25.0% | 45.2% | 0.3548 | 0.1041 | 0.6966 | 0.7579 |
| Naive Additive (P6 Train Mean) | 9 | 828 | 27.4% | 55.0% | 0.4066 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 9 | 828 | 16.9% | 37.0% | 0.2779 | 0.0531 | 0.6529 | 0.6899 |
| CellFlow (inverse PCA) | 9 | 828 | 5.7% | 18.1% | 0.1393 | 0.0291 | 0.2107 | 0.2033 |
| CRISP (per-cell FM) | 9 | 828 | 14.1% | 29.6% | 0.2315 | 0.0275 | 0.3580 | 0.3139 |
| chemCPA (Lightning) | 9 | 828 | 1.3% | 5.4% | 0.0570 | -0.0029 | 0.1629 | 0.1808 |
| PRnet (SciPlex, Gaussian) | 9 | 828 | 2.1% | 9.1% | 0.0770 | 0.0051 | 0.2612 | 0.2448 |
| Squidiff (PCA DDIM-50) | 9 | 828 | 11.6% | 27.3% | 0.2108 | 0.0088 | 0.1884 | 0.1997 |

### P6->P14 All 48 Lines

| Method | Lines | Groups | Top-1 Retr ↑ | Top-5 Retr ↑ | MRR ↑ | Drug×Line Resid PCC ↑ | Line Sens Sp ↑ | Line Sens Pr ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P6 Experimental Replicate (Ceiling) | 48 | 4256 | 22.2% | 41.5% | 0.3242 | 0.0996 | 0.7562 | 0.7392 |
| Naive Additive (P6 Train Mean) | 48 | 4319 | 27.2% | 52.0% | 0.3950 | 0.0000 | 0.0000 | 0.0000 |
| CellDrift v2 (Full) | 48 | 4319 | 16.2% | 35.8% | 0.2686 | 0.0568 | 0.7302 | 0.7022 |
| CellFlow (inverse PCA) | 48 | 4319 | 4.4% | 15.6% | 0.1195 | 0.0539 | 0.4320 | 0.1594 |
| CRISP (per-cell FM) | 48 | 4319 | 12.1% | 26.6% | 0.2074 | 0.0616 | 0.2663 | 0.1815 |
| chemCPA (Lightning) | 48 | 4319 | 1.2% | 5.9% | 0.0580 | 0.0046 | 0.2806 | 0.2024 |
| PRnet (SciPlex, Gaussian) | 48 | 4319 | 2.5% | 9.1% | 0.0792 | 0.0115 | 0.3403 | 0.2022 |
| Squidiff (PCA DDIM-50) | 48 | 4319 | 9.7% | 24.6% | 0.1879 | 0.0318 | 0.2669 | 0.2093 |
