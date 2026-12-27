# Tahoe-100M Plate 3 Specialized Biological & Mechanistic Analyses

## 1. Multi-Organ Manifold Distance (`d_cos`) vs CellDrift Gating `α(e0)` Across All 17 Unseen Cell Lines

- Spearman(`d_cos`, `alpha_mean`) = **-0.998** (monotonic unsupervised attenuation for distant organ lineages).
- Mean `MSE_de` across all 17 unseen organ cell lines: **CellDrift = 0.1002** vs CRISP (Strict) = 0.3604 vs CellFlow = 0.2234 vs ChemCPA = 0.3320.

| Organ | Cell Line | `d_cos` | `α(e0)` | CellDrift R²_de / MSE_de | CellFlow R²_de / MSE_de | CRISP R²_de / MSE_de | ChemCPA R²_de / MSE_de | NaiveAdd R²_de / MSE_de |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pancreas | `hTERT-HPNE` | 0.0142 | 0.706 | 0.886 / 0.1114 | 0.822 / 0.1909 | 0.689 / 0.3108 | 0.754 / 0.2784 | 0.804 / 0.1983 |
| CNS/Brain | `H4` | 0.0155 | 0.688 | 0.871 / 0.1093 | 0.740 / 0.2422 | 0.498 / 0.5043 | 0.673 / 0.3202 | 0.786 / 0.1870 |
| Skin | `RPMI-7951` | 0.0159 | 0.680 | 0.886 / 0.0817 | 0.781 / 0.1651 | 0.580 / 0.3405 | 0.694 / 0.2566 | 0.790 / 0.1601 |
| Breast | `HS-578T` | 0.0169 | 0.670 | 0.903 / 0.0811 | 0.754 / 0.2253 | 0.667 / 0.2986 | 0.663 / 0.3373 | 0.808 / 0.1721 |
| Liver | `SNU-423` | 0.0169 | 0.667 | 0.936 / 0.0584 | 0.815 / 0.1771 | 0.741 / 0.2421 | 0.711 / 0.3019 | 0.871 / 0.1211 |
| Pancreas | `MIA-PaCa-2` | 0.0169 | 0.662 | 0.890 / 0.1230 | 0.732 / 0.3207 | 0.611 / 0.4597 | 0.621 / 0.4675 | 0.844 / 0.1796 |
| Pancreas | `Panc-03.27` | 0.0173 | 0.657 | 0.925 / 0.0596 | 0.829 / 0.1465 | 0.719 / 0.2133 | 0.754 / 0.2243 | 0.867 / 0.1034 |
| Pancreas | `PANC-1` | 0.0173 | 0.659 | 0.959 / 0.0460 | 0.870 / 0.1470 | 0.771 / 0.2592 | 0.754 / 0.2908 | 0.928 / 0.0808 |
| Skin | `LOX-IMVI` | 0.0174 | 0.657 | 0.915 / 0.0701 | 0.832 / 0.1504 | 0.763 / 0.2373 | 0.747 / 0.2395 | 0.862 / 0.1181 |
| CNS/Brain | `A-172` | 0.0191 | 0.627 | 0.888 / 0.0984 | 0.736 / 0.2402 | 0.559 / 0.4286 | 0.644 / 0.3485 | 0.793 / 0.1870 |
| Pancreas | `Hs-766T` | 0.0206 | 0.607 | 0.851 / 0.1103 | 0.797 / 0.1738 | 0.590 / 0.3903 | 0.730 / 0.2486 | 0.800 / 0.1648 |
| Breast | `BT-474` | 0.0208 | 0.605 | 0.905 / 0.0846 | 0.753 / 0.2138 | 0.544 / 0.4052 | 0.672 / 0.3163 | 0.860 / 0.1232 |
| Skin | `SK-MEL-2` | 0.0212 | 0.604 | 0.847 / 0.1047 | 0.702 / 0.2188 | 0.562 / 0.3658 | 0.611 / 0.3102 | 0.786 / 0.1548 |
| Pancreas | `CFPAC-1` | 0.0223 | 0.585 | 0.904 / 0.0822 | 0.782 / 0.1998 | 0.710 / 0.2536 | 0.668 / 0.3183 | 0.821 / 0.1476 |
| Pancreas | `AsPC-1` | 0.0230 | 0.580 | 0.870 / 0.1178 | 0.796 / 0.2013 | 0.677 / 0.3169 | 0.657 / 0.3615 | 0.816 / 0.1740 |
| Skin | `C32` | 0.0235 | 0.569 | 0.753 / 0.2039 | 0.672 / 0.3026 | 0.588 / 0.3927 | 0.587 / 0.3998 | 0.700 / 0.2699 |
| Liver | `HepG2-C3A` | 0.0354 | 0.429 | 0.844 / 0.1616 | 0.580 / 0.4824 | 0.418 / 0.7078 | 0.479 / 0.6236 | 0.788 / 0.2242 |

## 2. Driver-Mutation Differential Specificity (`Δ_mutant - Δ_wildtype` on Unseen OOD Cell Lines)

Evaluates whether CellDrift predicts the *sign and relative magnitude* of transcriptional divergence between driver-mutant and wild-type unseen cell lines treated with the exact same drug (note: `Naive Additive` predicts identically 0 difference across all cell lines).

| Split | Driver | #Mut / #WT | #Drugs | Top-100 Diff PCC ↑ | Top-100 Diff Sp ↑ | Targeted Kinase/MAPK/PI3K Diff PCC ↑ |
|---|---|---:|---:|---:|---:|---:|
| `split` | **TP53** | 2 / 2 | 91 | +0.2963 | +0.2619 | +0.2836 |
| `split` | **PIK3CA** | 1 / 3 | 90 | +0.4163 | +0.3864 | +0.4013 |
| `split2` | **KRAS** | 6 / 3 | 91 | +0.3494 | +0.3187 | +0.3202 |
| `split2` | **TP53** | 6 / 3 | 91 | +0.1832 | +0.1240 | +0.1642 |
| `split3` | **BRAF** | 3 / 1 | 90 | +0.2130 | +0.1620 | +0.1908 |
| `split3` | **TP53** | 2 / 2 | 90 | +0.2428 | +0.1584 | +0.2340 |

## 3. Mechanism-of-Action (`moa_fine`) Stratified OOD Performance (3-Organ Pool)

### R²_de50 ↑ / MSE_de ↓ by Drug MOA

| MOA (`moa_fine`) | CellDrift | CellFlow | CRISP (Strict) | ChemCPA | Squidiff | scDFM |
|---|---:|---:|---:|---:|---:|---:|
| unclear | 0.880 / 0.1014 | 0.777 / 0.2087 | 0.659 / 0.3204 | 0.698 / 0.3166 | 0.691 / 0.2956 | 0.711 / 0.2990 |
| Other MAPK inhibitor | 0.890 / 0.0978 | 0.762 / 0.2298 | 0.611 / 0.3845 | 0.630 / 0.3675 | 0.638 / 0.3562 | 0.654 / 0.3434 |
| PI3K/AKT inhibitor | 0.839 / 0.1393 | 0.660 / 0.3167 | 0.514 / 0.4828 | 0.527 / 0.4715 | 0.528 / 0.4641 | 0.553 / 0.4376 |
| DNA synthesis/repair inhibitor | 0.888 / 0.0709 | 0.770 / 0.1578 | 0.535 / 0.3551 | 0.685 / 0.2229 | 0.648 / 0.2532 | 0.706 / 0.2066 |
| MTOR inhibitor | 0.891 / 0.0828 | 0.730 / 0.2319 | 0.544 / 0.4002 | 0.619 / 0.3508 | 0.599 / 0.3598 | 0.641 / 0.3271 |
| Other TK inhibitor | 0.934 / 0.0752 | 0.829 / 0.2166 | 0.696 / 0.3684 | 0.748 / 0.3207 | 0.726 / 0.3471 | 0.764 / 0.3013 |
| EGFR/ERBB inhibitor | 0.872 / 0.1007 | 0.741 / 0.2302 | 0.582 / 0.3865 | 0.637 / 0.3390 | 0.629 / 0.3441 | 0.661 / 0.3121 |
| GSK3 inhibitor | 0.945 / 0.0483 | 0.860 / 0.1394 | 0.686 / 0.3272 | 0.790 / 0.2224 | 0.761 / 0.2510 | 0.798 / 0.2082 |
| Protein synthesis inhibitor | 0.920 / 0.0666 | 0.865 / 0.1335 | 0.731 / 0.2649 | 0.807 / 0.1943 | 0.782 / 0.2221 | 0.821 / 0.1780 |
| RAF inhibitor | 0.835 / 0.1361 | 0.614 / 0.3444 | 0.416 / 0.5849 | 0.448 / 0.5292 | 0.437 / 0.5327 | 0.479 / 0.4843 |
| CDK inhibitor | 0.903 / 0.0972 | 0.772 / 0.2376 | 0.636 / 0.3844 | 0.706 / 0.3084 | 0.688 / 0.3312 | 0.724 / 0.2905 |
| Microtubule inhibitor | 0.902 / 0.0785 | 0.767 / 0.1986 | 0.622 / 0.3308 | 0.664 / 0.2932 | 0.653 / 0.3057 | 0.684 / 0.2707 |

### Energy Distance ↓ by Drug MOA

| MOA (`moa_fine`) | CellDrift | CellFlow | CRISP (Strict) | ChemCPA | Squidiff | scDFM |
|---|---:|---:|---:|---:|---:|---:|
| unclear | 0.368 | 1.000 | 2.520 | 2.018 | 1.771 | 1.189 |
| Other MAPK inhibitor | 0.350 | 1.064 | 2.775 | 2.304 | 1.976 | 1.347 |
| PI3K/AKT inhibitor | 0.447 | 1.321 | 3.135 | 2.624 | 2.321 | 1.580 |
| DNA synthesis/repair inhibitor | 0.263 | 0.869 | 2.689 | 1.792 | 1.650 | 0.964 |
| MTOR inhibitor | 0.343 | 1.081 | 2.755 | 2.180 | 1.953 | 1.317 |
| Other TK inhibitor | 0.283 | 1.043 | 2.737 | 2.170 | 1.948 | 1.259 |
| EGFR/ERBB inhibitor | 0.353 | 1.084 | 2.787 | 2.207 | 1.970 | 1.277 |
| GSK3 inhibitor | 0.219 | 0.777 | 2.495 | 1.741 | 1.623 | 0.981 |
| Protein synthesis inhibitor | 0.269 | 0.778 | 2.284 | 1.642 | 1.537 | 0.884 |
| RAF inhibitor | 0.410 | 1.401 | 3.470 | 2.855 | 2.519 | 1.708 |
| CDK inhibitor | 0.343 | 1.127 | 2.794 | 2.083 | 1.931 | 1.239 |
| Microtubule inhibitor | 0.302 | 0.983 | 2.539 | 2.023 | 1.796 | 1.155 |

