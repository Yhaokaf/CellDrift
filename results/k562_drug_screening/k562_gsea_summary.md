# K562 (CML) In-Silico Drug Screening & Repurposing Benchmark (CRISP Fig. 5 Protocol)

- **Dataset / Split**: SciPlex3 `split2` (trained strictly on solid tumors A549 + MCF7; zero-shot evaluated on unseen leukemia **K562**, `dose = 1.0`).
- **Gene sets**: MSigDB `c2.cp.v2024.1.Hs.symbols.gmt` (3,917 canonical pathways; 1,000 phenotype permutations).
- **Reference cohort**: 134 transcriptionally active drugs, of which **62 (46.3%)** significantly suppress ≥1 CML-related pathway in ground truth (`NES < -1, FDR < 0.25`).

## 1. Strict CRISP Screening Table (Predicted CML NES sum at `NES < -1, FDR < 0.05`)

| Model | #Pred Hits | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Anti-Cancer Path Pre | Anti-Cancer Path Rec | Non-Cancer Path Pre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CellDrift | 11 | 0.600 | 0.300 | 0.200 | 0.150 | 0.120 | 0.515 | 0.486 | 0.087 | 0.286 | 0.051 | 0.011 |
| CRISP (Strict) | 134 | 1.000 | 0.600 | 0.500 | 0.500 | 0.480 | 0.559 | 0.590 | 0.136 | 0.438 | 0.521 | 0.008 |
| CRISP (Official) | 79 | 1.000 | 0.900 | 0.867 | 0.775 | 0.700 | 0.761 | 0.758 | 0.495 | 0.513 | 0.180 | 0.020 |
| CellFlow | 134 | 0.900 | 0.850 | 0.733 | 0.625 | 0.620 | 0.701 | 0.704 | 0.296 | 0.544 | 0.140 | 0.007 |
| ChemCPA | 134 | 0.800 | 0.800 | 0.767 | 0.650 | 0.580 | 0.629 | 0.655 | 0.202 | 0.395 | 0.755 | 0.009 |
| Naive Additive | 21 | 0.900 | 0.800 | 0.533 | 0.400 | 0.320 | 0.598 | 0.574 | 0.284 | 0.477 | 0.064 | 0.046 |

## 2. Continuous CML NES Ranking Table (No FDR cutoff; avoids zero-hit ties)

| Model | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Sorafenib Rank | Sorafenib CML NES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CellDrift | 0.500 | 0.450 | 0.400 | 0.400 | 0.360 | 0.395 | 0.451 | -0.219 | 128/134 | -1.98 |
| CRISP (Strict) | 1.000 | 0.600 | 0.500 | 0.575 | 0.540 | 0.538 | 0.588 | 0.090 | 104/134 | -11.93 |
| CRISP (Official) | 0.600 | 0.500 | 0.500 | 0.450 | 0.460 | 0.487 | 0.503 | -0.032 | 105/134 | -7.82 |
| CellFlow | 0.200 | 0.350 | 0.367 | 0.350 | 0.360 | 0.343 | 0.392 | -0.199 | 49/134 | -9.71 |
| ChemCPA | 1.000 | 0.850 | 0.767 | 0.625 | 0.580 | 0.653 | 0.689 | 0.267 | 68/134 | -14.96 |
| Naive Additive | 0.800 | 0.800 | 0.767 | 0.675 | 0.640 | 0.652 | 0.635 | 0.327 | 60/134 | 0.00 |
