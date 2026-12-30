# K562 (CML) In-Silico Drug Screening & Repurposing Benchmark (CRISP Fig. 5 Protocol)

- **Dataset / Split**: SciPlex3 `split2` (trained strictly on solid tumors A549 + MCF7; zero-shot evaluated on unseen leukemia **K562**, `dose = 1.0`).
- **Gene sets**: MSigDB `c2.cp.v2024.1.Hs.symbols.gmt` (3,917 canonical pathways; 1,000 phenotype permutations).
- **Reference cohort**: 128 transcriptionally active drugs, of which **62 (48.4%)** significantly suppress ≥1 CML-related pathway in ground truth (`NES < -1, FDR < 0.25`).

## 1. Strict CRISP Screening Table (Predicted CML NES sum at `NES < -1, FDR < 0.05`)

| Model | #Pred Hits | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Anti-Cancer Path Pre | Anti-Cancer Path Rec | Non-Cancer Path Pre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| celldrift | 13 | 0.500 | 0.300 | 0.200 | 0.150 | 0.120 | 0.497 | 0.503 | -0.002 | 0.346 | 0.035 | 0.025 |
| crisp | 128 | 0.300 | 0.500 | 0.600 | 0.525 | 0.480 | 0.505 | 0.484 | 0.037 | 0.470 | 0.498 | 0.010 |
| chemcpa | 128 | 1.000 | 0.750 | 0.567 | 0.550 | 0.540 | 0.554 | 0.624 | 0.268 | 0.469 | 0.553 | 0.010 |
| cellflow | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.484 | 0.000 | 0.122 | 0.005 | 0.000 |

## 2. Continuous CML NES Ranking Table (No FDR cutoff; avoids zero-hit ties)

| Model | P@10 | P@20 | P@30 | P@40 | P@50 | AUROC | AUPRC | NES Sp | Sorafenib Rank | Sorafenib CML NES |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| celldrift | 0.500 | 0.500 | 0.433 | 0.375 | 0.400 | 0.405 | 0.474 | -0.201 | 89/128 | -2.64 |
| crisp | 0.300 | 0.500 | 0.600 | 0.525 | 0.480 | 0.507 | 0.484 | 0.035 | 30/128 | -14.96 |
| chemcpa | 1.000 | 0.750 | 0.567 | 0.550 | 0.540 | 0.554 | 0.624 | 0.268 | 45/128 | -15.61 |
| cellflow | 0.700 | 0.600 | 0.467 | 0.425 | 0.400 | 0.371 | 0.494 | -0.292 | 91/128 | -7.83 |
