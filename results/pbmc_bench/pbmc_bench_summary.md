# PBMC-Bench Cross-Platform Zero-Shot Transfer (9 Sequencing Technologies, Zero Retraining)

Saved strict native `NeurIPS` checkpoints (`split`, `split2`, `split3`, `seed=1327`) evaluated directly on external `PBMC-Bench` (`31,021` cells, `13,346` overlapping genes across 9 sequencing protocols: `10x v3`, `10x v2`, `v2 A/B`, `Drop-seq`, `inDrops`, `Seq-Well`, `CEL-Seq2`, `Smart-seq2`) with **zero retraining**.

| Protocol | Split | Method | Evals | SignAcc_de50 ↑ | PrΔ_de50 ↑ | Sp_de50 ↑ | MSE_Δ_de50 ↓ | Up25 PrΔ ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| unseen_split | split | celldrift | 238 | 0.4865 | +0.3293 | +0.2555 | 1.1794 | +0.2270 |
| unseen_split | split | crisp | 238 | 0.4524 | +0.0659 | +0.0501 | 2.9805 | +0.0446 |
| unseen_split | split | naive_additive | 238 | 0.5745 | +0.4538 | +0.3630 | 1.1223 | +0.1006 |
| unseen_split2 | split2 | celldrift | 1431 | 0.7230 | +0.5667 | +0.5498 | 0.7207 | +0.2442 |
| unseen_split2 | split2 | crisp | 1431 | 0.4620 | +0.2153 | +0.0911 | 5.0037 | +0.0709 |
| unseen_split2 | split2 | naive_additive | 1431 | 0.8574 | +0.6850 | +0.7220 | 0.6530 | +0.3802 |
| unseen_split3 | split3 | celldrift | 2370 | 0.6141 | +0.3805 | +0.2721 | 0.3840 | +0.1687 |
| unseen_split3 | split3 | crisp | 2370 | 0.2575 | -0.1248 | -0.1427 | 1.8528 | +0.1118 |
| unseen_split3 | split3 | naive_additive | 2370 | 0.6344 | +0.3874 | +0.3410 | 0.3778 | +0.2173 |
