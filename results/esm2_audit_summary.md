# ESM-2 Protein Language Model Precision Audit

Measured on 7 canonical UniProt protein sequences (644 residues) and 56 single-point missense mutations (1540 global mutation pairs, 196 within-protein pairs) on CPU (`torch 2.8.0+cpu`, `transformers 5.27.0`).

## facebook/esm2_t6_8M_UR50D (7,512,474 parameters)

Baseline `fp32` biological sanity check: conserved/hotspot mutations score -0.89 nats mean delta-log-P vs -0.19 nats for conservative/variable surface mutations (separation: 0.70 nats). Contact helper verified against `esm.predict_contacts` (max abs diff: 0.00e+00).

### 1. Precision Sweep: Aggregate vs Biological Invariants

| Precision | Masked Logit Rel L2 (%) | PPPL Rel Drift (%) | Top-1 vs fp32 (%) | Mutation Kendall tau | Global Inv. (of 1,540) | Within-Prot Inv. (of 196) | Top-5 Destab. Overlap | Long-Range Top-L Jaccard | Top-L/5 Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 0.00% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 1.000 | 1.000 |
| `fp16` | 0.05% | 0.03% | 96.4% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 0.988 | 1.000 |
| `bf16` | 0.39% | 0.78% | 92.9% | 0.9873 | 9 (0.58%) | 2 (1.02%) | 5/5 | 0.945 | 0.925 |
| `int8_weight_only` | 0.46% | 0.19% | 91.1% | 0.9766 | 18 (1.17%) | 5 (2.55%) | 4/5 | 0.955 | 0.906 |
| `int8_dynamic` | 2.44% | 1.76% | 91.1% | 0.8844 | 89 (5.78%) | 9 (4.59%) | 4/5 | 0.416 | 0.455 |

### 2. Layer-Group Attribution and Surgical `fp32` Guard (`int8_dynamic`)

Top logit driver: `ffn`; top ranking-inversion driver: `ffn`; top contact-drift driver: `contact_head`.

| Submodule Configuration | Linear Params in fp32 (%) | Masked Logit Rel L2 (%) | PPPL Drift (%) | Kendall tau | Global Inv. | Top-5 Overlap | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `int8_dynamic` (no guard) | 0.0% | 2.44% | 1.76% | 0.8844 | 89 | 4/5 | 0.416 |
| Only `attention` in `int8_dynamic` | 67.1% | 1.14% | 1.30% | 0.9688 | 24 | 5/5 | 0.855 |
| Only `ffn` in `int8_dynamic` | 34.4% | 2.19% | 1.95% | 0.8896 | 85 | 4/5 | 0.812 |
| Only `lm_head` in `int8_dynamic` | 98.5% | 1.05% | 0.37% | 0.9377 | 48 | 4/5 | 1.000 |
| Only `contact_head` in `int8_dynamic` | 100.0% | 0.00% | 0.00% | 1.0000 | 0 | 5/5 | 0.464 |
| Surgical guard: keep `attention` in `fp32` | 32.9% | 2.59% | 1.84% | 0.8714 | 99 | 4/5 | 0.464 |
| Surgical guard: keep `ffn` in `fp32` | 65.6% | 1.63% | 1.07% | 0.9286 | 55 | 4/5 | 0.465 |
| Surgical guard: keep `lm_head` in `fp32` | 1.5% | 2.38% | 1.55% | 0.9260 | 57 | 4/5 | 0.416 |
| Surgical guard: keep `contact_head` in `fp32` | 0.0% | 2.44% | 1.76% | 0.8844 | 89 | 4/5 | 0.776 |
| Surgical guard: keep `lm_head+contact_head` in `fp32` | 1.5% | 2.38% | 1.55% | 0.9260 | 57 | 4/5 | 0.776 |
| Surgical guard: keep `attention+lm_head` in `fp32` | 34.4% | 2.19% | 1.95% | 0.8896 | 85 | 4/5 | 0.464 |
| Surgical guard: keep `ffn+lm_head` in `fp32` | 67.1% | 1.14% | 1.30% | 0.9688 | 24 | 5/5 | 0.465 |

On `facebook/esm2_t6_8M_UR50D`, the `int8_dynamic` surgical fp32 guard that keeps only `attention` in fp32 is worse than the full model on the saved fields: masked PPPL relative drift 1.84% versus 1.76%, and 99 global inversions versus 89.

### 2. Layer-Group Attribution and Surgical `fp32` Guard (`bf16`)

Top logit driver: `lm_head`; top ranking-inversion driver: `attention`; top contact-drift driver: `contact_head`.

| Submodule Configuration | Linear Params in fp32 (%) | Masked Logit Rel L2 (%) | PPPL Drift (%) | Kendall tau | Global Inv. | Top-5 Overlap | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `bf16` (no guard) | 0.0% | 0.39% | 0.78% | 0.9873 | 9 | 5/5 | 0.945 |
| Only `attention` in `bf16` | 67.1% | 0.11% | 0.18% | 0.9935 | 5 | 5/5 | 0.979 |
| Only `ffn` in `bf16` | 34.4% | 0.08% | 0.30% | 0.9948 | 4 | 4/5 | 0.992 |
| Only `lm_head` in `bf16` | 98.5% | 0.13% | 0.05% | 0.9961 | 3 | 5/5 | 1.000 |
| Only `contact_head` in `bf16` | 100.0% | 0.00% | 0.00% | 1.0000 | 0 | 5/5 | 0.973 |
| Surgical guard: keep `attention` in `fp32` | 32.9% | 0.15% | 0.33% | 0.9922 | 6 | 4/5 | 0.970 |
| Surgical guard: keep `ffn` in `fp32` | 65.6% | 0.16% | 0.22% | 0.9948 | 4 | 5/5 | 0.966 |
| Surgical guard: keep `lm_head` in `fp32` | 1.5% | 0.15% | 0.44% | 0.9922 | 6 | 5/5 | 0.964 |
| Surgical guard: keep `contact_head` in `fp32` | 0.0% | 0.19% | 0.47% | 0.9922 | 6 | 5/5 | 0.970 |
| Surgical guard: keep `lm_head+contact_head` in `fp32` | 1.5% | 0.15% | 0.44% | 0.9922 | 6 | 5/5 | 0.970 |
| Surgical guard: keep `attention+lm_head` in `fp32` | 34.4% | 0.08% | 0.30% | 0.9948 | 4 | 4/5 | 0.970 |
| Surgical guard: keep `ffn+lm_head` in `fp32` | 67.1% | 0.11% | 0.18% | 0.9935 | 5 | 5/5 | 0.966 |

## facebook/esm2_t12_35M_UR50D (33,501,394 parameters)

Baseline `fp32` biological sanity check: conserved/hotspot mutations score -1.97 nats mean delta-log-P vs -0.37 nats for conservative/variable surface mutations (separation: 1.60 nats). Contact helper verified against `esm.predict_contacts` (max abs diff: 0.00e+00).

### 1. Precision Sweep: Aggregate vs Biological Invariants

| Precision | Masked Logit Rel L2 (%) | PPPL Rel Drift (%) | Top-1 vs fp32 (%) | Mutation Kendall tau | Global Inv. (of 1,540) | Within-Prot Inv. (of 196) | Top-5 Destab. Overlap | Long-Range Top-L Jaccard | Top-L/5 Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp32` | 0.00% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 1.000 | 1.000 |
| `fp16` | 0.05% | 0.00% | 100.0% | 1.0000 | 0 (0.00%) | 0 (0.00%) | 5/5 | 0.988 | 1.000 |
| `bf16` | 0.42% | 0.05% | 98.2% | 0.9948 | 4 (0.26%) | 1 (0.51%) | 5/5 | 0.949 | 0.940 |
| `int8_weight_only` | 0.46% | 0.19% | 96.4% | 0.9883 | 9 (0.58%) | 2 (1.02%) | 5/5 | 0.950 | 0.962 |
| `int8_dynamic` | 3.46% | 2.01% | 87.5% | 0.9169 | 64 (4.16%) | 11 (5.61%) | 5/5 | 0.422 | 0.512 |

### 2. Layer-Group Attribution and Surgical `fp32` Guard (`int8_dynamic`)

Top logit driver: `ffn`; top ranking-inversion driver: `ffn`; top contact-drift driver: `contact_head`.

| Submodule Configuration | Linear Params in fp32 (%) | Masked Logit Rel L2 (%) | PPPL Drift (%) | Kendall tau | Global Inv. | Top-5 Overlap | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `int8_dynamic` (no guard) | 0.0% | 3.46% | 2.01% | 0.9169 | 64 | 5/5 | 0.422 |
| Only `attention` in `int8_dynamic` | 66.9% | 1.18% | 1.17% | 0.9688 | 24 | 5/5 | 0.850 |
| Only `ffn` in `int8_dynamic` | 33.8% | 2.68% | 5.26% | 0.9260 | 57 | 4/5 | 0.767 |
| Only `lm_head` in `int8_dynamic` | 99.3% | 1.10% | 0.12% | 0.9364 | 49 | 4/5 | 1.000 |
| Only `contact_head` in `int8_dynamic` | 100.0% | 0.00% | 0.00% | 1.0000 | 0 | 5/5 | 0.444 |
| Surgical guard: keep `attention` in `fp32` | 33.1% | 2.89% | 5.80% | 0.8974 | 79 | 4/5 | 0.451 |
| Surgical guard: keep `ffn` in `fp32` | 66.2% | 1.65% | 1.18% | 0.9338 | 51 | 5/5 | 0.434 |
| Surgical guard: keep `lm_head` in `fp32` | 0.7% | 3.07% | 1.87% | 0.9416 | 45 | 5/5 | 0.422 |
| Surgical guard: keep `contact_head` in `fp32` | 0.0% | 3.46% | 2.01% | 0.9169 | 64 | 5/5 | 0.740 |
| Surgical guard: keep `lm_head+contact_head` in `fp32` | 0.7% | 3.07% | 1.87% | 0.9416 | 45 | 5/5 | 0.740 |
| Surgical guard: keep `attention+lm_head` in `fp32` | 33.8% | 2.68% | 5.26% | 0.9260 | 57 | 4/5 | 0.451 |
| Surgical guard: keep `ffn+lm_head` in `fp32` | 66.9% | 1.18% | 1.17% | 0.9688 | 24 | 5/5 | 0.434 |

On `facebook/esm2_t12_35M_UR50D`, the `int8_dynamic` surgical fp32 guard that keeps only `attention` in fp32 is worse than the full model on the saved fields: masked PPPL relative drift 5.80% versus 2.01%, and 79 global inversions versus 64.

### 2. Layer-Group Attribution and Surgical `fp32` Guard (`bf16`)

Top logit driver: `lm_head`; top ranking-inversion driver: `lm_head`; top contact-drift driver: `contact_head`.

| Submodule Configuration | Linear Params in fp32 (%) | Masked Logit Rel L2 (%) | PPPL Drift (%) | Kendall tau | Global Inv. | Top-5 Overlap | Top-L Contact Jaccard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full `bf16` (no guard) | 0.0% | 0.42% | 0.05% | 0.9948 | 4 | 5/5 | 0.949 |
| Only `attention` in `bf16` | 66.9% | 0.14% | 0.22% | 1.0000 | 0 | 5/5 | 0.979 |
| Only `ffn` in `bf16` | 33.8% | 0.10% | 0.15% | 1.0000 | 0 | 5/5 | 0.990 |
| Only `lm_head` in `bf16` | 99.3% | 0.14% | 0.08% | 0.9987 | 1 | 5/5 | 1.000 |
| Only `contact_head` in `bf16` | 100.0% | 0.00% | 0.00% | 1.0000 | 0 | 5/5 | 0.962 |
| Surgical guard: keep `attention` in `fp32` | 33.1% | 0.17% | 0.09% | 1.0000 | 0 | 5/5 | 0.961 |
| Surgical guard: keep `ffn` in `fp32` | 66.2% | 0.20% | 0.30% | 1.0000 | 0 | 5/5 | 0.963 |
| Surgical guard: keep `lm_head` in `fp32` | 0.7% | 0.16% | 0.12% | 0.9987 | 1 | 5/5 | 0.971 |
| Surgical guard: keep `contact_head` in `fp32` | 0.0% | 0.21% | 0.16% | 0.9987 | 1 | 5/5 | 0.981 |
| Surgical guard: keep `lm_head+contact_head` in `fp32` | 0.7% | 0.16% | 0.12% | 0.9987 | 1 | 5/5 | 0.981 |
| Surgical guard: keep `attention+lm_head` in `fp32` | 33.8% | 0.10% | 0.15% | 1.0000 | 0 | 5/5 | 0.961 |
| Surgical guard: keep `ffn+lm_head` in `fp32` | 66.9% | 0.14% | 0.22% | 1.0000 | 0 | 5/5 | 0.963 |
