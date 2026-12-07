# Paper 2 Addendum: Cross-Domain Computational Biology Extension (ESM-2)

Ready-to-paste paragraph and LaTeX table snippet for `When Aggregate Metrics Pass and Physics Breaks`, grounded directly in `results/esm2_audit_results.json`.

## Prose Paragraph (LaTeX-Ready)

```latex
\paragraph{Cross-domain check: protein language models (ESM-2).}
The same decoupling between passing aggregate metrics and broken domain invariants appears outside continuum PDEs. We audited two official ESM-2 checkpoints (\texttt{facebook/esm2\_t6\_8M\_UR50D}, 7.51\,M parameters, and \texttt{facebook/esm2\_t12\_35M\_UR50D}, 33.50\,M parameters) across seven canonical UniProt sequences (644 residues) and 56 curated single-point missense mutations (1{,}540 global pairs, 196 within-protein pairs). While \texttt{fp16} is virtually lossless (0/1{,}540 mutation inversions and 0.988 long-range Top-$L$ contact Jaccard on both models) and weight-only \texttt{int8} (W8A32) preserves 0.955 and 0.950 Top-$L$ contact Jaccard, dynamic \texttt{int8} quantization (W8A8) moves masked pseudo-perplexity by only 1.76\,\% (8M) and 2.01\,\% (35M) while silently inverting 89/1{,}540 (5.78\,\%) and 64/1{,}540 (4.16\,\%) missense mutation rankings (Kendall $\tau = 0.8844$ and $0.9169$; within-protein inversion rate 4.59\,\% and 5.61\,\%) and collapsing long-range ($|i-j| \ge 24$) Top-$L$ contact Jaccard to 0.416 and 0.422. Layer-group attribution isolates two compact failure bottlenecks: quantizing only \texttt{contact\_head} (121 parameters on 8M, 241 parameters on 35M; 0.0016\,\% and 0.0007\,\% of linear weights) produces 0.00\,\% logit and perplexity drift yet drops Top-$L$ contact Jaccard to 0.464 and 0.444 on its own. Keeping only \texttt{lm\_head} and \texttt{contact\_head} in \texttt{fp32} (1.51\,\% of linear parameters on 8M, 0.74\,\% on 35M) lifts Top-$L$ contact Jaccard to 0.776 and 0.740 while cutting global mutation inversions from 89 to 57 (8M) and from 64 to 45 (35M), outperforming an \texttt{ffn} \texttt{fp32} guard that holds 66.2\,\% of linear parameters on the 35M model.
```

## LaTeX Table Snippet

```latex
\begin{table}[t]
\centering\small
\caption{ESM-2 precision audit on 7 UniProt proteins (644 residues) and 56 missense mutations (1{,}540 pairs). Under \texttt{int8} dynamic quantization (W8A8), small masked pseudo-perplexity (PPPL) drift hides mutation ranking inversions and a collapse in long-range ($|i-j| \ge 24$) Top-$L$ contact Jaccard. A surgical \texttt{fp32} guard on \texttt{lm\_head} and \texttt{contact\_head} protects less than 1.6\,\% of linear parameters while restoring both invariants.}\label{tab:esm2-audit}
\begin{tabular}{llrrrrr}
\toprule
Model & Regime & \texttt{fp32} Lin. & Logit L2 & PPPL Drift & Inv.\ (/1{,}540) & Top-$L$ Jaccard \\
\midrule
ESM-2 8M & \texttt{fp16} & 0.0\,\% & 0.05\,\% & 0.03\,\% & 0 & 0.988 \\
ESM-2 8M & \texttt{bf16} & 0.0\,\% & 0.39\,\% & 0.78\,\% & 9 & 0.945 \\
ESM-2 8M & \texttt{int8} weight-only (W8A32) & 0.0\,\% & 0.46\,\% & 0.19\,\% & 18 & 0.955 \\
ESM-2 8M & \texttt{int8} dynamic (W8A8) & 0.0\,\% & 2.44\,\% & 1.76\,\% & 89 & 0.416 \\
ESM-2 8M & W8A8 + \texttt{lm+contact} \texttt{fp32} & 1.51\,\% & 2.38\,\% & 1.55\,\% & 57 & 0.776 \\
\midrule
ESM-2 35M & \texttt{fp16} & 0.0\,\% & 0.05\,\% & 0.00\,\% & 0 & 0.988 \\
ESM-2 35M & \texttt{bf16} & 0.0\,\% & 0.42\,\% & 0.05\,\% & 4 & 0.949 \\
ESM-2 35M & \texttt{int8} weight-only (W8A32) & 0.0\,\% & 0.46\,\% & 0.19\,\% & 9 & 0.950 \\
ESM-2 35M & \texttt{int8} dynamic (W8A8) & 0.0\,\% & 3.46\,\% & 2.01\,\% & 64 & 0.422 \\
ESM-2 35M & W8A8 + \texttt{lm+contact} \texttt{fp32} & 0.74\,\% & 3.07\,\% & 1.87\,\% & 45 & 0.740 \\
\bottomrule
\end{tabular}
\end{table}
```
