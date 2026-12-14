# Retrieval ablation (gold chunk ids, deterministic)

| change | R@1 | R@3 | R@5 | MRR | P@5 | false-decline | unanswerable caught | chunks |
|---|---|---|---|---|---|---|---|---|
| baseline (1000/200, k=5, rerank, dense 0.5, c=60) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| chunk size 200 (overlap 20%) | 0.583 (-0.20) | 0.722 (-0.25) | 0.833 (-0.17) | 0.868 (-0.13) | 0.239 (-0.01) | 0.028 | 0.538 | 57 |
| chunk size 350 (overlap 20%) | 0.722 (-0.06) | 0.917 (-0.05) | 0.972 (-0.03) | 0.972 (-0.03) | 0.25 (+0.01) | 0.028 | 0.538 | 31 |
| chunk size 500 (overlap 20%) | 0.75 (-0.03) | 0.944 (-0.03) | 0.972 (-0.03) | 0.972 (-0.03) | 0.261 (+0.02) | 0.0 (-0.03) | 0.538 | 23 |
| chunk size 750 (overlap 20%) | 0.778 | 0.972 | 0.972 (-0.03) | 1.0 | 0.239 (-0.01) | 0.0 (-0.03) | 0.538 | 14 |
| chunk size 2000 (overlap 20%) | 0.806 (+0.03) | 1.0 (+0.03) | 1.0 | 0.986 (-0.01) | 0.233 (-0.01) | 0.278 (+0.25) | 0.692 (+0.15) | 6 |
| top_k 3 | 0.778 | 1.0 (+0.03) | 1.0 | 1.0 | 0.407 (+0.16) | 0.028 | 0.538 | 11 |
| top_k 8 | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| reranker off | 0.722 (-0.06) | 0.917 (-0.05) | 1.0 | 0.954 (-0.05) | 0.244 | n/a | n/a | 11 |
| fusion weight dense=0.0 (bm25=1.0) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| fusion weight dense=0.3 (bm25=0.7) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| fusion weight dense=0.7 (bm25=0.3) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| fusion weight dense=1.0 (bm25=0.0) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| reranker OFF, fusion dense=0.0 (bm25=1.0) | 0.667 (-0.11) | 0.806 (-0.17) | 0.889 (-0.11) | 0.924 (-0.08) | 0.222 (-0.02) | n/a | n/a | 11 |
| reranker OFF, fusion dense=0.3 (bm25=0.7) | 0.694 (-0.08) | 0.861 (-0.11) | 0.889 (-0.11) | 0.949 (-0.05) | 0.222 (-0.02) | n/a | n/a | 11 |
| reranker OFF, fusion dense=0.5 (bm25=0.5) | 0.722 (-0.06) | 0.917 (-0.05) | 1.0 | 0.954 (-0.05) | 0.244 | n/a | n/a | 11 |
| reranker OFF, fusion dense=0.7 (bm25=0.3) | 0.75 (-0.03) | 0.917 (-0.05) | 1.0 | 0.968 (-0.03) | 0.244 | n/a | n/a | 11 |
| reranker OFF, fusion dense=1.0 (bm25=0.0) | 0.722 (-0.06) | 0.972 | 1.0 | 0.972 (-0.03) | 0.244 | n/a | n/a | 11 |
| RRF constant c=10 | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| RRF constant c=200 | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |
| dense only (semantic strategy) | 0.778 | 0.972 | 1.0 | 1.0 | 0.244 | 0.028 | 0.538 | 11 |

36 answerable cases with gold chunks, 13 unanswerable (68-case dataset_v2, Claude-drafted, 0 hand-verified). The corpus is 3 documents / 7 KB, so a single run saturates (R@5 = 1.0 almost everywhere); read the differences between rows, not the absolute values, and treat gaps under ~0.03 as noise. P@5 = share of the top 5 that are gold chunks. Gate columns need reranker scores, so they are n/a with the reranker off. Fusion is weighted reciprocal-rank fusion (LangChain EnsembleRetriever); 'dense=1.0' and 'bm25=1.0' make it a single retriever.
