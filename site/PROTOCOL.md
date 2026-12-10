# Experimental snapshot: 10 December 2026

This page reports selected measured results, with source search and target validation kept separate. The numerical source of truth is [data/research.json](data/research.json). It contains full-precision measurements, exact optimizer DSL, and SHA-256 fingerprints of the local input artifacts. Those local experiment files are not all in the public repository; their names and hashes provide provenance, not public download links.

## Historical target comparison

Muon and AnnealSink each have five completed training runs, paired by training seeds 0–4. Each uses the nanochat d21 target: 1,099,370,314 parameters, FineWeb-Edu, a 32,768-token vocabulary, sequence length 2,048, and the SSSL attention-window pattern. Every run completes 21,000 optimizer updates with 1,048,576 tokens per global batch, for 22,020,096,000 training tokens. Training uses 4-GPU DDP, device microbatch 16 sequences, and 8 accumulation steps.

Both programs have an effective matrix learning rate of 0.02, as specified literally in their DSL. The historical compiler does not honor the constructor's matrix-learning-rate override; a reported `scaled_matrix_lr` should therefore not be treated as the effective DSL learning rate. Both use the historical native target weight-decay schedule, approximately 0.05706465 down to zero. The trainer handles other parameter groups separately.

- **Muon** here is specifically the supplied plain-momentum program ending in `update = polar(m)`. It is not the Nesterov variant, nor a claim about all Muon implementations.
- **AnnealSink** is a historical discovery. It is not a new discovery from the source Skills experiment below. It applies sigmoid momentum warmup, Nesterov lookahead, a polar transform, sequential row and column normalization, and norm restoration.
- **BPB** is validation bits per byte; lower is better. The chart uses final validation values, not the best intermediate checkpoint.
- **CORE** is nanochat's centered aggregate across downstream tasks; higher is better. These runs use full evaluation (`max_per_task = -1`) at step 21,000, with 22 task entries in each result.
- Means and **sample standard deviations** use the five training seeds. Standard deviation is not a confidence interval. The five paired outcomes are shown individually.

AnnealSink has lower BPB in all five pairs. It has higher CORE in four pairs, but the mean CORE difference is small relative to seed variation. This page makes no universal or state-of-the-art claim, and does not convert a BPB difference into accuracy or compute savings. Target results informed earlier development; these are historical confirmations within that recipe, not a blind evaluation on an unseen task.

## Current source-search ablation

The source task uses a 201.1M-parameter model, ClimbMix, vocabulary 8,192, context 2,048, 7,672 updates, a global batch of 524,288 tokens, and training seed 42. Four arms compare specialized Skills versus a generalist proposer, with versus without written experiment review. Each arm has search seed 0 and a budget of 60 new designs; common initial-population candidates are excluded from this count.

The source training protocol fingerprint is `1a503ac82dd9b54a988783a908abcdbcea9fa3c77889c12c4696aed1a4c062fc`.

| Arm | Finite training results | Best BPB | Best trial |
|---|---:|---:|---|
| Skills + review | 59/60 | 0.823897 | s0054 |
| Skills, no review | 60/60 | 0.820233 | s0058 |
| Generalist + review | 59/60 | 0.819213 | s0053 |
| Generalist, no review | 60/60 | 0.825328 | s0054 |

All four arms have 60 saved training outcomes. One candidate failed in each reviewed arm. The generalist + review arm has only 59 committed reviews: its final review was interrupted after the last training outcome had been saved. Its final training result remains included in the table.

The initial FismoLite reference has 0.825429 BPB at lr = 0.02 in this protocol. The winner is FismoLite + tanh, with lr = 0.024, wd = 0.02, beta1 = 0.95, and gamma = 1. Because both the structure and hyperparameters change, its gain cannot be assigned to tanh alone. Search scores come from a repeatedly used validation set and require independent confirmation. One search seed per arm does not establish a reliable benefit from either specialization or review. Sixty correlated candidates are not sixty independent search replicates.

## A transfer boundary

The exact source winner, generalist s0053, completes two 1.1B target runs:

| Training seed | BPB | CORE |
|---|---:|---:|
| 0 | 0.7397362695983329 | 0.25164370841253997 |
| 1 | 0.7442803981427583 | 0.26100881140703414 |

Its target configuration keeps source lr = 0.024 and fixed wd = 0.02. Both BPB results are worse than the corresponding historical Muon runs, which have lr = 0.02 and a different weight-decay schedule. This is a transfer observation under those configurations, not a matched causal test of tanh. Source and target also differ in data, tokenizer, attention, model scale, and training schedules. Absolute source and target BPB values should not be directly compared.

## Artifacts and release scope

- [Research snapshot](data/research.json): measured seed values, summary statistics, protocols, caveats, exact DSL, and input fingerprints.
- [AnnealSink DSL](assets/si_anneal_sink.dsl)
- [Muon DSL](assets/muon.dsl)
- [FismoLite + tanh DSL](assets/source8_generalist_s0053.dsl)
- [Snapshot exporter](../tools/export_homepage_data.py): reads existing local results without running or altering training.

The public repository is a workbench snapshot. Some current experiment runners and underlying datasets are not included. The webpage publishes the selected evidence and programs; it does not claim that a fresh clone reproduces every current research run without additional setup and data.
