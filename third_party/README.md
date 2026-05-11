# Vendored Source Dependencies

`third_party/` contains source-only snapshots copied into `optscienist` so the project can be uploaded as a standalone GitHub repository.

- `openevolve/`: evolution engine used by the OpenEvolve optimizer-search loop.
- `nanoGPT_visual/`: DSL compiler, optimizer implementations, nanoGPT benchmark scripts, configs, and plotting helpers.
- `nanochat_vanilla/`: nanochat training/evaluation package, scripts, tasks, and tests used by the long-run optimizer validation environment.

The snapshots intentionally exclude sibling `.git/` directories, virtualenvs, caches, datasets, checkpoints, and run outputs. See `../docs/SOURCE_INVENTORY.md` for the investigation and copy policy.
