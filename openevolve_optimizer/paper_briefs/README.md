# Local Paper Briefs

把本地论文摘要放在这个目录，`Theorist` 会在每轮提案时自动读取它们。

支持的文件格式：

- `.md`
- `.txt`
- `.json`

约定：

- 每个文件对应一篇论文或一条方法摘要
- `README.md` 不会被读入 prompt
- 建议每篇摘要控制在 `300-1200` 字内，只保留真正影响优化器设计的机制

推荐的 markdown 模板：

```md
# Scalable Shampoo Variants

Keywords: shampoo, preconditioner, large-scale stability, gating

Core idea:
- Keep second-order structure but reduce instability from aggressive matrix transforms.
- Prefer softer branch mixing and lower state growth when scaling to larger models.

Mechanism notes:
- Good: smooth interpolation between momentum and preconditioned branch
- Good: explicit lower bound on update density
- Risk: extra polar or hard masking can become brittle at large scale

What to transfer into DSL:
- stable gated mixing
- conservative state count
- avoid zeroing whole blocks
```

推荐的 json 模板：

```json
{
  "title": "Scalable Optimizer Idea",
  "keywords": ["optimizer", "stability", "gating"],
  "summary": "Write the optimizer-relevant summary here."
}
```
