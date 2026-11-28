# weights/ —— 手动留档的权重与部署契约

这个目录只在**你决定留档某一次训练**时才放东西。日常训练的产物都在
`logs/rsl_rl/<experiment_name>/<run>/`（不入 git）。

| 文件 | 从哪来 | 进 git 吗 |
|---|---|---|
| `model_xxx.pt` | 从 run 目录复制 | ❌ 已被 `.gitignore` 排除（大文件） |
| `xxx.onnx` | 从 run 目录复制（已带部署契约 metadata） | ❌ 同上 |
| `trapping_metadata.json` | **现生成**，不要手抄别的 run 里的旧文件 | ✅ 文本，可进 git |

## 生成部署契约（别复制旧副本）

契约改过一次（`action_scale` 曾全是 0），所以**从别处拷来的 metadata 可能是错的**。
一律重新生成：

```bash
cd ~/cquick_mjlab && source scripts/env.sh
python -m cquick_mjlab.deploy export-metadata \
  --module cquick_mjlab.tasks.trapping.deployment_contract \
  --out weights/trapping_metadata.json

# 顺手验一下 ONNX 和它对得上
python -m cquick_mjlab.deploy check --onnx weights/<你的>.onnx --metadata weights/trapping_metadata.json
```

真值永远在 `src/cquick_mjlab/tasks/trapping/deployment_contract.py`（它又从 `contract.py` 取数值）；
这里存的只是某一时刻的快照。