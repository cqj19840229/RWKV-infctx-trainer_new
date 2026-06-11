# RWKV 多任务训练

实现了可选的 task-balanced 多任务采样。JSONL 每行内容和 role 不会被修改；
每个任务仍使用 `RWKV-v6/src/data.py` 原有的 conversation tokenization 与 mask
逻辑。

## 新增配置

在现有 `data:` 下增加 `multitask:`：

- `enabled`: 默认 `false`。关闭后继续使用原单任务流程。
- `sampling_strategy`: 当前支持 `task_balanced`。
- `sample_unit`: `sample` 或 `batch`，默认 `sample`。
- `seed`: 固定随机种子，默认 `42`。
- `epoch_samples`: 全部 rank 合计的目标 epoch 样本数。未配置时按
  `max(original_count / normalized_weight)` 自动估计。
- `datasets`: 任务列表，每项包含 `name`、`path`、`weight`，可选
  `cache_path`。

权重和不为 1 时会归一化并输出 warning。路径不存在、JSONL 为空或 JSON
无效时直接报错。多 GPU 时有效样本数会向下对齐到
`world_size * microbatch_size`。

完整片段见 `multitask-example.yaml`。所有可能出现的 role 必须同时声明在
`conversation_sender_value_map`、`conversation_sender_suffix` 和
`conversation_sender_mask` 中。

## 训练

保持原训练入口不变：

```powershell
C:\Users\56884\anaconda3\envs\rwkv\python.exe `
  C:\medical\RWKV-infctx-trainer\RWKV-v6\lightning_trainer.py fit `
  -c C:\path\to\config.yaml
```

Linux 部署时对应命令：

```bash
python3 /opt/chenqiujuan/RWKV-V1/RWKV-v6/lightning_trainer.py fit \
  -c /opt/chenqiujuan/config/v3/config-h100-8gpu.yaml
```

首次运行会为各 JSONL 建立独立 Hugging Face tokenized cache。后续运行直接
复用缓存。

## 验证比例

```powershell
C:\Users\56884\anaconda3\envs\rwkv\python.exe `
  C:\medical\RWKV-infctx-trainer\cqj\trainmodify\verify_sampling.py `
  C:\path\to\config.yaml --samples 1000
```

验证不同 rank：

```powershell
C:\Users\56884\anaconda3\envs\rwkv\python.exe `
  C:\medical\RWKV-infctx-trainer\cqj\trainmodify\verify_sampling.py `
  C:\path\to\config.yaml --samples 1000 --world-size 8 --rank 0
```

将 `--rank 0` 改为 `--rank 1`，序列应不同，比例仍接近配置权重。

## 回退单任务

删除 `data.multitask`，或设置：

```yaml
data:
  multitask:
    enabled: false
```

此时 `RWKVDataModule` 完整走原有 `data_path` / `datapack_config_path` 单任务
路径。
