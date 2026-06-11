powershell

& 'C:\Users\56884\anaconda3\envs\rwkv\python.exe' `
  'C:\medical\RWKV-infctx-trainer\cqj\accuracy_test\tools\eval_epochs_multitask.py' `
  --checkpoint-dir <checkpoint目录> `
  --eval-jsonl <评测JSONL> `
  --export-script 'C:\medical\RWKV-infctx-trainer\RWKV-v6\export_checkpoint.py' `
  --tmp-model-dir <临时模型目录> `
  --output-csv <eval_by_epoch.csv> `
  --output-detail-jsonl <eval_details.jsonl> `
  --device cuda `
  --strategy 'cuda fp16' `
  --max-new-tokens 80 `
  --temperature 0.01 `
  --top-p 0.2 `
  --delete-tmp-model `
  --limit 1000

linux

python eval_epochs_multitask.py \
  --checkpoint-dir /mnt/data/cqj/checkpoint \
  --eval-jsonl /mnt/data/cqj/source_data/v2/mixed_75_25.jsonl \
  --export-script /mnt/data/cqj/RWKV-infctx-trainer/RWKV-v6/export_checkpoint.py \
  --tmp-model-dir /mnt/data/cqj/testmodel/models \
  --output-csv /mnt/data/cqj/testmodel/eval_results/eval_by_epoch.csv \
  --output-detail-jsonl /mnt/data/cqj/testmodel/eval_results/eval_details.jsonl \
  --device cuda \
  --strategy "cuda fp16" \
  --max-new-tokens 80 \
  --temperature 0.01 \
  --top-p 0.2 \
  --delete-tmp-model \
  --limit 1000

  **参数说明**


- `python .../eval_epochs_multitask.py`  
  执行多 epoch 模型评测脚本。

- `--checkpoint-dir /mnt/data/cqj/checkpoint`  
  DeepSpeed checkpoint 根目录。脚本自动扫描其中符合以下格式的目录：
  ```text
  epoch=epoch=28-step=step=87.ckpt
  ```

- `--eval-jsonl .../eval_multitask.jsonl`  
  评测数据集。每行必须是一个 JSON 对象，答案 role 应为 `disease` 或 `indication`。

- `--export-script .../RWKV-v6/export_checkpoint.py`  
  将 DeepSpeed checkpoint 转换为可推理 `.pth` 模型的脚本。

- `--tmp-model-dir /mnt/data/cqj/model/eval_tmp`  
  临时 `.pth` 模型保存目录。脚本每次只导出并评测一个 epoch。

- `--output-csv .../eval_by_epoch.csv`  
  汇总指标输出文件，包含各 epoch、各任务和 `overall` 的准确率、F1、错误率等。

- `--output-detail-jsonl .../eval_details.jsonl`  
  样本级结果文件，记录 prompt、真实答案、预测答案和每条样本的指标。

- `--device cuda`  
  使用 NVIDIA GPU 推理。没有 GPU 时可改为：
  ```bash
  --device cpu
  ```

- `--strategy "cuda fp16"`  
  指定运行设备及数值精度。这里表示 CUDA 半精度推理。

- `--max-new-tokens 80`  
  每条样本最多生成 80 个 token。答案较长时可适当增大。

- `--temperature 0.01`  
  采样温度。数值很低，输出接近确定性，适合准确率评测。完全贪心可使用 `0`。

- `--top-p 0.2`  
  nucleus sampling 范围，只从累计概率最高的部分 token 中采样。

- `--delete-tmp-model`  
  每个 epoch 评测完成后删除临时 `.pth`，节省磁盘空间。去掉该参数则保留模型。

- `--limit 1000`  
  最多评测 1000 条有效样本。去掉此参数将评测整个 JSONL。

**可选参数**

- `--ctx-len 2048`  
  推理上下文长度，默认 `2048`。

- `--export-dtype bf16`  
  临时模型导出精度，可选 `bf16` 或 `fp32`，默认 `bf16`。

- `--log-every 50`  
  每评测 50 条样本打印一次进度。

- `--rwkv-dir .../RWKV-v6`  
  指定包含 `src/model.py` 的 RWKV-v6 目录。默认使用 `export_checkpoint.py` 所在目录。