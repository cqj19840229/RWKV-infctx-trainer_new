& 'C:\Users\56884\anaconda3\envs\rwkv\python.exe' C:\medical\RWKV-infctx-trainer\cqj\dataprocess\make_mixed_multitask_jsonl.py ^
  --input C:\path\sm2prop.jsonl:0.6 ^
  --input C:\path\fragment2indication.jsonl:0.3 ^
  --input C:\path\task3.jsonl:0.1 ^
  --output C:\path\mixed_multitask.jsonl ^
  --seed 42 ^
  --print-stats


& 'C:\Users\56884\anaconda3\envs\rwkv\python.exe' C:\medical\RWKV-infctx-trainer\cqj\dataprocess\make_mixed_multitask_jsonl.py ^
  --input C:\medical\RWKV-infctx-trainer\indication.jsonl:0.3 ^
  --input C:\medical\RWKV-infctx-trainer\bioavailability.jsonl:0.1 ^
  --output C:\medical\RWKV-infctx-trainer\mixed_multitask.jsonl ^
  --seed 42 ^
  --print-stats
  
powershell

& "C:\Users\56884\anaconda3\envs\rwkv\python.exe" `
  "C:\medical\RWKV-infctx-trainer\cqj\dataprocess\make_mixed_multitask_jsonl.py" `
  --input "C:\medical\RWKV-infctx-trainer\indication.jsonl:0.5" `
  --input "C:\medical\RWKV-infctx-trainer\bioavailability.jsonl:0.5" `
  --output "C:\medical\RWKV-infctx-trainer\mixed_multitask.jsonl" `
  --seed 42 `
  --print-stats

& "C:\Users\56884\anaconda3\envs\rwkv\python.exe" `
  "C:\medical\RWKV-infctx-trainer\cqj\dataprocess\make_mixed_multitask_jsonl.py" `
  --input "C:\medical\RWKV-infctx-trainer\indication.jsonl:0.75" `
  --input "C:\medical\RWKV-infctx-trainer\bioavailability.jsonl:0.25" `
  --output "C:\medical\RWKV-infctx-trainer\mixed_75_25.jsonl" `
  --seed 42 `
  --print-stats

`seed` 一样只能保证“在同一组参数下可复现”，不能保证“不同配比时条数一样”。  
真正决定合成后数据记录数的是：

- 各数据集原始条数
- 你设定的比例
- 是否指定 `--total-size`

如果**不指定** `--total-size`，脚本会用“最大数据集 / 它的目标比例”来反推总条数，所以比例一变，总条数通常就会变。这是正常的。

**怎么理解**

假设两个数据集：

- 小集：`375`
- 大集：`1125`

如果配比是 `0.25 / 0.75`：

- 推导总量约 `1125 / 0.75 = 1500`
- 结果约是 `375 + 1125`
- 基本不额外放大小集

如果配比是 `0.5 / 0.5`：

- 推导总量约 `1125 / 0.5 = 2250`
- 小集会被上采样到 `1125`
- 总量明显变大

所以同一个种子下，比例不同，输出条数不同，完全合理。

**推荐比例**

1. 保持原始数据分布  
用在：先做基线训练，想看“自然数据分布下模型表现”  
推荐：`0.25 / 0.75`

2. 轻度增强小任务  
用在：小数据集重要，但不想过度重复  
推荐：`0.35 / 0.65` 或 `0.4 / 0.6`

3. 强调任务平衡  
用在：两个任务同等重要，担心小任务被大任务淹没  
推荐：`0.5 / 0.5`

4. 强行偏向小任务  
用在：小任务是核心目标，大任务只是辅助  
推荐：`0.6 / 0.4` 甚至更高  
这个要小心，小数据会重复很多，容易过拟合

**我更建议的实践**

- 第一轮：`0.25 / 0.75`
  看自然分布基线
- 第二轮：`0.4 / 0.6`
  看小任务是否明显改善
- 第三轮：`0.5 / 0.5`
  看继续拉平是否还有收益

如果你想**只比较比例，不让总条数跟着变**，那就一定加 `--total-size`。  
例如固定总量 1500：

```powershell
& 'C:\Users\56884\anaconda3\envs\rwkv\python.exe' C:\medical\RWKV-infctx-trainer\cqj\dataprocess\make_mixed_multitask_jsonl.py ^
  --input C:\path\small.jsonl:0.4 ^
  --input C:\path\large.jsonl:0.6 ^
  --output C:\path\mixed_1500.jsonl ^
  --total-size 1500 ^
  --seed 42 ^
  --print-stats
```

这样你换成 `0.25/0.75`、`0.4/0.6`、`0.5/0.5` 时，**总条数都还是 1500**，更适合做对比实验。

如果你愿意，我可以直接按你这两个数据集给你列一张表，把 `0.25/0.75`、`0.4/0.6`、`0.5/0.5` 三种情况下的最终条数都算出来。