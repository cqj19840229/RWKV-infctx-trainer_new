请在当前 RWKV-infctx-trainer 项目中新增一个多任务模型评测脚本，用于评估每个 epoch checkpoint 在指定 JSONL 数据集上的准确率趋势，并检查推理 prompt 和训练问答结构是否一致。

目标：
我有多个 epoch 的 DeepSpeed checkpoint，例如：

/mnt/data/cqj/checkpoint/epoch=epoch=0-step=step=3.ckpt
/mnt/data/cqj/checkpoint/epoch=epoch=1-step=step=6.ckpt
...
/mnt/data/cqj/checkpoint/epoch=epoch=30-step=step=93.ckpt

我希望逐个 epoch 测试在同一个 eval JSONL 数据集上的效果，输出每个 epoch 的准确率、标签 F1、格式错误率，看看准确率是否随着 epoch 稳步提高。

数据格式：
每一行是 JSON，例如：

{"text": [{"role": "system", "content": "SM2PROP"}, {"role": "smiles", "content": "C1(C#CC2=CC=CC=C2)=CC=CC=N1"}, {"role": "disease", "content": "['痤疮', '面部细纹', '银屑病']"}]}

或者：

{"text": [{"role": "system", "content": "fragment2indication"}, {"role": "fragment", "content": "C1CC=CC=N1"}, {"role": "indication", "content": "['呕吐']"}]}

重要要求：

1. 不要统一 role。
2. 保留原始 role，例如 system、smiles、disease、fragment、indication。
3. 根据 role 判断输入和答案：

   * system、smiles、fragment 是输入 role
   * disease、indication 是答案 role
4. 推理 prompt 必须和训练格式一致。
5. role 到文本前缀的映射为：
   system -> System
   smiles -> SMILES
   disease -> Disease
   fragment -> Fragment
   indication -> Indication
6. 对于 disease 样本，prompt 应该以 "\n\nDisease: " 结尾。
7. 对于 indication 样本，prompt 应该以 "\n\nIndication: " 结尾。
8. 目标答案是 disease 或 indication 的 content。

请新增脚本：

tools/eval_epochs_multitask.py

命令示例：

python tools/eval_epochs_multitask.py 
--checkpoint-dir /mnt/data/cqj/checkpoint
--eval-jsonl /mnt/data/cqj/testmodel/eval_multitask.jsonl 
--export-script /mnt/data/cqj/RWKV-infctx-trainer/RWKV-v6/export_checkpoint.py 
--tmp-model-dir /mnt/data/cqj/model/eval_tmp 
--output-csv /mnt/data/cqj/testmodel/eval_results/eval_by_epoch.csv 
--device cuda 
--strategy "cuda fp16" 
--max-new-tokens 80 
--temperature 0.01 
--top-p 0.2 
--delete-tmp-model 
--limit 1000

脚本功能：

1. 自动扫描 checkpoint-dir 下所有 "*.ckpt" 目录。
2. 从目录名解析 epoch 和 step，例如 epoch=epoch=28-step=step=87.ckpt 解析为 epoch=28、step=87。
3. 按 epoch 顺序评估。
4. 每个 checkpoint 评估前，如果目录下没有 latest 文件，则自动写入：
   latest 文件内容为：
   checkpoint
5. 调用 export_checkpoint.py 把 DeepSpeed checkpoint 临时导出为 .pth。
6. 加载导出的 .pth 进行推理。
7. 对 eval_jsonl 每条样本构造 prompt。
8. 生成模型输出。
9. 对输出做 stop 截断，遇到以下内容停止：
   "\n\nSystem:"
   "\n\nSMILES:"
   "\n\nFragment:"
   "\n\nDisease:"
   "\n\nIndication:"
   "<|im_end|>"
10. 解析预测标签。
11. 解析真实标签。
12. 计算指标。

解析标签要求：

1. 优先用 ast.literal_eval 解析类似：
   ['痤疮', '面部细纹', '银屑病']
2. 如果 literal_eval 失败，则去掉中英文括号、引号，按逗号、顿号、分号、换行切分。
3. 统一 strip 空格。
4. 空字符串过滤掉。

指标：

1. exact_match：预测字符串和真实字符串完全一致。
2. set_exact_match：预测标签集合和真实标签集合完全一致，不考虑顺序。
3. label_precision
4. label_recall
5. label_f1
6. format_error_rate：预测无法解析成非空标签列表的比例。
7. repeat_role_error_rate：输出里出现 System:、SMILES:、Fragment:、Disease:、Indication: 等 role 前缀的比例。
8. empty_output_rate：空输出比例。
9. task_name：按 system content 或答案 role 区分任务。
10. 每个任务单独统计指标。
11. 也输出 overall 总体指标。

输出 CSV 至少包含：
epoch
step
checkpoint_path
task
num_samples
exact_match
set_exact_match
label_precision
label_recall
label_f1
format_error_rate
repeat_role_error_rate
empty_output_rate
tmp_model_path

同时输出一个 detail JSONL，保存每条样本的评测详情：

--output-detail-jsonl /mnt/data/cqj/testmodel/eval_results/eval_details.jsonl

每行包含：
epoch
step
task
prompt
target_raw
prediction_raw
target_labels
prediction_labels
exact_match
set_exact_match
label_f1
format_error

磁盘要求：

1. 因为磁盘空间紧张，不要一次性导出所有 epoch。
2. 每次只导出一个 epoch 的 .pth。
3. 评测完成后，如果 --delete-tmp-model 开启，删除临时 .pth。
4. tmp_model_dir 不存在时自动创建。
5. output_csv 父目录不存在时自动创建。

推理部分：
请先检查项目现有的 RWKV 推理代码，例如 dragon_test.py 或现有 FastAPI 服务使用的推理逻辑，尽量复用已有加载模型和 generate 代码。
如果项目里没有可复用函数，则封装一个 infer_one(prompt) 函数，并在代码里清楚标注需要根据当前 RWKV 推理接口适配的位置。

额外检查：

1. 打印前 3 条样本的 prompt 和 target，帮助确认问答结构正常。
2. 如果 prompt 里出现 User: 或 Assistant:，打印 warning，因为当前训练格式应该是 System/SMILES/Disease 或 System/Fragment/Indication。
3. 如果答案 role 不在 disease、indication 中，跳过并 warning。
4. 如果一条样本有多个答案 role，只取最后一个答案 role 作为 target，前面的内容作为 prompt 的一部分。

最后请输出：

1. 修改了哪些文件。
2. 如何运行评测。
3. 如何查看 eval_by_epoch.csv。
4. 如何按 epoch 找最优 checkpoint。
5. 如何检查推理 prompt 是否和训练结构一致。
