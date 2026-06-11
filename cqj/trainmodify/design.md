请在当前 RWKV-infctx-trainer 项目中实现“多任务训练 multitask training”支持。

目标：
我有多个任务数据集，每个任务的数据量可能差异很大。训练时希望模型同时学习多个任务，并且不要让大数据任务淹没小数据任务。

重要要求：

1. 不要统一 role。
2. 不要把 role 强制改成 user/assistant。
3. 保留每个任务自己的原始 role。
4. 多任务数据格式类似：

任务一 SM2PROP：
{"text": [{"role": "system", "content": "SM2PROP"}, {"role": "smiles", "content": "C1(C#CC2=CC=CC=C2)=CC=CC=N1"}, {"role": "disease", "content": "['痤疮', '面部细纹', '银屑病']"}]}

任务二 fragment2indication：
{"text": [{"role": "system", "content": "fragment2indication"}, {"role": "fragment", "content": "C1CC=CC=N1"}, {"role": "indication", "content": "['呕吐']"}]}

任务三可能是：
{"text": [{"role": "system", "content": "xxx_task"}, {"role": "xxx_input", "content": "..."}, {"role": "xxx_output", "content": "..."}]}

请实现一个可选的多任务训练数据加载方式，支持多个数据集和任务采样权重。

功能要求：

1. 默认关闭，不影响现有单任务训练。
2. 开启后支持多个数据集路径。
3. 每个数据集可以配置任务名、路径、采样权重。
4. 训练时按任务权重动态采样。
5. 小数据集允许重复采样，也就是上采样。
6. 大数据集可以按权重下采样。
7. 支持 fixed seed，保证可复现。
8. 支持 DDP / DeepSpeed 多 GPU 训练，不同 rank 的采样序列不能完全一样。
9. 支持每个 epoch 重置随机种子，例如 seed + epoch + rank。
10. 支持 epoch_samples，控制每个 epoch 总训练样本数。
11. 如果 epoch_samples 未指定，可以根据最大数据集和采样权重自动估计。
12. 不修改 JSONL 每一行的内容，只控制采样。
13. 保留现有 conversation_format、conversation_sender_value_map、conversation_sender_mask 逻辑。
14. 只要 YAML 里声明了所有 role，就可以正常训练。
15. 输出 role 继续由 conversation_sender_mask 控制。

期望 YAML 配置示例：

data:
multitask:
enabled: true
sampling_strategy: task_balanced
sample_unit: sample
seed: 42
epoch_samples: 100000
datasets:
- name: sm2prop
path: /opt/chenqiujuan/data/sm2prop.jsonl
weight: 0.6
- name: fragment2indication
path: /opt/chenqiujuan/data/fragment2indication.jsonl
weight: 0.3
- name: task3
path: /opt/chenqiujuan/data/task3.jsonl
weight: 0.1

sample_unit 支持：

1. sample：每个样本按任务权重随机选择任务。
2. batch：每个 batch 先按任务权重选择任务，整个 batch 来自同一个任务。

默认推荐：
sample_unit: sample

采样逻辑：

* 如果权重为 0.6、0.3、0.1，那么一个 epoch 内样本比例应大致接近 60%、30%、10%。
* 如果某个任务数据少，允许重复抽样。
* 如果某个任务数据多，按权重随机抽样。
* 如果 weight 之和不是 1，自动归一化，并打印 warning。
* 如果某个数据集 path 不存在，直接报错。
* 如果某个数据集为空，直接报错。
* 中文内容必须正常处理，使用 utf-8 读取。

YAML 里的 role 配置示例：

conversation_sender_value_map:
system: System
smiles: SMILES
disease: Disease
fragment: Fragment
indication: Indication
xxx_input: XxxInput
xxx_output: XxxOutput

conversation_sender_mask:
system: false
smiles: false
fragment: false
xxx_input: false
disease: true
indication: true
xxx_output: true

其中：

* 输入 role 设置为 false。
* 输出答案 role 设置为 true。
* system 通常设置为 false。

日志要求：
训练启动时打印每个任务的信息：

task name
dataset path
original_count
sampling_weight
estimated_samples_per_epoch
upsample_or_downsample 状态

测试要求：

1. 用两个小 JSONL 文件测试 70/30 采样。
2. 用三个小 JSONL 文件测试 60/30/10 采样。
3. 打印前 1000 个 sample 的 task 分布，确认比例接近配置权重。
4. 测试 multitask.enabled: false 时，原来的单任务训练流程不受影响。
5. 测试 DDP / DeepSpeed 下不同 rank 的采样序列不完全相同。
6. 给出一个最小训练命令：

python3 /opt/chenqiujuan/RWKV-V1/RWKV-v6/lightning_trainer.py fit 
-c /opt/chenqiujuan/config/v3/config-h100-8gpu.yaml

请最后输出：

1. 修改了哪些文件。
2. 新增了哪些配置项。
3. 示例 YAML。
4. 如何运行训练。
5. 如何验证采样比例。
6. 如何回退到原来的单任务训练。
