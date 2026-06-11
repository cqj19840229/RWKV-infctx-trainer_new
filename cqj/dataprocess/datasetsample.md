请在当前项目中新增一个“多数据集、多任务 JSONL 重采样混合脚本”，用于 RWKV-infctx-trainer 多任务训练前的数据均衡采样。

背景：
我有多个 JSONL 数据集，每个数据集代表一个任务。每一行都是一个 JSON 对象，格式类似：

任务一 SM2PROP：
{"text": [{"role": "system", "content": "SM2PROP"}, {"role": "smiles", "content": "C1(C#CC2=CC=CC=C2)=CC=CC=N1"}, {"role": "disease", "content": "['痤疮', '面部细纹', '银屑病']"}]}

任务二 fragment2indication：
{"text": [{"role": "system", "content": "fragment2indication"}, {"role": "fragment", "content": "C1CC=CC=N1"}, {"role": "indication", "content": "['呕吐']"}]}

任务三也可能是类似格式：
{"text": [{"role": "system", "content": "xxx_task"}, {"role": "xxx_input", "content": "..."}, {"role": "xxx_output", "content": "..."}]}

要求：

1. 不要把 role 统一成 user/assistant，必须保留每个数据集原始 role，例如 system、smiles、disease、fragment、indication、xxx_input、xxx_output 等。

2. 脚本只能按行读取、抽样、混合、打乱、写出，不能修改每一行 JSON 的内容。

3. 新增脚本路径建议为：
   tools/make_mixed_multitask_jsonl.py

4. 脚本支持传入多个数据集路径和采样比例，例如：

   python tools/make_mixed_multitask_jsonl.py 
   --input /opt/chenqiujuan/data/sm2prop.jsonl:0.6 
   --input /opt/chenqiujuan/data/fragment2indication.jsonl:0.3 
   --input /opt/chenqiujuan/data/task3.jsonl:0.1 
   --output /opt/chenqiujuan/data/mixed_multitask.jsonl 
   --seed 42

5. --input 可以传多次，每个格式为：
   path:ratio

   例如：
   --input file1.jsonl:0.6
   --input file2.jsonl:0.3
   --input file3.jsonl:0.1

6. 如果 ratio 加起来不是 1，自动归一化，并打印 warning。

7. 如果某个数据集数据量不足，需要对该数据集进行有放回上采样，也就是使用 random.choice 重复抽样。

8. 如果某个数据集数据量过多，可以进行下采样。

9. 支持两种生成总量策略：
   A. 如果用户指定 --total-size，则最终输出 exactly total_size 条。
   B. 如果用户没有指定 --total-size，则以最大数据集和它的采样比例作为基准，自动推算最终总量。

   例如：
   file1 有 100000 条，ratio=0.7；
   file2 有 1000 条，ratio=0.3；
   如果不指定 total-size，则 total_size ≈ 100000 / 0.7，file2 会被上采样到约 total_size * 0.3 条。

10. 支持参数：
    --input path:ratio，可以传多次
    --output 输出 jsonl 文件
    --seed 随机种子，默认 42
    --total-size 可选，指定最终混合数据总条数
    --shuffle 是否打乱，默认 true
    --no-shuffle 关闭打乱
    --validate-json 是否检查每一行是不是合法 JSON，默认 true
    --no-validate-json 关闭 JSON 校验
    --print-stats 输出每个数据集原始数量、采样后数量、目标比例、实际比例

11. 脚本必须能处理中文，读写都使用 utf-8。

12. 如果某个输入文件不存在，直接报错。

13. 如果某个输入文件为空，直接报错。

14. 输出文件父目录不存在时自动创建。

15. 写出前先写到临时文件，例如 output.tmp，成功后再 rename 成正式输出文件，避免中途失败产生坏文件。

16. 打乱时使用 seed 保证可复现。

17. 代码需要有类型注解，结构清晰，包含 main()。

18. argparse help 信息要清楚。

19. 运行结束后打印统计信息，例如：
    dataset path
    original_count
    sampled_count
    target_ratio
    actual_ratio
    upsample_or_downsample

20. 请同时给出使用示例，包括：

* 两个数据集 70/30 混合
* 三个数据集 60/30/10 混合
* 指定 --total-size 的用法
* 查看输出前 5 行的命令

示例命令一：两个数据集

python tools/make_mixed_multitask_jsonl.py 
--input /opt/chenqiujuan/data/sm2prop.jsonl:0.7 
--input /opt/chenqiujuan/data/fragment2indication.jsonl:0.3 
--output /opt/chenqiujuan/data/mixed_70_30.jsonl 
--seed 42 
--print-stats

示例命令二：三个数据集

python tools/make_mixed_multitask_jsonl.py 
--input /opt/chenqiujuan/data/sm2prop.jsonl:0.6 
--input /opt/chenqiujuan/data/fragment2indication.jsonl:0.3 
--input /opt/chenqiujuan/data/task3.jsonl:0.1 
--output /opt/chenqiujuan/data/mixed_60_30_10.jsonl 
--seed 42 
--print-stats

示例命令三：指定最终总条数

python tools/make_mixed_multitask_jsonl.py 
--input /opt/chenqiujuan/data/sm2prop.jsonl:0.6 
--input /opt/chenqiujuan/data/fragment2indication.jsonl:0.3 
--input /opt/chenqiujuan/data/task3.jsonl:0.1 
--output /opt/chenqiujuan/data/mixed_total_100000.jsonl 
--total-size 100000 
--seed 42 
--print-stats

查看输出前 5 行：

head -5 /opt/chenqiujuan/data/mixed_60_30_10.jsonl

另外，请提醒我：训练配置 YAML 里仍然需要声明所有会出现在数据里的 role。

例如如果数据里包含：

system
smiles
disease
fragment
indication
xxx_input
xxx_output

那么 YAML 里需要类似：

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

其中输入 role 设置为 false，输出答案 role 设置为 true。

目标：
通过对小数据集上采样、对大数据集必要时下采样，让多个任务在训练时按照指定比例出现。例如：
SM2PROP 60%
fragment2indication 30%
task3 10%

这样可以避免大数据任务淹没小数据任务。
