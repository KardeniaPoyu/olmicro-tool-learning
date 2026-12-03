# Olmicro 的工具学习曲线能回答什么研究问题？

截至 2026 年 12 月 2 日，已有工作分别研究了工具选择与结果读取的错误、同题换证据后的回答变化，以及中间检查点的可微调性。这让我们可以问一个更具体的问题。在同一条预训练轨迹上，哪个检查点更快学会根据字段名读取返回值？把选工具的训练损失去掉，会怎样改变这个次序？Ai2 于 2026 年 11 月 30 日发布 Olmicro，275M 模型的 Stage 1 有 163 个公开分支，允许在同一模型、分词器和训练轨迹上复查这个问题。[Ai2 发布说明](https://allenai.org/blog/olmicro) · [275M 检查点说明](https://huggingface.co/allenai/olmicro-275m-base)

## 最接近的已有工作

| 原始研究 | 作者已经测过什么 | 对本项目的约束 |
|---|---|---|
| Toolformer，2023 年 2 月 | Schick 等通过自监督训练，使模型学习何时调用哪个 API、如何给参数，以及怎样利用返回值继续预测。 | 学会将调用和作答串起来已有直接先例。这里比较不同预训练起点达到同一行为标准所需的监督。[论文](https://arxiv.org/abs/2302.04761) |
| Amuro and Char，2024 年 8 月初版，与 Overtrained Language Models Are Harder to Fine-Tune，ICML 2025 | 前者比较 OLMo 中间检查点。在 MNLI 上，微调前表现变化很小，微调后晚期表现更好。后者发现，在一些指令微调和多模态设置下，延长预训练反而会降低微调后的表现。 | 晚期的优势需要注明任务、预算、可训练参数和优化器。零步排名无法概括适应速度这一点已有证据。[Amuro and Char](https://arxiv.org/abs/2408.06663) · [Springer 等](https://proceedings.mlr.press/v267/springer25a.html) |
| ASAP，2026 年 10 月预印本 | Qin 等用轨迹续写、参考前缀与恢复策略，让基座模型执行软件工程和深度研究任务，发现相同预训练轨迹的不同检查点可以表现出不同的代理行为。 | 代理行为随预训练步变化已有直接先例。ASAP 测试当下能表现出的行为。本实验在各个检查点追加等量监督，追踪更新后的变化。[论文](https://arxiv.org/abs/2610.19425) |
| ToolFailBench，2026 年 7 月，与 How Good Are LLMs at Processing Tool Outputs?，EACL 2026 | Soni 将跳过工具、忽略结果等错误分开计分，也设置了可以直接答的题。Kate 等让 15 个模型处理结构化 JSON 返回，观察到答案受结构、规模、推理难度及提示策略影响。 | 路由与读取分别打分、把工具回包独立拿来测，均有先例。这里另测同一检查点在两种训练损失下，读值学习曲线如何分岔。所有测试题都需要工具。[ToolFailBench](https://arxiv.org/abs/2607.04686) · [Kate 等](https://aclanthology.org/2026.eacl-long.134/) |
| Entity-Based Knowledge Conflicts，EMNLP 2021，与 EviScope，GroundLM 2026 | Longpre 等保留问题，替换上下文中的答案实体，测模型依赖记忆还是文中证据。Deswal 构造同题四种证据条件，以配组指标检查证据增删、干扰和冲突的影响。 | 固定问题和配对计分均有先例。本项目使用临时箱号与有明确真值的工具，可以把正确工具的当前值、历史值和另一工具的返回逐项控制。[Longpre 等](https://aclanthology.org/2021.emnlp-main.565/) · [EviScope](https://aclanthology.org/2026.groundlm-1.20/) |
| How Training Data Shapes the Use of Parametric and In-Context Knowledge，ACL 2026 | Kim 等用合成语料操纵数据性质，并沿真实预训练过程追踪参数知识与上下文知识的使用。 | 上下文依赖随预训练变化也是已有问题。这套实验用公共权重测下游适应，无法定位预训练语料中起作用的文档或属性。[论文](https://aclanthology.org/2026.acl-long.1064/) |

## 如何区分能成立的解释

1. **字段位置捷径。** 两个字段都出现颜色时，抄首字段也能在部分反事实题对上双对。四项绑定测验固定颜色次序、互换字段角色，再覆盖相反的颜色排列。全对证明该策略能在这组文本中辨认角色。已有长上下文工作测到键值检索对位置敏感，这给出了控制位置的理由。短回包上的首字段偏好，其行为成因仍需单独验证。[Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) · [本项目测前约定](protocol.md)
2. **动作监督影响读值。** 在相同的教师返回、训练顺序和答案损失系数下，比较只学读值和联合训练。若去掉动作损失后，早期检查点相对自己的读值曲线提升更多，并缩小与晚期的差距，才支持动作监督增加了早期学习成本。主检验看固定更新区间的曲线面积，以容纳早期检查点零步表现已经很好的情况。即使消融出现差异，要归因到梯度方向冲突，也需另测两个损失的梯度及其干预效果。[测前判据](protocol.md) · [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
3. **词面或模板熟悉度。** 只换问法与只换回包键名是两项不同的外推。只在原字段名成功，结论应保留字段名条件。Lee 等通过调整小模型的工具名与参数名改变了调用效果，为检验词面依赖提供了直接动机。他们观察的是调用格式，本实验还测返回值的字段名。[Lee 等，ACL 2026](https://aclanthology.org/2026.acl-long.948/) · [本项目三种格式](protocol.md)

## 发表定位与检索边界

可独立交付的贡献是一个 CPU 可运行的行为实验。它在同一条预训练轨迹上，以相同监督预算对照两个损失，记录模型在每个成对世界的路由与读值。读者可以从原始预测证伪“模型只是抄第一个颜色”，也能重新计算换字段名造成的差异。技术文章可以围绕一个看似已经答对、换一个值就失败的箱号展开。研究稿则应报告配对的处理效应、不同顺序的结果及迁移失败。若排名和效应高度依赖单个字段名，这本身足以写成一则关于评估设计的研究记录。

本轮按 “pretraining checkpoints + agentic/tool evaluation”“intermediate checkpoints + fine-tuning”“tool response processing”“paired counterfactual evidence” 等关键词，定向核查 ACL Anthology、PMLR、arXiv、NeurIPS 和 Ai2 原文。上述检索定位到了多个分别覆盖核心手段的近邻。它不能确立研究优先权。一条预训练轨迹、一次训练集生成、少数问法和候选词约束，足以支持该条件下的适应曲线。跨模型规律、通用工具能力和具体注意力回路仍是独立的待检验主张。

## 对追加“按问题切键”实验的检索补充

2026 年 12 月 3 日补查实体与属性绑定研究。Feng 和 Steinhardt 在上下文中改变实体与属性的对应关系，并干预模型内部表征来检验绑定机制。Gur-Arieh 等还研究了不同绑定检索机制共同影响模型行为。这些工作已经明确区分“给定上下文”和“查询上下文中的哪一个实体”。因此，切换所问字段本身也属于有先例的干预。本项目关注的是同一回包和等量监督下、不同训练配方能否学会切换目标，用行为验收来测。还没有做激活替换或注意力头干预，不能借用这些论文的内部机制结论解释 Olmicro。[Feng 与 Steinhardt](https://arxiv.org/abs/2310.17191) · [Mixing Mechanisms](https://arxiv.org/abs/2510.06182) · [本项目追加约定](role-protocol.md)
