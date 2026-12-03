# Olmicro Tool Learning

同一个小语言模型在预训练早、中、晚期，需要多少监督才能先查对工具、再读对当前值？本项目用 275M 参数的 Ai2 Olmicro、可在双线程 CPU 上运行的微调脚本，以及能独立复算的成对工具结果来研究这个问题。

[中文技术博客](docs/blog.md) · [离线交互文章](article.html) · [科研判断与验收](docs/research-note.md) · [相关研究](docs/related-work.md) · [English quickstart](README.en.md)

<!-- measured:start -->

**满分的适用范围。** 晚期模型在 32 个新箱号上通过全部 16 项时，正确工具已经给定，答案只从红蓝中选。512 条提示去掉箱号后，只有 32 种；混合监督见过全部 32 种。只用训练标签查表就能逐项重现模型的选择。在另外 8 个新箱号上，两个训练顺序的红蓝二选一都为 128/128；同一位置的全词表首选直接给出正确颜色的分别只有 26/128 和 22/128。进一步从训练中扣下一半“工具、字段位置、所问字段”组合，四条晚期轨迹在异色回包上均为已见 32/32、未见 0/32。跨预训练阶段的原实验测到了这种有限词汇下的学习曲线。早期检查点去掉选工具损失后，前 64 次更新的读值平均通过率低了 5.34 个百分点。[高分复核与迁移实测](docs/saturation.md)

<!-- measured:end -->

## 一分钟试出位置捷径

在 Python 3.12 下运行，无需下载模型或安装依赖。

```bash
python3 bench.py --rule first --format familiar
python3 bench.py --rule field --format familiar
python3 bench.py --rule blind --format familiar
```

每个格式有 32 道题。第一条规则选对工具，随后抄第一个颜色。它在 64 个单次作答中答对 48 次，在 32 个反事实题对中通过 16 对。当相同的红蓝排列分别配上“当前”和“历史”两种标签时，要求四个排列都正确，它通过 0 题。按字段取值的规则三个指标均满分。始终直接猜红的规则单次命中 32/64，端到端双世界通过 0/32。

| 指标 | 一题如何得分 |
|---|---|
| `route_ok` | 模型第一步在两个工具和两个直接答案中选中正确工具 |
| `strict_pair` | 选对工具，当前值分别设为红和蓝时两次均答对 |
| `oracle_pair` | 强制给正确工具和回包，两个世界均答对 |
| `binding4_oracle` | 强制给正确工具，当前值与历史值冲突，交换字段位置并交换颜色后四次均答对 |
| `binding4_strict` | 自主路由正确且上述四次均答对 |

## 接入自己的打分器

实现 `score(prompt, choices)`。返回与候选顺序相同的有限分数，数值最大者胜。允许返回列表、元组或迭代器。模型只收到提示文本和允许接续的词，不会收到题号之外的潜在状态、答案或阶段信息。每个不同输入只调用一次打分器，适用于确定性策略。示例可以直接运行。

```python
from collections import Counter
from bench import evaluate, rule_policy

score = rule_policy("first")  # Replace with your model's next-token scorer.
counts = Counter()
for row, item in evaluate(score, formats=("familiar",)):
    counts.update(item)
print(counts["strict_pair"], counts["binding4_oracle"])  # 16 0
```

实验用的 Olmicro 计算带前导空格的单 token 候选分数。其他分词器需要自行定义候选文本的打分方法。用 `python3 bench.py --rule first --traces demo.jsonl.gz` 可导出规则策略逐题原始记录。

## 从归档验收结果

发行包内含正式预测。在解包目录执行下列命令，根据原始 logits 重建动作、答案、32 题配组指标与测前规定的判决。

```bash
sha256sum -c MANIFEST.sha256
python3 -m unittest discover -s tests
python3 analyze.py --out results
```

[summary.csv](results/summary.csv) 有 18 条训练轨迹在各测点和格式的计数。[interaction.csv](results/interaction.csv) 有各顺序、阶段、格式下的配对学习曲线面积。[verification.json](results/verification.json) 记录完整性、原始文件哈希和判据。[item_scores.csv.gz](results/item_scores.csv.gz) 保留逐题得分。每条轨迹的 `jsonl.gz` 与 `meta.json` 位于 `results/s<预训练步>/`。仅需查看数据结构可直接打开 [一条真实记录](examples/trace.json)。

## 从官方权重重跑

使用 Linux x86_64、Python 3.12、Bash、curl 及约 4 GiB 可用硬盘。LA 实测机器为 Xeon Silver 4210R，8 vCPU，约 15.6 GiB 内存。安装和下载使用网络，训练、绘图和评分均可在依赖就绪后离线运行。模型进程设置 nice 15、空闲 I/O 优先级和两个 CPU 线程。各阶段实测耗时和内存见[运行记录](docs/runtime.md)。

```bash
./setup.sh
python3 fetch.py
./reproduce.sh replay
diff results/summary.csv replay/summary.csv
./cpu.sh verify_native.py --out replay
```

单条训练可用 `./cpu.sh run.py 1000 --arms read --seeds 17 --out replay-one`。完整复跑命令串行运行 3 个固定提交的 Stage 1 检查点。训练联合分支和仅读值分支时都会重置模型和优化器，4 次遍历使用同一组 128 道训练题。32 道测试题与前次预实验的全部箱号互斥。模型配置、分词器和 PyTorch 版本固定，权重下载时逐文件核验官方 SHA-256。独立重演脚本绕过冻结层缓存，重算训练及官方原生前向。[测前方案](docs/protocol.md) · [官方模型卡](https://huggingface.co/allenai/olmicro-275m-base)

## 复查“当前”与“之前”切换实验

这一探索性对照只用晚期检查点和训练顺序 17、47。它重新从原权重训练，固定 32 个此前从未出现过的测试箱号。每条回包分别问当前值和历史值，并核验问句分词只差一个 token。八项冲突回包之外另设八项同色回包，检验“问历史就把当前颜色反过来”的捷径。[同色对照](docs/agreement-control.md) · [测前设计](docs/role-protocol.md) · [八项结果](results/roles/summary.csv)

```bash
python3 roles.py analyze --out results/roles
./cpu.sh roles.py run --out replay/roles
diff results/roles/summary.csv replay/roles/summary.csv
```

## 复核满分、迁移与未见组合

先用 Python 标准库从存档逐题复算。第一条命令还原原训练提示并测量重叠，第二条重算新问法、字段名、颜色和全词表首 token，第三条重算有意扣下训练组合的对照。

```bash
python3 template_audit.py
python3 score_saturation.py --out results/saturation
python3 composition.py analyze --out results/composition
```

取得官方权重后，可运行以下命令重演两个对照。

```bash
./cpu.sh saturation.py --out replay/saturation
python3 score_saturation.py --out replay/saturation
diff results/saturation/summary.csv replay/saturation/summary.csv
./cpu.sh composition.py run --out replay/composition
diff results/composition/summary.csv replay/composition/summary.csv
```

[满分复核的测前约定](docs/saturation-protocol.md) · [查表匹配明细](results/saturation/template-audit.json) · [结果与复跑命令](docs/saturation.md)

## 重画图与离线文章

```bash
source/uv venv --python /usr/bin/python3 .cache/plotvenv
UV_CACHE_DIR="$PWD/.cache/uv" source/uv pip install --python .cache/plotvenv/bin/python matplotlib==3.10.8
MPLCONFIGDIR="$PWD/.cache/mpl" .cache/plotvenv/bin/python plot.py --out results
.venv/bin/python render_article.py
```

[第一幅图](results/reading-curves.png) 显示在正确工具已给定时，通过同题换值的速度。[第二幅图](results/format-transfer.png) 显示训练到第 32 次更新后，改写问题或更换字段名的表现。这两幅图的跨顺序范围描述相同训练集的三种顺序。[第三幅图](results/composition/learning-curves.png) 单独画出两个镜像划分中已见与未见组合的训练曲线，每折两种顺序。实验单位和外推边界见[研究记录](docs/research-note.md)。

原项目代码、合成数据及文档使用 [Apache License 2.0](LICENSE)。权重和第三方软件从各自发布者获取，见 [NOTICE](NOTICE)。

[逐题迁移对照](results/paired-transfer.csv) 按同一箱号列出两种写法都对、只有原写法对、只有改写对和两种都错的数量，用于追查一个总分差来自哪些题对。分支、顺序与更新数保持相同。
