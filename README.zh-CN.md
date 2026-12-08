# NexaloidHMM

BMES HMM 的训练数据、评测工具、发布产物，以及用于未知词恢复的可选 Nexaloid
CandidateProvider 插件。

本仓库刻意保持很小：运行时绑定、包发布与分词核心都在 `Nexaloid`。

[English](README.md) · **中文**

## 目录

```text
data/tasks/unk_hmm/     训练数据、留出用例、模型、词表、指标
data/releases/hmm/      导出的运行时产物与 manifest
tools/                  训练、评测、质量门禁、导出、合成辅助
plugins/                可选的 Zig HMM lattice 插件源码
include/                Nexaloid 插件 ABI 头文件
```

## 校验当前产物

```powershell
python tools/check_hmm_quality.py
python tools/export_nxhmm.py
python tools/check_nxhmm.py
```

当前期望产物：

```text
path   data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm
sha256 2e2050050dd8dd541de7533c478b5e02b07251ff4ecda284eb3353fc27312dab
```

同步到同级的 `Nexaloid` 检出：

```powershell
python tools/sync_nxhmm_to_nexaloid.py --nexaloid-dir ..\Nexaloid
```

## 发布

CI 会验证入库的训练资产能重建并校验 `.nxhmm` 发布产物。

用 `Release HMM Artifact` 工作流把当前 `.nxhmm`、校验和与 manifest 发布到 GitHub Release。
若要同时向 `Nexaloid` 开一个同步 PR，设置：

```text
sync_repo=Nexaloid/Nexaloid
NEXALOID_SYNC_TOKEN=<有目标仓库 push + PR 权限的 token>
```

## 重建模型

```powershell
python tools/train_bmes_hmm.py --train data/tasks/unk_hmm/train_wordhub.txt --out data/tasks/unk_hmm/bmes_hmm_wordhub.json
python tools/check_hmm_quality.py
python tools/export_nxhmm.py
python tools/check_nxhmm.py
```

## 可选合成数据

Sogou + DeepSeek 的合成数据脚本随仓库提供，但依赖本地 WordHub 数据与 `DEEPSEEK_API_KEY`。

```powershell
python tools/synthesize_sogou_hmm_data.py --wordhub G:\WordHub --limit 3000 --batch-size 20 --base-url https://api.deepseek.com
python tools/build_unk_hmm_training.py --wordhub G:\WordHub
```

默认训练构建器只使用合成行中当前高置信的那一片。

## 构建插件

```powershell
zig build-lib -dynamic -lc --name nexaloid_plugin_hmm_lattice plugins/hmm_lattice_plugin.zig
```

从 Nexaloid 加载插件时这样写配置：

```json
{"artifact":"data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm","hmm_score":-14.0,"lexicon_score":-5.0,"thread_safe":true}
```

要传 JSON 而不是裸的产物路径。`thread_safe` 只能在配置里声明；没有它的插件会强制核心的批量
路径串行执行（实测 8 线程批量慢 1.45 倍）。`Nexaloid/tools/hmm_thread_safe_benchmark.py`
可复现这个测量。Python 与 Node 绑定会从 `manifest["runtime"]` 生成这份配置。

## 插件运行时行为

插件刻意保守，不会覆盖已有的证据：

- `lexicon_score`（默认 `-5.0`）给有词表支撑的候选打分。它高于逐字回退（-10）、低于普通词典
  词，所以提示既不能切开也不能压过更长的基座词典词条。
- `max_unknown_len`（默认取产物头部值，当前 `2`）限制纯 HMM token。更长的解码会被丢弃，而不是
  把几个已知词合并起来。
- 插件候选不得替换同跨度的基座词典词，也不得切开或落在多字基座词内部。完全包含基座词的跨度
  仍然允许，所以实体式的超跨度仍可用。

## 两个不同的质量数字

本仓库历史上只报一个数字，而那不是运行时的数字。现在两者分开，且都由机器产出：

| 区块 | 解码器 | 400 例 WordHub 留出 |
|---|---|---|
| `manifest["quality"]` | Python 词表 lattice DP（`tools/eval_bmes_hmm_lattice.py`） | `400/400`，token F1 `1.0000` |
| `manifest["runtime_plugin_baseline"]` | 随包 `hmm_lattice` 插件 + 真实核心（`Nexaloid/tools/hmm_runtime_baseline.py`） | `332/400`，token F1 `0.9409` |
| 同上，但不装插件 | 仅基座词典 | `273/400`，token F1 `0.8839` |

本 README 的早期版本声称运行时插件是 `0.9592` / `360-400`。那个数字在**当前构建上无法复现**，
应视为错误；实测值是 `0.9409` / `332-400`。

从同级检出重新生成运行时区块（需要已构建的核心与 `zig`）：

```powershell
python ..\Nexaloid\tools\hmm_runtime_baseline.py
python tools\export_nxhmm.py   # 把基线写进 manifest
python tools\check_nxhmm.py    # 基线对该产物或评测集过期时报错
```

**已知的评测弱点，现在是被测量而不是被假设。** `check_nxhmm.py` 会报告
`heldout_lexicon_overlap`，当前 `0.9826`：`eval_wordhub.tsv` 里 1,786 个期望词中有 1,755 个
就在产物自带的词表里，400 例中 369 例（92.25%）只靠查词典就能完全覆盖。这就是运行时通道归因
在该集合上显示 `+0.0000` 的原因——那是**循环论证**，不是解码器死了。

用词表丢弃（dropout）诚实地测解码器：保留金标，但在解码时把这些词从词表里去掉。

```powershell
python tools\eval_hmm_dropout.py --rates 0.5 1 --seeds 3
python ..\Nexaloid\tools\hmm_runtime_baseline.py --scores -14 --lexicon-dropout 1
```

2026-11-30 测量，把所有可丢弃的金标词都丢弃：

| 测量 | 结果 |
|---|---|
| Python lattice token F1 | `0.7775`（`166/400` 完全正确） |
| 2 字恢复率 | `0.9894`（1497/1513） |
| 超过 `max_unknown_len` 的恢复 | 各长度（3 字以上）均为 `0` |
| 运行时插件，仅词表通道 | `273/400`，token F1 `0.8851` |
| 运行时插件，含 BMES 通道 | `296/400`，token F1 `0.9048` |
| 运行时 BMES 边际贡献 | **+23 例完全正确，+0.0198 token F1** |

2026-11-30 上午由此得出两个结论，**第一个是错的**，下面更正，并保留可见——它正好说明这套评测
是如何误导人的。

1. ~~解码器有效。~~ 这里的 `+23 例` 测的是恢复**词典**此前认证过的词，因为 `eval_wordhub.tsv`
   的分词继承自与词表相同的 WordHub 切片。对照人工判断，符号会翻转——见下文「真实文本，人工
   判定」。
2. `max_unknown_len = 2` 是硬天花板。479 个可丢弃金标词中有 223 个（46.6%）超过 2 字，每次都
   得 `0/N`。这一条成立：它是解码器约束的性质，不是标注的性质。

## 真实文本，人工判定

36 条真实评论句经人工裁决（`data/tasks/unk_hmm/eval_real.tsv`；34 条计分，2 条因源文本含
字面空格、`text<TAB>word word` 无法表示而丢弃）。对照该金标：

| 配置 | 完全正确 | token F1 |
|---|---:|---:|
| 仅基座词典，无插件 | **23 / 34 可用（整体 23/36）** | **0.9538** |
| 随包插件，仅词表通道 | 19 / 36 | 0.9374 |
| 随包插件，仅 BMES 通道 | 14 / 36 | 0.8972 |
| 随包插件，双通道 | **7 / 36** | **0.8761** |
| Python lattice 解码器（那个 `1.0000` 门禁） | 1 / 34 | 0.6259 |
| Python 纯 Viterbi | 1 / 34 | 0.4137 |

**HMM 插件在真实文本上是净回归。** 它让切分比什么都不做更差：`-16` 句完全正确、`-0.078`
token F1，BMES 通道边际贡献 `-0.0613`。两个通道各自都有害，合起来更差。`check_nxhmm.py`
每次运行都会打印 `REGRESSION`。

同一份标注还支持两个事实：

- 真实文本上的词表重叠只有 **0.4481**，34 句中 **0 句**能只靠查词典答对——而 WordHub 留出集
  上是 98.26% 重叠、92.25% 完全覆盖。旧的评测集测的根本不是同一件事。
- 插件在这批句子里提出的 42 个不同跨度中，标注人**接受 13、拒绝 29**（61% 的合并被拒）。
  仅 `好的` 就在 8 句里被拒。插件**过度合并**：合并形容词 + 的、副词 + 形容词（`又薄`、
  `又贵`、`还慢`、`太次`）、动词 + 宾语（`多买`、`发鞋`），还会切坏品牌名
  （`芬怡` → `的芬`/`怡就`）。

内部一致性检查：标注人的「金标等于基座」计数（23/36）与「金标等于插件」计数（7/36），独立地
复现了加载真实二进制测出的 `without_plugin` 与 `runtime_plugin` 完全正确数。两条流水线完全
一致。

### 这改变了什么

`min_real_token_f1` 是**棘轮**（0.60，实测 0.6259），不是目标；0.90 的目标记录在
`GATES["real_token_f1_target"]`，目前未达成。不要把 `quality.lattice_heldout` 的 `1.0000`
或 `0.9409` 当作真实中文准确率引用。

证据指出的具体修法，按顺序：

1. `lexicon_score = -5.0` 太宽松——词表通道正是合并 `好的` 的原因，单它一项就损失 4 句。
2. `hmm_score = -14.0` 合并副词-形容词与动词-宾语，BMES 通道单它损失 9 句。61% 的拒绝率要求
   的是**边际门槛**，而不是一个平坦的分数。
3. 在 1 和 2 修好之前**不要**提高 `max_unknown_len`；提高它只会放大一个已经过度合并的解码器。

`check_hmm_quality.py` 在 dropout token F1 低于 `0.75`、或 2 字恢复率低于 `0.95` 时失败，
所以模型里非词典的那一半现在有了守卫。

## 真实文本采集

`Nexaloid/tools/hmm_real_text_harvest.py` 采样真实评论句（jd + 大众点评，过滤后 36,336 句，
抽 400 句），在 `data/tasks/unk_hmm/real_text_harvest/` 下写两个资产：

- `auto_consistent.tsv` —— 334 句基座词典与装载 HMM 的分词器结果一致。可立即作为真实文本回归
  下限使用，无需标注。
- `review_pending.tsv` —— 66 句（16.5%）插件改变了切分，每个新跨度归因到 `lexicon` 或
  `hmm`。这是人工标注队列。

它刻意不编造金标。队列已经把真正的收益（`太差`、`穿上`、`货到`）与过度合并（`号国`）分开，
这正是 `max_unknown_len` 调参之前需要的。

`Nexaloid/tools/hmm_real_text_agreement.py` 已注册进 Python 回归套件，把 334 条一致行锁住：
插件若开始改动它此前不碰的真实语句，这个门禁今天就会红，早于任何标注。

### 标注流程（2026-11-30 完成，`eval_real.tsv` 中 36 行）

在 TSV 里裁决太慢，所以 `tools/make_annotator.py` 把它渲染成一个离线页面
`data/tasks/unk_hmm/real_text_harvest/annotation/index.html`（纯 HTML + 生成的 `data.js`，
`file://` 直接打开，无服务器、无构建）。决策是对争议 token 的一次点击：接受保留合并，拒绝把
它展开成该跨度下记录的基座 token，一次点击作用于所有共享该跨度的句子。进度存在
`localStorage`；导出只发出已确认的行。`annotation/selftest.js` 在打桩的 DOM 里跑页面的真实
代码并断言不变量，包括「拒绝所有跨度后，36 行全部还原为基座切分」。

重新采集后重新生成并复检：

```powershell
python ..\Nexaloid\tools\hmm_review_sheet.py      # 按语料证据给跨度排序，重建模板
python tools\make_annotator.py                   # 重建 annotation/data.js
python tools\check_gold_file.py                  # 校验保存的金标文件，还原裁决
python ..\Nexaloid\tools\hmm_runtime_baseline.py --cases ..\NexaloidHMM\data\tasks\unk_hmm\eval_real.tsv --scores -14 --out data\releases\hmm\runtime_real_baseline.json
python tools\export_nxhmm.py
python tools\check_nxhmm.py                      # 插件落后于基座时打印 REGRESSION
```

`tools/check_gold_file.py` 在任何人给标注打分之前先校验它：检查每行金标能否重建源文本、报告
多少行等于 `base`、多少行等于 `plugin`、多少行是真正自定义的，并还原每个跨度的接受/拒绝裁决，
让标注背后的决定可见，而不是埋在 token 里。

`labeled_cases` 刻意拒绝无法重建文本的行。含字面空格的源句在 `text<TAB>word word` 里根本无法
表达；而这里每个指标都靠累加 token 长度推偏移，丢一个空格会让后面所有跨度错位，污染整个分数
而不只是那一行。36 条标注行中有 2 条正是因此被丢弃。
