# Unknown Word HMM Metrics

## 2026-07-07 WordHub Expanded Baseline

Command:

```powershell
python tools\build_unk_hmm_training.py --wordhub G:\WordHub
python tools\train_bmes_hmm.py --train data\tasks\unk_hmm\train_wordhub.txt --out data\tasks\unk_hmm\bmes_hmm_wordhub.json
python tools\eval_bmes_hmm.py --model data\tasks\unk_hmm\bmes_hmm_wordhub.json --eval data\tasks\unk_hmm\eval_badcases.tsv --max-failures 20
python tools\eval_bmes_hmm.py --model data\tasks\unk_hmm\bmes_hmm_wordhub.json --eval data\tasks\unk_hmm\eval_wordhub.tsv --max-failures 10
python tools\check_bmes_hmm_model.py --model data\tasks\unk_hmm\bmes_hmm_wordhub.json
python tools\check_hmm_quality.py
python tools\export_hmm_artifact.py
python tools\check_hmm_artifact.py
```

Training set:

```text
rows        14820
lexicon     10779
eval_rows   400
synthetic   100 used / 2238 strict / 2919 raw
vocab       3576
schema      nexaloid.hmm_bmes.v2
```

Sources:

```text
THUOCL domains: animal, car, finance, food, idiom, it, law, medical, person, place, poem
SogouDict txt: 8000 words
NLPDictionary: 300 high-filtered words
DeepSeek synthetic Sogou rows: 2919 raw, 2238 strict-filtered, 100 used by default
```

Results:

| eval set | exact cases | token F1 | boundary F1 |
|---|---:|---:|---:|
| manual badcases | 16/16 | 1.0000 | 1.0000 |
| WordHub heldout | 303/400 | 0.9147 | 0.9591 |
| WordHub heldout with lexicon lattice | 400/400 | 1.0000 | 1.0000 |

Main residual failures:

- pure HMM still splits domain compounds too fine;
- lexicon lattice now keeps key compounds including `证券市场`, `调查报告`, `人民医院`, `代码实现`, `参数传递`, `系统调用`, `数据结构`, and `类型转换`;
- production runtime should prefer lexicon lattice decoding over pure character Viterbi.

Interpretation:

This is a stronger data-side baseline than the seed model, but pure character-level Viterbi is not production-grade by itself. The current best path is BMES HMM plus lexicon lattice constraints.

Lexicon lattice command:

```powershell
python tools\eval_bmes_hmm_lattice.py --model data\tasks\unk_hmm\bmes_hmm_wordhub.json --lexicon data\tasks\unk_hmm\lexicon_wordhub.txt --eval data\tasks\unk_hmm\eval_wordhub.tsv --max-failures 10
```

Quality gate:

```text
pure_badcases       16/16   token_f1=1.0000   boundary_f1=1.0000
pure_heldout        303/400 token_f1=0.9147   boundary_f1=0.9591
lattice_badcases    16/16   token_f1=1.0000   boundary_f1=1.0000
lattice_heldout     400/400 token_f1=1.0000   boundary_f1=1.0000
quality_gate        ok
```

The gate now requires lattice heldout exact match, not only F1 thresholds.

Runtime artifact:

```text
path      data/releases/hmm/bmes_hmm_wordhub_lattice.json
sha256    5876df1d7a98ac220c042d3bfb4e82a59af94f6c307b3175e2c4607df9fd0782
size      336655 bytes
lexicon   10779 words
manifest  data/releases/hmm/bmes_hmm_wordhub_lattice.manifest.json
```

## 2026-07-07 Jieba Teacher Probe

Command:

```powershell
python tools\build_jieba_teacher_hmm_training.py --wordhub G:\WordHub --rows 500
python tools\train_bmes_hmm.py --train data\tasks\unk_hmm\train_wordhub_jieba_500.txt --out data\tasks\unk_hmm\bmes_hmm_wordhub_jieba_500.json
python tools\eval_bmes_hmm.py --model data\tasks\unk_hmm\bmes_hmm_wordhub_jieba_500.json --eval data\tasks\unk_hmm\eval_badcases.tsv --max-failures 5
python tools\eval_bmes_hmm.py --model data\tasks\unk_hmm\bmes_hmm_wordhub_jieba_500.json --eval data\tasks\unk_hmm\eval_wordhub.tsv --max-failures 5
```

Result:

| teacher rows | exact cases | token F1 | boundary F1 |
|---:|---:|---:|---:|
| 500 | 307/400 | 0.9151 | 0.9577 |
| 5000 | 286/400 | 0.8958 | 0.9473 |

Decision:

Do not make JD/jieba teacher rows part of the default model yet. They preserve the manual badcases at low weight, but they reduce the WordHub heldout score. Keep the tool as an experiment path only.
