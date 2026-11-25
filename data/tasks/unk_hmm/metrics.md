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
python tools\export_nxhmm.py
python tools\check_nxhmm.py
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
path      data/releases/hmm/bmes_hmm_wordhub_lattice.nxhmm
sha256    2e2050050dd8dd541de7533c478b5e02b07251ff4ecda284eb3353fc27312dab
size      202217 bytes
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

## 2026-11-25 OpenCode Go Synthetic Expansion (negative result)

Second DeepSeek batch generated through the OpenCode Go gateway
(`deepseek-v4.1-flash`), 200 target words, 184 rows written to
`synth_sogou_deepseek.round2.tsv`. Merged pool: 2,919 existing + 184 new =
3,103 rows (deduplicated by raw text).

Commands (per `N`):

```powershell
python tools\build_unk_hmm_training.py --wordhub G:\WordHub --synthetic <merged> --synthetic-train-limit N --synthetic-lexicon-limit N --out <train> --lexicon-out <lexicon> --eval-out <eval>
python tools\train_bmes_hmm.py --train <train> --out <model>
python tools\eval_bmes_hmm.py --model <model> --eval data\tasks\unk_hmm\eval_wordhub.tsv
```

Result on the unchanged WordHub heldout:

| synthetic rows | exact cases | token F1 | boundary F1 |
|---:|---:|---:|---:|
| 100 (baseline) | 303/400 | 0.9147 | 0.9591 |
| 200 | 303/400 | 0.9145 | 0.9591 |
| 300 | 301/400 | 0.9129 | 0.9575 |
| 500 | 299/400 | 0.9111 | 0.9549 |

Manual badcases stayed 16/16 and lexicon-lattice stayed 400/400 at `N=200`.

Decision:

Keep `--synthetic-train-limit` at 100. Free-form synthetic rows from this batch
do not improve the template-derived heldout and degrade it slightly as the limit
grows; there is no real-text gold set yet that could show a compensating gain.
`synth_sogou_deepseek.round2.tsv` is kept as a candidate pool, to be revisited
after either (a) a real-text finance evaluation set exists, or (b) a stricter
row filter rejects implausible tokens such as `怎奈至此`.
