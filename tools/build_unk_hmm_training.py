from __future__ import annotations

import argparse
import random
import re
from collections import OrderedDict
from pathlib import Path


HAN_WORD = re.compile(r"^[\u3400-\u9fff]{2,10}$")


THUOCL_FILES = {
    "medical": "THUOCL_medical.txt",
    "law": "THUOCL_law.txt",
    "it": "THUOCL_IT.txt",
    "finance": "THUOCL_caijing.txt",
    "place": "THUOCL_diming.txt",
    "person": "THUOCL_lishimingren.txt",
    "animal": "THUOCL_animal.txt",
    "car": "THUOCL_car.txt",
    "idiom": "THUOCL_chengyu.txt",
    "food": "THUOCL_food.txt",
    "poem": "THUOCL_poem.txt",
}


STOP = {
    "中国",
    "美国",
    "医院",
    "学校",
    "法院",
    "发展",
    "部门",
    "政府",
    "服务",
    "支持",
    "评论",
    "资源",
    "能力",
    "问题",
    "系统",
    "相关",
    "项目",
    "使用",
    "合同约定",
}


def read_seed(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            rows.append(line.split())
    return rows


def read_eval_tsv(path: Path, strict: bool = False) -> list[list[str]]:
    if not path.exists():
        return []
    rows: list[list[str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2 and "".join(parts[1].split()) == parts[0]:
            row = parts[1].split()
            if not strict or keep_synthetic_row(row):
                rows.append(row)
    return rows


def keep_synthetic_row(row: list[str]) -> bool:
    bad_inside = "的了着过把被在从向给和与及或"
    for token in row:
        if len(token) >= 7:
            return False
        if len(token) > 1 and any(ch in token for ch in bad_inside):
            return False
    return True


def read_thuocl(path: Path, limit: int) -> list[str]:
    words: list[str] = []
    for raw in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        word = raw.strip().split(maxsplit=1)[0] if raw.strip() else ""
        if word in STOP or not HAN_WORD.match(word):
            continue
        words.append(word)
        if len(words) >= limit:
            break
    return words


def first_field(raw: str) -> str:
    line = raw.strip()
    if not line:
        return ""
    return re.split(r"[\t,， ]+", line, maxsplit=1)[0].strip()


def keep_word(word: str) -> bool:
    return word not in STOP and bool(HAN_WORD.match(word))


def add_unique(out: list[str], seen: set[str], word: str, limit: int) -> None:
    if len(out) >= limit:
        return
    if keep_word(word) and word not in seen:
        seen.add(word)
        out.append(word)


def read_sogou_txt(root: Path, max_files: int, per_file: int, limit: int) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    files = sorted(root.glob("*.txt"))[:max_files]
    for path in files:
        taken = 0
        for raw in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            before = len(words)
            add_unique(words, seen, first_field(raw), limit)
            if len(words) > before:
                taken += 1
            if taken >= per_file or len(words) >= limit:
                break
        if len(words) >= limit:
            break
    return words


def read_nlp_dictionary(root: Path, limit: int) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()
    files = [
        root / "Emotional_dictionary" / "pos_all_dict.txt",
        root / "Emotional_dictionary" / "neg_all_dict.txt",
        root / "degree_dict" / "very.txt",
        root / "degree_dict" / "more.txt",
        root / "degree_dict" / "most.txt",
        root / "degree_dict" / "ish.txt",
    ]
    for path in files:
        if not path.exists():
            continue
        for raw in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            add_unique(words, seen, first_field(raw), limit)
            if len(words) >= limit:
                return words
    return words


def pick(items: list[str], rng: random.Random) -> str:
    return items[rng.randrange(len(items))]


def generate_train(pools: dict[str, list[str]], count: int, rng: random.Random) -> list[list[str]]:
    templates = [
        lambda: [pick(pools["person"], rng), "参加", pick(pools["it"], rng), "项目", "评审"],
        lambda: ["患者", "服用", pick(pools["medical"], rng), "控制", "症状"],
        lambda: [pick(pools["place"], rng), "发布", pick(pools["law"], rng), "相关", "通知"],
        lambda: [pick(pools["finance"], rng), "公司", "完成", pick(pools["finance"], rng), "审核"],
        lambda: ["团队", "使用", pick(pools["it"], rng), "优化", "知识库"],
        lambda: [pick(pools["person"], rng), "毕业", "于", pick(pools["place"], rng), "大学"],
        lambda: ["甲方", "应", "完成", pick(pools["law"], rng), "审核"],
        lambda: [pick(pools["place"], rng), pick(pools["it"], rng), "平台", "上线"],
        lambda: [pick(pools["person"], rng), "负责", pick(pools["it"], rng), "系统", "上线"],
        lambda: ["医生", "建议", "使用", pick(pools["medical"], rng), "治疗"],
        lambda: [pick(pools["place"], rng), "法院", "审理", pick(pools["law"], rng), "案件"],
        lambda: [pick(pools["finance"], rng), "机构", "完成", "风控", "审核"],
        lambda: ["研发", "团队", "排查", pick(pools["it"], rng), "问题"],
        lambda: [pick(pools["person"], rng), "负责", pick(pools["finance"], rng), "业务"],
        lambda: ["合同", "约定", pick(pools["law"], rng), "责任"],
        lambda: [pick(pools["place"], rng), "用户", "反馈", "登录", "异常"],
        lambda: ["用户", "购买", pick(pools["food"], rng), "后", "反馈"],
        lambda: ["维修", "人员", "检查", pick(pools["car"], rng), "故障"],
        lambda: ["资料", "引用", pick(pools["idiom"], rng), "说明"],
        lambda: ["系统", "识别", pick(pools["sogou"], rng), "失败"],
        lambda: ["词典", "新增", pick(pools["sogou"], rng), "样本"],
        lambda: ["用户", "评价", pick(pools["nlp"], rng), "程度", "较高"],
        lambda: ["动物园", "记录", pick(pools["animal"], rng), "数量"],
        lambda: ["文章", "提到", pick(pools["poem"], rng), "意象"],
    ]
    return [templates[i % len(templates)]() for i in range(count)]


def generate_eval(pools: dict[str, list[str]], count: int, rng: random.Random) -> list[list[str]]:
    templates = [
        lambda: [pick(pools["person"], rng), "负责", pick(pools["it"], rng), "系统", "上线"],
        lambda: ["医生", "建议", "使用", pick(pools["medical"], rng), "治疗"],
        lambda: [pick(pools["place"], rng), "法院", "审理", pick(pools["law"], rng), "案件"],
        lambda: [pick(pools["finance"], rng), "机构", "完成", "风控", "审核"],
        lambda: ["研发", "团队", "排查", pick(pools["it"], rng), "问题"],
        lambda: [pick(pools["person"], rng), "负责", pick(pools["finance"], rng), "业务"],
        lambda: ["合同", "约定", pick(pools["law"], rng), "责任"],
        lambda: [pick(pools["place"], rng), "用户", "反馈", "登录", "异常"],
        lambda: ["平台", "收录", pick(pools["sogou"], rng), "词条"],
        lambda: ["评论", "包含", pick(pools["nlp"], rng), "表达"],
        lambda: ["用户", "搜索", pick(pools["food"], rng), "做法"],
        lambda: ["车辆", "出现", pick(pools["car"], rng), "异常"],
        lambda: ["文本", "包含", pick(pools["idiom"], rng), "短语"],
    ]
    return [templates[i % len(templates)]() for i in range(count)]


def generate_lexicon_rows(
    pools: dict[str, list[str]],
    limit: int,
    rng: random.Random,
) -> list[list[str]]:
    templates = {
        "person": lambda word: [word, "参加", "会议"],
        "it": lambda word: ["研发", "团队", "排查", word, "问题"],
        "medical": lambda word: ["医生", "建议", "使用", word, "治疗"],
        "law": lambda word: ["合同", "约定", word, "责任"],
        "finance": lambda word: [word, "机构", "完成", "审核"],
        "place": lambda word: [word, "用户", "反馈", "异常"],
        "car": lambda word: ["车辆", "出现", word, "异常"],
        "food": lambda word: ["用户", "搜索", word, "做法"],
        "idiom": lambda word: ["文本", "包含", word, "短语"],
        "animal": lambda word: ["动物园", "记录", word, "数量"],
        "poem": lambda word: ["文章", "提到", word, "意象"],
        "sogou": lambda word: ["平台", "收录", word, "词条"],
        "nlp": lambda word: ["评论", "包含", word, "表达"],
    }
    pairs = [(domain, word) for domain, words in pools.items() for word in words]
    rng.shuffle(pairs)
    rows: list[list[str]] = []
    for domain, word in pairs[:limit]:
        rows.append(templates.get(domain, templates["sogou"])(word))
    return rows


def boundary_guard_rows() -> list[list[str]]:
    return [
        ["长春", "市长", "春节前", "发表", "讲话"],
        ["市长", "春节前", "发表"],
        ["春节前", "发表", "讲话"],
        ["团队", "使用", "字符串", "优化", "知识库"],
        ["字符串", "优化", "知识库"],
        ["参数传递", "系统"],
        ["证券市场", "责任"],
        ["调查报告", "责任"],
        ["系统调用", "系统", "上线"],
        ["数据结构", "问题"],
        ["类型转换", "系统"],
        ["支持环", "异常"],
        ["正常运行", "系统"],
        ["北京大学", "计算机", "学院"],
        ["人民医院", "用户", "反馈"],
        ["保险公司", "责任"],
        ["保险公司", "法院", "审理", "证券法", "案件"],
        ["省政府", "法院", "审理", "保险公司", "案件"],
        ["沿海", "法院", "审理", "上市公司", "案件"],
        ["车上", "法院", "审理", "上市公司", "案件"],
        ["合同", "约定", "合同约定", "责任"],
        ["臺灣", "使用者", "登入", "後臺", "系統"],
        ["系統", "會", "顯示", "後臺", "數據"],
        ["使用者", "查看", "後臺", "數據"],
        ["資料庫", "正常", "顯示", "數據"],
        ["C:\\Users\\test\\a.txt", "路径", "正常"],
        ["C:\\Users\\test\\a.txt", "路径", "不存在"],
        ["路径", "不存在"],
        ["患者", "服用", "二甲双胍", "治疗"],
        ["患者", "HbA1c", "为", "百分之七点二"],
        ["北京大学", "计算所", "项目"],
    ]


def write_rows(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(" ".join(row) for row in rows) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_eval(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# raw\texpected segmented words"]
    for row in rows:
        lines.append("".join(row) + "\t" + " ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wordhub", type=Path, default=Path(r"G:\WordHub"))
    parser.add_argument("--seed", type=Path, default=Path("data/tasks/unk_hmm/train_seed.txt"))
    parser.add_argument("--out", type=Path, default=Path("data/tasks/unk_hmm/train_wordhub.txt"))
    parser.add_argument("--lexicon-out", type=Path, default=Path("data/tasks/unk_hmm/lexicon_wordhub.txt"))
    parser.add_argument("--eval-out", type=Path, default=Path("data/tasks/unk_hmm/eval_wordhub.tsv"))
    parser.add_argument("--synthetic", type=Path, default=Path("data/tasks/unk_hmm/synth_sogou_deepseek.tsv"))
    parser.add_argument("--synthetic-limit", type=int, default=None)
    parser.add_argument("--synthetic-train-limit", type=int, default=100)
    parser.add_argument("--synthetic-lexicon-limit", type=int, default=100)
    parser.add_argument("--per-domain", type=int, default=200)
    parser.add_argument("--sogou-files", type=int, default=500)
    parser.add_argument("--sogou-per-file", type=int, default=80)
    parser.add_argument("--sogou-limit", type=int, default=8000)
    parser.add_argument("--nlp-limit", type=int, default=300)
    parser.add_argument("--generated", type=int, default=800)
    parser.add_argument("--eval-generated", type=int, default=400)
    parser.add_argument("--train-lexicon-rows", type=int, default=10000)
    parser.add_argument("--lexicon-rows", type=int, default=12000)
    parser.add_argument("--guard-repeat", type=int, default=80)
    parser.add_argument("--anchor-repeat", type=int, default=30)
    parser.add_argument("--seed-random", type=int, default=7)
    args = parser.parse_args()

    data_dir = args.wordhub / "THUOCL" / "data"
    pools = {
        name: read_thuocl(data_dir / filename, args.per_domain)
        for name, filename in THUOCL_FILES.items()
    }
    pools["sogou"] = read_sogou_txt(
        args.wordhub / "SogouDict" / "txt",
        args.sogou_files,
        args.sogou_per_file,
        args.sogou_limit,
    )
    pools["nlp"] = read_nlp_dictionary(args.wordhub / "NLPDictionary", args.nlp_limit)
    missing = [name for name, words in pools.items() if not words]
    if missing:
        raise SystemExit(f"empty pools: {', '.join(missing)}")

    anchors = read_seed(args.seed)
    all_synthetic_rows = read_eval_tsv(args.synthetic, strict=True)
    synthetic_train_limit = args.synthetic_limit if args.synthetic_limit is not None else args.synthetic_train_limit
    synthetic_lexicon_limit = args.synthetic_limit if args.synthetic_limit is not None else args.synthetic_lexicon_limit
    synthetic_rows = all_synthetic_rows[:synthetic_train_limit]
    synthetic_lexicon_rows = all_synthetic_rows[:synthetic_lexicon_limit]
    anchors += [
        ["你", "还", "小", "明天", "再说"],
        ["长春", "市长", "春节前", "发表", "讲话"],
        ["研究", "生命", "起源"],
        ["我们", "在", "日本", "东京", "做", "检索", "实验"],
        ["中国科学院", "计算所"],
        ["北京大学", "计算机", "学院"],
        ["小明", "不是", "小", "明天"],
        ["雷锋", "入职", "金融", "公司"],
        ["宋徽宗", "入职", "统计", "公司"],
        ["张伟", "入职", "技术", "团队"],
        ["王小明", "参加", "项目", "评审"],
        ["小李", "负责", "杭研", "项目"],
        ["李雷", "和", "韩梅梅", "参加", "会议"],
        ["支付宝", "风控", "审核", "通过"],
        ["飞书", "文档", "同步", "失败"],
        ["钉钉", "审批", "流程", "异常"],
        ["微信支付", "回调", "失败"],
        ["华为云", "函数计算", "上线"],
        ["法院", "经", "审理", "查明", "事实"],
        ["甲方", "应", "在", "三日", "内", "完成", "审核"],
        ["患者", "检查", "结果", "恢复", "正常"],
        ["北京市", "海淀区", "中关村", "东路", "一号院", "八号楼", "B座"],
        ["这款", "Type-C", "转", "HDMI2.1", "线"],
        ["foo.bar+test@example.co.jp"],
        ["二甲双胍", "五百毫克", "每日", "两次"],
        ["臺灣", "使用者", "登入", "後臺", "系統"],
        ["系統", "會", "顯示", "後臺", "數據"],
        ["使用者", "查看", "後臺", "數據"],
        ["資料庫", "正常", "顯示", "數據"],
        ["C:\\Users\\test\\a.txt", "路径", "不存在"],
        ["https://example.com/a-b?x=1", "访问", "失败"],
        ["foo.bar+test@example.co.jp", "收到", "邮件"],
        ["2026-07-07T10:30:00+09:00", "生成", "记录"],
    ]
    guard_rows = boundary_guard_rows()
    lexicon_rows = generate_lexicon_rows(pools, args.lexicon_rows, random.Random(args.seed_random + 2))
    rows = anchors * args.anchor_repeat
    rows += synthetic_rows
    rows += guard_rows * args.guard_repeat
    rows += lexicon_rows[: args.train_lexicon_rows]
    rows += generate_train(pools, args.generated, random.Random(args.seed_random))
    eval_rows = generate_eval(pools, args.eval_generated, random.Random(args.seed_random + 1))
    release_lexicon_rows = anchors + synthetic_lexicon_rows + guard_rows + [[word] for row in anchors + synthetic_lexicon_rows + guard_rows for word in row] + lexicon_rows

    write_rows(args.out, rows)
    write_rows(args.lexicon_out, release_lexicon_rows)
    write_eval(args.eval_out, eval_rows)
    print(f"rows\t{len(rows)}")
    print(f"lexicon_rows\t{len(release_lexicon_rows)}")
    print(f"eval_rows\t{len(eval_rows)}")
    print(f"synthetic_rows\t{len(synthetic_rows)}")
    print(f"synthetic_lexicon_rows\t{len(synthetic_lexicon_rows)}")
    print(f"wrote\t{args.out}")
    print(f"wrote_lexicon\t{args.lexicon_out}")
    print(f"wrote_eval\t{args.eval_out}")
    for name, words in OrderedDict(sorted(pools.items())).items():
        print(f"{name}\t{len(words)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
