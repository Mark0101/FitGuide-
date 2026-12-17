"""生成 45 段受控标定集的随机化录制分配表（可复现、零人工偏差）。

设计依据：docs/验收标准.md 第五节 / docs/交接_模型训练_给外部AI.md 第 12 节
    3 人 × 3 机位（正对 0° / 斜向 45° / 侧面 75°）× 各 5 段 = 45 段
    每段录 4 个 take：2 个正确 + 2 个故意做错；错误在随机位置。

为什么要随机化（这是整套方案的核心，不是形式主义）：
    验收对照组的输入只有 4 个 metadata 量——机位角度、窗口在片中的相对位置、
    该片段总窗口数、窗口内有效帧比例。现有 Fitness-AQA 数据里这些量能到
    AUC 0.68–0.86，就是因为"错误总在某些机位、总在片段后段"。标定集必须
    把这四条通道全部堵死，对照组才会掉到 ≈0.5，模型的 ΔAUC 才第一次是真的。

本脚本固化的四条防捷径约束：
    ① 错误 take 的位置随机（在 4 个 take 槽里随机抽 2 个），不是总在最后
    ② 错误类型（A 膝前移 / B 膝内扣 / C 浅蹲）在段间、机位间均衡覆盖
    ③ 每段 take 数固定=4、时长固定 → "总窗口数"不泄漏标签
    ④ 机位与错误类型解耦：每个机位都录全 A/B/C → 机位不能单独猜标签

运行：python calibration_45/generate_assignment.py
输出：calibration_45/assignment.csv + labels_prefill/*.json + splits/*.json
依赖：仅 numpy 标准库（不依赖 sklearn，本机 _isfinite.dll 被拦）
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SEED = 20261217                       # 固定种子：任何人重跑得到同一张表
SUBJECTS = ("S1", "S2", "S3")         # 3 名受试者（用代号，标注里不要写姓名）
VIEWS = (("F", 0.0, "front"), ("O", 45.0, "oblique"), ("S", 75.0, "side"))
SESSIONS = 5                          # 每人每机位 5 段
TAKES = 4                             # 每段 4 个深蹲（2 正确 + 2 错误）
ERROR_TYPES = ("A", "B", "C")         # A=膝前移 B=膝内扣 C=浅蹲
# 每个(人,机位)的 20 个 take 里，错误 take 共 10 个（5 段×2），
# 三种错误配额 4/3/3 —— 保证每种错误在每个机位都有足够分层样本。
ERROR_QUOTA = {"A": 4, "B": 3, "C": 3}
N_QUOTA = TAKES * SESSIONS - sum(ERROR_QUOTA.values())   # 10 个正确 take

# 时间协议（秒）：段首站立 1.0s + 每个 take 2.4s + take 间站立 1.2s + 段尾 1.0s
LEAD = 1.0
TAKE_DUR = 2.4
GAP = 1.2
TAIL = 1.0
SEG_DUR = LEAD + TAKES * TAKE_DUR + (TAKES - 1) * GAP + TAIL

ERROR_JSON = {
    "A": "error_knees_forward.json",
    "B": "error_knees_inward.json",
    "C": "error_shallow_squat.json",
}
LABEL_CN = {"A": "膝前移", "B": "膝内扣", "C": "浅蹲", "N": "正确"}


def take_window(i: int) -> tuple[float, float]:
    """第 i 个 take（0-based）的起止时刻。"""
    s = LEAD + i * (TAKE_DUR + GAP)
    return round(s, 2), round(s + TAKE_DUR, 2)


def error_span(a: float, b: float, rng: np.random.Generator) -> tuple[float, float]:
    """错误 take 内标注错误的时间段：起点/长度都在 take 内随机，避免位置捷径。"""
    length = b - a
    lo = rng.uniform(0.05, 0.25)          # 错误从第 5%–25% 处开始
    frac = rng.uniform(0.60, 0.75)        # 持续 take 的 60%–75%（覆盖下蹲-上起主体）
    return round(a + lo * length, 2), round(min(b, a + (lo + frac) * length), 2)


def build() -> list[dict]:
    rows: list[dict] = []
    for si, subj in enumerate(SUBJECTS):
        for vi, (vcode, deg, vname) in enumerate(VIEWS):
            # 每个(人,机位)独立派生种子：可复现，且各组合随机化不同
            rng = np.random.default_rng(SEED + si * 100 + vi * 10)

            # 错误类型池 4A+3B+3C，打乱后按 5 段×2 分配
            pool = [t for t, n in ERROR_QUOTA.items() for _ in range(n)]
            rng.shuffle(pool)
            err_types = [pool[k * 2:(k + 1) * 2] for k in range(SESSIONS)]

            # 分 3 train + 1 val + 1 test，段位随机（不让 test 总是某一段）
            split_slots = ["train"] * 3 + ["val", "test"]
            rng.shuffle(split_slots)

            for k in range(SESSIONS):
                key = f"CAL_{subj}_{vcode}_R{k + 1}"
                split = split_slots[k]
                err_pair = list(err_types[k])      # 本段的 2 个错误（可能同类两次，不去重）
                # 错误 take 的位置：从 4 个槽随机抽 2 个
                pos = sorted(rng.choice(TAKES, size=2, replace=False).tolist())
                err_take_types = iter(rng.permutation(err_pair).tolist())

                for t in range(TAKES):
                    a, b = take_window(t)
                    is_err = t in pos
                    label = next(err_take_types) if is_err else "N"
                    es, ee = error_span(a, b, rng) if is_err else ("", "")
                    rows.append({
                        "session_key": key,
                        "subject": subj,
                        "view_code": vcode,
                        "view_deg": deg,
                        "view_name": vname,
                        "session": f"R{k + 1}",
                        "split": split,
                        "take_index": t + 1,
                        "label": label,
                        "label_cn": LABEL_CN[label],
                        "est_start": a,
                        "est_end": b,
                        "error_start": es,
                        "error_end": ee,
                        "seg_duration": SEG_DUR,
                    })
    return rows


def write_csv(rows: list[dict]) -> None:
    cols = ["session_key", "subject", "view_code", "view_deg", "view_name",
            "session", "split", "take_index", "label", "label_cn",
            "est_start", "est_end", "error_start", "error_end", "seg_duration"]
    with open(ROOT / "assignment.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def write_prefill(rows: list[dict]) -> None:
    """按标签时间段格式预填标注（现场按实际视频微调时刻即可）。"""
    lab = ROOT / "labels_prefill"
    for fn in ERROR_JSON.values():
        (lab / fn).write_text("{}", encoding="utf-8")   # 先清空，避免重跑残留
    for r in rows:
        if r["label"] == "N":
            continue
        fn = ERROR_JSON[r["label"]]
        p = lab / fn
        data = json.loads(p.read_text(encoding="utf-8")) if p.stat().st_size else {}
        data.setdefault(r["session_key"], []).append([r["error_start"], r["error_end"]])
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    # 三段为空列表也要有键（对齐 Fitness-AQA 格式：空列表 = 该段该错误无正例）
    all_keys = sorted({r["session_key"] for r in rows})
    for fn in ERROR_JSON.values():
        p = lab / fn
        data = json.loads(p.read_text(encoding="utf-8")) if p.stat().st_size else {}
        for k in all_keys:
            data.setdefault(k, [])
        p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    sp = lab / "splits"
    for split in ("train", "val", "test"):
        keys = sorted({r["session_key"] for r in rows if r["split"] == split})
        (sp / f"{split}_keys.json").write_text(
            json.dumps(keys, ensure_ascii=False, indent=1), encoding="utf-8")


def audit(rows: list[dict]) -> None:
    """自检：把四条防捷径约束用数字打出来，供验收复核。"""
    print(f"段数 {len({r['session_key'] for r in rows})} / take 数 {len(rows)} / 段时长 {SEG_DUR}s")

    # ① 每段 take 数一致（总窗口数不泄漏）
    per_seg = {}
    for r in rows:
        per_seg[r["session_key"]] = per_seg.get(r["session_key"], 0) + 1
    counts = set(per_seg.values())
    print(f"① 每段 take 数集合 {sorted(counts)} → {'PASS' if counts == {TAKES} else 'FAIL'}")

    # ② 错误位置是否均匀（4 个槽位都应作为错误 take 出现）
    err_pos = [r["take_index"] for r in rows if r["label"] != "N"]
    hist = {i: err_pos.count(i) for i in range(1, TAKES + 1)}
    print(f"② 错误 take 位置分布 {hist} → {'PASS' if all(v > 0 for v in hist.values()) else 'FAIL'}")

    # ③ 每个机位 A/B/C 覆盖（分层 AUC 有样本）
    print("③ 各机位错误类型计数（分层样本）:")
    for vcode, _, vname in VIEWS:
        vs = [r for r in rows if r["view_code"] == vcode and r["label"] != "N"]
        c = {t: sum(1 for r in vs if r["label"] == t) for t in ERROR_TYPES}
        print(f"   {vname:8s} {c} → {'PASS' if all(c[t] >= 6 for t in ERROR_TYPES) else 'FAIL'}")

    # ④ 机位×标签不耦合（每个机位下正确/错误都出现）
    print("④ 机位×标签矩阵:")
    for vcode, _, vname in VIEWS:
        vs = [r for r in rows if r["view_code"] == vcode]
        c = {t: sum(1 for r in vs if r["label"] == t) for t in ("N",) + ERROR_TYPES}
        print(f"   {vname:8s} {c}")

    # ⑤ 划分交集为 0
    seg2split = {r["session_key"]: r["split"] for r in rows}
    sets = {s: {k for k, v in seg2split.items() if v == s}
            for s in ("train", "val", "test")}
    inter = (sets["train"] & sets["val"]) | (sets["train"] & sets["test"]) | (sets["val"] & sets["test"])
    print(f"⑤ 划分交集 {len(inter)} / 段数 train={len(sets['train'])} val={len(sets['val'])} test={len(sets['test'])} → "
          f"{'PASS' if not inter else 'FAIL'}")


def main() -> None:
    rows = build()
    write_csv(rows)
    write_prefill(rows)
    print(f"已写出 assignment.csv（{len(rows)} 行）与 labels_prefill/")
    print(f"录制时间协议：段首{LEAD}s + {TAKES}×[{TAKE_DUR}s蹲 + {GAP}s站] + 段尾{TAIL}s = {SEG_DUR}s/段")
    audit(rows)


if __name__ == "__main__":
    main()
