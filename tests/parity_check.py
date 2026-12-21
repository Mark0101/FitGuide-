"""校验 Python 与小程序 JS 两版模型输出完全一致。

两处实现一旦漂移，会出现"前端显示 3 组、后端存档 2 组"这种最难查的问题，
所以用网格穷举做一致性检查，而不是靠抽查几个画像。
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))
from plan_model import build_plan  # noqa: E402

JS = os.path.join(ROOT, "miniprogram", "utils", "plan_model.js")

NODE_SNIPPET = """
const m = require(process.argv[2]);
const inputs = JSON.parse(require('fs').readFileSync(process.argv[3], 'utf8'));
const out = inputs.map(([h, w, a]) => {
  const r = m.buildPlan(h, w, a);
  if(!r.plan)return [r.profile,r.plan,r.target,r.bmi,r.exercises];
  return [
    r.bmi, r.bmi_class, r.target,
    r.factors.age, r.factors.bmi, r.factors.capacity,
    r.plan.exercises_per_session, r.plan.sets_per_exercise,
    r.plan.sets_range, r.plan.reps, r.plan.sessions_per_week,
    r.plan.weekly_sets, r.plan.intensity_pct_1rm,
    r.plan.rest_seconds, r.plan.warmup_minutes,
    r.exercises.map(e => e.name), r.notes.length, r.warnings.length
  ];
});
process.stdout.write(JSON.stringify(out));
"""


def py_row(h, w, a):
    r = build_plan(h, w, a)
    if r["plan"] is None:
        return [r["profile"],r["plan"],r["target"],r["bmi"],r["exercises"]]
    p = r["plan"]
    return [
        r["bmi"], r["bmi_class"], r["target"],
        r["factors"]["age"], r["factors"]["bmi"], r["factors"]["capacity"],
        p["exercises_per_session"], p["sets_per_exercise"],
        p["sets_range"], p["reps"], p["sessions_per_week"],
        p["weekly_sets"], p["intensity_pct_1rm"],
        p["rest_seconds"], p["warmup_minutes"],
        [e["name"] for e in r["exercises"]], len(r["notes"]), len(r["warnings"]),
    ]


def main():
    cases = []
    for h in range(150, 195, 5):
        for w in range(45, 125, 5):
            for a in (16, 18, 22, 25, 30, 40, 50, 60, 65, 70, 75, 80, 85):
                cases.append([h, w, a])
    print(f"网格输入 {len(cases)} 组")

    with tempfile.TemporaryDirectory() as tmp:
        inp = os.path.join(tmp, "in.json")
        with open(inp, "w", encoding="utf-8") as f:
            json.dump(cases, f)
        r = subprocess.run(["node", "-e", NODE_SNIPPET, "parity", JS, inp], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            print("node 执行失败：")
            print(r.stderr[-1500:])
            return 1
        js_rows = json.loads(r.stdout)

    bad = 0
    for (h, w, a), jsr in zip(cases, js_rows):
        pr = py_row(h, w, a)
        # JSON 往返后元组会变成 list，统一比较
        if json.loads(json.dumps(pr)) != jsr:
            bad += 1
            if bad <= 5:
                print(f"不一致 h={h} w={w} a={a}")
                print(f"  py={pr}")
                print(f"  js={jsr}")
    if bad:
        print(f"共 {bad} 组不一致")
        return 2
    print(f"全部一致（{len(cases)} 组）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
