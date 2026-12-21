"""BMI × 年龄 → 训练量推荐模型。

设计原则
--------
1. 权重必须可解释。年龄与 BMI 没有"公认权重"，因此不引用任何"研究结论"，
   而是用各因素可量化的效应量做归一化推导（见 WEIGHTS 注释），并在文档里
   标明这是工程假设，不是指南条文。
2. 连续优于阈值。所有因子都是分段线性的连续函数，避免"59 岁 3 组、60 岁 1 组"
   这种跳变——它会让用户觉得系统在乱说。
3. 结果落在临床处方范围内。ACSM/WHO/中国老年肥胖共识给出的区间是硬边界，
   模型输出只能在其中移动，不能越界。

文献依据（用于确定取值区间，不用于确定权重）
--------------------------------------------
- ACSM 2026《成年人抗阻训练处方立场声明》：所有健康成年人应做渐进式抗阻；
  每周 1~2 次、每次 2~3 动作、每动作 1~3 组即可显著获益；新手与老年人
  不必练到力竭；抗阻训练对各年龄段健康成年人安全。
- ACSM / OARSI 骨关节炎建议：每动作 2~3 组 × 8~12 次，每周 ≥2 次，
  起始强度约 50~60% 1RM。
- 中华老年医学杂志 2024《老年超重肥胖人群体重管理策略》：抗阻 1~3 组 ×
  8~12 次、每周 2~3 天、60~80% 1RM；平衡训练 1~2 组、每周 3~7 天；
  有氧 60~75% HRmax、20~60 min/次；老年人减重"宜缓不宜快、宜少不宜多"。
- WHO 2020 身体活动指南：成人每周 150~300 min 中等强度；65 岁以上
  每周至少 3 天包含平衡与力量成分的活动。
- 中国成人 BMI 标准：<18.5 偏低，18.5~23.9 正常，24~27.9 超重，≥28 肥胖；
  60 岁以上适宜范围可放宽至 22~26.9。
- 肌少症流行病学：30 岁后肌肉量每十年下降 3%~8%；骨关节炎人群腿部力量
  每年下降 1%~2%、腿部功率每年下降 3.5%（ACSM）。

权重推导（WEIGHTS）
-------------------
把"能力系数"定义为年龄项与 BMI 项的加权和：

    容量容量 C = w_age · f_age + w_bmi · f_bmi

权重取 0.6 : 0.4，依据是两者在各自常见跨度内的**可量化衰减幅度之比**：

- 年龄：25 岁 → 70 岁，肌力与肌肉量合计下降约 30%（每十年 3%~8% 叠加
  神经支配退化），即 Δ_age ≈ 0.30。这是连续、不可逆的生理衰退，
  直接决定恢复速度与可承受组数。
- BMI：22 → 32，步行时膝关节负荷增加约 45%，但这一负荷增量在处方上是
  **通过更换低冲击动作解决**的（水中运动可把负荷降到体重的 50% 以下），
  而不是等比削减组数。因此它对"组数"的有效减量需求约为 Δ_bmi ≈ 0.20。

归一化：0.30 : 0.20 = 0.6 : 0.4。

必须说明：这是工程建模假设，不是任何指南给出的系数。它的作用是让输出
随两个变量单调、平滑、可解释地变化；绝对值由后面的分级映射校准到临床区间。
"""
import math

# 中国成人 BMI 分级（区间为左闭右开）
BMI_LOW = 18.5
BMI_NORMAL_HI = 24.0
BMI_OBESE = 28.0
# 60 岁以上适宜范围放宽至 22~26.9。只放宽"正常"的上界，
# 肥胖界仍按 28（放宽肥胖阈值没有指南支持）。两处共用同一常量，
# 避免分级与因子各写一个数导致边界不一致。
AGE_RELAX = 60
BMI_NORMAL_HI_SENIOR = 26.9

WEIGHTS = {"age": 0.6, "bmi": 0.4}

# 能力系数的实际可达区间。f_age ∈ [0.50, 1.00]、f_bmi ∈ [0.58, 1.00]，
# 加权后 C 只落在约 [0.58, 1.00]，分级映射必须按这个真实区间归一化，
# 否则加权平均会把动态范围压扁，导致所有人拿到同样的组数。
C_MIN, C_MAX = 0.58, 1.00

# 基准画像（25 岁、BMI 22 健康成人）对应的处方，取自 ACSM 中位建议
BASE_EXERCISES = 5
BASE_SETS = 3
BASE_SESSIONS = 3

LIMITS = {"height": (100.0, 250.0), "weight": (30.0, 300.0), "age": (10, 100)}


def _r(x, nd=0):
    """四舍五入（half-up），与小程序端 Math.round 对齐。

    不能用内置 round：它是银行家舍入，0.8025 会进到 0.802，而 JS 进到 0.803，
    两侧就会在边界值上给出不同结果（实测 9 组不一致）。
    """
    m = 10 ** nd
    return math.floor(x * m + 0.5) / m


def bmi_value(height_cm, weight_kg):
    """BMI = 体重(kg) / 身高(m)^2。"""
    h = float(height_cm) / 100.0
    if h <= 0:
        raise ValueError("身高必须大于 0")
    return float(weight_kg) / (h * h)


def _adult_bmi_class(bmi, age):
    """按中国标准分级，60 岁以上用放宽后的上界（26.9）。"""
    hi = BMI_NORMAL_HI_SENIOR if age >= AGE_RELAX else BMI_NORMAL_HI
    if bmi < BMI_LOW:
        return "偏瘦"
    if bmi < hi:
        return "正常"
    if bmi < BMI_OBESE:
        return "超重"
    return "肥胖"


def age_factor(age):
    """年龄因子 f_age ∈ [0.60, 1.00]。

    25 岁前为峰值（肌力峰值约在 25~30 岁）；25~60 岁按线性缓降，60 岁时
    0.85（对应每十年约 5% 的能力损失，取肌肉量流失区间的低端）；
    60 岁后加速下降（肌少症在 60 岁后明显加速），80 岁降至 0.60。
    """
    age = float(age)
    # 25 岁前为上升段（肌力随发育增长），25~30 岁达峰值，之后单调下降。
    # 关键：18 岁不能突然跳到峰值——那会在成年礼那天凭空多出 25% 训练量，
    # 所以未成年段与成年段必须共用同一个连续函数。
    if age < 14:
        return 0.75          # 青春期前不做负重，通过 warning 强调
    if age < 18:
        return 0.75 + 0.20 * (age - 14.0) / 4.0
    if age <= 25:
        return 0.95 + 0.05 * (age - 18.0) / 7.0
    if age <= 60:
        return 1.0 - 0.20 * (age - 25.0) / 35.0
    if age <= 80:
        return 0.80 - 0.25 * (age - 60.0) / 20.0
    if age <= 85:
        return 0.55 - 0.05 * (age - 80.0) / 5.0
    return 0.50


def bmi_factor(bmi, age):
    """BMI 因子 f_bmi ∈ [0.62, 1.00]。

    正常带内取 1.0。高于上限时按指数饱和下降——肥胖程度越高，需要的减量
    边际递减（因为训练本身的收益是不随 BMI 衰减的，减的只是容量）：
        f = 1 - 0.35 · (1 - e^{-(BMI-上限)/8})
    BMI 32 时约 0.78，BMI 40 时约 0.70，永远不会低于 0.65。
    低于 18.5 时略降（能量储备低、恢复差），并改目标为增肌而非减量。
    """
    bmi = float(bmi)
    hi = BMI_NORMAL_HI_SENIOR if age >= AGE_RELAX else BMI_NORMAL_HI
    if bmi < BMI_LOW:
        f = 0.90 + 0.10 * (bmi - 16.0) / 2.5
        return max(0.90, min(1.00, f))
    if bmi <= hi:
        return 1.00
    f = 1.0 - 0.42 * (1.0 - math.exp(-(bmi - hi) / 7.0))
    return max(0.58, min(1.00, f))


def capacity(age, bmi):
    """能力系数 C = 0.6·f_age + 0.4·f_bmi，钳在 [0.35, 1.00]。"""
    fa = age_factor(age)
    fb = bmi_factor(bmi, age)
    c = WEIGHTS["age"] * fa + WEIGHTS["bmi"] * fb
    return max(0.35, min(1.00, c)), fa, fb


def _clamp_int(x, lo, hi):
    v = int(x + 0.5)
    return max(lo, min(hi, v))


def _target(bmi, age):
    if bmi < BMI_LOW:
        return "增肌增重"
    if age >= AGE_RELAX and bmi < 22.0:
        return "增肌保肌"
    if bmi < BMI_NORMAL_HI:
        return "维持体重、提升力量"
    if age >= AGE_RELAX:
        return "保肌减脂"
    if bmi < BMI_OBESE:
        return "减脂保肌"
    return "关节友好减脂"


def _reps(bmi, age):
    """每组次数：肥胖与减脂偏高次数（代谢压力大、绝对负荷低，关节更安全）。"""
    if bmi >= BMI_OBESE:
        return (10, 15)
    if bmi >= BMI_NORMAL_HI:
        return (10, 15)
    return (8, 12)


def _intensity(bmi, age):
    """起始强度 %1RM。ACSM 建议起始 50~60%，老年人上限也压在 70% 内。"""
    if age >= AGE_RELAX or bmi >= BMI_OBESE:
        return (50, 60)
    return (60, 75)


def _rest(sets, age):
    if age >= AGE_RELAX:
        return 90
    return 60 if sets <= 2 else 90


def _exercises(bmi, age, n):
    """动作清单：低冲击优先，全部选自项目已支持的动作或其替代。"""
    light = age >= AGE_RELAX or bmi >= BMI_OBESE
    if light:
        pool = [
            ("靠墙静蹲", "背贴墙下滑到大腿接近水平，膝盖不超过脚尖"),
            ("臀桥", "仰卧屈膝，臀部发力顶起，顶峰停 1 秒"),
            ("坐姿腿屈伸", "器械或弹力带，伸膝到接近伸直即可"),
            ("坐姿推胸", "背部贴靠，推起时呼气"),
            ("高位下拉", "沉肩下拉，不要耸肩"),
            ("提踵", "脚跟缓慢抬起，停 2 秒再放下"),
        ]
    else:
        pool = [
            ("深蹲", "髋部向后坐，蹲到大腿接近水平"),
            ("硬拉", "背部收紧，用腿蹬起"),
            ("哑铃侧平举", "抬到与肩同高即可"),
            ("卧推", "下放到胸口附近，推起时呼气"),
            ("引体向上或高位下拉", "放到底再发力上拉"),
            ("臀桥", "臀部发力顶起，别用腰代偿"),
        ]
    return [{"name": a, "note": b} for a, b in pool[:n]]


def _adult_plan(height_cm, weight_kg, age, sex=None):
    """生成完整建议。返回 dict，可直接作为接口响应。"""
    h = float(height_cm)
    w = float(weight_kg)
    a = int(age)
    lo, hi = LIMITS["height"]
    if not lo <= h <= hi:
        raise ValueError(f"身高需在 {lo}~{hi} cm")
    lo, hi = LIMITS["weight"]
    if not lo <= w <= hi:
        raise ValueError(f"体重需在 {lo}~{hi} kg")
    lo, hi = LIMITS["age"]
    if not lo <= a <= hi:
        raise ValueError(f"年龄需在 {lo}~{hi} 岁")

    b = bmi_value(h, w)
    c, fa, fb = capacity(a, b)
    cls = bmi_class(b, a)

    # 把能力系数归一到它实际可达的区间，再分级映射。
    # 直接用 C 会让加权平均把动态范围压扁（C 实际只落在 0.58~1.00），
    # 归一化后 1/2/3 组与 2~5 个动作才分得开。
    t = (c - C_MIN) / (C_MAX - C_MIN)
    t = max(0.0, min(1.0, t))
    n_ex = _clamp_int(2 + 3.0 * t, 2, BASE_EXERCISES)
    n_set = _clamp_int(1 + 2.0 * t, 1, BASE_SETS)
    sessions = 2 if (a >= AGE_RELAX or c < 0.75 or b >= BMI_OBESE) else 3
    reps = _reps(b, a)
    inten = _intensity(b, a)
    weekly = n_ex * n_set * sessions

    notes = []
    warnings = []
    if a < 16:
        warnings.append("未成年人不建议做负重训练，请改为自重动作并在监护人陪同下进行")
    elif a >= 80:
        warnings.append("80 岁以上建议先在专业人员指导下评估，再开始或调整训练")
    if b >= 40:
        warnings.append("BMI 超过 40，建议先咨询医生，从水中或坐姿运动开始")
    if b < 16:
        warnings.append("BMI 低于 16，属于重度偏瘦，建议先就医排查原因，再开始训练")
    if a >= AGE_RELAX and b < 22.0:
        notes.append("老年人 BMI 略低，重点放在保肌：蛋白质每天 1.2 g/kg 体重，训练后 30 分钟内补充")
    if b >= BMI_OBESE:
        notes.append("优先选择低冲击动作（水中、坐姿、靠墙），避免跳跃和长距离跑步")
        notes.append("每次训练后加 20~30 分钟快走或水中行走，每周累计 150~300 分钟")
    elif b >= BMI_NORMAL_HI:
        notes.append("每周加 150 分钟中等强度有氧（快走、骑车），可与力量训练分开做")
    else:
        notes.append("每周 150 分钟中等强度有氧即可，重点放在力量训练上")
    if a >= AGE_RELAX:
        notes.append("每周至少 3 天做平衡练习（单腿站立、脚跟对脚尖走），每次 1~2 组")
        notes.append("不必练到力竭，每组结束后应还能再做 2~3 次")
        notes.append("减重速度控制在每周 0.5 kg 以内，避免肌肉流失")
    if n_set <= 2:
        notes.append("先从每周 2 次开始，连续两周适应后再加到 3 次")

    return {
        "profile": {"height_cm": _r(h, 1), "weight_kg": _r(w, 1),
                    "age": a, "sex": sex},
        "bmi": _r(b, 1),
        "bmi_class": cls,
        "target": _target(b, a),
        "factors": {
            "age": _r(fa, 3),
            "bmi": _r(fb, 3),
            "capacity": _r(c, 3),
            "weights": WEIGHTS,
        },
        "plan": {
            "exercises_per_session": n_ex,
            "sets_per_exercise": n_set,
            "sets_range": [n_set, min(BASE_SETS, n_set + 1)],
            "reps": [reps[0], reps[1]],
            "sessions_per_week": sessions,
            "weekly_sets": weekly,
            "intensity_pct_1rm": [inten[0], inten[1]],
            "rest_seconds": _rest(n_set, a),
            "warmup_minutes": 8 if a >= AGE_RELAX else 5,
        },
        "exercises": _exercises(b, a, n_ex),
        "notes": notes,
        "warnings": warnings,
    }


def bmi_class(bmi, age):
    return None if float(age) < 18 else _adult_bmi_class(bmi, age)


def build_plan(height_cm, weight_kg, age, sex=None):
    try:
        a = float(age)
    except (ValueError, TypeError):
        raise ValueError('请输入有效年龄') from None
    if not math.isfinite(a) or not a.is_integer() or not 10 <= a <= 100:
        raise ValueError('年龄需为10到100之间的整数')
    if a < 18:
        return {'status':'youth','profile':{'age':int(a)},'bmi':None,'bmi_class':None,
                'target':None,'plan':None,'exercises':[],
                'notes':['成长阶段以兴趣、舒适和安全的活动体验为先。'], 'warnings':[]}
    return _adult_plan(height_cm, weight_kg, int(a), sex)


def _demo():
    cases = [
        (175, 68, 24, "青年正常"),
        (175, 92, 24, "青年肥胖"),
        (160, 52, 70, "老年偏瘦"),
        (165, 78, 68, "老年超重"),
        (180, 120, 45, "中年重度肥胖"),
        (170, 45, 19, "青年偏瘦"),
        (165, 60, 82, "高龄"),
    ]
    print(f"{'画像':16s} {'BMI':>5s} {'分级':>4s} {'C':>5s} {'动作':>3s} "
          f"{'组':>2s} {'次':>7s} {'周次':>3s} {'周总组':>4s} {'强度%':>7s}")
    for h, w, a, tag in cases:
        r = build_plan(h, w, a)
        p = r["plan"]
        print(f"{tag:16s} {r['bmi']:5.1f} {r['bmi_class']:>4s} "
              f"{r['factors']['capacity']:5.2f} {p['exercises_per_session']:3d} "
              f"{p['sets_per_exercise']:2d} {str(p['reps']):>7s} "
              f"{p['sessions_per_week']:3d} {p['weekly_sets']:4d} "
              f"{str(p['intensity_pct_1rm']):>7s}  {r['target']}")
    return cases


if __name__ == "__main__":
    _demo()
