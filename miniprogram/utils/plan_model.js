/**
 * BMI × 年龄 → 训练量推荐模型（小程序端）
 *
 * 与 backend/plan_model.py 是同一套公式，两侧必须保持一致：
 * 当前接入只在本机生成成人计划草稿；后端模块保留用于一致性校验，未新增推荐接口。
 * 不显示体重分级；未成年人仅记录年龄，不生成成人计划或体重目标。
 *
 * 年龄 0.6、BMI 0.4 是同学模块的工程假设，尚未验证适用性。
 */

var BMI_LOW = 18.5;
var BMI_NORMAL_HI = 24.0;
var BMI_OBESE = 28.0;
var AGE_RELAX = 60;
var BMI_NORMAL_HI_SENIOR = 26.9;

var WEIGHTS = { age: 0.6, bmi: 0.4 };
var C_MIN = 0.58;
var C_MAX = 1.0;

var BASE_EXERCISES = 5;
var BASE_SETS = 3;
var LIMITS = { height: [100, 250], weight: [30, 300], age: [10, 100] };

function clamp(x, lo, hi) {
  return Math.max(lo, Math.min(hi, x));
}

function clampInt(x, lo, hi) {
  return clamp(Math.floor(x + 0.5), lo, hi);
}

function bmiValue(heightCm, weightKg) {
  var h = Number(heightCm) / 100;
  if (!(h > 0)) throw new Error('身高必须大于 0');
  return Number(weightKg) / (h * h);
}

function bmiClass(bmi, age) {
  if (Number(age) < 18) return null;
  var hi = age >= AGE_RELAX ? BMI_NORMAL_HI_SENIOR : BMI_NORMAL_HI;
  if (bmi < BMI_LOW) return '偏瘦';
  if (bmi < hi) return '正常';
  if (bmi < BMI_OBESE) return '超重';
  return '肥胖';
}

function ageFactor(age) {
  age = Number(age);
  if (age < 14) return 0.75;
  if (age < 18) return 0.75 + 0.20 * (age - 14) / 4;
  if (age <= 25) return 0.95 + 0.05 * (age - 18) / 7;
  if (age <= 60) return 1.0 - 0.20 * (age - 25) / 35;
  if (age <= 80) return 0.80 - 0.25 * (age - 60) / 20;
  if (age <= 85) return 0.55 - 0.05 * (age - 80) / 5;
  return 0.50;
}

function bmiFactor(bmi, age) {
  bmi = Number(bmi);
  var hi = age >= AGE_RELAX ? BMI_NORMAL_HI_SENIOR : BMI_NORMAL_HI;
  if (bmi < BMI_LOW) {
    return clamp(0.90 + 0.10 * (bmi - 16) / 2.5, 0.90, 1.0);
  }
  if (bmi <= hi) return 1.0;
  return clamp(1.0 - 0.42 * (1.0 - Math.exp(-(bmi - hi) / 7.0)), 0.58, 1.0);
}

function capacity(age, bmi) {
  var fa = ageFactor(age);
  var fb = bmiFactor(bmi, age);
  var c = WEIGHTS.age * fa + WEIGHTS.bmi * fb;
  return { capacity: clamp(c, 0.35, 1.0), fa: fa, fb: fb };
}

function targetOf(bmi, age) {
  if (bmi < BMI_LOW) return '增肌增重';
  if (age >= AGE_RELAX && bmi < 22.0) return '增肌保肌';
  if (bmi < BMI_NORMAL_HI) return '维持体重、提升力量';
  if (age >= AGE_RELAX) return '保肌减脂';
  if (bmi < BMI_OBESE) return '减脂保肌';
  return '关节友好减脂';
}

function repsOf(bmi) {
  if (bmi >= BMI_OBESE) return [10, 15];
  if (bmi >= BMI_NORMAL_HI) return [10, 15];
  return [8, 12];
}

function intensityOf(bmi, age) {
  if (age >= AGE_RELAX || bmi >= BMI_OBESE) return [50, 60];
  return [60, 75];
}

function restOf(sets, age) {
  if (age >= AGE_RELAX) return 90;
  return sets <= 2 ? 60 : 90;
}

function exercisesOf(bmi, age, n) {
  var light = age >= AGE_RELAX || bmi >= BMI_OBESE;
  var pool = light ? [
    { name: '靠墙静蹲', note: '背贴墙下滑到大腿接近水平，膝盖不超过脚尖' },
    { name: '臀桥', note: '仰卧屈膝，臀部发力顶起，顶峰停 1 秒' },
    { name: '坐姿腿屈伸', note: '器械或弹力带，伸膝到接近伸直即可' },
    { name: '坐姿推胸', note: '背部贴靠，推起时呼气' },
    { name: '高位下拉', note: '沉肩下拉，不要耸肩' },
    { name: '提踵', note: '脚跟缓慢抬起，停 2 秒再放下' }
  ] : [
    { name: '深蹲', note: '髋部向后坐，蹲到大腿接近水平' },
    { name: '硬拉', note: '背部收紧，用腿蹬起' },
    { name: '哑铃侧平举', note: '抬到与肩同高即可' },
    { name: '卧推', note: '下放到胸口附近，推起时呼气' },
    { name: '引体向上或高位下拉', note: '放到底再发力上拉' },
    { name: '臀桥', note: '臀部发力顶起，别用腰代偿' }
  ];
  return pool.slice(0, n);
}

function assertRange(v, key, label) {
  var lo = LIMITS[key][0];
  var hi = LIMITS[key][1];
  if (!(v >= lo && v <= hi)) {
    throw new Error(label + '需在 ' + lo + '~' + hi);
  }
}

/**
 * 生成训练建议。
 * @param {number} heightCm 身高 cm
 * @param {number} weightKg 体重 kg
 * @param {number} age 年龄
 * @param {string} [sex] 'male' | 'female'，仅用于文案，不参与计算
 */
function adultPlan(heightCm, weightKg, age, sex) {
  var h = Number(heightCm);
  var w = Number(weightKg);
  var a = Math.round(Number(age));
  if (!isFinite(h) || !isFinite(w) || !isFinite(a)) throw new Error('请输入有效数字');
  assertRange(h, 'height', '身高');
  assertRange(w, 'weight', '体重');
  assertRange(a, 'age', '年龄');

  var b = bmiValue(h, w);
  var cap = capacity(a, b);
  var c = cap.capacity;
  var cls = bmiClass(b, a);

  var t = clamp((c - C_MIN) / (C_MAX - C_MIN), 0, 1);
  var nEx = clampInt(2 + 3.0 * t, 2, BASE_EXERCISES);
  var nSet = clampInt(1 + 2.0 * t, 1, BASE_SETS);
  var sessions = (a >= AGE_RELAX || c < 0.75 || b >= BMI_OBESE) ? 2 : 3;
  var reps = repsOf(b);
  var inten = intensityOf(b, a);

  var notes = [];
  var warnings = [];
  if (a < 16) warnings.push('未成年人不建议做负重训练，请改为自重动作并在监护人陪同下进行');
  else if (a >= 80) warnings.push('80 岁以上建议先在专业人员指导下评估，再开始或调整训练');
  if (b >= 40) warnings.push('BMI 超过 40，建议先咨询医生，从水中或坐姿运动开始');
  if (b < 16) warnings.push('BMI 低于 16，属于重度偏瘦，建议先就医排查原因，再开始训练');
  if (a >= AGE_RELAX && b < 22.0) {
    notes.push('老年人 BMI 略低，重点放在保肌：蛋白质每天 1.2 g/kg 体重，训练后 30 分钟内补充');
  }
  if (b >= BMI_OBESE) {
    notes.push('优先选择低冲击动作（水中、坐姿、靠墙），避免跳跃和长距离跑步');
    notes.push('每次训练后加 20~30 分钟快走或水中行走，每周累计 150~300 分钟');
  } else if (b >= BMI_NORMAL_HI) {
    notes.push('每周加 150 分钟中等强度有氧（快走、骑车），可与力量训练分开做');
  } else {
    notes.push('每周 150 分钟中等强度有氧即可，重点放在力量训练上');
  }
  if (a >= AGE_RELAX) {
    notes.push('每周至少 3 天做平衡练习（单腿站立、脚跟对脚尖走），每次 1~2 组');
    notes.push('不必练到力竭，每组结束后应还能再做 2~3 次');
    notes.push('减重速度控制在每周 0.5 kg 以内，避免肌肉流失');
  }
  if (nSet <= 2) notes.push('先从每周 2 次开始，连续两周适应后再加到 3 次');

  return {
    profile: { height_cm: Math.round(h * 10) / 10, weight_kg: Math.round(w * 10) / 10, age: a, sex: sex || null },
    bmi: Math.round(b * 10) / 10,
    bmi_class: cls,
    target: targetOf(b, a),
    factors: {
      age: Math.round(cap.fa * 1000) / 1000,
      bmi: Math.round(cap.fb * 1000) / 1000,
      capacity: Math.round(c * 1000) / 1000,
      weights: WEIGHTS
    },
    plan: {
      exercises_per_session: nEx,
      sets_per_exercise: nSet,
      sets_range: [nSet, Math.min(BASE_SETS, nSet + 1)],
      reps: reps,
      sessions_per_week: sessions,
      weekly_sets: nEx * nSet * sessions,
      intensity_pct_1rm: inten,
      rest_seconds: restOf(nSet, a),
      warmup_minutes: a >= AGE_RELAX ? 8 : 5
    },
    exercises: exercisesOf(b, a, nEx),
    notes: notes,
    warnings: warnings
  };
}

function buildPlan(heightCm, weightKg, age, sex) {
  var a=Number(age);
  if(!Number.isInteger(a)||a<10||a>100)throw new Error('年龄需为10到100之间的整数');
  if(a<18)return {status:'youth',profile:{age:a},bmi:null,bmi_class:null,target:null,plan:null,exercises:[],notes:['成长阶段以兴趣、舒适和安全的活动体验为先。'],warnings:[]};
  return adultPlan(heightCm,weightKg,a,sex);
}
var API = {
  bmiValue: bmiValue,
  bmiClass: bmiClass,
  ageFactor: ageFactor,
  bmiFactor: bmiFactor,
  capacity: capacity,
  buildPlan: buildPlan,
  WEIGHTS: WEIGHTS,
  LIMITS: LIMITS
};

// 小程序环境用 module.exports；浏览器预览用 window，保持同一份算法源
if (typeof module !== 'undefined' && module.exports) {
  module.exports = API;
}
if (typeof window !== 'undefined') {
  window.planModel = API;
}
