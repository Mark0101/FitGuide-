/**
 * 页面逻辑冒烟测试：mock 小程序运行时，验证 onboard 页的数据流。
 * 真实渲染仍需开发者工具，这里只保证逻辑与数据绑定不出错。
 */
const path = require('path');

let storage = {};
global.wx = {
  getStorageSync: (k) => storage[k],
  setStorageSync: (k, v) => { storage[k] = v; },
  showToast: () => {},
  pageScrollTo: () => {},
  reLaunch: () => {}
};
global.Page = (opts) => { global.__page = opts; };

require(path.join(__dirname, '..', 'miniprogram', 'pages', 'onboard', 'onboard.js'));
const page = global.__page;

if (!page) {
  console.error('FAIL: Page 未注册');
  process.exit(1);
}

page.setData = function (patch) {
  for (const k of Object.keys(patch)) this.data[k] = patch[k];
};

const cases = [
  { h: '175', w: '68', a: '24', expect: '正常' },
  { h: '175', w: '92', a: '24', expect: '肥胖' },
  { h: '165', w: '68', a: '70', expect: '正常' },
  { h: '170', w: '45', a: '19', expect: '偏瘦' }
];

let bad = 0;
for (const c of cases) {
  page.data.height = '';
  page.data.weight = '';
  page.data.age = '';
  page.data.plan = null;
  page.onInput({ currentTarget: { dataset: { field: 'height' } }, detail: { value: c.h } });
  page.onInput({ currentTarget: { dataset: { field: 'weight' } }, detail: { value: c.w } });
  page.onInput({ currentTarget: { dataset: { field: 'age' } }, detail: { value: c.a } });

  if (!page.data.bmi) {
    console.error(`FAIL: ${c.h}/${c.w}/${c.a} 预览 BMI 为空`);
    bad++;
    continue;
  }
  page.onSubmit();
  const p = page.data.plan;
  if (!p) {
    console.error(`FAIL: ${c.h}/${c.w}/${c.a} 未生成计划，error=${page.data.error}`);
    bad++;
    continue;
  }
  if (p.bmi_class !== c.expect) {
    console.error(`FAIL: 分级 ${p.bmi_class} != ${c.expect}`);
    bad++;
  }
  if (page.data.bmiTone !== 'good' && p.bmi_class === '正常') {
    console.error('FAIL: 正常分级未映射 good 色调');
    bad++;
  }
  console.log(`ok ${c.h}/${c.w}/${c.a} BMI=${page.data.bmi} ${p.bmi_class} ` +
    `${p.plan.exercises_per_session}动作x${p.plan.sets_per_exercise}组x${p.plan.sessions_per_week}次 ` +
    `动作=${p.exercises.map(e => e.name).join('/')}`);
}

// 缺一项必须拦截（先清掉上一轮残留的 plan，否则会误判为"没拦住"）
page.data.plan = null;
page.data.height = '175';
page.data.weight = '';
page.data.age = '30';
page.onSubmit();
if (page.data.plan) {
  console.error('FAIL: 缺体重仍然生成了计划');
  bad++;
} else {
  console.log('ok 缺项被拦截：' + page.data.error);
}

// 越界必须拦截
page.data.plan = null;
page.data.weight = '500';
page.onSubmit();
if (page.data.plan) {
  console.error('FAIL: 体重 500 未拦截');
  bad++;
} else {
  console.log('ok 越界被拦截：' + page.data.error);
}

// 保存后重进页面应回填
page.data.height = '172';
page.data.weight = '70';
page.data.age = '30';
page.onSubmit();
storage = storage; // 已在 setStorageSync 写入
const page2 = Object.assign({}, page, { data: JSON.parse(JSON.stringify(page.data)) });
page2.data.plan = null;
page2.onLoad();
if (!page2.data.plan) {
  console.error('FAIL: 重进页面未回填计划');
  bad++;
} else {
  console.log('ok 重进页面已回填');
}

if (bad) {
  console.error(`\n${bad} 项失败`);
  process.exit(1);
}
console.log('\n全部通过');
