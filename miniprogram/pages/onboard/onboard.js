const planModel = require('../../utils/plan_model')

// 提交后要跳去的首页，按实际路径填；留空则只保存不跳转
const NEXT_PAGE = '/pages/plan/plan'

Page({
  data: {
    height: '',
    weight: '',
    age: '',
    bmi: '',
    bmiClass: '',
    bmiTone: '',
    plan: null,
    error: '',
    rangeHint: ''
  },

  onLoad() {
    // 已经填过就直接显示上次的计划，避免每次进来都重填
    const saved = wx.getStorageSync('fitguide_plan')
    if (saved && saved.plan) {
      this.setData({
        height: String(saved.profile.height_cm),
        weight: String(saved.profile.weight_kg),
        age: String(saved.profile.age),
        bmi: saved.bmi.toFixed(1),
        bmiClass: saved.bmi_class,
        bmiTone: this.toneOf(saved.bmi_class),
        plan: saved
      })
    }
  },

  onInput(e) {
    const field = e.currentTarget.dataset.field
    const patch = {}
    patch[field] = e.detail.value
    patch.error = ''
    patch.plan = null
    this.setData(patch)
    this.preview()
  },

  toneOf(cls) {
    if (cls === '正常') return 'good'
    if (cls === '偏瘦') return 'warn'
    return 'alert'
  },

  // 边输边给 BMI 反馈，但分级要等年龄才知道（60 岁以上标准不同）
  preview() {
    const h = Number(this.data.height)
    const w = Number(this.data.weight)
    const a = Number(this.data.age) || 30
    if (!(h >= 100 && h <= 250) || !(w >= 30 && w <= 300)) {
      this.setData({ bmi: '', bmiClass: '', bmiTone: '', rangeHint: '' })
      return
    }
    const b = planModel.bmiValue(h, w)
    const cls = planModel.bmiClass(b, a)
    this.setData({
      bmi: b.toFixed(1),
      bmiClass: cls,
      bmiTone: this.toneOf(cls),
      rangeHint: a >= 60 ? '60 岁以上适宜范围 22~26.9' : '成人适宜范围 18.5~23.9'
    })
  },

  onSubmit() {
    const h = Number(this.data.height)
    const w = Number(this.data.weight)
    const a = Number(this.data.age)
    if (!this.data.height || !this.data.weight || !this.data.age) {
      this.setData({ error: '三项都要填' })
      return
    }
    try {
      const plan = planModel.buildPlan(h, w, a)
      wx.setStorageSync('fitguide_plan', plan)
      this.setData({
        plan,
        bmi: plan.bmi.toFixed(1),
        bmiClass: plan.bmi_class,
        bmiTone: this.toneOf(plan.bmi_class),
        error: ''
      })
      wx.pageScrollTo({ scrollTop: 0, duration: 200 })
    } catch (err) {
      this.setData({ error: err.message || '请检查输入' })
    }
  },

  onEdit() {
    this.setData({ plan: null })
  },

  onStart() {
    if (NEXT_PAGE) {
      wx.reLaunch({ url: NEXT_PAGE })
    } else {
      wx.showToast({ title: '已保存', icon: 'success' })
    }
  }
})
