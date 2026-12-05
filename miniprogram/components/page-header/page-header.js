Component({
  properties:{title:String,description:String,back:{type:Boolean,value:false}},
  data:{top:24,barHeight:44},
  lifetimes:{attached(){
    const info=wx.getWindowInfo?wx.getWindowInfo():wx.getSystemInfoSync()
    const capsule=wx.getMenuButtonBoundingClientRect()
    this.setData({top:info.statusBarHeight||24,barHeight:Math.max(44,(capsule.top-(info.statusBarHeight||24))*2+capsule.height)})
  }},
  methods:{settings(){wx.navigateTo({url:'/pages/settings/settings'})},goBack(){wx.navigateBack({fail:()=>wx.redirectTo({url:'/pages/equipment/equipment'})})}}
})
