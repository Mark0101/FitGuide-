Component({
  properties:{section:String,title:String,description:String,back:{type:Boolean,value:false},brand:{type:Boolean,value:true},settingsVisible:{type:Boolean,value:true}},
  data:{top:24,barHeight:44},
  lifetimes:{attached(){
    const info=wx.getWindowInfo?wx.getWindowInfo():wx.getSystemInfoSync()
    const capsule=wx.getMenuButtonBoundingClientRect()
    this.setData({top:info.statusBarHeight||24,barHeight:Math.max(44,(capsule.top-(info.statusBarHeight||24))*2+capsule.height)})
  }},
  methods:{settings(){require('../../lib/flow').go('/pages/settings/settings')},goBack(){require('../../lib/flow').back()}}
})
