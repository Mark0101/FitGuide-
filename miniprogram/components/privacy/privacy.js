Component({
  data:{visible:false},
  lifetimes:{detached(){this.settle('disagree',false)}},
  methods:{
    open(resolve){
      this.resolvers=(this.resolvers || []).concat(resolve)
      this.setData({visible:true})
    },
    settle(event,update=true){
      const resolvers=this.resolvers || []
      this.resolvers=[]
      if(update)this.setData({visible:false})
      resolvers.forEach(resolve=>resolve(event==='agree' ? {event,buttonId:'privacy-agree'} : {event}))
    },
    agree(){this.settle('agree')},
    decline(){this.settle('disagree')},
    policy(){wx.openPrivacyContract({fail:()=>wx.showToast({title:'暂时无法打开隐私说明',icon:'none'})})},
    preventScroll(){}
  }
})
