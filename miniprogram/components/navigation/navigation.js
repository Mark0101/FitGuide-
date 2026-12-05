const {tabs}=require('../../lib/ui')
Component({
  properties:{selected:{type:Number,value:0},locked:{type:Boolean,value:false},pushed:{type:Boolean,value:false}},
  data:{tabs},
  methods:{
    switchPage(e){
      const index=Number(e.currentTarget.dataset.index)
      if(index===this.data.selected || !tabs[index])return
      if(this.data.locked){wx.showToast({title:'请先结束当前操作，再切换页面',icon:'none'});return}
      const page=tabs[index].page
      wx.reLaunch({url:'/pages/'+page+'/'+page,fail:()=>wx.showToast({title:'页面打开失败，请重试',icon:'none'})})
    }
  }
})
