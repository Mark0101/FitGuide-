const {tabs}=require('../../lib/ui')
Component({
  properties:{embedded:Boolean,returnHome:Boolean,origin:{type:Number,value:-1},selected:{type:Number,value:0},locked:{type:Boolean,value:false},pushed:{type:Boolean,value:false}},
  data:{tabs},
  methods:{
    switchPage(e){
      const index=Number(e.currentTarget.dataset.index)
      if(!tabs[index] || (index===this.data.selected && !this.data.returnHome))return
      if(this.data.locked){wx.showToast({title:'请先结束当前操作，再切换页面',icon:'none'});return}
      if(this.data.embedded){this.triggerEvent('switchtab',{index});return}
      require('../../lib/flow').switchTab(index,this.data.selected)
    }
  }
})
