const MOTION_MS=320
Component({
  options:{styleIsolation:'apply-shared'},
  properties:{
    items:{type:Array,value:[]},current:{type:Number,value:0},selected:{type:Array,value:[]},
    disabled:{type:Boolean,value:false},evaluation:{type:Boolean,value:false},variant:{type:String,value:'exercise'}
  },
  data:{front:null,back1:null,back2:null,frontIndex:0,cards:[],active:0,step:300,
    mounted:false,expanded:false,phase:'closed',draftSelected:[],safeTop:24,stageTop:110,cardHeight:420,
    originY:0,originWidth:347,originHeight:150,openWidth:325},
  observers:{
    'items,current,selected,variant'(){this.refresh()},
    disabled(value){if(value && this.data.mounted)this.cancel()}
  },
  lifetimes:{
    attached(){
      this.detached=false
      this.windowInfo=wx.getWindowInfo?wx.getWindowInfo():wx.getSystemInfoSync()
      const top=this.windowInfo.statusBarHeight||24
      const height=this.windowInfo.windowHeight||812
      this.setData({safeTop:top,stageTop:top+132,cardHeight:Math.min(440,Math.max(220,height-top-314))})
      this.refresh()
    },
    detached(){this.detached=true;this.motionVersion=(this.motionVersion||0)+1;this.clearTimers()}
  },
  methods:{
    clearTimers(){for(const key of ['enterTimer','readyTimer','closeTimer']){clearTimeout(this[key]);this[key]=null}},
    refresh(){
      const items=this.data.items||[], selected=this.data.selected||[]
      let index=Math.min(Math.max(0,this.data.current),Math.max(0,items.length-1))
      if(this.data.variant==='equipment' && selected.length){const first=items.findIndex(x=>x.id===selected[0]);if(first>=0)index=first}
      const next={front:items[index]||null,frontIndex:index,
        back1:items.length>1?items[(index+1)%items.length]:null,
        back2:items.length>2?items[(index+2)%items.length]:null}
      if(!this.data.mounted)Object.assign(next,{active:index,cards:items.map(x=>({...x,picked:selected.includes(x.id)})),draftSelected:selected.slice()})
      this.setData(next)
    },
    expand(){
      if(this.data.disabled || this.data.mounted || this.measuring || !this.data.items.length)return
      this.measuring=true
      const version=this.motionVersion=(this.motionVersion||0)+1
      this.createSelectorQuery().select('.stack-front').boundingClientRect(rect=>{
        this.measuring=false
        if(this.detached || version!==this.motionVersion || this.data.disabled)return
        this.show(rect,version)
      }).exec()
    },
    show(rect,version){
      this.clearTimers()
      const info=this.windowInfo||{},width=info.windowWidth||375,selected=this.data.selected||[]
      const frame=rect||{top:this.data.stageTop,width:width-28,height:160}
      this.setData({mounted:true,expanded:false,phase:'opening',active:this.data.frontIndex,
        cards:this.data.items.map((x,i)=>({...x,picked:selected.includes(x.id),unfoldDelay:Math.min(Math.abs(i-this.data.frontIndex)*35,105),nearStart:Math.abs(i-this.data.frontIndex)<=2})),draftSelected:selected.slice(),
        step:width*670/750,
        originY:frame.top-this.data.stageTop-width*12/750,originWidth:frame.width,originHeight:frame.height,openWidth:width*662/750},()=>{
        this.triggerEvent('expandchange',{open:true})
        this.enterTimer=setTimeout(()=>{
          if(this.detached || version!==this.motionVersion)return
          this.setData({expanded:true})
          this.readyTimer=setTimeout(()=>{
            if(!this.detached && version===this.motionVersion){this.setData({phase:'open'});this.measure()}
          },MOTION_MS)
        },24)
      })
    },
    measure(){this.createSelectorQuery().select('.deck-slide').boundingClientRect(rect=>{if(!this.detached && rect && rect.width>0)this.setData({step:rect.width})}).exec()},
    close(after){
      if(!this.data.mounted || this.data.phase==='closing')return
      this.clearTimers()
      const version=this.motionVersion=(this.motionVersion||0)+1
      this.setData({expanded:false,phase:'closing'})
      this.triggerEvent('expandchange',{open:false})
      this.closeTimer=setTimeout(()=>{
        if(this.detached || version!==this.motionVersion)return
        this.setData({mounted:false,phase:'closed',active:this.data.frontIndex},()=>{
          if(this.detached || version!==this.motionVersion)return
          this.refresh();if(after)after()
        })
      },MOTION_MS)
    },
    cancel(){this.close()},
    select(index){
      if(this.data.disabled || this.data.phase!=='open' || !this.data.cards[index] || index===this.data.active)return
      this.setData({active:index})
    },
    change(e){this.select(Number(e.detail.current))},
    tap(e){
      if(this.data.disabled || this.data.phase!=='open' || Date.now()<(this.ignoreTapUntil||0))return
      const index=Number(e.currentTarget.dataset.index),item=this.data.cards[index]
      if(!item)return
      if(this.data.variant==='equipment'){
        const previous=this.data.draftSelected
        const selected=previous.includes(item.id)?previous.filter(x=>x!==item.id):previous.concat(item.id)
        this.setData({draftSelected:selected,cards:this.data.cards.map(x=>({...x,picked:selected.includes(x.id)}))})
      }else this.confirm(index)
    },
    confirm(value){
      if(this.data.disabled || this.data.phase!=='open')return
      if(this.data.variant==='equipment'){
        const selected=this.data.draftSelected.slice()
        if(selected.length)this.close(()=>this.triggerEvent('select',{selected}))
        return
      }
      const index=typeof value==='number'?value:this.data.active,item=this.data.cards[index]
      if(item)this.close(()=>this.triggerEvent('select',{current:index,id:item.id}))
    },
    previous(){this.select(this.data.active-1)},next(){this.select(this.data.active+1)},
    dot(e){this.select(Number(e.currentTarget.dataset.index))},
    dragStart(){this.ignoreTapUntil=Date.now()+450},dragEnd(){this.ignoreTapUntil=Date.now()+180},
    noop(){}
  }
})
