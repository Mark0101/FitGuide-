const onboarding=require('../../lib/onboarding'),face=require('../../lib/level-face'),flow=require('../../lib/flow')
const palettes=[[177,205,80],[255,193,62],[253,105,88]],inks=[[37,60,0],[78,47,0],[86,24,6]],mix=(a,b,p)=>a+(b-a)*p,clamp=x=>Math.max(0,Math.min(2,x)),rgb=a=>'rgb('+a.map(Math.round).join(',')+')'
Page({
  data:{pos:0,index:0,canvasLive:false,bg:'#b1cd50',ink:'#253c00',top:80,names:['Noob','Pro','Master'],showNote:false,note:''},
  onLoad(){
    flow.enter(this)
    const info=wx.getWindowInfo?wx.getWindowInfo():{windowWidth:390,statusBarHeight:24}
    this.width=info.windowWidth||390
    const menu=wx.getMenuButtonBoundingClientRect?wx.getMenuButtonBoundingClientRect():null
    this.setData({top:Math.max((info.statusBarHeight||24)+44,menu?menu.bottom+30:0)})
    this.paint(onboarding.level())
  },
  onReady(){
    this.createSelectorQuery().select('#level-face').fields({node:true,size:true}).exec(r=>{
      if(this.destroyed || !r[0] || !r[0].node)return
      const {node,width,height}=r[0],dpr=(wx.getWindowInfo?wx.getWindowInfo().pixelRatio:2)||2
      node.width=width*dpr
      node.height=height*dpr
      this.canvas=node
      this.ctx=node.getContext('2d')
      // Preserve the original scale. The extra 80 units are for the rotated smile.
      this.ctx.scale(node.width/680,node.height/480)
      // Native canvases can escape the page mask. Keep the same pose on the
      // view layer until the page is visible, or the first gesture arrives.
      if(!this._flowLeaving)this.revealTimer=setTimeout(()=>{
        if(!this.destroyed&&!this._flowLeaving&&!this.data.canvasLive)this.paint(this.data.pos)
      },640)
    })
  },
  onShow(){flow.show(this)},
  beforeLeave(){
    clearTimeout(this.revealTimer)
    this.stopSnap()
    if(this.ctx)this.ctx.clearRect(0,0,680,480)
    this.setData({canvasLive:false})
  },
  paint(value,kick=0){
    if(this._flowLeaving||this.destroyed)return
    const pos=clamp(value),i=pos<=1?0:1,t=pos-i
    const bg=rgb(palettes[i].map((v,k)=>mix(v,palettes[i+1][k],t)))
    const ink=rgb(inks[i].map((v,k)=>mix(v,inks[i+1][k],t)))
    this.setData({pos,index:Math.round(pos),bg,ink,canvasLive:!!this.ctx})
    if(this.ctx)face.draw(this.ctx,pos,ink,kick)
    if(Number.isInteger(pos)&&wx.setBackgroundColor)wx.setBackgroundColor({backgroundColor:bg})
  },
  stopSnap(){
    this.snapTarget=null
    if(this.frameId!==undefined && this.canvas && this.canvas.cancelAnimationFrame)
      this.canvas.cancelAnimationFrame(this.frameId)
    this.frameId=undefined
    clearTimeout(this.timer)
  },
  snap(target){
    this.stopSnap()
    const from=this.data.pos,to=clamp(target),start=Date.now(),distance=Math.abs(to-from)
    if(!distance)return
    this.snapTarget=to
    const duration=distance>1.25?850:Math.min(750,180+distance*570)
    const frame=()=>{
      if(this.destroyed || this.snapTarget!==to)return
      const t=Math.min(1,(Date.now()-start)/duration),q=t*t*(3-2*t)
      this.paint(mix(from,to,q),Math.sin(Math.max(0,(t-.76)/.24)*Math.PI)*.6)
      if(t===1){this.snapTarget=null;return}
      if(this.canvas && this.canvas.requestAnimationFrame)this.frameId=this.canvas.requestAnimationFrame(frame)
      else this.timer=setTimeout(frame,16)
    }
    frame()
  },
  choose(e){this.snap(Number(e.currentTarget.dataset.index))},
  touchStart(e){this.stopSnap();this.drag={x:e.touches[0].clientX,pos:this.data.pos}},
  touchMove(e){if(this.drag)this.paint(this.drag.pos+(e.touches[0].clientX-this.drag.x)/this.width*2.7)},
  touchEnd(){if(this.drag){this.drag=null;this.snap(Math.round(this.data.pos))}},
  submit(){
    if(this._flowLeaving)return
    const level=this.snapTarget==null?Math.round(this.data.pos):this.snapTarget
    this.stopSnap()
    this.paint(level)
    onboarding.setLevel(level)
    if(this.data.note.trim())wx.setStorageSync('fitguide.trainingNote.v1',this.data.note.trim())
    const url=onboarding.afterLevel()
    flow.go(url,{home:url.includes('/home/')})
  },
  close(){flow.go('/pages/index/index',{replace:true})},
  info(){wx.showModal({title:'Training levels',content:'Noob · 初次接触训练\nPro · 有规律训练经验\nMaster · 长期进阶训练经验',showCancel:false,confirmText:'Got it'})},
  toggleNote(){this.setData({showNote:!this.data.showNote})},
  note(e){this.setData({note:e.detail.value})},
  onHide(){clearTimeout(this.revealTimer);this.stopSnap()},
  onUnload(){this.destroyed=true;clearTimeout(this.revealTimer);this.stopSnap()}
})
