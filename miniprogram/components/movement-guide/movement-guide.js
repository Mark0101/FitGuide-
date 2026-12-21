const {movement}=require('../../lib/movements')
Component({
  options:{styleIsolation:'apply-shared'},
  properties:{entering:Boolean,exercise:{type:String,value:''}},
  data:{frames:[],active:1,playing:false},
  observers:{exercise(id){this.stop();this.setData({frames:movement(id),active:1})}},
  lifetimes:{detached(){this.stop()}},pageLifetimes:{hide(){this.stop()}},
  methods:{
    select(e){this.stop();const active=Number(e.currentTarget.dataset.index);if(this.data.frames[active])this.setData({active})},
    toggle(){
      if(this.data.playing){this.stop();return}if(!this.data.frames.length)return;
      const sequence=[0,1,2,1];let index=0;this.setData({active:0,playing:true});
      this.timer=setInterval(()=>{index=(index+1)%sequence.length;this.setData({active:sequence[index]})},850)
    },
    stop(){clearInterval(this.timer);this.timer=null;if(this.data&&this.data.playing)this.setData({playing:false})},
    credit(){wx.showModal({title:'插画来源',content:'动作姿态：Everkinetic / Bryl Lim（Workout Guide）。FitGuide 改编为彩色卡通插画，采用 CC BY-SA 4.0。',confirmText:'复制来源',cancelText:'关闭',success:r=>{if(r.confirm)wx.setClipboardData({data:'https://github.com/bryllim/workout-guide · https://creativecommons.org/licenses/by-sa/4.0/'})}})}
  }
})
