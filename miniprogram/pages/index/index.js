const flow=require('../../lib/flow'),onboarding=require('../../lib/onboarding')
Page({
  data:{top:24,lifting:false,copyShown:false,artShown:false,actionShown:false,finished:false,muted:false,layout:{}},
  onLoad(){
    const info=wx.getWindowInfo?wx.getWindowInfo():wx.getSystemInfoSync(),width=info.windowWidth||390,height=info.windowHeight||844;
    const top=info.statusBarHeight||24,scale=width/390,menu=wx.getMenuButtonBoundingClientRect?wx.getMenuButtonBoundingClientRect():null;
    const safeBottom=info.safeArea?Math.max(0,(info.screenHeight||height)-info.safeArea.bottom):20;
    const logoTop=Math.max(top+45,menu?menu.bottom+10:0,92*scale),copyTop=logoTop+78*scale;
    const buttonTop=height-safeBottom-126*scale,artHeight=Math.max(110,Math.min(width*553/800,buttonTop-copyTop-185*scale));
    this.setData({top,layout:{width,height,scale,logoTop,copyTop,buttonTop,artHeight,
      artTop:Math.max(copyTop+150*scale,(copyTop+145*scale+buttonTop-artHeight)/2),
      introTop:(height-width*.75)/2-4*scale,
      liftY:height/2-9*scale-(logoTop+24*scale)}});
  },
  onReady(){
    this.loadTimeout=setTimeout(()=>{if(this.started===undefined){this.stop();this.complete()}},2500);
    const query=wx.createSelectorQuery();query.select('#logo-canvas').fields({node:true,size:true}).exec(result=>{
      if(this.destroyed||!result[0]||!result[0].node){this.complete();return}
      this.canvas=result[0].node;this.context=this.canvas.getContext('2d');this.canvas.width=640;this.canvas.height=480;
      this.sheets={};this.loading={};
      Promise.all([this.loadSheet(0),this.loadSheet(1)]).then(()=>this.prepareSound()).catch(()=>this.complete());
    });
  },
  loadSheet(index){
    if(this.sheets[index])return Promise.resolve(this.sheets[index]);if(this.loading[index])return this.loading[index];
    this.loading[index]=new Promise((resolve,reject)=>{
      const image=this.canvas.createImage();image.onload=()=>{if(!this.destroyed&&!this.hidden)this.sheets[index]=image;delete this.loading[index];resolve(image)};
      image.onerror=()=>{delete this.loading[index];reject(new Error('Logo frame unavailable'))};image.src='/assets/startup/logo-'+index+'.png';
    });return this.loading[index];
  },
  prepareSound(){
    if(this.destroyed||this.hidden||this.settled)return;
    if(!wx.createInnerAudioContext){this.begin();return}
    const audio=this.audio=wx.createInnerAudioContext();audio.obeyMuteSwitch=true;audio.loop=false;audio.volume=1;
    audio.onPlay(()=>{if(this.started===undefined)this.begin()});
    audio.onError(()=>this.begin());audio.onCanplay(()=>{if(this.started===undefined&&!this.destroyed&&!this.hidden)audio.play()});
    audio.src='/assets/startup/sound.m4a';audio.play();this.soundFallback=setTimeout(()=>this.begin(),500);
  },
  begin(){
    if(this.started!==undefined||this.hidden||this.destroyed||this.settled)return;clearTimeout(this.soundFallback);clearTimeout(this.loadTimeout);this.started=Date.now();this.animate();
  },
  animate(){
    if(this.destroyed||this.hidden)return;const seconds=(Date.now()-this.started)/1000;
    if(seconds<3.04){
      const frame=Math.min(90,Math.floor(seconds*30000/1001)),sheet=Math.floor(frame/16),local=frame%16,image=this.sheets[sheet];
      if(image && frame!==this.lastFrame){this.lastFrame=frame;this.context.drawImage(image,(local%4)*640,Math.floor(local/4)*480,640,480,0,0,640,480);for(const key of Object.keys(this.sheets))if(Number(key)<sheet-1)delete this.sheets[key]}
      if(sheet<5)this.loadSheet(sheet+1).catch(()=>{});
    }
    if(seconds>=3.04&&!this.data.lifting){this.setData({lifting:true});this.sheets={}}
    if(seconds>=3.45&&!this.data.copyShown)this.setData({copyShown:true});
    if(seconds>=3.74&&!this.data.artShown)this.setData({artShown:true});
    if(seconds>=4.19&&!this.data.actionShown)this.setData({actionShown:true});
    if(seconds>=3.87&&!this.data.finished)this.setData({finished:true});
    if(seconds<4.19)this.animation=setTimeout(()=>this.animate(),33);
  },
  complete(){this.settled=true;if(!this.destroyed)this.setData({lifting:true,copyShown:true,artShown:true,actionShown:true,finished:true})},
  toggleSound(){const muted=!this.data.muted;this.setData({muted});if(this.audio)this.audio.volume=muted?0:1},
  stop(){clearTimeout(this.soundFallback);clearTimeout(this.loadTimeout);clearTimeout(this.animation);if(this.audio)this.audio.stop();this.sheets={};this.loading={}},
  start(){
    if(this._flowLeaving)return
    this.stop()
    const nextLevel=onboarding.level()
    this.setData({nextLevel,nextColor:onboarding.levels[nextLevel].color})
    flow.go(onboarding.entry(),{replace:true})
  },
  onShow(){this.hidden=false;flow.show(this)},
  onHide(){this.hidden=true;this.stop();this.complete()},
  onUnload(){this.destroyed=true;this.stop();if(this.audio)this.audio.destroy()}
})
