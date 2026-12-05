const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path')
const root=path.resolve(__dirname,'../miniprogram'),{movement}=require(path.join(root,'lib/movements'))
const {items,qualityItems}=require(path.join(root,'lib/catalog'))
for(const item of items.concat(qualityItems)){
  const frames=movement(item.id);assert.equal(frames.length,3,item.id)
  for(const frame of frames)assert.ok(fs.existsSync(path.join(root,frame.image)),frame.image)
}
assert.ok(!fs.readFileSync(path.join(root,'components/exercise-deck/exercise-deck.wxml'),'utf8').includes('originScale'),'card return must not stretch its contents')
assert.ok(!fs.readFileSync(path.join(root,'components/navigation/navigation.wxml'),'utf8').includes('nav-label'))
let definition,clock=0,serial=0,timers=new Map(),draws=0,sound
const original={now:Date.now,setTimeout:global.setTimeout,clearTimeout:global.clearTimeout}
Date.now=()=>clock
global.setTimeout=(fn,delay)=>{const id=++serial;timers.set(id,{at:clock+delay,fn});return id}
global.clearTimeout=id=>timers.delete(id)
const advance=ms=>{const end=clock+ms;while(true){const next=[...timers].filter(([,t])=>t.at<=end).sort((a,b)=>a[1].at-b[1].at)[0];if(!next)break;clock=next[1].at;timers.delete(next[0]);next[1].fn()}clock=end}
global.Page=value=>definition=value
global.wx={getWindowInfo:()=>({windowWidth:390,windowHeight:844,statusBarHeight:47,screenHeight:844,safeArea:{bottom:810}}),getMenuButtonBoundingClientRect:()=>({bottom:83}),redirectTo(){},createInnerAudioContext:()=>{
  const handlers={};sound={onPlay(fn){handlers.play=fn},onError(fn){handlers.error=fn},onCanplay(fn){handlers.ready=fn},play(){handlers.play()},stop(){this.stopped=true},destroy(){this.destroyed=true}};return sound
}}
try{
  require(path.join(root,'pages/index/index.js'))
  const page={...definition,data:structuredClone(definition.data),setData(change){Object.assign(this.data,change)}}
  page.onLoad();assert.ok(page.data.layout.artTop+page.data.layout.artHeight<page.data.layout.buttonTop)
  page.canvas={createImage(){}};page.context={drawImage(){draws++}};page.sheets=Object.fromEntries(Array.from({length:6},(_,i)=>[i,{}]));page.loading={}
  page.prepareSound();advance(3080);assert.equal(page.data.lifting,true);advance(850);assert.equal(page.data.finished,true)
  advance(400);assert.equal(page.data.actionShown,true,'CTA must appear after the canvas is removed')
  page.toggleSound();assert.equal(sound.volume,0);assert.ok(draws>30)
  page.onHide();assert.equal(sound.stopped,true);assert.equal(timers.size,0);page.onUnload();assert.equal(sound.destroyed,true)
  console.log('Approved artwork mapping, non-stretched cards, complete startup timeline, audio control and hide/unload cleanup: OK')
}finally{Date.now=original.now;global.setTimeout=original.setTimeout;global.clearTimeout=original.clearTimeout}
