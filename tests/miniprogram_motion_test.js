const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm')
const root=path.resolve(__dirname,'../miniprogram'),storage=new Map()
let config,lastRoute='',clock=1000,timerId=0,pageStack=[]
const timers=new Map(),original={now:Date.now,setTimeout:global.setTimeout,clearTimeout:global.clearTimeout}
Date.now=()=>clock
global.setTimeout=(fn,delay)=>{const id=++timerId;timers.set(id,{fn,at:clock+delay});return id}
global.clearTimeout=id=>timers.delete(id)
function advance(ms){const until=clock+ms;for(;;){const next=[...timers].filter(([,t])=>t.at<=until).sort((a,b)=>a[1].at-b[1].at)[0];if(!next)break;clock=next[1].at;timers.delete(next[0]);next[1].fn()}clock=until}
global.Page=value=>{config=value};global.Component=value=>{config=value}
global.getCurrentPages=()=>pageStack
global.wx={getStorageSync:key=>storage.get(key),setStorageSync:(k,v)=>storage.set(k,v),navigateTo:o=>{lastRoute=o.url},navigateBack:()=>{lastRoute='back'},redirectTo:o=>{lastRoute=o.url},pageScrollTo(){},
  getWindowInfo:()=>({windowWidth:375,windowHeight:812,statusBarHeight:24})}
function mount(file){
  const resolved=path.join(root,file+'.js');delete require.cache[require.resolve(resolved)];require(resolved)
  const props=Object.fromEntries(Object.entries(config.properties||{}).map(([k,v])=>[k,v.value]))
  const instance={...config,...config.methods,data:structuredClone({...props,...config.data})}
  instance.setData=(data,done)=>{Object.assign(instance.data,data);if(done)done()}
  instance.createSelectorQuery=()=>{let callback,selector;return{select(s){selector=s;return this},boundingClientRect(fn){callback=fn;return this},exec(){callback({top:220,width:selector==='.deck-slide'?335:347,height:170})}}}
  return instance
}
function deck(props,handler){
  const instance=mount('components/exercise-deck/exercise-deck');instance.setData(props)
  instance.triggerEvent=handler;instance.lifetimes.attached.call(instance);return instance
}
function open(instance){instance.expand();assert.equal(instance.data.mounted,true);advance(500);assert.equal(instance.data.phase,'open')}
const event=index=>({currentTarget:{dataset:{index}}})
try{
  const {items,qualityItems}=require(path.join(root,'lib/catalog'))
  const train=mount('pages/train/train');train.onLoad({id:'squat'})
  const events=[]
  const picker=deck({items,current:0},(name,detail)=>{events.push({name,detail});if(name==='expandchange')train.pickerState({detail});if(name==='select')train.chooseAction({detail})})
  assert.equal(picker.data.mounted,false);assert.equal(picker.data.front.id,'squat')
  open(picker);assert.equal(train.data.selectionOpen,true)
  picker.change({detail:{current:2}})
  assert.equal(picker.data.active,2);assert.equal(train.data.exercise.id,'squat','browsing must stay a draft')
  picker.cancel();assert.equal(train.data.selectionOpen,false);advance(300);assert.equal(picker.data.mounted,true)
  advance(30);assert.equal(picker.data.mounted,false);assert.equal(picker.data.front.id,'squat')
  assert.equal(events.filter(x=>x.name==='select').length,0,'X must not commit a selection')
  open(picker);picker.change({detail:{current:2}});picker.confirm()
  assert.equal(lastRoute,'');advance(500)
  assert.equal(lastRoute,'/pages/live/live?id=bench_press');assert.equal(train.data.exercise.id,'bench_press')
  const upload=mount('pages/upload/upload');upload.onLoad({})
  assert.equal(upload.data.analysisMode,false)
  const evaluation=deck({items:qualityItems,current:0,evaluation:true},(name,detail)=>{if(name==='expandchange')upload.pickerState({detail});if(name==='select')upload.chooseAction({detail})})
  open(evaluation);evaluation.change({detail:{current:1}});evaluation.cancel();advance(500)
  assert.equal(upload.data.exercise.id,'squat')
  open(evaluation);evaluation.tap(event(1));advance(500)
  assert.equal(lastRoute,'/pages/upload/upload?id=barbell_row')
  const form=mount('pages/upload/upload');form.onLoad({id:'barbell_row'})
  assert.equal(form.data.analysisMode,true);assert.equal(form.data.exercise.id,'barbell_row')
  pageStack=[{route:'pages/logs/logs',data:{}},form];form.pickAnother()
  assert.equal(lastRoute,'/pages/upload/upload','changing an action from history must open the selector')
  pageStack=[{route:'pages/upload/upload',data:{analysisMode:false}},form];form.pickAnother()
  assert.equal(lastRoute,'back','an existing action selector can be restored')
  open(evaluation);evaluation.setData({disabled:true});evaluation.observers.disabled.call(evaluation,true);advance(500)
  assert.equal(evaluation.data.mounted,false)
  const equipment=mount('pages/equipment/equipment')
  const gear=deck({items:equipment.data.choices,variant:'equipment',selected:[]},(name,detail)=>{if(name==='expandchange')equipment.pickerState({detail});if(name==='select')equipment.chooseEquipment({detail})})
  open(gear);gear.tap(event(0));gear.tap(event(1))
  assert.deepEqual(equipment.data.selected,[]);assert.deepEqual(gear.data.draftSelected,['杠铃','深蹲架'])
  gear.cancel();advance(500);assert.deepEqual(equipment.data.selected,[]);assert.deepEqual(gear.data.draftSelected,[])
  open(gear);gear.tap(event(0));gear.tap(event(1));gear.confirm();advance(500)
  assert.deepEqual(equipment.data.selected,['杠铃','深蹲架']);assert.ok(equipment.data.recommended.some(x=>x.id==='squat'))
  const logs=mount('pages/logs/logs')
  const records=[{id:'train',name:'深蹲',exercise:'squat',repetitions:12,art:items[0].art,theme:'lime'},{id:'quality',name:'杠铃划船',exercise:'barbell_row',repetitions:null,quality:{findings:[]},art:qualityItems[1].art,theme:'lilac'}]
  logs.setData({records})
  const history=deck({items:records,variant:'history'},(name,detail)=>{if(name==='expandchange')logs.pickerState({detail});if(name==='select')logs.chooseRecord({detail})})
  open(history);history.change({detail:{current:1}});history.cancel();advance(500)
  assert.equal(logs.data.recordIndex,0);assert.equal(logs.data.selectedRecord,null)
  open(history);history.tap(event(1));advance(500)
  assert.equal(logs.data.recordIndex,1);assert.equal(logs.data.selectedRecord.id,'quality')
  const staleEvents=[],stale=deck({items,current:0},name=>staleEvents.push(name))
  open(stale)
  let pendingClose
  stale.setData=(data,done)=>{Object.assign(stale.data,data);if(done)pendingClose=done}
  stale.confirm();advance(500);stale.lifetimes.detached.call(stale);pendingClose()
  assert.equal(staleEvents.includes('select'),false,'a detached picker must not confirm after a delayed render callback')
  const nodes=()=>items.map(()=>({style:{},setStyle(v){Object.assign(this.style,v)}}))
  let cards=nodes(),art=nodes()
  const state={},calls=[],owner={getState:()=>state,selectAllComponents:s=>s==='.motion-card'?cards:art,callMethod:name=>calls.push(name)}
  const context={module:{exports:{}}}
  vm.runInNewContext(fs.readFileSync(path.join(root,'components/exercise-deck/motion.wxs'),'utf8'),context)
  const motion=context.module.exports;let dataset={current:0,step:300,count:5,disabled:false}
  const touch=(x,y)=>({currentTarget:{dataset},touches:[{clientX:x,clientY:y}]})
  const scale=i=>Number(cards[i].style.transform.match(/scale\(([^)]+)\)/)[1])
  motion.activeChanged(0,undefined,owner);assert.equal(scale(0),1)
  motion.start(touch(200,100),owner);motion.move(touch(60,103),owner)
  assert.ok(scale(0)<1);assert.ok(scale(1)>.92)
  motion.activeChanged(1,0,owner);motion.end({},owner);assert.equal(scale(1),1)
  dataset={...dataset,current:1};motion.start(touch(100,100),owner);motion.move(touch(230,101),owner)
  motion.activeChanged(0,1,owner);motion.finish({detail:{current:1}},owner);motion.end({},owner);motion.finish({detail:{current:1}},owner)
  assert.equal(scale(0),1,'old animation completion cannot replace the latest choice')
  const before=cards[0].style.transform
  motion.start(touch(100,100),owner);motion.move(touch(104,160),owner);assert.equal(cards[0].style.transform,before);motion.end({},owner)
  dataset={...dataset,disabled:true};const locked=cards[0].style.transform;motion.start(touch(100,100),owner);motion.move(touch(0,100),owner);assert.equal(cards[0].style.transform,locked)
  cards=nodes();art=nodes()
  motion.activeChanged(2,0,owner)
  assert.equal(scale(2),1,'reopening must animate the newly mounted cards')
  assert.ok(art[2].style.transform,'reopening must use the newly mounted artwork')
  console.log('Stack flow: expand/push state, cancel rollback, selected routes, multi-select isolation, history selection and view-layer gestures: OK')
}finally{Date.now=original.now;global.setTimeout=original.setTimeout;global.clearTimeout=original.clearTimeout}
