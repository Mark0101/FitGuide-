const assert = require('node:assert/strict')
const flow = require('../miniprogram/lib/flow')
let definition
let stack = []
const native = []
global.getCurrentPages = () => stack
global.Page = global.Component = value => {definition=value}
global.wx = {
  getStorageSync:()=>null,
  nextTick:callback=>callback(),
  navigateTo:options=>native.push(options),
  navigateBack:options=>native.push(options),
  redirectTo:options=>native.push(options),
  reLaunch:options=>native.push(options)
}
function mount(file) {
  require('../miniprogram/'+file)
  return {...definition,...definition.methods,data:structuredClone(definition.data),
    setData(patch){Object.assign(this.data,patch)}}
}
const host=mount('pages/home/home')
const nav=mount('components/navigation/navigation')
const gear={panelName:'equipment',data:{},createSelectorQuery(){
  const q={select:()=>q,selectAll:()=>q,boundingClientRect:()=>q,exec(fn){
    fn([{left:28,top:60,width:80,height:60},[]])
  }}
  return q
}}
host.route='pages/home/home'
host.selectComponent=id=>id==='#equipment'?gear:null
host.createSelectorQuery=()=>assert.fail('measure the visible panel, not its parent')
stack=[host]
nav.triggerEvent=(type,detail)=>{
  assert.equal(type,'switchtab')
  host.switchTab({detail})
}
function tap(index) {
  nav.setData({embedded:true,selected:host.data.tab,returnHome:host.data.panel==='equipment'})
  nav.switchPage({currentTarget:{dataset:{index}}})
}
host.onLoad({})
host.onShow()
host.onReady()
assert.equal(host.data.warm,true)
tap(2)
assert.deepEqual(host.data.slots,{home:0,logs:1},'skip unrelated views on a long jump')
tap(1)
assert.deepEqual(host.data.slots,{home:0,logs:1,upload:-1},'do not jump a visible scene during reversal')
tap(0)
host.settle({target:{id:'inside-card'}})
assert.equal(host.data.moving,true)
host.settle({target:{id:'track'}})
assert.deepEqual(host.data.slots,{})
assert.equal(host.data.moving,false)
for (const i of [1,2,3,0,2,0,3,1,0]) {
  tap(i)
  assert.equal(host.data.tab,i)
  assert.equal(host.data.panel,nav.data.tabs[i].page)
  assert.ok(!host.data.flowLeaving)
}
host.start()
assert.equal(host.currentPanel(),gear)
assert.equal(host.data.tab,0)
host.navState({detail:{name:'logs',pushed:true,locked:true}})
assert.equal(host.data.pushed,false,'late events from a hidden panel must be ignored')
host.navState({detail:{name:'equipment',pushed:true,locked:false}})
tap(2)
assert.equal(host.data.panel,'equipment')
host.navState({detail:{name:'equipment',pushed:false,locked:false}})
flow.back()
assert.equal(host.data.panel,'home')
host.start()
tap(0)
assert.equal(host.data.panel,'home')
assert.equal(native.length,0,'tab and equipment changes must not create a native page')
host.start()
flow.go('/pages/plan/plan')
assert.equal(native.length,1)
assert.equal(native[0].url,'/pages/plan/plan')
assert.ok(!host.data.flowLeaving)
const plan={route:'pages/plan/plan',setData(patch){this.data=patch}}
flow.enter(plan)
assert.equal(plan.data.flowFrom,'equipment')
assert.match(plan.data.anchorStyle,/left:28px/)
host.onShow()
assert.equal(host.currentPanel(),gear)
tap(1)
const child={route:'pages/upload/upload',data:{analysisMode:true}}
stack.push(child)
flow.switchTab(2,1)
assert.equal(native.at(-1).delta,1)
stack.pop()
host.onShow()
assert.equal(host.data.panel,'logs')
assert.equal(host.pendingTab,null)
console.log('Persistent tab navigation, rapid switching, overlays, gear, native handoff and return: OK')
