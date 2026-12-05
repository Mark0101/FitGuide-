const assert=require('node:assert/strict')
const path=require('node:path')
let definition
global.Component=value=>{definition=value}
require(path.resolve(__dirname,'../miniprogram/components/card-sheet/card-sheet.js'))

const original={setTimeout:global.setTimeout,clearTimeout:global.clearTimeout,now:Date.now}
let now=0,nextTimer=0
const timers=new Map()
global.setTimeout=(callback,delay)=>{
  const id=++nextTimer
  timers.set(id,{callback,at:now+delay})
  return id
}
global.clearTimeout=id=>timers.delete(id)
Date.now=()=>now

function tick(milliseconds){
  const end=now+milliseconds
  let callbacks=0
  while(true){
    const due=[...timers].filter(([,timer])=>timer.at<=end)
      .sort((a,b)=>a[1].at-b[1].at || a[0]-b[0])[0]
    if(!due)break
    assert.ok(++callbacks<1000,'a timer must not reschedule forever')
    timers.delete(due[0])
    now=due[1].at
    due[1].callback()
  }
  now=end
}
function fixture(){
  const parent={detail:null},events=[]
  let updates=0
  const sheet={...definition,...definition.methods,data:{...structuredClone(definition.data),open:false}}
  sheet.setData=(values,done)=>{
    assert.ok(!sheet.isDetached,'detached sheets must not update data')
    updates++
    Object.assign(sheet.data,values)
    if(done)done()
  }
  function setOpen(open){
    sheet.data.open=open
    definition.properties.open.observer.call(sheet,open)
  }
  sheet.triggerEvent=name=>{
    events.push(name)
    if(name==='close'){parent.detail=null;setOpen(false)}
  }
  return {sheet,parent,events,updates:()=>updates,
    open(detail={id:'squat'}){parent.detail=detail;setOpen(true)},
    hide(){parent.detail=null;setOpen(false)}}
}
function openReady(fixture){
  fixture.open()
  tick(240)
  assert.equal(fixture.sheet.data.mounted,true)
  assert.equal(fixture.sheet.data.shown,true)
}

try{
  // A parent may clear its slot only after the component's exit has finished.
  const closing=fixture()
  openReady(closing)
  closing.sheet.close()
  closing.sheet.close()
  tick(219)
  assert.equal(closing.sheet.data.mounted,true)
  assert.equal(closing.parent.detail.id,'squat')
  assert.deepEqual(closing.events,[])
  tick(1)
  assert.equal(closing.sheet.data.mounted,false)
  assert.equal(closing.parent.detail,null)
  assert.deepEqual(closing.events,['close'])
  tick(300)
  assert.deepEqual(closing.events,['close'])

  const reopening=fixture()
  openReady(reopening)
  reopening.sheet.close()
  tick(80)
  reopening.hide()
  reopening.open({id:'bench_press'})
  tick(300)
  assert.equal(reopening.sheet.data.mounted,true)
  assert.equal(reopening.sheet.data.shown,true)
  assert.equal(reopening.parent.detail.id,'bench_press')
  assert.deepEqual(reopening.events,[])
  reopening.sheet.close()
  tick(220)
  assert.deepEqual(reopening.events,['close'])

  const dragging=fixture()
  openReady(dragging)
  dragging.sheet.touchStart({touches:[{clientY:100}]})
  dragging.sheet.touchMove({touches:[{clientY:140}]})
  assert.equal(dragging.sheet.data.dragY,40)
  tick(10)
  dragging.sheet.touchMove({touches:[{clientY:150}]})
  dragging.sheet.touchEnd({changedTouches:[{clientY:150}]})
  tick(60)
  assert.equal(dragging.sheet.data.dragY,0)
  assert.equal(dragging.sheet.data.dragging,false)
  assert.equal(dragging.sheet.data.shown,true)
  assert.equal(dragging.parent.detail.id,'squat')
  assert.deepEqual(dragging.events,[])
  dragging.sheet.touchStart({touches:[{clientY:100}]})
  dragging.sheet.touchMove({touches:[{clientY:210}]})
  dragging.sheet.touchEnd({changedTouches:[{clientY:210}]})
  tick(219)
  assert.equal(dragging.parent.detail.id,'squat')
  assert.deepEqual(dragging.events,[])
  tick(1)
  assert.equal(dragging.parent.detail,null)
  assert.deepEqual(dragging.events,['close'])

  const exitDetached=fixture()
  openReady(exitDetached)
  exitDetached.sheet.close()
  definition.lifetimes.detached.call(exitDetached.sheet)
  tick(300)
  assert.deepEqual(exitDetached.events,[])

  const entryDetached=fixture()
  entryDetached.open()
  const entryUpdates=entryDetached.updates()
  definition.lifetimes.detached.call(entryDetached.sheet)
  tick(300)
  assert.equal(entryDetached.updates(),entryUpdates)
  assert.deepEqual(entryDetached.events,[])

  const dragDetached=fixture()
  openReady(dragDetached)
  dragDetached.sheet.touchStart({touches:[{clientY:100}]})
  dragDetached.sheet.touchMove({touches:[{clientY:120}]})
  tick(5)
  dragDetached.sheet.touchMove({touches:[{clientY:140}]})
  const dragUpdates=dragDetached.updates()
  definition.lifetimes.detached.call(dragDetached.sheet)
  tick(100)
  assert.equal(dragDetached.updates(),dragUpdates)
  assert.deepEqual(dragDetached.events,[])
  assert.equal(timers.size,0)
  console.log('Sheet motion: deferred single close, retained content, fast reopen, drag rebound/dismissal and detached cleanup: OK')
}finally{
  global.setTimeout=original.setTimeout
  global.clearTimeout=original.clearTimeout
  Date.now=original.now
}
