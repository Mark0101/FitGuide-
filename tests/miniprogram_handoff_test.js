const assert = require('node:assert/strict')
const flow = require('../miniprogram/lib/flow')
const {items} = require('../miniprogram/lib/catalog')
let stack = [], scheduled = new Map(), id = 0, routes = []
global.getCurrentPages = () => stack
const realTimeout = global.setTimeout, realClear = global.clearTimeout
global.setTimeout = fn => {scheduled.set(++id,fn); return id}
global.clearTimeout = token => scheduled.delete(token)
function tick() {
  for (const [key,fn] of [...scheduled]) if(scheduled.delete(key)) fn()
}
function rect(left,top,width,height,gear) {return {left,top,width,height,dataset:{gear}}}
function page(name,rects) {
  return {
    route:'pages/'+name+'/'+name, data:{},
    setData(change){Object.assign(this.data,change)},
    createSelectorQuery(){
      const q = {select:()=>q,selectAll:()=>q,boundingClientRect:()=>q,
        exec(cb){if(rects)cb(rects)}}
      return q
    }
  }
}
global.wx = {navigateTo:o=>routes.push(o),reLaunch:o=>routes.push(o),redirectTo:o=>routes.push(o)}
try {
  const gear = page('equipment',[rect(275,692,92,42),[rect(50,700,50,23,'杠铃'),rect(105,700,62,23,'深蹲架')]])
  const plan = page('plan',[rect(16,640,358,74),[rect(16,220,172,50),rect(202,220,172,50)]])
  plan.data.items = items.map(x=>({...x,active:['squat','deadlift'].includes(x.id)}))
  stack = [gear]
  flow.go('/pages/plan/plan')
  flow.go('/pages/plan/plan')
  tick()
  assert.equal(routes.length,1,'double tap must only start one route')
  stack.push(plan)
  flow.enter(plan)
  assert.equal(plan.data.motionPhase,'measuring')
  flow.ready(plan)
  assert.equal(plan.data.motionPhase,'arrive')
  assert.match(plan.data.buttonFlight,/--dx:126px;/)
  assert.match(plan.data.chipFlights.squat,/--dx:34px;/)
  assert.match(plan.data.chipFlights.deadlift,/--dx:-213px;/)
  assert.deepEqual(Object.keys(plan.data.chipFlights),['squat','deadlift'])
  stack.pop()
  flow.show(gear)
  assert.equal(gear.data.flowFrom,'back')
  assert.equal(gear._flowLeaving,false)
  flow.go('/pages/logs/logs',{home:true,tabFrom:0})
  tick()
  const logs = page('logs')
  stack = [logs]
  flow.enter(logs)
  assert.equal(logs.data.flowFrom,'tab')
  assert.equal(logs.data.navFrom,0,'zero is a real tab index')
  flow.go('/pages/profile/profile',{home:true,tabFrom:2})
  tick()
  routes.at(-1).fail()
  assert.equal(logs.data.flowLeaving,false)
  const home = page('home')
  stack=[home]
  flow.go('/pages/equipment/equipment')
  tick()
  tick()
  const dest = page('equipment')
  flow.enter(dest)
  flow.ready(dest)
  tick()
  assert.equal(dest.data.motionPhase,'arrive','missing bounds cannot permanently hide buttons')
  assert.equal(dest.data.buttonFlight,'')
  flow.show(home)
  flow.go('/pages/equipment/equipment')
  stack = [logs]
  tick()
  tick()
  assert.equal(routes.length,4,'stale navigation must not fire after another route takes over')
  assert.equal(scheduled.size,0)
  console.log('Native motion: geometry, chip mapping, tab indicator, duplicate taps, failure and timeout recovery OK')
} finally {
  global.setTimeout = realTimeout
  global.clearTimeout = realClear
}
