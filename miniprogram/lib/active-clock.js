function begin(clock,now) {
  const c=clock||{elapsed:0,since:null}
  return c.since===null?{elapsed:c.elapsed,since:now}:c
}
function seconds(clock,now) {
  return clock?Math.max(0,clock.elapsed+(clock.since===null?0:Math.max(0,now-clock.since)/1000)):0
}
function pause(clock,now) {return {elapsed:seconds(clock,now),since:null}}
module.exports={begin,seconds,pause}
