function clock(value) {
  const seconds=Math.max(0,Number(value)||0)
  return String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(Math.floor(seconds%60)).padStart(2,'0')
}
function reportView(report) {
  if(!report)return null
  return {...report,attempts:(report.attempts||[]).map(row=>({...row,
    time:clock(row.start_seconds)+' – '+clock(row.end_seconds),
    tempoText:Number.isFinite(row.eccentric_seconds)&&Number.isFinite(row.concentric_seconds)?
      (row.eccentric_label||'下放')+' '+row.eccentric_seconds+' 秒 · '+(row.concentric_label||'推起 / 拉起')+' '+row.concentric_seconds+' 秒'+
      (Number.isFinite(row.turn_hold_seconds)&&row.turn_hold_seconds>=.2?' · 转折停顿 '+row.turn_hold_seconds+' 秒':''):'',
    issues:(row.issues||[]).map(issue=>({...issue,time:clock(issue.timestamp)})),
    unknownChecks:(row.checks||[]).filter(check=>check.status==='uncertain').length}))}
}
module.exports={clock,reportView}
