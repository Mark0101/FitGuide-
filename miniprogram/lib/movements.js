const definitions={
  squat:{slug:'squat',order:[1,2,3],phases:['站立','下蹲','最低点']},
  deadlift:{slug:'deadlift',order:[3,2,1],phases:['起始','拉起','站立']},
  bench_press:{slug:'bench-press',order:[1,2,3],phases:['推起','下放','胸前']},
  dumbbell_lateral_raise:{slug:'lateral-raise',order:[3,2,1],phases:['体侧','抬起','展开']},
  pull_up:{slug:'pull-up',order:[3,2,1],phases:['悬垂','拉起','上方']},
  barbell_row:{slug:'barbell-row',order:[3,2,1],phases:['俯身','提拉','收近']},
  overhead_press:{slug:'overhead-press',order:[3,2,1],phases:['胸前','上推','伸展']}
}
function movement(id){const item=definitions[id];return item?item.order.map((frame,index)=>({image:'/assets/movements/'+item.slug+'-'+frame+'.png',label:item.phases[index]})):[]}
module.exports={movement}
