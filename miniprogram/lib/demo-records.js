// Preview/trial examples are UI fixtures only; they are never sent to the sessions API.
function enabled(){try{return ['develop','trial'].includes(wx.getAccountInfoSync().miniProgram.envVersion)}catch(e){return false}}
function records(){if(!enabled())return [];return [
 {session_id:'demo-squat',exercise:'squat',created_at:1781712000,source:'live',repetitions:12,duration_seconds:48,average_rep_seconds:4,pose_coverage:.92,feedback_summary:[],demo:true},
 {session_id:'demo-deadlift',exercise:'deadlift',created_at:1781625600,source:'live',repetitions:10,duration_seconds:40,average_rep_seconds:4,pose_coverage:.88,feedback_summary:[{code:'tempo',text:'放慢回程，保持控制',count:2}],demo:true},
 {session_id:'demo-video',exercise:'squat',exercise_name:'杠铃深蹲',created_at:1781539200,source:'video',repetitions:null,quality:{findings:[{code:'depth',title:'下蹲深度 · 证据不足',advice:'示例：请让髋、膝和踝完整入镜。',timestamps:[]},{code:'knee',title:'膝部内移 · 本段未检出',advice:'示例状态不代表你的动作评价。',timestamps:[]}],notice:'这是用于体验卡片动效的演示记录，未分析真实视频。'},demo:true}
 ]}
module.exports={enabled,records}
