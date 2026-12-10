const {reportView}=require('../../lib/coaching')
Component({
  properties:{report:{type:Object,value:null},replay:{type:Boolean,value:false}},
  data:{view:null},
  observers:{report(value){this.setData({view:reportView(value)})}},
  methods:{play(e){const start=Number(e.currentTarget.dataset.start),end=Number(e.currentTarget.dataset.end)
    if(Number.isFinite(start)&&Number.isFinite(end)&&start>=0&&end>=start)this.triggerEvent('replay',{start,end})}}
})
