const {items}=require('../../lib/catalog')
const {navigate}=require('../../lib/api')
Page({data:{items},open(e){navigate('detail',e.currentTarget.dataset.id)}})
