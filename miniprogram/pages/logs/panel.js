const panel = require('../../lib/panel')
const model = require('./model')
const demo = require('../../lib/demo-records')
// Only preview and trial ship with local examples. Never wait for the server to slide in.
const records = model.decorate(demo.records())
Component(panel('logs', {...model, data:{...model.data,records}}))
