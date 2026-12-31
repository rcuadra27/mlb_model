import test from "node:test"
import assert from "node:assert/strict"
import {dailySeries,totals,gap} from "../src/performance.mjs"

const sample=[
  {date:"2026-09-08",bets:1,wins:0,net_dollars:-10},
  {date:"2026-08-09",bets:1,wins:1,net_dollars:10},
  {date:"2026-09-01",bets:1,wins:1,net_dollars:5},
  {date:"2026-09-02",bets:2,wins:2,net_dollars:18.18}
]
test("7 and 30 day windows are inclusive calendar periods, rebased to zero",()=>{
  const week=dailySeries(sample,7)
  assert.deepEqual(week.map(r=>r.cumulative),[18.18,8.18])
  assert.deepEqual(dailySeries(sample,30).map(r=>r.cumulative),[5,23.18,13.18])
  assert.equal(dailySeries(sample).at(-1).cumulative,23.18)
  assert.equal(sample[0].date,"2026-09-08")
})
test("returns use total $10 stakes, including zero profit entries",()=>{
  const rows=dailySeries([{date:"2026-09-01",bets:2,wins:1,net_dollars:0},{date:"2026-09-02",bets:1,wins:1,net_dollars:12}])
  assert.deepEqual(totals(rows),{bets:3,wins:2,losses:1,net:12,roi:40})
})
test("calibration gaps preserve zero and show observed minus predicted",()=>{
  assert.equal(gap({pred_pct:60.1,actual_pct:54.9,n:32}),-5.2)
  assert.equal(gap({pred_pct:0,actual_pct:0,n:4}),0)
  assert.equal(gap({pred_pct:0,actual_pct:null,n:4}),null)
  assert.equal(gap({pred_pct:0,actual_pct:0,n:0}),null)
})
test("unavailable results are not silently counted as break even",()=>{
  assert.equal(totals(dailySeries(null)).roi,null)
  const t=totals(dailySeries([...sample,{date:"2026-09-09",bets:1,wins:1,net_dollars:null}]))
  assert.equal(t.net,null)
  assert.equal(t.roi,null)
})

import {risk,scale,months,wilson} from "../src/performance.mjs"
test("drawdown starts at zero and follows peaks, flat days break loss streaks",()=>{
  const rows=dailySeries([-2,12,-3,-4,0,-1].map((net_dollars,i)=>({date:"2026-05-0"+(i+1),net_dollars})))
  const r=risk(rows)
  assert.deepEqual(r.dips,[-2,0,-3,-7,-7,-8])
  assert.equal(r.longest,2)
  assert.equal(r.positive,1)
  assert.equal(r.low,-8)
  assert.equal(r.best.net_dollars,12)
  assert.equal(r.worst.net_dollars,-4)
  assert.equal(risk(dailySeries([{date:"2026-01-01"}])),null)
})
test("monthly net resets and ROI weights by stake",()=>{
  const m=months(dailySeries(["05-30","05-31","06-01"].map((d,i)=>({date:"2026-"+d,bets:i+1,wins:1,net_dollars:[10,-4,3][i]}))))
  assert.deepEqual(m.map(r=>[r.month,r.net,r.roi]),[["2026-06",3,10],["2026-05",6,20]])
})
test("Wilson limits and chart ticks",()=>{
  assert.equal(wilson({n:0,actual_pct:0}),null)
  assert.deepEqual(wilson({n:100,actual_pct:50}).map(Math.round),[40,60])
  for(const v of [[0],[0,-350.08,29.18],[0,.01],[0,-1]]){
    const t=scale(v)
    assert.ok(t.includes(0)&&t.length>1&&t[0]>=Math.max(...v)&&t.at(-1)<=Math.min(...v))
  }
})
