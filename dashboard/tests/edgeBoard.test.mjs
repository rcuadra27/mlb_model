import test from "node:test"
import assert from "node:assert/strict"
import {edgeRow, matchesEdge} from "../src/edgeBoard.mjs"

const game={state:"completed",away_team:"A",home_team:"B",away:5,home:3,actual:8}
const ml={type:"ml",title:"A @ B — A",model_value_num:55,comparison_value_num:50,detail:"Model 55% vs market 50% · +120"}
test("underdog edge and expected profit use different units",()=>{
  const r=edgeRow(ml,game)
  assert.equal(r.gap,5)
  assert.ok(Math.abs(r.ev-21)<1e-8)
  assert.equal(r.units,1.2)
})
test("favorite returns and loss",()=>{
  const e={...ml,detail:"Model 55% · -125"}
  assert.equal(edgeRow(e,game).units,.8)
  assert.equal(edgeRow({...e,title:"A @ B — B"},game).units,-1)
})
test("unquoted picks and live games do not create returns",()=>{
  assert.equal(edgeRow({...ml,detail:""},game).units,null)
  assert.equal(edgeRow(ml,{...game,state:"live"}).grade,null)
  assert.equal(edgeRow(ml).grade,null)
})
test("totals use the posted line even on an under",()=>{
  const e={type:"total",direction:"under",comparison_value_num:8}
  assert.equal(edgeRow(e,game).grade,"push")
  assert.equal(edgeRow({...e,comparison_value_num:8.5},game).grade,"hit")
  assert.equal(edgeRow({...e,comparison_value_num:7.5},game).grade,"miss")
})
test("props retain counts and never inherit team outcomes",()=>{
  const r=edgeRow({type:"k",model_value_num:4,market_line:5.5,model_prob_pct:74},game)
  assert.equal(r.grade,null)
  assert.equal(r.gap,-1.5)
  assert.ok(matchesEdge(r,{q:"b",min:"1.5",status:"completed"}))
  assert.ok(!matchesEdge(r,{q:"",low:"-200"}))
})
test("players retain their names independently of matchup and event",()=>{
  for(const [type,title,event] of [
    ["prop","Jane Doe — 1+ K more likely","1+ strikeout"],
    ["prop","Jane Doe — Hit","Hit"],
    ["k","Jane Doe — Over 5.5 K","Over 5.5 K"]
  ]){
    const r=edgeRow({type,title,team_name:"A"},game)
    assert.equal(r.player,"Jane Doe")
    assert.equal(r.event,event)
    assert.equal(r.context,"A")
    assert.equal(r.grade,null)
  }
  assert.equal(edgeRow(ml,game).player,null)
  assert.equal(edgeRow({type:"prop",title:"Hit"}).event,"Hit")
})
