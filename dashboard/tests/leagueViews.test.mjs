import test from "node:test"
import assert from "node:assert/strict"
import {standingGroups,matchingMoves,gamesBehind,numberOrNull} from "../src/leagueViews.mjs"

const teams=[99,94,91,87,87,82].map((wins,i)=>({
  league_id:104,division_id:204,rank:i+1,team_name:String(i),wins,losses:162-wins
}))
test("wild card omits division leaders and identifies ties across the cutoff",()=>{
  const [{entries}]=standingGroups(teams,"Wild card","104")
  assert.deepEqual(entries.map(x=>x.place),[1,2,3,3,5])
  assert.deepEqual(entries.map(x=>x.position),["In position","In position","Tied","Tied",""])
  assert.deepEqual(entries.map(x=>x.behind),[-7,-4,0,0,5])
})
test("league standings use precise win percentage and handle half games",()=>{
  const rows=[{...teams[0],wins:48,losses:43},{...teams[1],wins:48,losses:42}]
  const [{entries}]=standingGroups(rows,"League","")
  assert.equal(entries[0].r,rows[1])
  assert.equal(entries[1].behind,.5)
  assert.equal(gamesBehind(rows[0],null),null)
  assert.equal(standingGroups(rows,"League","103").length,0)
})
test("insufficient wildcard records do not imply a position",()=>{
  const [{entries}]=standingGroups(teams.slice(0,3),"Wild card","")
  assert.ok(entries.every(x=>!x.position&&x.behind==null))
})
test("missing projections differ from zero",()=>{
  assert.equal(numberOrNull(null),null)
  assert.equal(numberOrNull(""),null)
  assert.equal(numberOrNull(0),0)
})
test("transactions match accented names and retain newest first",()=>{
  const row={player_name:"Eduarniel Núñez",team_id:112,category:"signing"}
  const records=[{...row,transaction_date:"2026-12-19"},{...row,transaction_date:"2026-12-25"},{...row,team_id:111},{...row,category:"trade"}]
  assert.deepEqual(matchingMoves(records,{team:"112",category:"signing",query:"nunez"}),[records[1],records[0]])
})

test("rehab assignment badges and filters agree without modifying the response",()=>{
  const rows=[
    {player_name:"Josiah Gray",category:"signing",description:"Sent on a rehab assignment to Harrisburg."},
    {player_name:"Clarke Schmidt",category:"signing",transaction_type:"Rehabilitation Assignment"},
    {player_name:"Buddy Kennedy",category:"signing",description:"Signed a minor league contract."},
    {category:"injury",description:"Returned from a rehab assignment to the injured list."}
  ]
  const select=category=>matchingMoves(rows,{query:"",team:"",category})
  assert.deepEqual(select("").map(r=>r.category),["rehab","rehab","signing","injury"])
  assert.deepEqual(select("rehab").map(r=>r.player_name),["Josiah Gray","Clarke Schmidt"])
  assert.deepEqual(select("signing"),[rows[2]])
  assert.equal(rows[0].category,"signing")
})
