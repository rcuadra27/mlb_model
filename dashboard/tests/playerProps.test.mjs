import test from "node:test"
import assert from "node:assert/strict"
import {starters,availableLines,playerMatches} from "../src/playerProps.mjs"

test("starters preserve team identity for both lineup headers",()=>{
  const game={home_sp_name:"Brandon Young",away_sp_name:"Ryan Johnson"}
  const names=starters(game,{pitcher_name:"Brandon Young"},{pitcher_name:"Ryan Johnson"})
  assert.equal(names.awayPitcherName,"Ryan Johnson")
  assert.equal(names.homePitcherName,"Brandon Young")
  assert.deepEqual(starters(game),names)
  assert.equal(starters(null,null,{pitcher_name:"Ryan Johnson"}).homePitcherName,null)
})
test("alternative lines preserve valid zeroes and skip missing values",()=>{
  const rows=["a","b","c","d","e"].map(key=>({key,label:key}))
  assert.deepEqual(availableLines({a:0,b:.44,c:null,d:2,e:1},rows).map(x=>x.label),["b","a","e"])
  assert.deepEqual(availableLines({},rows),[])
})
test("player lookup tolerates accents and capitalization",()=>{
  assert.ok(playerMatches("Martín Pérez"," PEREZ "))
  assert.ok(!playerMatches("Brandon Young","Ryan"))
})

import {rankedPlayers,lineOutcome} from "../src/playerProps.mjs"
test("rankings sort numbers and leave unavailable projections last in either direction",()=>{
  const rows=[null,"10","2",0].map((v,i)=>({name:String(i),player:{k:v}}))
  for(const asc of [true,false]){
    const result=rankedPlayers(rows,{stat:"k",asc})
    assert.deepEqual(result.map(r=>r.player.k),asc?[0,"2","10",null]:["10","2",0,null])
  }
  assert.equal(rows[0].player.k,null)
})
test("team, lineup and accent-insensitive search combine, keeping doubleheaders",()=>{
  const row={team:"STL",status:"Confirmed",name:"José",player:{p_hit:.55}}
  const rows=[row,{...row,team:"SEA"},{...row,status:"Projected"},{...row}]
  assert.equal(rankedPlayers(rows,{team:"STL",query:"jose",status:"Confirmed",stat:"p_hit"}).length,2)
})
test("line outcomes only use final actuals",()=>{
  assert.equal(lineOutcome("Over 4.5",5,false),null)
  assert.equal(lineOutcome("Over 4.5",null,true),null)
  assert.equal(lineOutcome("Over 4.5",0,true),"Under")
  assert.equal(lineOutcome("Over 4.5",5,true),"Over")
  assert.equal(lineOutcome("Over 4",4,true),"Push")
})
