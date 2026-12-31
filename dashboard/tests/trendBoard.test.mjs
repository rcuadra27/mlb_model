import test from "node:test"
import assert from "node:assert/strict"
import {trendMetrics,trendRows} from "../src/trendBoard.mjs"
const metric=id=>trendMetrics.find(m=>m.id===id)
test("search preserves original rank, plate appearances and scale",()=>{
 const rows=[{player_name:"A",hr:6},{player_name:"José",team_abbr:"PIT",hr:3,pa:31}]
 for(const q of ["jose","pit"]){
   const [r]=trendRows(metric("most_hr_last10"),rows,q)
   assert.equal(r.rank,2)
   assert.equal(r.width,50)
   assert.equal(r.meta,"31 PA")
 }
})
test("missing and zero ERA stay distinct",()=>{
 const rows=trendRows(metric("best_era_last3"),[{era:0},{era:null}])
 assert.deepEqual(rows.map(r=>r.value),["0.00 ERA","—"])
 assert.deepEqual(rows.map(r=>r.width),[0,null])
})
test("xwOBA precision and team context",()=>{
 assert.equal(trendRows(metric("hottest_hitters"),[{xwoba_14d:.507}])[0].value,".507")
 const [team]=trendRows(metric("teams_trending"),[{wins:8,losses:2,run_diff:19,win_streak:4}])
 assert.equal(team.meta,"8–2 · +19 run diff · W4")
})
test("market moves have no shared numeric scale",()=>{
 assert.equal(trendRows(metric("line_moves"),[{magnitude:42}])[0].width,null)
})
