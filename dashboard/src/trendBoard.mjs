import {playerMatches} from "./playerProps.mjs"

export const trendGroups = ["Overview","Hitters","Pitching","Teams","Markets"]
const ten="Last 10 team games", three="Last 3 starts"
export const trendMetrics=[
  ["hottest_hitters","Hitters","Expected wOBA (xwOBA)","Last 14 days","xwoba_14d",""],
  ["most_hr_last10","Hitters","Home runs",ten,"hr","HR"],
  ["most_hits_last10","Hitters","Hits",ten,"hits","H"],
  ["hitting_streaks","Hitters","Hitting streaks","Consecutive games","streak","G"],
  ["cold_bats_last10","Hitters","Batter strikeouts",ten,"strikeouts","K"],
  ["k_leaders","Pitching","Starter strikeouts","Up to 3 recent starts","total_k","K"],
  ["best_era_last3","Pitching","Lowest starter ERA",three,"era","ERA"],
  ["cold_pitchers","Pitching","Highest starter ERA",three,"era","ERA"],
  ["best_bullpens_last7","Teams","Lowest bullpen ERA","Last 7 days · 8+ IP","era","ERA"],
  ["teams_trending","Teams","Team records","Up to 10 games · ranked by wins","wins","W"],
  ["line_moves","Markets","Line movement","Selected slate",null,""],
  ["model_edges","Markets","Model edges","Selected slate",null,""]
].map(([id,group,title,period,field,unit])=>({id,group,title,period,field,unit}))

function numeric(v){
  return v==null || v==="" || !Number.isFinite(+v)?null:+v
}
export function trendRows(metric,source,query=""){
  const {field,unit,id}=metric
  const rows=source.map((r,i)=>{
    const team=r.team_name
    const name=r.player_name||r.pitcher_name||r.matchup||r.title||r.pick_description||team||"Unknown"
    const n=field?numeric(r[field]):null
    const value=n==null?"—":field==="xwoba_14d"?n.toFixed(3).replace(/^0/,""):
      (field==="era"?n.toFixed(2):n)+" "+unit
    const info=[name!==team?team:null]
    if(r.pa!=null)info.push(r.pa+" PA")
    if(field==="strikeouts"&&r.hits!=null)info.push(r.hits+" H")
    if(r.k_per_start!=null)info.push(r.k_per_start+" K/start")
    if(field==="era"&&r.innings!=null)info.push(r.innings+" IP")
    else if(field==="era"&&r.meta!==team)info.push(r.meta)
    if(id==="teams_trending"){
      if(r.wins!=null&&r.losses!=null)info.push(r.wins+"–"+r.losses)
      if(r.run_diff!=null)info.push((r.run_diff>0?"+":"")+r.run_diff+" run diff")
      if(r.win_streak>0)info.push("W"+r.win_streak)
    }
    if(id==="line_moves")info.push(r.description||r.meta)
    if(id==="model_edges")info.push(r.detail||r.detail_line,r.rate_detail)
    return {r,rank:r.rank??i+1,name,team,n,value,meta:info.filter(Boolean).join(" · ")}
  })
  const max=Math.max(0,...rows.map(row=>row.n??0))
  return rows.filter(({name,team,r})=>playerMatches([name,team,r.team_abbr].join(" "),query))
    .map(row=>({...row,width:row.n==null?null:max?100*row.n/max:0}))
}
