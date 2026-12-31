import {playerMatches} from "./playerProps.mjs"

export function numberOrNull(value){
  return value==null||String(value).trim()===""||!Number.isFinite(+value)?null:+value
}

function pct(r){
  const w=numberOrNull(r.wins),l=numberOrNull(r.losses)
  return w!=null&&l!=null&&w+l>0?w/(w+l):numberOrNull(r.pct)
}

export function gamesBehind(a,b){
  if(!a||!b||[a.wins,a.losses,b.wins,b.losses].some(x=>numberOrNull(x)==null))return null
  return ((b.wins-a.wins)+(a.losses-b.losses))/2
}

export function standingGroups(rows,view,league){
  const groups=new Map()
  for(const row of rows){
    const id=String(row.league_id)
    if(league && league!==id)continue
    const rank=numberOrNull(row.rank)
    if(view==="Wild card" && !(rank>1))continue
    const key=view==="Division"?id+"/"+(row.division_id??row.division_name):id
    if(!groups.has(key))groups.set(key,[])
    groups.get(key).push(row)
  }
  return Array.from(groups,([key,list])=>{
    const division=view==="Division",wild=view==="Wild card"
    list.sort((a,b)=>division?(numberOrNull(a.rank)??99)-(numberOrNull(b.rank)??99):
      (pct(b)??-1)-(pct(a)??-1)||a.team_name.localeCompare(b.team_name))
    const reference=list[wild?2:0]
    let place=0
    const entries=list.map((r,i)=>{
      const rate=pct(r)
      if(!i||rate!==pct(list[i-1]))place=i+1
      const tied=wild&&reference&&rate!=null&&rate===pct(reference)&&list[3]&&rate===pct(list[3])
      return {r,rate,place:division?r.rank:rate==null?null:place,
        position:wild&&reference&&pct(reference)!=null&&rate!=null?(tied?"Tied":i<3?"In position":""): "",
        behind:division?r.games_back:gamesBehind(r,reference)}
    })
    return {key,entries}
  })
}

export function matchingMoves(rows,{query,team,category}){
  // Older responses can mislabel rehab assignments as signings.
  return rows.map(r=>{
    const rehab=/\brehab(?:ilitation)?\s+assignment\b/i
    const mislabeled=["signing","assignment","other",null,undefined].includes(r.category)
    return mislabeled&&(rehab.test(r.description)||rehab.test(r.transaction_type))
      ? {...r,category:"rehab"} : r
  }).filter(r=>(!team||String(r.team_id)===team)&&(!category||category===r.category)
    &&playerMatches([r.player_name,r.description,r.team_name,r.transaction_type].join(" "),query))
    .sort((a,b)=>String(b.transaction_date).localeCompare(String(a.transaction_date)))
}
