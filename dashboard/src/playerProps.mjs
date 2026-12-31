export function starters(game,home,away){
  return {
    homePitcherName:home?.pitcher_name || game?.home_sp_name || null,
    awayPitcherName:away?.pitcher_name || game?.away_sp_name || null
  }
}

export function availableLines(pitcher,rows){
  return rows.flatMap(({label,key})=>{
    const p=pitcher[key]
    if(p==null || p==="" || !Number.isFinite(+p) || +p<0 || +p>1) return []
    return [{label,prob:+p}]
  }).sort((a,b)=>Math.abs(a.prob-.5)-Math.abs(b.prob-.5))
}

export function playerMatches(name,query){
  const clean=v=>String(v??"").normalize("NFD").replace(/[\u0300-\u036f]/g,"").toLowerCase().trim()
  return clean(name).includes(clean(query))
}

export function lineOutcome(label,actual,final){
  if(!final || actual==null || actual==="" || !Number.isFinite(+actual))return null
  const line=Number(label?.match(/^Over (\d+(?:\.\d+)?)$/)?.[1])
  if(!Number.isFinite(line))return null
  return +actual===line?"Push":+actual>line?"Over":"Under"
}

export function rankedPlayers(rows,{query="",team="",status="",stat,asc=false}){
  const value=r=>{
    const n=r.player[stat]
    return n==null || n==="" || !Number.isFinite(+n)?null:+n
  }
  return rows.filter(r=>(!team||team===r.team) && (!status||status===r.status)
    && playerMatches(r.name,query)).sort((a,b)=>{
    const x=value(a),y=value(b)
    if(x===y)return a.name.localeCompare(b.name)
    if(x==null)return 1
    if(y==null)return -1
    return asc?x-y:y-x
  })
}
