export const markets = {market:"All markets", ml:"Moneyline", total:"Totals", k:"Strikeouts", walks:"Walks", hits:"Hits allowed", er:"Earned runs", prop:"Batter baselines"}
const num = v => v == null || v === "" || !Number.isFinite(+v) ? null : +v

export function edgeRow(e, game) {
  const ml = e.type === "ml", total = e.type === "total"
  const pct = ml || e.type === "prop"
  const model = num(e.model_value_num)
  const line = num(e.market_line) ?? num(e.comparison_value_num)
  const gap = model == null || line == null ? null : model-line
  const parts = (e.title || "").split(" — ")
  const player = !ml && !total && parts.length>1 ? parts.slice(0,-1).join(" — ").trim() : null
  const pick = parts.at(-1)
  const event = e.type==="prop" ? pick.replace(/ more likely$/i,"").replace(/^1\+ K$/,"1+ strikeout").replace(/^1\+ Walk$/i,"1+ walk").replace(/^HR$/,"Home run").replace(/^2\+ TB$/,"2+ total bases") : pick
  const side = ["away","home"].find(s => game?.[s+"_team"] === pick)
  // Only use the price recorded with this edge, never a later game quote.
  const quote = ml ? num(e.detail?.match(/·\s*([+-]\d+)\s*$/)?.[1]) : null
  const odds = Math.abs(quote)>=100 ? quote : null
  const profit = odds == null ? null : odds>0 ? odds/100 : -100/odds
  const ev = profit!=null && model!=null && model>=0 && model<=100 ? model*(1+profit)-100 : null
  let grade=null
  if(game?.state==="completed" && game.actual!=null) {
    if(total && line!=null && ["over","under"].includes(e.direction)){
      const delta=(game.actual-line)*(e.direction==="over"?1:-1)
      grade=delta===0?"push":delta>0?"hit":"miss"
    }
    if(ml && side && game[side]!=null){
      const delta=2*game[side]-game.actual
      grade=delta===0?"push":delta>0?"hit":"miss"
    }
  }
  const units = grade && odds!=null ? (grade==="push"?0:grade==="hit"?profit:-1) : null
  return {e,game,model,line,gap,odds,ev,grade,units,pct,pick,team:ml?pick:e.team_name,
    player,event,context:!player && parts.length>1?parts.slice(0,-1).join(" — "):e.team_name,
    unit:pct?"pp":total?"runs":{k:"K",walks:"BB",hits:"H",er:"ER"}[e.type]}
}

export function matchesEdge(r,f){
  const text=[r.e.title,r.team,r.game?.away_team,r.game?.home_team,r.e.team_abbr,r.game?.abbr].join(" ").toLowerCase()
  return text.includes(f.q.trim().toLowerCase()) && (!f.status || r.game?.state===f.status)
    && (!f.min || (r.gap!=null && Math.abs(r.gap)+1e-9>=+f.min))
    && (!f.low || (r.odds!=null && r.odds>=+f.low))
    && (!f.high || (r.odds!=null && r.odds<=+f.high))
}
