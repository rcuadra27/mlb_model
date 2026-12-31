export function metric(v){
  return v==null || String(v).trim()==="" || !Number.isFinite(+v)?null:+v
}

export function gap(row){
  const pred=metric(row.pred_pct), actual=metric(row.actual_pct)
  if(!(row.n>0)||pred==null||actual==null)return null
  return Math.round((actual-pred)*10)/10
}

export function dailySeries(rows=[],days=0){
  if(!Array.isArray(rows))return []
  const all=rows.filter(r=>/^\d{4}-\d\d-\d\d$/.test(r.date)).sort((a,b)=>a.date.localeCompare(b.date))
  if(!all.length)return []
  const cutoff=days?Date.parse(all.at(-1).date)-(days-1)*86400000:-Infinity
  let cents=0
  return all.filter(r=>Date.parse(r.date)>=cutoff).map(r=>{
    const net=metric(r.net_dollars)
    cents=net==null||cents==null?null:cents+Math.round(net*100)
    return {...r,cumulative:cents==null?null:cents/100}
  })
}

export function totals(rows){
  const sum=key=>rows.some(r=>metric(r[key])==null)?null:rows.reduce((a,r)=>a+Number(r[key]),0)
  const bets=sum("bets"),wins=sum("wins"),net=rows.at(-1)?.cumulative??null
  return {bets,wins,net,losses:bets!=null&&wins!=null?bets-wins:null,
    roi:bets>0&&net!=null?net*10/bets:null}
}

export function wilson(row){
  const n=metric(row.n),rate=metric(row.actual_pct)
  if(!Number.isInteger(n)||n<1||rate==null||rate<0||rate>100)return null
  const p=rate/100,z=1.959964,k=z*z/n
  const center=p+k/2,radius=z*Math.sqrt((p*(1-p)+k/4)/n)
  return [Math.max(0,center-radius)*100/(1+k),Math.min(1,(center+radius)/(1+k))*100]
}

export function risk(rows){
  if(!rows.length||rows.some(r=>metric(r.cumulative)==null||metric(r.net_dollars)==null))return null
  let peak=0,low=0,run=0,longest=0,positive=0,best=rows[0],worst=rows[0]
  const dips=rows.map(r=>{
    peak=Math.max(peak,r.cumulative)
    const dip=Math.round((r.cumulative-peak)*100)/100
    low=Math.min(low,dip)
    const net=+r.net_dollars
    if(net>+best.net_dollars)best=r
    if(net<+worst.net_dollars)worst=r
    if(net>0)positive++
    run=net<0?run+1:0
    longest=Math.max(run,longest)
    return dip
  })
  return {dips,low,longest,positive,best,worst,mean:rows.at(-1).cumulative/rows.length}
}

export function months(rows){
  const groups=new Map()
  for(const r of rows){
    const key=r.date.slice(0,7)
    if(!groups.has(key))groups.set(key,[])
    groups.get(key).push(r)
  }
  return [...groups].map(([month,list])=>({month,...totals(dailySeries(list))})).reverse()
}

export function scale(values){
  const min=Math.min(0,...values),max=Math.max(0,...values)
  const raw=Math.max(.01,(max-min||4)/4)
  const unit=10**Math.floor(Math.log10(raw))
  const step=[1,2,5,10].find(x=>x*unit>=raw)*unit
  const a=Math.floor(min/step),b=Math.ceil(max/step)
  return Array.from({length:b-a+1+(a===b?2:0)},(_,i)=>+(step*(b-i+(a===b?1:0))).toFixed(2))
}
