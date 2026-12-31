import {useState} from "react";
import {metric,gap,dailySeries,totals,risk,scale,months,wilson} from "./performance.mjs";

const date=d=>d&&Number.isFinite(Date.parse(d))?new Date(d).toLocaleDateString("en-US",{timeZone:"UTC",month:"short",day:"numeric",year:"numeric"}):"—";
const num=(n,d=1,s="")=>metric(n)==null?"—":Number(n).toFixed(d)+s;
const pct=n=>num(n,1,"%");
const cash=n=>metric(n)==null?"—":(n<0?"−":"")+"$"+Math.abs(n).toLocaleString("en-US",{minimumFractionDigits:2,maximumFractionDigits:2});
const tone=n=>n>0?"gm-positive":n<0?"gm-negative":"";
const count=n=>metric(n)==null?"—":Number(n).toLocaleString("en-US");
const props={Strikeouts:"k",Walks:"walks","Hits allowed":"hits","Earned runs":"er"};
const sources={Moneyline:"daily",Totals:"ou_daily",Combined:"combined_daily"};

function Switch({label,items,value,onChange}){
  return <div className="pl-tools"><div role="group" aria-label={label}>{items.map(v=>
    <button key={v} aria-pressed={value===v} onClick={()=>onChange(v)}>{v}</button>)}</div></div>;
}
function Cards({items}){
  return <div className="pf-cards">{items.map(([label,value,hint,color])=>
    <div key={label} className="hc-panel"><small>{label}</small><strong className={color}>{value}</strong><small>{hint}</small></div>)}</div>;
}
function Reliability({rows}){
  const points=rows.filter(r=>gap(r)!=null&&wilson(r));
  if(!points.length)return null;
  const floor=points.every(r=>r.pred_pct>=40&&wilson(r)[0]>=40)?40:0;
  const ceiling=points.every(r=>r.pred_pct<=80&&wilson(r)[1]<=80)?80:100;
  const pos=v=>30+240*(v-floor)/(ceiling-floor);
  return <div className="pf-cal">
    <svg viewBox="0 0 300 300" role="img" aria-label="Observed versus predicted win rates. Values and intervals appear in the table below.">
      {[0,1,2,3,4].map(i=>{
        const v=floor+i*(ceiling-floor)/4,x=pos(v);
        return <g key={i}><path d={"M30 "+(300-x)+"H270 M"+x+" 30V270"} stroke="currentColor" opacity=".13"/>
          <text x={x} y="286" textAnchor="middle">{v}%</text><text x="26" y={304-x} textAnchor="end">{v}%</text></g>
      })}
      <path d="M30 270L270 30" stroke="currentColor" strokeDasharray="4 4"/>
      {points.map(r=>{
        const [a,b]=wilson(r),x=pos(r.pred_pct);
        return <g key={r.bucket} fill="var(--color-blue)"><title>{r.bucket+" · "+count(r.n)+" games"}</title>
          <path d={"M"+x+" "+(300-pos(a))+"V"+(300-pos(b))} stroke="var(--color-blue)" strokeWidth="2"/>
          <circle cx={x} cy={300-pos(r.actual_pct)} r="4"/></g>
      })}
    </svg>
    <div><h3>Reading the chart</h3>
      <p>Each dot compares predicted wins (horizontal) with observed wins (vertical) for one group.</p>
      <p>Above the diagonal, favorites won more often than predicted. Vertical bars show approximate 95% intervals.</p></div>
  </div>;
}

function Calibration({rows=[],pitching=false}){
  if(!rows?.some(r=>r.n>0))return <p className="hc-panel pl-empty">No graded observations available.</p>;
  return <section className="hc-panel pf-panel">
    <h2>{pitching?"Over probability by line":"Win probability by confidence range"}</h2>
    <p>{pitching?"Each line compares the predicted and observed share of starts above that threshold. A start can appear in several rows.":"Each range groups the team the model favored in each game."} Gap = observed minus predicted. Small samples can swing sharply.</p>
    {!pitching&&<Reliability rows={rows}/>}
    <div className="pf-scroll" role="region" aria-label="Calibration by group" tabIndex={0}>
      <table><thead><tr><th>{pitching?"Line":"Confidence"}</th><th>{pitching?"Starts":"Games"}</th>
        <th>Predicted</th><th>Observed</th><th>95% interval</th><th>Gap</th><th className="pf-vis">0 – 100%</th></tr></thead>
      <tbody>{rows.map(r=>{
        const delta=gap(r),bounds=wilson(r);
        return <tr key={r.bucket||r.line}><th>{r.bucket||r.line}</th><td data-label={pitching?"Starts":"Games"}>{count(r.n)}</td>
          <td data-label="Predicted">{r.n>0?pct(r.pred_pct):"—"}</td><td data-label="Observed">{r.n>0?pct(r.actual_pct):"—"}</td>
          <td data-label="95% interval">{bounds?bounds.map(pct).join(" – "):"—"}</td><td data-label="Gap">{delta==null?"—":(delta>0?"+":"")+num(delta,1," pp")}</td>
          <td className="pf-vis">{delta!=null&&<div className="pf-track" aria-hidden="true">
            <i style={{width:r.actual_pct+"%"}}/><b style={{left:r.pred_pct+"%"}}/></div>}</td></tr>;
      })}</tbody></table>
    </div>
    <details className="pf-method"><summary>How the intervals are calculated</summary><p>Wilson intervals estimate uncertainty in observed rates using rounded percentages and sample sizes. They assume independent outcomes within each group. Repeated players or teams can make that assumption less reliable.</p></details>
    <p>Blue bar = observed rate · Vertical mark = predicted rate · pp = percentage points</p>
  </section>;
}
function Moneyline({data}){
  const h=data.headline||{};
  const diff=gap({n:1,pred_pct:h.pick_home_baseline_pct,actual_pct:h.accuracy_pct});
  return <>
    <Cards items={[
      ["Games graded",count(h.games_graded),"Moneyline predictions"],
      ["Accuracy",pct(h.accuracy_pct),"Always pick home · "+pct(h.pick_home_baseline_pct)+(diff==null?"":" ("+(diff>0?"+":"")+num(diff,1," pp")+")")],
      ["Calibration error",num(h.calibration_error_pct,1," pp"),"Weighted average absolute gap"],
      ["Brier score",num(h.brier_score,3),"Market · "+num(h.brier_market,3)]
    ]}/>
    <p>Lower scores are better for Brier and calibration error. The market sample size is unknown, so the two Brier scores may cover different games.</p>
    <Calibration rows={data.ml_calibration}/>
  </>;
}

function Pitching({data}){
  const [choice,set]=useState("Strikeouts");
  const info=data["pitcher_"+props[choice]+"_calibration"];
  return <>
    <label>Pitcher market <select value={choice} onChange={e=>set(e.target.value)}>
      {Object.keys(props).map(k=><option key={k}>{k}</option>)}</select></label>
    <p>{count(info?.starters_graded)} starter appearances graded · {choice}</p>
    <Calibration pitching rows={info?.lines}/>
  </>;
}

function ReturnChart({rows}){
  const [index,setIndex]=useState(null);
  const [mode,setMode]=useState("Profit");
  const stats=risk(rows);
  if(!stats)return <p>Chart and risk metrics unavailable because daily returns are incomplete.</p>;
  const selected=Math.min(index??rows.length-1,rows.length-1);
  const row=rows[selected],draw=mode==="Drawdown";
  const values=[0,...(draw?stats.dips:rows.map(r=>r.cumulative))];
  const ticks=scale(values),hi=ticks[0],lo=ticks.at(-1);
  const y=v=>100*(hi-v)/(hi-lo),x=i=>100*i/rows.length;
  const summary=date(row.date)+" · Day "+cash(row.net_dollars)+" · "+mode+" "+cash(values[selected+1]);
  const labels=[...new Set(Array.from({length:5},(_,i)=>Math.round(i*(rows.length-1)/4)))];
  function inspect(e){
    const box=e.currentTarget.getBoundingClientRect();
    setIndex(Math.max(0,Math.min(rows.length-1,Math.round((e.clientX-box.left)*rows.length/box.width)-1)));
  }
  return <>
    <section className="hc-panel pf-panel">
      <div className="pf-filters"><h2>{draw?"Decline from running peak":"Cumulative simulated profit"}</h2>
        <Switch label="Chart metric" items={["Profit","Drawdown"]} value={mode} onChange={setMode}/></div>
      <p>{summary}</p>
      <div className="pf-series" onPointerMove={inspect} onPointerDown={inspect}
        style={{background:"linear-gradient(to bottom, #10b98110 "+y(0)+"%, #e11d480a "+y(0)+"%)"}}>
        {ticks.map(v=><span key={v} style={{top:y(v)+"%",borderColor:v===0?"currentColor":undefined}}>
          <b>{Number.isInteger(v)?cash(v).replace(".00",""):cash(v)}</b></span>)}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <polyline fill="none" stroke="var(--color-blue)" strokeWidth="2.5" strokeLinejoin="round" vectorEffect="non-scaling-stroke"
            points={values.map((v,i)=>x(i)+","+y(v)).join(" ")}/>
        </svg>
        <i style={{left:x(selected+1)+"%"}}><b style={{top:y(values[selected+1])+"%"}}/></i>
        {rows.length>1&&<input aria-label="Inspect graded day" aria-valuetext={summary} type="range" min="0" max={rows.length-1}
          value={selected} onChange={e=>setIndex(+e.target.value)}/>}
        {labels.map(i=><small key={i} style={{left:x(i+1)+"%"}}>{date(rows[i].date).split(",")[0]}</small>)}
      </div>
      <small>Hover, touch or use arrow keys to inspect a graded day. Drawdown measures the decline from the highest cumulative profit in this period, starting at $0.</small>
    </section>
    <section className="hc-panel pf-panel"><h2>Daily risk and returns</h2>
      <dl className="pf-risk">{[
        ["Max drawdown",cash(stats.low),"Peak to trough"],
        ["Best day",cash(stats.best.net_dollars),date(stats.best.date)],
        ["Worst day",cash(stats.worst.net_dollars),date(stats.worst.date)],
        ["Average net",cash(stats.mean),"Per graded day"],
        ["Profitable days",stats.positive+" / "+rows.length,pct(stats.positive*100/rows.length)],
        ["Longest losing streak",stats.longest,"Consecutive graded days"]
      ].map(([title,value,hint])=><div key={title}><dt>{title}</dt><dd>{value}</dd><dd><small>{hint}</small></dd></div>)}</dl>
    </section>
  </>;
}

function Monthly({rows}){
  return <section className="hc-panel pf-panel"><h2>Monthly results</h2><p>Only graded days in the selected period are included.</p>
    <div className="pf-scroll" tabIndex={0} role="region" aria-label="Monthly results">
      <table><thead><tr>{["Month","Picks","W – L","Hit rate","Net","ROI"].map(k=><th key={k}>{k}</th>)}</tr></thead>
      <tbody>{months(rows).map(m=><tr key={m.month}><th>{date(m.month+"-01").replace(" 1,","")}</th>
        <td data-label="Picks">{count(m.bets)}</td><td data-label="W – L">{count(m.wins)} – {count(m.losses)}</td><td data-label="Hit rate">{pct(m.bets>0&&m.wins!=null?100*m.wins/m.bets:null)}</td>
        <td data-label="Net" className={tone(m.net)}>{cash(m.net)}</td><td data-label="ROI">{pct(m.roi)}</td></tr>)}</tbody></table>
    </div></section>;
}

function Ledger({rows,groups=false}){
  return <section className="hc-panel pf-panel"><h2>{groups?"Moneyline by confidence · Full period":"Daily simulation · Newest first"}</h2>
    <div className="pf-scroll" tabIndex={0} role="region" aria-label="Simulation results">
      <table><thead><tr><th>{groups?"Confidence":"Date"}</th><th>Picks</th><th>Wins</th><th>Hit rate</th><th>Net</th><th>ROI</th>{!groups&&<th>Running net</th>}</tr></thead>
        <tbody>{rows.map(r=><tr key={r.bucket||r.date}>
          <th>{groups?r.bucket:date(r.date)}</th><td data-label="Picks">{count(r.bets)}</td><td data-label="Wins">{count(r.wins)}</td><td data-label="Hit rate">{pct(r.win_pct)}</td>
          <td data-label="Net" className={tone(r.net_dollars)}>{cash(r.net_dollars)}</td><td data-label="ROI">{pct(r.roi_pct)}</td>
          {!groups&&<td data-label="Running net">{cash(r.cumulative)}</td>}</tr>)}</tbody>
      </table>
    </div>
  </section>;
}
function Simulation({data}){
  const [market,setMarket]=useState("Moneyline");
  const [days,setDays]=useState(0);
  const rows=dailySeries(data[sources[market]],days);
  const t=totals(rows);
  const meta=data.meta||{};
  const excluded=meta.ou_slate_dates_excluded_from_ou_stats?.filter(d=>!meta.min_game_date||d>=meta.min_game_date)||[];
  return <>
    <div className="pf-filters">
      <Switch label="Simulation market" items={Object.keys(sources)} value={market} onChange={setMarket}/>
      <select aria-label="Simulation period" value={days} onChange={e=>setDays(+e.target.value)}>
        <option value={0}>Full period</option><option value={30}>Last 30 days</option><option value={7}>Last 7 days</option>
      </select>
    </div>
    <p>Hypothetical $10 stakes. Periods end on the last graded date for the selected market. The chart starts at $0 and advances one point per graded day. Returns use rounded daily figures.</p>
    {market!=="Totals"&&<p>Moneyline takes the model favorite in each graded game at recorded odds. Missing prices contribute $0 profit and still count toward stakes.</p>}
    {market!=="Moneyline"&&<p>Totals assume −110 odds. Passes, pushes and gaps below {meta.ou_pass_gap_lt??0.5} runs are excluded. Performance can use closing lines, so results can differ from the Games morning slate.
      {excluded.length>0&&" Excluded dates in the model period include "+excluded.map(date).join(", ")+"."}</p>}
    {market==="Combined"&&<p>One game may contribute both a moneyline and a totals pick.</p>}
    {!rows.length?<p className="hc-panel pl-empty">No daily results for this market.</p>:<>
      <Cards items={[
        ["Graded picks",count(t.bets),cash(t.bets==null?null:t.bets*10)+" staked"],
        ["Wins – losses",count(t.wins)+" – "+count(t.losses),"Hit rate · "+pct(t.bets&&t.wins!=null?t.wins/t.bets*100:null)],
        ["Net profit",cash(t.net),rows.length+" graded days",tone(t.net)],
        ["Return on stakes",pct(t.roi),"Net profit ÷ amount staked",tone(t.roi)]
      ]}/>
      <ReturnChart key={market+days} rows={rows}/>
      <Monthly rows={rows}/>
      {market==="Moneyline"&&!days&&data.buckets?.length>0&&<Ledger groups rows={data.buckets}/>}
      <Ledger rows={[...rows].reverse()}/>
    </>}
    <p>These simulations do not represent actual wagers or guarantee future results.</p>
  </>;
}
const views=["Moneyline","Pitcher props","Simulation","Model history","Methodology"];
export default function Performance({data}){
  const [tab,setTab]=useState("Moneyline");
  const m=data.meta||{},legacy=data.v9_history;
  const dates=(data.daily||[]).map(r=>r.date).filter(Boolean).sort();
  return <div className="pf-page">
    <div className="hc-title"><h1>Model performance</h1><span>{m.version||"Current model"}{m.snapshot_date&&" · Snapshot "+date(m.snapshot_date)}</span></div>
    <select className="pf-view" aria-label="Performance view" value={tab} onChange={e=>setTab(e.target.value)}>
      {views.map(view=><option key={view}>{view}</option>)}
    </select>
    <Switch label="Performance views" items={views} value={tab} onChange={setTab}/>
    {tab==="Moneyline"&&<><p>Grading starts {date(m.min_game_date||m.v10_launch_date||dates[0])}{dates.length>0&&" · Last graded moneyline "+date(dates.at(-1))}</p><Moneyline data={data}/></>}
    {tab==="Pitcher props"&&<><p>Grading starts {date(m.min_game_date||m.v10_launch_date)}</p><Pitching data={data}/></>}
    {tab==="Simulation"&&<Simulation data={data}/>}
    {tab==="Model history"&&(legacy?<><h2>{legacy.label||"Previous model · v9"}</h2>
      <p>These games cover an earlier period. Differences between versions can reflect the games played as well as model changes.</p>
      <Moneyline data={legacy}/></>:<p>Previous model results are unavailable.</p>)}
    {tab==="Methodology"&&<section className="hc-panel pf-panel">
      <h2>What gets graded</h2>
      <p>Moneyline accuracy counts how often the higher-probability team won. Equal probabilities select the home team. Ties and missing predictions are excluded.</p>
      <h2>Probability quality</h2>
      <p>Brier score averages the squared difference between the home win probability and the actual outcome (1 for a win, 0 for a loss). Calibration error weights each confidence range’s absolute gap by its game count.</p>
      <p>For example, if a group averages 60% predicted and wins 55%, its observed rate falls 5 percentage points below the prediction.</p>
      <h2>Coverage and pricing</h2>
      <p>Pitcher results measure how often a starter exceeded each listed threshold. The same start may qualify for several lines. Missing results appear as a dash.</p>
      <p>Simulation uses the stored game prices, which may come from different times of day. No individual price timestamps are available in this report. Performance covers the model period independently of the Games calendar.</p>
    </section>}
  </div>;
}
