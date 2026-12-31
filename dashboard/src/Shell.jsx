import {useRef,useState} from "react";
import {shiftDay} from "./history.mjs";
import "./shell.css";

function Icon({name}) {
  const paths = {
    moon:"M21 13a9 9 0 1 1-10-10 8 8 0 0 0 10 10Z",
    sun:"M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
    back: "M15 6l-6 6 6 6", forward: "M9 6l6 6-6 6",
    refresh: "M20 10a8 8 0 1 0 0 5M20 4v6h-6",
    menu: "M3 6h18M3 12h18M3 18h18", close: "M5 5l14 14M5 19L19 5",
    calendar: "M4 5h16v16H4zM4 10h16M8 3v4M16 3v4",
  };
  return <svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"><path d={paths[name]} /></svg>;
}

export function Masthead({tabs,active,open,setOpen,choose,preload,chatOpen,toggleChat}) {
  const toggle = useRef(null);
  const [dark,setDark]=useState(()=>document.documentElement.dataset.theme==="dark");
  const themeLabel=dark?"Switch to light mode":"Switch to dark mode";
  function changeTheme(){
    const next=dark?"light":"dark";
    document.documentElement.dataset.theme=next;
    setDark(!dark);
    try {localStorage.setItem("hot-corner-theme",next);} catch { /* Session only. */ }
  }
  return <header className="hc-head" onKeyDown={e=>{
    if (e.key === "Escape" && open) {setOpen(false); toggle.current.focus();}
  }}>
    <div className="hc-width hc-navrow">
      <button className="hc-brand" aria-label="The Hot Corner home" onClick={()=>choose("games")}>
        <img src="/the-hot-corner-mark.svg" alt="" width="32" height="32"/>The Hot Corner
      </button>
      <button ref={toggle} className="hc-control hc-menu" aria-expanded={open} aria-controls="site-nav" aria-label={open?"Close menu":"Menu"} onClick={()=>setOpen(!open)}>
        <Icon name={open?"close":"menu"}/>
      </button>
      <nav aria-label="Main" id="site-nav" data-open={open}>
        {tabs.map(t=><button key={t.id} aria-current={active===t.id?"page":undefined}
          onMouseEnter={()=>preload(t.id)} onClick={()=>choose(t.id)}>{t.label}</button>)}
      </nav>
      <button type="button" className="hc-theme" title={themeLabel} aria-label={themeLabel} onClick={changeTheme}>
        <Icon name={dark?"sun":"moon"}/>
      </button>
      <button className="hc-assist" type="button" aria-expanded={chatOpen} aria-label={chatOpen?"Close Hot Corner assistant":"Open Hot Corner assistant"} onClick={toggleChat}>
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path d="M5 3h14q2 0 2 2v10q0 2-2 2h-8l-6 5v-5q-2 0-2-2V5q0-2 2-2Z" stroke="currentColor" strokeWidth="1.6"/>
          <path d="M12 5.5 17 10l-5 4.5L7 10Z" fill="#f5a623"/>
        </svg>
      </button>
    </div>
  </header>;
}

export function SlateBar({day,today,label,pick,refresh,busy,updated}) {
  const archived = day < today;
  return <section className="hc-width hc-toolbar" aria-label="Schedule">
    <div className="hc-tools">
      <label className="hc-control hc-calendar">
        <Icon name="calendar"/>{label}
        <input type="date" aria-label="Jump to date" value={day} onClick={e=>{
          try {e.currentTarget.showPicker?.();} catch { /* Native input remains usable. */ }
        }} onChange={e=>{if(e.target.value)pick(e.target.value);}}/>
      </label>
      <button className="hc-control" disabled={day===today} onClick={()=>pick(today)}>Today</button>
      {refresh && <button className="hc-control" aria-label="Refresh data" disabled={busy} onClick={refresh}><Icon name="refresh"/></button>}
    </div>
    <div className="hc-week">
      <button aria-label="Previous day" onClick={()=>pick(shiftDay(day,-1))}><Icon name="back"/></button>
      {[-3,-2,-1,0,1,2,3].map(n=>{
        const value=shiftDay(day,n);
        const d=new Date(value+"T12:00:00Z");
        const fmt=options=>d.toLocaleDateString("en-US",{timeZone:"UTC",...options});
        return <button key={n} onClick={()=>pick(value)} aria-pressed={n===0}
          aria-label={fmt({dateStyle:"full"})} data-today={value===today}>
          <small>{fmt({weekday:"short"})}</small>{d.getUTCDate()}
        </button>;
      })}
      <button aria-label="Next day" onClick={()=>pick(shiftDay(day,1))}><Icon name="forward"/></button>
    </div>
    <div className="hc-status" role="status">{busy?"Refreshing…":archived?"Archived slate":day>today?"Upcoming slate":updated||"Today’s slate"}</div>
  </section>;
}

export function Notice({title,children,retry}) {
  return <section className="hc-panel hc-notice" role="status"><strong>{title}</strong>
    <p>{children}</p>{retry && <button className="hc-control" onClick={retry}>Try again</button>}
  </section>;
}
