import {useState} from "react";
import "./about.css";

const forecasts = [
  ["Moneyline", "Which team is more likely to win?", "The v10 model uses LightGBM to estimate win probability directly. It weighs starting pitching, lineup quality, team results, the ballpark and home field. The team with more projected runs can differ from the moneyline favorite."],
  ["Run totals", "How many runs will both teams score?", "A separate model estimates combined runs using recent league scoring, offense, defense, starters, park and umpire tendencies. A projection of 8.9 against a line of 8.5 gives a gap of +0.4 runs."],
  ["Batter props", "Will a hitter reach a milestone?", "Separate classifiers estimate the chance of at least one hit, two or more hits, a home run, a strikeout, two or more total bases and a walk. One home run can satisfy several of these outcomes, so the percentages overlap."],
  ["Starting pitchers", "How often will a starter clear a line?", "Count models estimate strikeouts, walks, hits allowed and earned runs. A projection of 5.3 strikeouts is an average. The probability of going over 5.5 measures the chance of finishing with six or more."]
];

export default function About({navigate}) {
  const [expanded,setExpanded]=useState(()=>typeof window==="undefined" || window.innerWidth>780);
  function go(tab) {
    navigate(tab);
    window.scrollTo(0,0);
  }
  return <article className="ab-page">
    <div className="hc-title"><h1>About The Hot Corner</h1></div>
    <section className="ab-intro hc-panel">
      <div>
        <h2>Pregame forecasts for MLB games and players</h2>
        <p>Compare projections with market prices and check them against final results. An independent project by Rodrigo Cuadra.</p>
        <div className="ab-actions">
          <button onClick={()=>go("games")}>Explore games →</button>
          <button onClick={()=>go("accuracy")}>View model performance →</button>
        </div>
      </div>
      <details className="ab-example" open={expanded} onToggle={e=>setExpanded(e.currentTarget.open)}>
        <summary>Reading an edge</summary>
        <small>Illustrative moneyline example</small>
        {["Model","Market"].map((label,i)=><div className="ab-line" key={label}>
          {label}<span><i style={{width:i?"54%":"60%"}}/></span><strong>{i?54:60}%</strong>
        </div>)}
        <p><strong>+6 percentage points</strong> is the difference between the two estimates. Even at 60%, the model gives the other team a 40% chance to win.</p>
      </details>
    </section>
    <h2>What the models predict</h2>
    <div className="ab-grid">{forecasts.map(([name,question,body])=>
      <section className="hc-panel" key={name}>
        <small>{name}</small><h3>{question}</h3><p>{body}</p>
      </section>)}</div>
    <div className="ab-grid ab-notes">
      <section><h2>Data sources</h2>
        <dl>{[
          ["MLB Stats API","Schedules, starters, lineups and results."],
          ["Statcast","Pitch and contact data, including expected weighted on-base average (xwOBA)."],
          ["The Odds API","Recorded market prices and totals lines."],
          ["Open-Meteo","Weather forecasts for game conditions."]
        ].map(([name,body])=><div key={name}><dt>{name}</dt><dd>{body}</dd></div>)}</dl>
      </section>
      <section><h2>How to interpret results</h2>
        <details open><summary>When are forecasts made?</summary><p>The daily pipeline uses the information available when it runs. A projected lineup can change before first pitch. Check the lineup status and listed starters before comparing players.</p></details>
        <details><summary>Why can lines differ between tabs?</summary><p>Games can show a morning line while Performance can grade totals against a closing line. Prices can move between snapshots. The displayed odds may no longer be available.</p></details>
        <details><summary>How reliable is a probability?</summary><p>If a model is well calibrated, teams given a 60% chance should win about 60 times in 100 similar games. Use the Performance tab to compare predicted and observed rates alongside sample sizes.</p></details>
        <details><summary>Does higher accuracy mean higher returns?</summary><p>Prices determine payouts, so a model can pick more winners and still lose money. Simulation uses hypothetical stakes. Past performance cannot guarantee future results.</p></details>
      </section>
    </div>
    <section className="ab-contact hc-panel">
      <div><h2>Questions or corrections?</h2><p>For a data issue, include the game date, matchup and tab.</p></div>
      <a href="mailto:contact@the-hot-corner.com">contact@the-hot-corner.com</a>
      <a href="https://github.com/rcuadra27/mlb_model">Project on GitHub ↗</a>
    </section>
    <p>Forecasts are statistical estimates. The Hot Corner does not provide betting advice. Please wager responsibly.</p>
  </article>;
}
