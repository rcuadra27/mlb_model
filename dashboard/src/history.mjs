// The MLB game log exposes calendar dates, not completion times.
// Exclude the entire cutoff day, including earlier doubleheader games.
export function shiftDay(day, offset) {
  const d = new Date(day + "T12:00:00Z");
  d.setUTCDate(d.getUTCDate() + offset);
  return d.toISOString().slice(0, 10);
}

export function pacificDay(instant) {
  const d = new Date(instant);
  return instant && Number.isFinite(+d)
    ? d.toLocaleDateString("en-CA", {timeZone: "America/Los_Angeles"}) : null;
}

export function priorStarts(log, cutoff, n) {
  return log.filter(s => /^\d{4}-\d{2}-\d{2}$/.test(s.date) &&
    s.date < cutoff && Number(s.stat?.gamesStarted) === 1)
    .sort((a,b) => b.date.localeCompare(a.date)).slice(0,n);
}

export function priorGame(g, cutoff) {
  const day = g.officialDate || pacificDay(g.gameDate);
  return !!day && day < cutoff && (!g.resumeDate || g.resumeDate.slice(0,10) < cutoff)
    && (!g.gameDate || (pacificDay(g.gameDate) || "invalid") < cutoff);
}

export function forecastWindow(rows, start, zone, hours) {
  const d = new Date(start);
  if (!start || !Number.isFinite(+d)) return [];
  const day = d.toLocaleDateString("en-CA", {timeZone: zone});
  const hour = d.toLocaleTimeString("en-GB", {hour:"2-digit",hourCycle:"h23",timeZone:zone});
  const i = rows.findIndex(r => r.timeLocal === day + "T" + hour + ":00");
  return i < 0 ? [] : rows.slice(i, i + hours);
}

export function rankedEdges(rows, filter) {
  return rows.filter(e => filter === "market" ? ["ml","total","k","walks","hits","er"].includes(e.type)
    : e.type === filter).map((e,i) => ({...e, rank:i+1}));
}

// Never let an in-flight request for one date satisfy another date.
// A manual refresh supersedes any older write to the same cache entry.
const pending = new Map();
export function loadSlate(key, force, load, save) {
  if (!force && pending.has(key)) return pending.get(key);
  const request = Promise.resolve().then(load).then(data => {
    if (pending.get(key) === request) save(data);
    return data;
  }).finally(() => {
    if (pending.get(key) === request) pending.delete(key);
  });
  pending.set(key, request);
  return request;
}
