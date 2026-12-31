import About from "./About.jsx";
import Performance from "./Performance.jsx";
import {standingGroups,numberOrNull,matchingMoves} from "./leagueViews.mjs";
import {trendGroups,trendMetrics,trendRows} from "./trendBoard.mjs";
import {rankedPlayers,lineOutcome,starters,availableLines,playerMatches} from "./playerProps.mjs";
import {markets, edgeRow, matchesEdge} from "./edgeBoard.mjs";
import "./games.css";
import { Masthead, SlateBar, Notice } from "./Shell.jsx";
import { loadSlate, forecastWindow, pacificDay, priorGame, priorStarts, rankedEdges, shiftDay } from "./history.mjs";
import { Component, useEffect, useState, useCallback, useMemo, useRef, Fragment } from "react";
import {
  BatterPropLineupPair, isLineupConfirmed,
  displayBattingOrder,
  filterBattersForDisplay,
  prepareGameBatterLineups,
} from "./BatterPropTable.jsx";

const API = "https://us-central1-mlb-model-491223.cloudfunctions.net/get-daily-predictions";

function pacificTodayStr() {
  return new Date().toLocaleDateString("en-CA", { timeZone: "America/Los_Angeles" });
}

function useIsMobile(breakpoint = 768) {
  const [isMobile, setIsMobile] = useState(
    typeof window !== "undefined"
      ? window.matchMedia(`(max-width: ${breakpoint}px)`).matches
      : false
  );
  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia(`(max-width: ${breakpoint}px)`);
    const onChange = (e) => setIsMobile(e.matches);
    mq.addEventListener("change", onChange);
    setIsMobile(mq.matches);
    return () => mq.removeEventListener("change", onChange);
  }, [breakpoint]);
  return isMobile;
}

const MOBILE_HEADER_H = 56;
function pageShellStyle() {
  return { width:"100%", minWidth:0 };
}

const NAV_TABS = [
  { id: "games", label: "Games" },
  { id: "edges", label: "Top Edges" },
  { id: "players", label: "Players" },
  { id: "trends", label: "Trends" },
  { id: "standings", label: "Standings" },
  { id: "transactions", label: "Transactions" },
  { id: "accuracy", label: "Performance" },
  { id: "about", label: "About" },
];

let trendsCache = null;
let trendsCacheDate = null;


function fetchTrendsData({ force = false, date = null } = {}) {
  const d = date || pacificTodayStr();
  if (!force && trendsCache && trendsCacheDate === d) {
    return Promise.resolve(trendsCache);
  }
  const url = `${API}?view=trends&date=${encodeURIComponent(d)}`;
  return loadSlate(url, force, () => fetch(url).then(parseAccuracyResponse), (data) => {
    trendsCache = data;
    trendsCacheDate = d;
  });
}

function prefetchTrends(date) {
  fetchTrendsData({date}).catch(() => {});
}

let edgesCache = null;
let edgesCacheDate = null;


function fetchEdgesData(date, { force = false } = {}) {
  if (!date) return Promise.reject(new Error("date required"));
  if (!force && edgesCache && edgesCacheDate === date) {
    return Promise.resolve(edgesCache);
  }
  const url = `${API}?view=edges&date=${encodeURIComponent(date)}`;
  return loadSlate(url, force, () => fetch(url).then(parseAccuracyResponse), (data) => {
    edgesCache = data;
    edgesCacheDate = date;
  });
}

function prefetchEdges(date) {
  if (!date) return;
  if (edgesCache && edgesCacheDate === date) return;
  fetchEdgesData(date).catch(() => {});
}

let standingsCache = null;
let standingsCacheDate = null;


function fetchStandingsData(date, { force = false } = {}) {
  const d = date || pacificTodayStr();
  if (!force && standingsCache && standingsCacheDate === d) {
    return Promise.resolve(standingsCache);
  }
  const url = `${API}?view=standings&date=${encodeURIComponent(d)}`;
  return loadSlate(url, force, () => fetch(url).then(parseAccuracyResponse), (data) => {
    standingsCache = data;
    standingsCacheDate = d;
  });
}

function prefetchStandings(date) {
  const d = date || pacificTodayStr();
  if (standingsCache && standingsCacheDate === d) return;
  fetchStandingsData(d).catch(() => {});
}

const transactionsCache = new Map();


function fetchTransactionsData(date, days = 14, { force = false } = {}) {
  const d = date || pacificTodayStr();
  const safeDays = Math.max(1, Math.min(60, Number(days) || 14));
  const key = `${d}:${safeDays}`;
  if (!force && transactionsCache.has(key)) {
    return Promise.resolve(transactionsCache.get(key));
  }
  const url = `${API}?view=transactions&date=${encodeURIComponent(d)}&days=${safeDays}`;
  return loadSlate(url, force, () => fetch(url).then(parseAccuracyResponse), (data) => {
    transactionsCache.set(key, data);
  });
}

function prefetchTransactions(date) {
  const d = date || pacificTodayStr();
  if (transactionsCache.has(`${d}:14`)) return;
  fetchTransactionsData(d, 14).catch(() => {});
}

const playersCache = new Map();


function fetchPlayersData(date, { force = false } = {}) {
  const d = date || pacificTodayStr();
  if (!force && playersCache.has(d)) {
    return Promise.resolve(playersCache.get(d));
  }
  const url = `${API}?view=players&date=${encodeURIComponent(d)}`;
  return loadSlate(url, force, () => fetch(url).then(parseAccuracyResponse), (data) => {
    playersCache.set(d, data);
  });
}

function prefetchPlayers(date) {
  const d = date || pacificTodayStr();
  if (playersCache.has(d)) return;
  fetchPlayersData(d).catch(() => {});
}
const CHAT_API = "https://us-central1-mlb-model-491223.cloudfunctions.net/mlb-agent-chat";
const MLB_API = "https://statsapi.mlb.com/api/v1.1/game";

const MLB_SCHEDULE = "https://statsapi.mlb.com/api/v1/schedule";
const MLB_BOX = "https://statsapi.mlb.com/api/v1/game";
const MLB_PEOPLE = "https://statsapi.mlb.com/api/v1/people";
const today = new Date().toLocaleDateString("en-CA", { timeZone: "America/Los_Angeles" });
const REFRESH_INTERVAL = 45000;

/** Min |market O/U line − predicted total| to show Over/Under vs Pass (aligned with inference + grading). */
const OU_LINE_GAP_THRESHOLD = 0.5;

function shortDateLabel(ymd) {
  const [Y, M, D] = ymd.split("-").map((n) => parseInt(n, 10));
  if (!Y) return ymd;
  const dt = new Date(Date.UTC(Y, (M || 1) - 1, D || 1, 12));
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "America/Los_Angeles" });
}

function formatSectionScheduleDate(ymd) {
  const [y, m, d] = ymd.split("-").map((n) => parseInt(n, 10));
  if (!y) return ymd;
  return new Date(Date.UTC(y, m - 1, d, 12)).toLocaleDateString("en-US", { month: "short", day: "numeric", timeZone: "America/Los_Angeles" });
}

function getInitialDateFromUrl() {
  try {
    const p = new URLSearchParams(window.location.search).get("date");
    if (p && /^\d{4}-\d{2}-\d{2}$/.test(p)) return p;
  } catch {
    /* ignore */
  }
  return today;
}

function readHashGameId() {
  const m = String(window.location.hash || "").match(/game=(\d+)/);
  return m ? m[1] : null;
}

function formatLeagueRecord(lr) {
  if (!lr || lr.wins == null || lr.losses == null) return null;
  return `${lr.wins}-${lr.losses}`;
}
const LIVESCORE_POLL = 30000;

/** UI palette — The Hot Corner design tokens */
const COL = {
  cardBg: "var(--color-bg-card)", borderSoft: "var(--color-bg-border)", textPrimary: "var(--color-text-primary)",
  bg: "var(--color-bg-primary)",
  pageBorder: "var(--color-bg-border)",
  card: "var(--color-bg-card)",
  cardInner: "var(--hc-soft)",
  border: "var(--color-bg-border)",
  model: "var(--hc-amber)",
  modelTint: "rgba(245,158,11,0.12)",
  accentGold: "#D97706",
  market: "var(--color-blue)",
  marketMuted: "var(--hc-muted)",
  positive: "var(--color-positive)",
  negative: "var(--color-negative)",
  text: "var(--color-text-primary)",
  textSecondary: "var(--hc-muted)",
  textMuted: "var(--hc-muted)",
  controlBg: "var(--color-bg-card)",
  controlBorder: "var(--color-bg-border)",
  logoBg: "var(--color-bg-border)",
};
const FONT_BODY = "'Inter', system-ui, sans-serif";
const FONT_DISPLAY = FONT_BODY;
const FONT_MONO = "'JetBrains Mono', ui-monospace, monospace";
const GAMES_REC_STACK_WIDTH = 72;
const GAMES_TIME_MIN_HEIGHT = 40;
const PANEL_BG = "var(--hc-stripe)";
const PANEL_BORDER = "var(--color-bg-card)";
const CSS_TEXT = "var(--color-text-primary)";
const CSS_CARD = "var(--color-bg-card)";
const CSS_CARD_ALT = "var(--color-bg-primary)";

function isGameHours() {
  const now = new Date();
  const pt = new Date(now.toLocaleString("en-US", { timeZone: "America/Los_Angeles" }));
  const h = pt.getHours();
  return h >= 9 && h < 23;
}

const TEAM_IDS = {
  "Arizona Diamondbacks": 109, "Atlanta Braves": 144, "Baltimore Orioles": 110,
  "Boston Red Sox": 111, "Chicago Cubs": 112, "Chicago White Sox": 145,
  "Cincinnati Reds": 113, "Cleveland Guardians": 114, "Colorado Rockies": 115,
  "Detroit Tigers": 116, "Houston Astros": 117, "Kansas City Royals": 118,
  "Los Angeles Angels": 108, "Los Angeles Dodgers": 119, "Miami Marlins": 146,
  "Milwaukee Brewers": 158, "Minnesota Twins": 142, "New York Mets": 121,
  "New York Yankees": 147, "Oakland Athletics": 133, "Philadelphia Phillies": 143,
  "Pittsburgh Pirates": 134, "San Diego Padres": 135, "San Francisco Giants": 137,
  "Seattle Mariners": 136, "St. Louis Cardinals": 138, "Tampa Bay Rays": 139,
  "Texas Rangers": 140, "Toronto Blue Jays": 141, "Washington Nationals": 120,
  "Athletics": 133,
};

const MLB_TEAM_ID_TO_FULL = Object.fromEntries(
  Object.entries(TEAM_IDS).map(([name, id]) => [id, name]),
);

/** Standard 3-letter abbreviations for micro charts */
const TEAM_ABBR = {
  "Arizona Diamondbacks": "ARI", "Atlanta Braves": "ATL", "Baltimore Orioles": "BAL",
  "Boston Red Sox": "BOS", "Chicago Cubs": "CHC", "Chicago White Sox": "CWS",
  "Cincinnati Reds": "CIN", "Cleveland Guardians": "CLE", "Colorado Rockies": "COL",
  "Detroit Tigers": "DET", "Houston Astros": "HOU", "Kansas City Royals": "KC",
  "Los Angeles Angels": "LAA", "Los Angeles Dodgers": "LAD", "Miami Marlins": "MIA",
  "Milwaukee Brewers": "MIL", "Minnesota Twins": "MIN", "New York Mets": "NYM",
  "New York Yankees": "NYY", "Oakland Athletics": "OAK", "Philadelphia Phillies": "PHI",
  "Pittsburgh Pirates": "PIT", "San Diego Padres": "SD", "San Francisco Giants": "SF",
  "Seattle Mariners": "SEA", "St. Louis Cardinals": "STL", "Tampa Bay Rays": "TB",
  "Texas Rangers": "TEX", "Toronto Blue Jays": "TOR", "Washington Nationals": "WSH",
  "Athletics": "ATH",
};

const TEAM_BADGE_COLORS = {
  "Arizona Diamondbacks": "#A71930",
  "Atlanta Braves": "#CE1141",
  "Baltimore Orioles": "#DF4601",
  "Boston Red Sox": "#BD3039",
  "Chicago Cubs": "#0E3386",
  "Chicago White Sox": "#27251F",
  "Cincinnati Reds": "#C6011F",
  "Cleveland Guardians": "#E31937",
  "Colorado Rockies": "#33006F",
  "Detroit Tigers": "#0C2340",
  "Houston Astros": "#EB6E1F",
  "Kansas City Royals": "#004687",
  "Los Angeles Angels": "#BA0021",
  "Los Angeles Dodgers": "#005A9C",
  "Miami Marlins": "#00A3E0",
  "Milwaukee Brewers": "#FFC52F",
  "Minnesota Twins": "#002B5C",
  "New York Mets": "#FF5910",
  "New York Yankees": "#0C2340",
  "Oakland Athletics": "#003831",
  "Athletics": "#003831",
  "Philadelphia Phillies": "#E81828",
  "Pittsburgh Pirates": "#FDB827",
  "San Diego Padres": "#2F241D",
  "San Francisco Giants": "#FD5A1E",
  "Seattle Mariners": "#005C5C",
  "St. Louis Cardinals": "#C41E3A",
  "Tampa Bay Rays": "#092C5C",
  "Texas Rangers": "#003278",
  "Toronto Blue Jays": "#134A8E",
  "Washington Nationals": "#AB0003",
};

function teamAbbr(full) {
  if (!full) return "—";
  return TEAM_ABBR[full] || full.split(/\s+/).pop()?.slice(0, 3).toUpperCase() || "—";
}

/** Team nickname for compact layouts (logo carries city identity). */
function teamNickname(full) {
  if (!full) return "—";
  if (full === "Chicago White Sox" || full === "Boston Red Sox") {
    return full.split(/\s+/).slice(-2).join(" ");
  }
  if (full === "Toronto Blue Jays") return "Blue Jays";
  if (full === "Los Angeles Angels") return "Angels";
  if (full === "Los Angeles Dodgers") return "Dodgers";
  if (full === "New York Yankees") return "Yankees";
  if (full === "New York Mets") return "Mets";
  if (full === "San Francisco Giants") return "Giants";
  if (full === "San Diego Padres") return "Padres";
  if (full === "St. Louis Cardinals") return "Cardinals";
  if (full === "Tampa Bay Rays") return "Rays";
  if (full === "Kansas City Royals") return "Royals";
  if (full === "Colorado Rockies") return "Rockies";
  const parts = full.split(/\s+/);
  return parts[parts.length - 1] || full;
}

function teamBadgeColor(full) {
  return TEAM_BADGE_COLORS[full] || getTeamTheme(full).primary || COL.logoBg;
}

/** Relative luminance 0–1; below ~0.45 reads as dark on our card backgrounds. */
function hexLuminance(hex) {
  const h = (hex || "").replace("#", "");
  if (h.length !== 6) return 1;
  const r = parseInt(h.slice(0, 2), 16) / 255;
  const g = parseInt(h.slice(2, 4), 16) / 255;
  const b = parseInt(h.slice(4, 6), 16) / 255;
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

/** Text accent on dark cards — white when team primary is too dark (e.g. Rockies purple). */
function teamAccentText(theme) {
  if (theme?.accentText) return theme.accentText;
  const primary = theme?.primary;
  if (primary && hexLuminance(primary) < 0.45) return COL.text;
  return primary ?? COL.model;
}

/** Dark-theme tint for team-colored table/card backgrounds (readable with light text). */
function teamSoftTint(primary) {
  const hex = (primary || COL.model).replace("#", "");
  if (hex.length !== 6) return COL.modelTint;
  const r = parseInt(hex.slice(0, 2), 16);
  const g = parseInt(hex.slice(2, 4), 16);
  const b = parseInt(hex.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, var(--hc-tint))`;
}

/** Primary / soft background for lineup cards & pred-run bars */
function getTeamTheme(fullTeamName) {
  const n = (fullTeamName || "").toLowerCase();
  const fallback = { primary: COL.model, soft: COL.modelTint, stroke: "rgba(245,158,11,0.35)", onPrimary: CSS_TEXT };
  const mk = (primary, stroke) => ({
    primary,
    soft: teamSoftTint(primary),
    stroke,
    onPrimary: hexLuminance(primary) > 0.54 ? "#0B162B" : "#fff",
    accentText: COL.text,
  });
  if (n.includes("astros")) return mk("#EB6E1F", "rgba(235,110,31,0.38)");
  if (n.includes("guardians")) return mk("#5B7DB1", "rgba(91,125,177,0.35)");
  if (n.includes("yankees")) return mk("#5B7DB1", "rgba(91,125,177,0.35)");
  if (n.includes("dodgers")) return mk("#005A9C", "rgba(0,90,156,0.35)");
  if (n.includes("red sox")) return mk("#BD3039", "rgba(189,48,57,0.35)");
  if (n.includes("cubs")) return mk("#0E3386", "rgba(14,51,134,0.35)");
  if (n.includes("tigers")) return mk("#5B7DB1", "rgba(91,125,177,0.35)");
  if (n.includes("rockies")) return mk("#33006F", "rgba(51,0,111,0.35)");
  if (n.includes("braves")) return mk("#CE1141", "rgba(206,17,65,0.35)");
  if (n.includes("mets")) return mk("#FF5910", "rgba(255,89,16,0.35)");
  if (n.includes("phillies")) return mk("#E81828", "rgba(232,24,40,0.35)");
  if (n.includes("cardinals")) return mk("#C41E3A", "rgba(196,30,58,0.35)");
  if (n.includes("twins")) return mk("#5B7DB1", "rgba(91,125,177,0.35)");
  if (n.includes("rangers")) return mk("#003278", "rgba(0,50,120,0.35)");
  if (n.includes("orioles")) return mk("#DF4601", "rgba(223,70,1,0.35)");
  if (n.includes("reds")) return mk("#C6011F", "rgba(198,1,31,0.35)");
  return fallback;
}

/** Pred runs: two proportional bars (away vs home). */
function PredRunsBars({ awayTeam, homeTeam, awayPred, homePred }) {
  const a = awayPred != null && awayPred !== "" ? Number(awayPred) : NaN;
  const h = homePred != null && homePred !== "" ? Number(homePred) : NaN;
  const max = Math.max(0.01, Number.isFinite(a) ? a : 0, Number.isFinite(h) ? h : 0);
  const themeAway = getTeamTheme(awayTeam);
  const themeHome = getTeamTheme(homeTeam);
  const rows = [
    { abbr: teamAbbr(awayTeam), v: a, theme: themeAway },
    { abbr: teamAbbr(homeTeam), v: h, theme: themeHome },
  ];
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {rows.map(({ abbr, v, theme }, i) => {
        const pct = Number.isFinite(v) && max > 0 ? Math.min(100, (v / max) * 100) : 0;
        return (
          <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
            <span style={{ fontSize: 11, fontWeight: 800, color: COL.textSecondary, width: 34, flexShrink: 0, letterSpacing: "0.02em" }}>{abbr}</span>
            <div style={{ flex: 1, minWidth: 0, height: 13, borderRadius: 6, background: "rgba(15, 23, 42, 0.09)", overflow: "hidden" }}>
              <div style={{
                width: `${pct}%`,
                height: "100%",
                borderRadius: 6,
                background: `linear-gradient(90deg, ${theme.primary} 0%, ${theme.primary}CC 100%)`,
                minWidth: pct > 0 ? 3 : 0,
              }}
              />
            </div>
            <span style={{ fontSize: 13, fontWeight: 800, color: COL.text, fontVariantNumeric: "tabular-nums", fontFamily: FONT_MONO, width: 40, textAlign: "right", flexShrink: 0 }}>
              {Number.isFinite(v) ? v.toFixed(2) : "—"}
            </span>
          </div>
        );
      })}
    </div>
  );
}

const GP_STAT_WRAP = {
  display: "flex",
  flexDirection: "column",
  minWidth: 0,
  alignSelf: "stretch",
  borderRadius: 10,
  overflow: "hidden",
  border: `1px solid ${COL.border}`,
  boxShadow: "0 1px 3px rgba(15, 23, 42, 0.06)",
  background: COL.card,
};
const GP_STAT_HEADER = {
  background: COL.bg,
  color: COL.text,
  fontSize: 10,
  fontWeight: 800,
  letterSpacing: "0.1em",
  textTransform: "uppercase",
  padding: "8px 8px",
  textAlign: "center",
};
const GP_STAT_BODY = {
  background: COL.cardInner,
  padding: "10px 10px",
  flex: 1,
  display: "flex",
  flexDirection: "column",
  alignItems: "center",
  justifyContent: "center",
  minHeight: 0,
};

function logoUrl(t) {
  const id = TEAM_IDS[t];
  return id ? `https://www.mlbstatic.com/team-logos/${id}.svg` : null;
}

function toAmerican(p) {
  if (!p || p <= 0 || p >= 1) return null;
  return p >= 0.5 ? `-${Math.round(p / (1 - p) * 100)}` : `+${Math.round((1 - p) / p * 100)}`;
}

function fmt(price) {
  if (price === null || price === undefined) return "—";
  const n = parseInt(price, 10);
  return Number.isNaN(n) ? "—" : n > 0 ? `+${n}` : `${n}`;
}

function fmtMoneyline(price) {
  return fmt(price);
}

/** Reject live/in-game ML pollution stored in morning columns (e.g. -15000). */
function saneMlPrice(price) {
  if (price === null || price === undefined) return null;
  const n = Number(price);
  if (!Number.isFinite(n) || n === 0) return null;
  if (Math.abs(n) > 500) return null;
  return n;
}

/** Pre-game ML from API overlay (first inference snapshot) or morning features. */
function pickPregameMlPrices(g) {
  const pregameHome = saneMlPrice(g?.pregame_home_price);
  const pregameAway = saneMlPrice(g?.pregame_away_price);
  if (pregameHome != null && pregameAway != null) {
    return { home: pregameHome, away: pregameAway };
  }

  const morningHome = saneMlPrice(g?.morning_home_price);
  const morningAway = saneMlPrice(g?.morning_away_price);
  if (morningHome != null && morningAway != null) {
    return { home: morningHome, away: morningAway };
  }

  const closingHome = saneMlPrice(g?.closing_home_price);
  const closingAway = saneMlPrice(g?.closing_away_price);
  if (closingHome != null && closingAway != null) {
    return { home: closingHome, away: closingAway };
  }

  const home = pregameHome ?? morningHome ?? closingHome;
  const away = pregameAway ?? morningAway ?? closingAway;
  return { home, away };
}

function pickPregameMarketPct(g) {
  const homeRaw = g?.market_p_home;
  const awayRaw = g?.market_p_away;
  const homeFromApi = homeRaw != null && homeRaw >= 8 && homeRaw <= 92 ? Number(homeRaw) : null;
  const awayFromApi = awayRaw != null && awayRaw >= 8 && awayRaw <= 92 ? Number(awayRaw) : null;
  const mornPh = g?.morning_p_home;
  const mornPa = mornPh != null ? 1 - Number(mornPh) : null;
  const sanePh = mornPh != null && mornPh >= 0.08 && mornPh <= 0.92 ? Number(mornPh) * 100 : null;
  const sanePa = mornPa != null && mornPa >= 0.08 && mornPa <= 0.92 ? mornPa * 100 : null;
  return {
    home: homeFromApi ?? sanePh,
    away: awayFromApi ?? sanePa,
  };
}

/** Raw implied prob from American odds (no devig) */
function americanToRawProb(am) {
  if (am == null || am === undefined) return null;
  const n = Number(am);
  if (!Number.isFinite(n)) return null;
  if (n > 0) return 100 / (n + 100);
  return (-n) / ((-n) + 100);
}

/** Devigged market % for home / away */
function deviggedMarketPct(homeAm, awayAm) {
  const ph = americanToRawProb(homeAm);
  const pa = americanToRawProb(awayAm);
  if (ph == null || pa == null) return { home: null, away: null };
  const s = ph + pa;
  if (s <= 0) return { home: null, away: null };
  return { home: (ph / s) * 100, away: (pa / s) * 100 };
}

/**
 * O/U display pick from model total vs market line.
 * Pass (no directional bet) when abs(line minus predicted total) is below OU_LINE_GAP_THRESHOLD.
 */
function computeOU(totalPred, line) {
  if (line == null || totalPred == null) return null;
  const L = Number(line);
  const T = Number(totalPred);
  if (!Number.isFinite(L) || !Number.isFinite(T)) return null;
  if (Math.abs(L - T) < OU_LINE_GAP_THRESHOLD) return "push";
  return T > L ? "over" : "under";
}

/** Split ET/PT for bold styling on the schedule cards. */
function formatFirstPitchParts(utcStr) {
  if (!utcStr) return null;
  const d = new Date(utcStr);
  const et = d.toLocaleTimeString("en-US", { timeZone: "America/New_York", hour: "numeric", minute: "2-digit", hour12: true });
  const pt = d.toLocaleTimeString("en-US", { timeZone: "America/Los_Angeles", hour: "numeric", minute: "2-digit", hour12: true });
  return { et, pt };
}

function formatGameDetailTimestamp(utcStr) {
  if (!utcStr) return null;
  const d = new Date(utcStr);
  const t = d.toLocaleTimeString("en-US", { timeZone: "America/Los_Angeles", hour: "numeric", minute: "2-digit", hour12: true });
  const ds = d.toLocaleDateString("en-US", { timeZone: "America/Los_Angeles", month: "short", day: "numeric", year: "numeric" });
  return `${t} · ${ds}`;
}

function formatGameDateLong(utcStr) {
  if (!utcStr) return null;
  const d = new Date(utcStr);
  return d.toLocaleDateString("en-US", {
    timeZone: "America/New_York",
    month: "long",
    day: "numeric",
    year: "numeric",
  });
}

function formatFirstPitchET(utcStr) {
  if (!utcStr) return null;
  const d = new Date(utcStr);
  const t = d.toLocaleTimeString("en-US", {
    timeZone: "America/New_York",
    hour: "numeric",
    minute: "2-digit",
    hour12: true,
  });
  return `${t} ET`;
}

function formatMatchupAt(awayTeam, homeTeam) {
  return `${teamNickname(awayTeam)} at ${teamNickname(homeTeam)}`;
}

function formatLiveSituation(liveRow) {
  if (!liveRow) return null;
  const parts = [];
  if (liveRow.currentInning && liveRow.inningState) {
    parts.push(`${liveRow.inningState} ${ordinal(liveRow.currentInning)}`);
  }
  if (liveRow.outs != null) {
    parts.push(`${liveRow.outs} out${liveRow.outs === 1 ? "" : "s"}`);
  }
  const bases = [];
  if (liveRow.onFirst) bases.push("1st");
  if (liveRow.onSecond) bases.push("2nd");
  if (liveRow.onThird) bases.push("3rd");
  if (bases.length === 3) parts.push("Bases loaded");
  else if (bases.length === 2) parts.push(`Runners on ${bases.join(" & ")}`);
  else if (bases.length === 1) parts.push(`Runner on ${bases[0]}`);
  return parts.length ? parts.join(" · ") : null;
}

function formatRelativeAgo(dateObj) {
  if (!dateObj) return null;
  const s = Math.floor((Date.now() - dateObj.getTime()) / 1000);
  if (s < 5) return "just now";
  if (s < 60) return `${s} sec ago`;
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  return formatTime(dateObj);
}

function formatTime(date) {
  if (!date) return null;
  return date.toLocaleTimeString("en-US", {
    timeZone: "America/Los_Angeles",
    hour: "numeric", minute: "2-digit", hour12: true,
  }) + " PT";
}

function ordinal(n) {
  if (n == null) return "";
  const v = n % 100;
  if (v >= 11 && v <= 13) return `${n}th`;
  switch (n % 10) {
    case 1: return `${n}st`;
    case 2: return `${n}nd`;
    case 3: return `${n}rd`;
    default: return `${n}th`;
  }
}

function isLiveStatus(status) {
  const s = (status || "").toLowerCase();
  if (s.includes("final") || s.includes("game over")) return false;
  if (s.includes("completed early")) return false;
  return s.includes("progress") || s.includes("warmup") || s.includes("delayed") || s === "live";
}

/** True when the game is over (includes weather-shortened "Completed Early" and abstract Final). */
function isMlbGameFinished(detailedState, abstractGameState, codedGameState) {
  const abs = (abstractGameState || "").trim().toLowerCase();
  if (abs === "final") return true;
  const code = (codedGameState || "").trim().toUpperCase();
  if (code === "F") return true;
  const d = (detailedState || "").trim().toLowerCase();
  if (d === "final" || d === "game over") return true;
  if (d.includes("completed early")) return true;
  if (d.includes("game over")) return true;
  return false;
}

function isPostponedOrCancelled(detailedState, abstractGameState) {
  const abs = (abstractGameState || "").trim().toLowerCase();
  if (abs.includes("postponed")) return true;
  const d = (detailedState || "").trim().toLowerCase();
  return d.includes("postponed") || d.includes("cancelled") || d.includes("canceled");
}

/** Sort: live/upcoming first, then finals, postponed last. */
function dashboardSortKey(g, liveMap) {
  const lr = liveMap[g.game_id];
  const detailed = lr?.status ?? g.status ?? "";
  const abstract = lr?.abstractGameState ?? null;
  const coded = lr?.codedGameState ?? null;
  if (isPostponedOrCancelled(detailed, abstract)) return 2;
  if (isMlbGameFinished(detailed, abstract, coded)) return 1;
  return 0;
}

/**
 * Group schedule rows: live, not-yet-started (incl. postponed), final.
 * Mirrors GamesTableRow's gameLive / gameFinished / gamePostponed logic.
 */
function getHomepageGameSection(g, liveMap) {
  const lr = liveMap?.[g.game_id];
  const detailed = lr?.status ?? g.status ?? "";
  const abstract = lr?.abstractGameState ?? null;
  const coded = lr?.codedGameState ?? null;
  const gamePostponed = isPostponedOrCancelled(detailed, abstract);
  const gameFinished = !gamePostponed && isMlbGameFinished(detailed, abstract, coded);
  const gameLive = !gameFinished && !gamePostponed && (isLiveStatus(detailed) || isLiveStatus(g.status));
  if (gameFinished) return "completed";
  if (gameLive) return "live";
  return "upcoming";
}

/**
 * For finished games, prefer MLB schedule/linescore runs (official final).
 * BigQuery `away_runs` / `home_runs` may be stale snapshots from during the game.
 */
function pickFinishedGameRuns(mlbLinescoreRuns, dbRuns) {
  if (mlbLinescoreRuns != null && mlbLinescoreRuns !== "") {
    const n = Number(mlbLinescoreRuns);
    if (Number.isFinite(n)) return n;
  }
  if (dbRuns != null && dbRuns !== "") {
    const n = Number(dbRuns);
    if (Number.isFinite(n)) return n;
  }
  return null;
}

function personName(personLike) {
  if (!personLike || typeof personLike !== "object") return null;
  return personLike.fullName || null;
}

/** balls-strikes, e.g. 2-1 */
function formatPitchCount(balls, strikes) {
  if (balls == null && strikes == null) return "—";
  return `${balls ?? 0}-${strikes ?? 0}`;
}

function mergeLinescoreDetail(target, ls) {
  if (!ls || !target) return;
  const offense = ls.offense || {};
  const defense = ls.defense || {};
  const runnerOn = (base) => base != null && typeof base === "object" && base.id != null;
  const bn = personName(offense.batter);
  const pn = personName(defense.pitcher);
  target.batterName = bn ?? target.batterName ?? null;
  target.pitcherName = pn ?? target.pitcherName ?? null;
  if (ls.balls != null) target.balls = Number(ls.balls);
  if (ls.strikes != null) target.strikes = Number(ls.strikes);
  if (ls.outs != null) target.outs = Number(ls.outs);
  target.onFirst = runnerOn(offense.first);
  target.onSecond = runnerOn(offense.second);
  target.onThird = runnerOn(offense.third);
}

/** Pregame / warmup → season AVG; in progress or final → game scorecard line */
function shouldShowGameBattingLine(status) {
  const s = (status || "").toLowerCase();
  if (s.includes("scheduled") || s.includes("pre-game") || s.includes("warmup")) return false;
  if (s.includes("postponed") || s.includes("cancelled") || s.includes("suspended")) return false;
  return true;
}

/** Build a scorecard string from MLB boxscore stats.batting (game stats). */
function formatGameBattingLine(bat) {
  if (!bat || typeof bat !== "object") return null;
  const summary = bat.summary;
  if (summary != null && String(summary).trim()) return String(summary).trim();

  const ab = Number(bat.atBats ?? bat.atBat ?? 0);
  const h = Number(bat.hits ?? 0);
  const hr = Number(bat.homeRuns ?? 0);
  const t = Number(bat.triples ?? 0);
  const d = Number(bat.doubles ?? 0);
  const bb = Number(bat.baseOnBalls ?? 0);
  const k = Number(bat.strikeOuts ?? 0);
  const rbi = Number(bat.rbi ?? 0);
  const r = Number(bat.runs ?? 0);

  if (ab === 0 && h === 0 && hr === 0 && d === 0 && t === 0) return null;

  let line = `${h}-${ab}`;
  if (hr >= 1) line += hr > 1 ? `, ${hr} HR` : ", HR";
  else if (t >= 1) line += t > 1 ? `, ${t} 3B` : ", 3B";
  else if (d === 1) line += ", 2B";
  else if (d > 1) line += `, ${d}×2B`;

  const tail = [];
  if (rbi > 0) tail.push(`${rbi} RBI`);
  if (r > 0) tail.push(`${r} R`);
  if (bb > 0) tail.push(`${bb} BB`);
  if (k > 0) tail.push(`${k} K`);
  if (tail.length) line += `, ${tail.join(", ")}`;
  return line;
}

function parseBatterGameLine(line) {
  if (!line || typeof line !== "string") return null;
  const parts = line.split(",").map((p) => p.trim()).filter(Boolean);
  const first = parts[0] || "";
  const hitMatch = first.match(/^(\d+)\s*-\s*(\d+)/);
  if (!hitMatch) return null;

  const hits = Number(hitMatch[1]);
  const atBats = Number(hitMatch[2]);
  if (!Number.isFinite(hits) || !Number.isFinite(atBats)) return null;

  const countToken = (labelRe) => {
    for (const raw of parts.slice(1)) {
      const normalized = raw.replace(/[×x]/gi, "x").trim();
      let n = 1;
      let label = normalized;
      const counted = normalized.match(/^(\d+)\s+(2B|3B|HR|K|SO|BB)$/i)
        || normalized.match(/^(\d+)x(2B|3B|HR|K|SO|BB)$/i);
      if (counted) {
        n = Number(counted[1]);
        label = counted[2];
      }
      if (labelRe.test(label)) return Number.isFinite(n) ? n : 1;
    }
    return 0;
  };

  const doubles = countToken(/^2B$/i);
  const triples = countToken(/^3B$/i);
  const homeRuns = countToken(/^HR$/i);
  const strikeouts = countToken(/^(K|SO)$/i);
  const walks = countToken(/^BB$/i);
  const singles = Math.max(0, hits - doubles - triples - homeRuns);
  const totalBases = singles + (2 * doubles) + (3 * triples) + (4 * homeRuns);

  return { hits, atBats, doubles, triples, homeRuns, strikeouts, walks, totalBases };
}

function Logo({ team, size = 44 }) {
  const url = logoUrl(team);
  const ini = team ? team.split(" ").map(w => w[0]).slice(-2).join("") : "?";
  if (!url) return (
    <div
      className="team-logo-chip"
      aria-label={team || "Team"}
      style={{ width: size, height: size, fontSize: size * 0.28, fontWeight: 900, color: "#0B1120" }}
    >
      {ini}
    </div>
  );
  return (
    <div className="team-logo-chip" style={{ width: size, height: size }} aria-label={team || "Team"}>
      <img src={url} alt={team} onError={e => { e.currentTarget.style.display = "none"; e.currentTarget.nextElementSibling.hidden=false; }} /><span hidden style={{color:"#111827", fontSize:Math.round(size*0.35), fontWeight:700}}>{teamAbbr(team)}</span>
    </div>
  );
}

function Pill({ children, color }) {
  const c = {
    green: { bg: "rgba(34,197,94,0.15)", text: COL.positive, bd: "rgba(34,197,94,0.35)" },
    red: { bg: "rgba(239,68,68,0.15)", text: COL.negative, bd: "rgba(239,68,68,0.35)" },
    blue: { bg: COL.modelTint, text: COL.model, bd: "rgba(59,130,246,0.35)" },
    gray: { bg: "rgba(107,114,128,0.12)", text: COL.textMuted, bd: "rgba(107,114,128,0.25)" },
  }[color] || { bg: "rgba(107,114,128,0.12)", text: COL.textMuted, bd: "rgba(107,114,128,0.25)" };
  return (
    <span style={{ background: c.bg, color: c.text, border: `1px solid ${c.bd}`, padding: "3px 10px", borderRadius: 100, fontSize: 11, fontWeight: 700, whiteSpace: "nowrap" }}>
      {children}
    </span>
  );
}

/** Fixed-width O/U rec pill for the Games table REC column. */
function GamesOuRecPill({ children, color }) {
  const c = {
    green: { bg: "rgba(34,197,94,0.15)", text: COL.positive, bd: "rgba(34,197,94,0.35)" },
    red: { bg: "rgba(239,68,68,0.15)", text: COL.negative, bd: "rgba(239,68,68,0.35)" },
    gray: { bg: "rgba(107,114,128,0.12)", text: COL.textMuted, bd: "rgba(107,114,128,0.25)" },
  }[color] || { bg: "rgba(107,114,128,0.12)", text: COL.textMuted, bd: "rgba(107,114,128,0.25)" };
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        minWidth: GAMES_REC_STACK_WIDTH,
        width: GAMES_REC_STACK_WIDTH,
        boxSizing: "border-box",
        background: c.bg,
        color: c.text,
        border: `1px solid ${c.bd}`,
        padding: "4px 0",
        borderRadius: 100,
        fontSize: 11,
        fontWeight: 700,
        whiteSpace: "nowrap",
        letterSpacing: "0.02em",
        lineHeight: 1.2,
      }}
    >
      {children}
    </span>
  );
}

/** ML implied move: positive delta = home more favored */
function MlOddsArrow({ deltaProb }) {
  if (deltaProb == null || Math.abs(deltaProb) < 0.005) return null;
  const home = deltaProb > 0;
  return (
    <span style={{ fontSize: 11, marginLeft: 4, color: home ? COL.positive : COL.negative, fontWeight: 800 }}>
      {home ? "▲" : "▼"}
    </span>
  );
}

/** Model % minus market % — edge pill (compact in metrics strip). */
function EdgeVsMarketPill({ modelPct, marketPct, compact = false }) {
  const fs = compact ? 11 : 13;
  if (modelPct == null || marketPct == null) {
    return <span style={{ fontSize: fs, fontWeight: 700, color: COL.textMuted }}>—</span>;
  }
  const e = Number(modelPct) - Number(marketPct);
  if (!Number.isFinite(e)) return <span style={{ fontSize: fs, fontWeight: 700, color: COL.textMuted }}>—</span>;
  if (Math.abs(e) < 0.2) {
    return (
      <span style={{
        display: "inline-block",
        padding: compact ? "2px 6px" : "3px 8px",
        borderRadius: 999,
        fontSize: compact ? 10 : 11,
        fontWeight: 600,
        color: COL.textMuted,
        background: "rgba(148, 163, 184, 0.14)",
        border: "1px solid rgba(148, 163, 184, 0.3)",
      }}
      >Flat</span>
    );
  }
  const pos = e > 0;
  return (
    <span style={{
      display: "inline-block",
      padding: compact ? "2px 7px" : "3px 9px",
      borderRadius: 999,
      fontSize: compact ? 11 : 12,
      fontWeight: 800,
      fontVariantNumeric: "tabular-nums",
      letterSpacing: "-0.02em",
      background: pos ? "rgba(22, 163, 74, 0.12)" : "rgba(220, 38, 38, 0.1)",
      color: pos ? COL.positive : COL.negative,
      border: `1px solid ${pos ? "rgba(22, 163, 74, 0.35)" : "rgba(220, 38, 38, 0.32)"}`,
    }}
    >
      {pos ? "+" : ""}{e.toFixed(1)}%
    </span>
  );
}

/** MODEL / MARKET / ODDS / EDGE as aligned columns (homepage cards). */
function TeamMetricsColumns({ r, teamIndex, gameLive, gameFinished, awayRunsLive, homeRunsLive, theme }) {
  const th = theme || { primary: COL.model, soft: COL.cardInner, stroke: COL.border, onPrimary: "#FFFFFF" };
  const oppRuns = teamIndex === 0 ? homeRunsLive : awayRunsLive;
  const runsVal = r.score != null && r.score !== "" ? Math.round(Number(r.score)) : null;
  const runsLead = runsVal != null && oppRuns != null && Number(runsVal) > Number(oppRuns);

  const labelStyle = {
    fontSize: 8,
    fontWeight: 800,
    color: COL.textMuted,
    letterSpacing: "0.08em",
    textTransform: "uppercase",
    lineHeight: 1,
  };
  const tile = {
    minWidth: 0,
    padding: "6px 6px",
    textAlign: "center",
    background: CSS_CARD,
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
  };

  return (
    <div style={{ flexShrink: 0, display: "flex", flexDirection: "column", gap: 6, minWidth: 240 }}>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(4, minmax(54px, 1fr))",
          borderRadius: 8,
          border: `1px solid ${COL.border}`,
          overflow: "hidden",
          background: CSS_CARD,
          boxShadow: "0 1px 3px rgba(15,23,42,0.04)",
        }}
      >
        <div style={{ ...tile, borderRight: `1px solid ${COL.border}`, background: th.soft }}>
          <div style={labelStyle}>Model</div>
          <div style={{
            marginTop: 4,
            fontSize: 17,
            fontWeight: 900,
            fontVariantNumeric: "tabular-nums",
            lineHeight: 1.1,
            letterSpacing: "-0.02em",
            color: COL.text,
            textAlign: "center",
            width: "100%",
          }}
          >
            {r.pct != null ? `${Number(r.pct).toFixed(1)}%` : "—"}
          </div>
        </div>
        <div style={{ ...tile, borderRight: `1px solid ${COL.border}` }}>
          <div style={labelStyle}>Market</div>
          <div style={{
            marginTop: 4,
            fontSize: 16,
            fontWeight: 800,
            fontVariantNumeric: "tabular-nums",
            lineHeight: 1.1,
            letterSpacing: "-0.02em",
            color: COL.marketMuted,
            textAlign: "center",
            width: "100%",
          }}
          >
            {r.marketP != null ? `${Number(r.marketP).toFixed(1)}%` : "—"}
          </div>
        </div>
        <div style={{ ...tile, borderRight: `1px solid ${COL.border}` }}>
          <div style={labelStyle}>Odds</div>
          <div style={{
            marginTop: 4,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            gap: 3,
            width: "100%",
            fontSize: 13,
            fontWeight: 800,
            fontVariantNumeric: "tabular-nums",
            color: COL.text,
            lineHeight: 1.1,
          }}
          >
            <span>{r.ml}</span>
            <MlOddsArrow deltaProb={r.mlDelta} />
          </div>
        </div>
        <div style={tile}>
          <div style={labelStyle}>Edge</div>
          <div style={{ marginTop: 4, display: "flex", justifyContent: "center", width: "100%" }}>
            <EdgeVsMarketPill modelPct={r.pct} marketPct={r.marketP} compact />
          </div>
        </div>
      </div>
      {(gameLive || (gameFinished && runsVal != null)) && (
        <div style={{
          display: "flex",
          alignItems: "stretch",
          gap: 6,
          justifyContent: "flex-end",
        }}
        >
          {gameLive && (
            <div style={{
              flex: 1,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "4px 10px",
              borderRadius: 6,
              background: "rgba(220,38,38,0.07)",
              border: `1px solid rgba(220,38,38,0.18)`,
              minWidth: 0,
            }}
            >
              <span style={{
                fontSize: 8,
                fontWeight: 800,
                color: COL.negative,
                letterSpacing: "0.1em",
              }}
              >LIVE ML
              </span>
              <span style={{
                fontSize: 12,
                fontWeight: 800,
                color: COL.text,
                fontVariantNumeric: "tabular-nums",
              }}
              >{r.liveMl != null ? fmtMoneyline(r.liveMl) : "—"}</span>
            </div>
          )}
          {(gameFinished || gameLive) && runsVal != null && (
            <div style={{
              display: "flex",
              alignItems: "center",
              gap: 6,
              padding: "4px 10px",
              borderRadius: 6,
              background: gameFinished ? "rgba(234,179,8,0.14)" : th.soft,
              border: `1px solid ${gameFinished ? "rgba(234,179,8,0.35)" : th.stroke}`,
            }}
            >
              <span style={{
                fontSize: 8,
                fontWeight: 800,
                color: COL.textMuted,
                letterSpacing: "0.1em",
              }}
              >{gameFinished ? "FINAL" : "RUNS"}</span>
              <span style={{
                fontSize: 14,
                fontWeight: 900,
                fontVariantNumeric: "tabular-nums",
                color: runsLead ? COL.positive : COL.text,
              }}
              >{runsVal}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/** Runners on 1st / 2nd / 3rd from MLB linescore.offense (schedule linescore hydrate). */
function BaseDiamond({ onFirst, onSecond, onThird, compact = false }) {
  const d = compact ? 8 : 11;
  const wrapW = compact ? 40 : 52;
  const wrapH = compact ? 36 : 48;
  const baseDot = (on) => ({
    width: d,
    height: d,
    borderRadius: 2,
    transform: "rotate(45deg)",
    background: on ? COL.model : COL.card,
    border: `${compact ? 1.5 : 2}px solid ${on ? COL.model : COL.border}`,
    boxSizing: "border-box",
  });
  const occupied = [onFirst && "1st", onSecond && "2nd", onThird && "3rd"].filter(Boolean);
  const label = occupied.length ? `Runners: ${occupied.join(", ")}` : "Bases empty";
  return (
    <div
      role="img"
      aria-label={label}
      style={{ position: "relative", width: wrapW, height: wrapH, flexShrink: 0 }}
    >
      <div style={{ position: "absolute", left: "50%", top: 0, transform: "translateX(-50%)", width: d, height: d }}>
        <div style={baseDot(onSecond)} />
      </div>
      <div style={{ position: "absolute", left: 0, top: "50%", transform: "translateY(-50%)", width: d, height: d }}>
        <div style={baseDot(onThird)} />
      </div>
      <div style={{ position: "absolute", right: 0, top: "50%", transform: "translateY(-50%)", width: d, height: d }}>
        <div style={baseDot(onFirst)} />
      </div>
    </div>
  );
}

function eraTone(era) {
  const x = parseFloat(era);
  if (!Number.isFinite(x)) return COL.textSecondary;
  if (x >= 5) return COL.negative;
  if (x <= 3.5) return COL.positive;
  return COL.textSecondary;
}

const PITCHER_MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace';

function lineupBatterMatches(lineName, atBatName) {
  if (!lineName || !atBatName) return false;
  return lineName.trim().toLowerCase() === atBatName.trim().toLowerCase();
}

function BatIcon({ size = 15 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      aria-hidden
      style={{ display: "inline-block", verticalAlign: "-3px", marginRight: 4, flexShrink: 0, color: COL.model }}
    >
      <path
        fill="currentColor"
        d="M21.2 2.8c.5-.5.5-1.35 0-1.85s-1.35-.5-1.85 0L2.8 17.6c-.5.5-.5 1.35 0 1.85s1.35.5 1.85 0L21.2 2.8z"
      />
      <ellipse cx="20.8" cy="2.4" rx="2.4" ry="1.5" transform="rotate(42 20.8 2.4)" fill="currentColor" />
    </svg>
  );
}

/** Compact pitcher info bar (not a tall card). */
function PitcherStarterCard({ spName, stats, theme, spStatus }) {
  const name = spName || "SP TBD";
  const gs = stats?.gs != null && stats.gs !== "—" ? String(stats.gs) : null;
  const th = theme || { primary: COL.model, soft: COL.cardInner, stroke: COL.border, onPrimary: "#FFFFFF" };
  const hasNamedStarter = !!(spName && spName !== "SP TBD");
  const isProbable = spStatus === "probable";

  const compact = !!theme;
  const lblSize = compact ? 8 : 9;
  const valSize = compact ? 12 : 14;
  const hdrPad = compact ? "6px 10px" : "10px 12px";
  const bodyPad = compact ? "6px 4px" : "10px 6px";
  const nameSize = compact ? 13 : 14;

  const StatCell = ({ label, value, color }) => (
    <div style={{
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      flex: 1,
      minWidth: 0,
      padding: "2px 4px",
    }}
    >
      <span style={{
        fontSize: lblSize,
        fontWeight: 800,
        color: COL.textMuted,
        letterSpacing: "0.08em",
      }}
      >{label}</span>
      <span style={{
        marginTop: 2,
        fontSize: valSize,
        fontWeight: 800,
        fontFamily: PITCHER_MONO,
        fontVariantNumeric: "tabular-nums",
        color: color || COL.text,
      }}
      >{value}</span>
    </div>
  );

  return (
    <div style={{
      borderRadius: 10,
      overflow: "hidden",
      background: CSS_CARD,
      border: `1px solid ${COL.border}`,
      boxShadow: "0 2px 6px rgba(15, 23, 42, 0.06)",
      minWidth: 0,
    }}
    >
      <div style={{
        padding: hdrPad,
        background: `linear-gradient(135deg, ${th.soft} 0%, ${CSS_CARD} 100%)`,
        borderBottom: `1px solid ${COL.border}`,
        display: "flex",
        alignItems: "center",
        gap: 8,
      }}
      >
        <div style={{
          width: 3,
          alignSelf: "stretch",
          borderRadius: 2,
          background: th.primary,
        }}
        />
        <div style={{ minWidth: 0, flex: 1 }}>
          <div style={{
            fontSize: lblSize,
            fontWeight: 800,
            color: COL.textMuted,
            letterSpacing: "0.08em",
          }}
          >STARTING PITCHER
          </div>
          {isProbable && (
            <div style={{
              fontSize: compact ? 8 : 9,
              fontWeight: 800,
              color: COL.text,
              letterSpacing: "0.06em",
              marginTop: 2,
            }}
            >Probable
            </div>
          )}
          <div style={{
            fontSize: nameSize,
            fontWeight: 800,
            color: COL.text,
            letterSpacing: "-0.01em",
            marginTop: 2,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
          >{name}</div>
        </div>
        {stats && stats.wins != null && stats.losses != null && (
          <span style={{
            fontSize: compact ? 10 : 11,
            fontWeight: 900,
            color: th.onPrimary,
            background: th.primary,
            padding: compact ? "2px 8px" : "3px 10px",
            borderRadius: 999,
            letterSpacing: "0.04em",
            fontVariantNumeric: "tabular-nums",
            boxShadow: `0 1px 3px ${th.stroke}`,
          }}
          >{stats.wins}-{stats.losses}</span>
        )}
      </div>
      {stats ? (
        <div style={{
          display: "flex",
          alignItems: "center",
          padding: bodyPad,
          gap: 0,
        }}
        >
          <StatCell label="ERA" value={stats.era ?? "—"} color={eraTone(stats.era)} />
          <div style={{ width: 1, alignSelf: "stretch", background: COL.border }} />
          <StatCell label="WHIP" value={stats.whip ?? "—"} />
          <div style={{ width: 1, alignSelf: "stretch", background: COL.border }} />
          <StatCell label="K/9" value={stats.k9 ?? "—"} />
          {gs != null && (
            <>
              <div style={{ width: 1, alignSelf: "stretch", background: COL.border }} />
              <StatCell label="GS" value={gs} />
            </>
          )}
        </div>
      ) : hasNamedStarter && isProbable ? (
        <div style={{ fontSize: 11, color: COL.textMuted, padding: compact ? "8px 12px" : "12px 14px" }}>
          Probable starter — stats unavailable
        </div>
      ) : (
        <div style={{ fontSize: 11, color: COL.textMuted, padding: compact ? "8px 12px" : "12px 14px" }}>Starter not confirmed</div>
      )}
    </div>
  );
}

function useLiveScores(dateStr) {
  const [map, setMap] = useState({});

  const liveRequest = useRef(0);
  const load = useCallback(async () => {
    const request = ++liveRequest.current;
    const url = `${MLB_SCHEDULE}?sportId=1&date=${dateStr}&gameTypes=R&hydrate=linescore`;
    try {
      const res = await fetch(url);
      const data = await res.json();
      const out = {};
      const livePks = [];
      const runnerOn = (base) => base != null && typeof base === "object" && base.id != null;
      for (const d of data.dates || []) {
        for (const g of d.games || []) {
          const pk = g.gamePk;
          const ls = g.linescore;
          const st = g.status?.detailedState || "";
          const teams = ls?.teams;
          const offense = ls?.offense || {};
          const defense = ls?.defense || {};
          out[pk] = {
            status: st,
            abstractGameState: g.status?.abstractGameState ?? null,
            codedGameState: g.status?.codedGameState ?? null,
            awayRuns: teams?.away?.runs,
            homeRuns: teams?.home?.runs,
            awayRecord: formatLeagueRecord(g.teams?.away?.leagueRecord),
            homeRecord: formatLeagueRecord(g.teams?.home?.leagueRecord),
            currentInning: ls?.currentInning,
            inningState: ls?.inningState,
            venueName: g.venue?.name || g.venue?.default || null,
            outs: ls?.outs != null ? Number(ls.outs) : null,
            onFirst: runnerOn(offense.first),
            onSecond: runnerOn(offense.second),
            onThird: runnerOn(offense.third),
            batterName: personName(offense.batter),
            pitcherName: personName(defense.pitcher),
            balls: ls?.balls != null ? Number(ls.balls) : null,
            strikes: ls?.strikes != null ? Number(ls.strikes) : null,
          };
          if (isLiveStatus(st)) livePks.push(pk);
        }
      }
      await Promise.all(
        livePks.map(async (pk) => {
          try {
            const r = await fetch(`${MLB_BOX}/${pk}/linescore`);
            if (!r.ok) return;
            const j = await r.json();
            const detailLs = j.linescore ?? j;
            if (out[pk]) mergeLinescoreDetail(out[pk], detailLs);
          } catch {
            /* ignore */
          }
        }),
      );
      if (request === liveRequest.current) setMap(out);
    } catch {
      /* ignore */
    }
  }, [dateStr]);

  // Initial + date-driven schedule fetch; load() updates map state from MLB API.
  // eslint-disable-next-line react-hooks/set-state-in-effect -- async fetch pattern
  useEffect(() => { load(); }, [load]);

  useEffect(() => {
    const id = setInterval(() => {
      if (dateStr === pacificTodayStr() && isGameHours()) load();
    }, LIVESCORE_POLL);
    return () => clearInterval(id);
  }, [load, dateStr]);

  return map;
}

/** No browser Odds API — server morning pull only (see market_movement job). */
const PER_BOOK_ODDS_UNAVAILABLE_MSG = "Per-book sportsbook lines are temporarily unavailable.";

function useLiveMoneylines() {
  return null;
}

function useAllBookMoneylines() {
  return { books: null, quotaExhausted: false };
}

function useAllBookRunlines() {
  return { books: null, quotaExhausted: false };
}

function useAllBookTotals() {
  return { books: null, quotaExhausted: false };
}

function useGameWeather(gamePk) {
  const [weather, setWeather] = useState(null);
  useEffect(() => {
    if (!gamePk) {
      queueMicrotask(() => setWeather(null));
      return;
    }
    let cancelled = false;
    fetch(`${MLB_API}/${gamePk}/feed/live`)
      .then(r => r.json())
      .then((d) => {
        if (cancelled) return;
        const wx = d?.gameData?.weather;
        const venue = d?.gameData?.venue;
        const dt = d?.gameData?.datetime?.dateTime || null;
        const out = {
          condition: wx?.condition ?? null,
          temp: wx?.temp ?? null,
          wind: wx?.wind ?? null,
          venueId: venue?.id ?? null,
          venueName: venue?.name ?? null,
          city: venue?.location?.city ?? null,
          state: venue?.location?.stateAbbrev || venue?.location?.state || null,
          lat: venue?.location?.defaultCoordinates?.latitude ?? null,
          lng: venue?.location?.defaultCoordinates?.longitude ?? null,
          startUtc: dt,
        };
        if (!wx && !venue) {
          setWeather(null);
        } else {
          setWeather(out);
        }
      })
      .catch(() => {
        if (!cancelled) setWeather(null);
      });
    return () => { cancelled = true; };
  }, [gamePk]);
  return weather;
}

const WEATHER_CODE_LABEL = {
  0: "Clear", 1: "Mostly Clear", 2: "Partly Cloudy", 3: "Cloudy",
  45: "Fog", 48: "Freezing Fog",
  51: "Light Drizzle", 53: "Drizzle", 55: "Heavy Drizzle",
  61: "Light Rain", 63: "Rain", 65: "Heavy Rain",
  66: "Freezing Rain", 67: "Freezing Rain",
  71: "Light Snow", 73: "Snow", 75: "Heavy Snow", 77: "Snow Grains",
  80: "Rain Showers", 81: "Rain Showers", 82: "Heavy Rain Showers",
  85: "Snow Showers", 86: "Heavy Snow Showers",
  95: "Thunderstorm", 96: "Thunderstorm", 99: "Severe Thunderstorm",
};

function degreesToCompass(deg) {
  if (deg == null || !Number.isFinite(Number(deg))) return null;
  const dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
  const idx = Math.round(((Number(deg) % 360) / 22.5)) % 16;
  return dirs[idx];
}

function useBallparkForecast(lat, lng, startUtc, hours = 4) {
  const [data, setData] = useState(null);
  useEffect(() => {
    if (lat == null || lng == null || !pacificDay(startUtc) || pacificDay(startUtc) < pacificTodayStr()) {
      setData(null);
      return;
    }
    let cancelled = false;
    const url = `https://api.open-meteo.com/v1/forecast`
      + `?latitude=${lat}&longitude=${lng}`
      + `&hourly=temperature_2m,relative_humidity_2m,precipitation_probability,weather_code,wind_speed_10m,wind_direction_10m`
      + `&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=auto`;
    fetch(url)
      .then(r => r.json())
      .then((j) => {
        if (cancelled) return;
        const h = j?.hourly;
        if (!h?.time || !Array.isArray(h.time)) {
          setData(null);
          return;
        }
        const tz = j.timezone || "UTC";
        const allRows = h.time.map((t, i) => ({
          timeLocal: t,
          tempF: Number.isFinite(h.temperature_2m?.[i]) ? Math.round(h.temperature_2m[i]) : null,
          humidity: Number.isFinite(h.relative_humidity_2m?.[i]) ? Math.round(h.relative_humidity_2m[i]) : null,
          precipProb: Number.isFinite(h.precipitation_probability?.[i]) ? Math.round(h.precipitation_probability[i]) : null,
          code: h.weather_code?.[i] ?? null,
          windMph: Number.isFinite(h.wind_speed_10m?.[i]) ? Math.round(h.wind_speed_10m[i]) : null,
          windDeg: Number.isFinite(h.wind_direction_10m?.[i]) ? Math.round(h.wind_direction_10m[i]) : null,
        }));

        const rows = forecastWindow(allRows, startUtc, tz, hours);
        setData(rows.length ? { timezone: tz, rows } : null);
      })
      .catch(() => {
        if (!cancelled) setData(null);
      });
    return () => { cancelled = true; };
  }, [lat, lng, startUtc, hours]);
  return data;
}

/** Parse the MLB feed's wind string.
 * Formats seen in the wild: "11 mph, SSE", "11 mph, Out To LF", "Calm", "8 mph, In From RF".
 */
function parseMlbWind(windStr) {
  if (!windStr || typeof windStr !== "string") return null;
  const raw = windStr.trim();
  if (/^calm$/i.test(raw)) return { mph: 0, dir: "Calm", ballpark: null, ou: "Neutral" };
  const mphMatch = raw.match(/(\d+)\s*mph/i);
  const mph = mphMatch ? Number(mphMatch[1]) : null;
  const after = raw.replace(/^\s*\d+\s*mph\s*,?\s*/i, "").trim();
  let ou = "Neutral";
  if (/^out to/i.test(after)) ou = mph != null && mph >= 7 ? "High on Over" : "Slight Over";
  else if (/^in from/i.test(after)) ou = mph != null && mph >= 7 ? "Suppresses Offense" : "Slight Under";
  else if (mph != null && mph >= 15) ou = "Blustery";
  return { mph, dir: after || null, ballpark: /out to|in from/i.test(after) ? after : null, ou };
}

function prettifyBallparkDir(dir) {
  if (!dir) return null;
  return dir
    .replace(/LF/gi, "Left Field")
    .replace(/CF/gi, "Center Field")
    .replace(/RF/gi, "Right Field")
    .replace(/LCF/gi, "Left Center")
    .replace(/RCF/gi, "Right Center");
}

function usePitcherLastStarts(personId, seasonYear, cutoff, n = 3) {
  const [loading, setLoading] = useState(false);
  const [rows, setRows] = useState([]);

  useEffect(() => {
    if (!personId || !seasonYear) {
      setLoading(false);
      setRows([]);
      return;
    }
    let cancelled = false;
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 15000);
    setLoading(true);
    setRows([]);
    (async () => {
      try {
        const url = `${MLB_PEOPLE}/${personId}/stats?stats=gameLog&group=pitching&season=${seasonYear}&sportId=1`;
        const r = await fetch(url, { signal: ctrl.signal });
        if (!r.ok) throw new Error("gameLog");
        const j = await r.json();
        const splits = j.stats?.[0]?.splits || [];
        const top = priorStarts(splits, cutoff, n).map((s) => {
          const st = s.stat || {};
          return {
            date: s.date,
            opponent: s.opponent?.name || "—",
            isHome: !!s.isHome,
            summary: st.summary || null,
            ip: st.inningsPitched ?? "—",
            er: st.earnedRuns != null ? st.earnedRuns : st.runs,
            h: st.hits,
            bb: st.baseOnBalls,
            so: st.strikeOuts,
          };
        });
        if (!cancelled) {
          setRows(top);
          setLoading(false);
        }
      } catch {
        if (!cancelled) {
          setRows([]);
          setLoading(false);
        }
      } finally {
        clearTimeout(timer);
      }
    })();
    return () => {
      cancelled = true;
      ctrl.abort();
      clearTimeout(timer);
    };
  }, [personId, seasonYear, cutoff, n]);
  return { loading, rows };
}

function packStandingTeam(tr, divisionNameShort) {
  if (!tr) return null;
  const gp = Math.max(1, Number(tr.gamesPlayed) || 1);
  const rs = Number(tr.runsScored) || 0;
  const ra = Number(tr.runsAllowed) || 0;
  const dr = tr.divisionRank ?? tr.leagueRank;
  const rank = dr != null && dr !== "" ? Number(dr) : null;
  let divisionLabel = null;
  if (rank != null && divisionNameShort) {
    const o = rankOrdinal(rank);
    divisionLabel = o ? `${o} ${divisionNameShort}` : null;
  }
  return {
    rank,
    rg: (rs / gp).toFixed(1),
    rag: (ra / gp).toFixed(1),
    divisionLabel,
    wins: tr.wins != null ? Number(tr.wins) : null,
    losses: tr.losses != null ? Number(tr.losses) : null,
  };
}

function rankOrdinal(n) {
  if (n == null || !Number.isFinite(Number(n))) return null;
  const v = Math.floor(Number(n));
  const j = v % 10;
  const k = v % 100;
  if (j === 1 && k !== 11) return `${v}st`;
  if (j === 2 && k !== 12) return `${v}nd`;
  if (j === 3 && k !== 13) return `${v}rd`;
  return `${v}th`;
}

/** Division/league ranks + R/G and RA/G from MLB standings. */
function useTeamStandingsForGame(awayName, homeName, seasonYear, cutoff, enabled = true) {
  const [data, setData] = useState(null);
  useEffect(() => {
    if (!enabled) {
      queueMicrotask(() => setData(null));
      return;
    }
    const idA = TEAM_IDS[awayName];
    const idH = TEAM_IDS[homeName];
    if (!idA || !idH || !seasonYear) {
      queueMicrotask(() => setData(null));
      return;
    }
    let cancelled = false;
    fetch(`https://statsapi.mlb.com/api/v1/standings?leagueId=103,104&season=${seasonYear}&group=division&hydrate=division&date=${shiftDay(cutoff,-1)}`)
      .then(r => r.json())
      .then((j) => {
        if (cancelled) return;
        const find = (tid) => {
          for (const rec of j.records || []) {
            const divShort = rec.division?.nameShort || rec.division?.name || "";
            for (const tr of rec.teamRecords || []) {
              if (tr.team?.id === tid) return packStandingTeam(tr, divShort);
            }
          }
          return null;
        };
        setData({
          away: find(idA),
          home: find(idH),
        });
      })
      .catch(() => {
        if (!cancelled) setData(null);
      });
    return () => { cancelled = true; };
  }, [awayName, homeName, seasonYear, cutoff, enabled]);
  return data;
}

/** Fetch all MLB standings once and return a map keyed by team full name. */
function useAllTeamStandings(seasonYear, cutoff, enabled = true) {
  const [map, setMap] = useState({});
  useEffect(() => {
    if (!enabled || !seasonYear) return;
    let cancelled = false;
    fetch(`https://statsapi.mlb.com/api/v1/standings?leagueId=103,104&season=${seasonYear}&group=division&hydrate=division&date=${shiftDay(cutoff,-1)}`)
      .then(r => r.json())
      .then((j) => {
        if (cancelled) return;
        const out = {};
        for (const rec of j.records || []) {
          const divShort = rec.division?.nameShort || rec.division?.name || "";
          for (const tr of rec.teamRecords || []) {
            const tid = tr.team?.id;
            const packed = packStandingTeam(tr, divShort);
            const fullName = tid != null ? MLB_TEAM_ID_TO_FULL[tid] : null;
            if (fullName) out[fullName] = packed;
          }
        }
        setMap(out);
      })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [seasonYear, cutoff, enabled]);
  return map;
}

function isScheduleGameFinal(game) {
  const a = game?.status?.abstractGameState;
  const c = game?.status?.codedGameState;
  const d = game?.status?.detailedState || "";
  return a === "Final" || c === "F" || String(d).toLowerCase().includes("final");
}

function resultForTeamInGame(game, teamId) {
  const a = game?.teams?.away?.team?.id;
  const h = game?.teams?.home?.team?.id;
  if (!a || !h || !teamId) return null;
  const side = a === teamId ? "away" : h === teamId ? "home" : null;
  if (!side) return null;
  const my = game.teams[side]?.score;
  const op = game.teams[side === "away" ? "home" : "away"]?.score;
  if (my == null || op == null) return null;
  if (my > op) return "W";
  if (my < op) return "L";
  return "T";
}

/** Last ~10 final games for a team (MLB schedule). */
function useTeamRecentForm(teamName, seasonYear, excludeGamePk, cutoff) {
  const [rows, setRows] = useState(null);
  const teamId = TEAM_IDS[teamName];
  useEffect(() => {
    if (!teamId || !seasonYear) {
      queueMicrotask(() => setRows(null));
      return;
    }
    let cancelled = false;
    const end = shiftDay(cutoff, -1);
    const start = shiftDay(cutoff, -120);
    fetch(`https://statsapi.mlb.com/api/v1/schedule?sportId=1&teamId=${teamId}&startDate=${start}&endDate=${end}`)
      .then((r) => r.json())
      .then((j) => {
        if (cancelled) return;
        const games = (j.dates || []).flatMap((d) => d.games || []).filter(isScheduleGameFinal);
        games.sort((a, b) => {
          const da = new Date(a.gameDate || a.officialDate || 0).getTime();
          const db = new Date(b.gameDate || b.officialDate || 0).getTime();
          return db - da;
        });
        const ex = excludeGamePk != null ? String(excludeGamePk) : null;
        const out = [];
        const seen = new Set();
        for (const g of games) {
          if (!priorGame(g, cutoff) || seen.has(g.gamePk)) continue;
          seen.add(g.gamePk);
          if (ex && String(g.gamePk) === ex) continue;
          const res = resultForTeamInGame(g, teamId);
          if (!res) continue;
          const side = g.teams?.away?.team?.id === teamId ? "away" : "home";
          const opp = g.teams?.[side === "away" ? "home" : "away"]?.team;
          const myR = g.teams?.[side]?.score;
          const opR = g.teams?.[side === "away" ? "home" : "away"]?.score;
          out.push({
            gamePk: g.gamePk,
            date: (g.officialDate || g.gameDate || "").slice(0, 10),
            result: res,
            myRuns: myR,
            oppRuns: opR,
            oppAbbr: teamAbbr(opp?.name || ""),
          });
          if (out.length >= 10) break;
        }
        setRows(out);
      })
      .catch(() => {
        if (!cancelled) setRows([]);
      });
    return () => { cancelled = true; };
  }, [teamId, seasonYear, excludeGamePk, cutoff]);
  return rows;
}

/** Pregame win probability may be 0–1 or already 0–100. */
function winProbPercent(p) {
  if (p == null || p === "") return null;
  const x = Number(p);
  if (!Number.isFinite(x)) return null;
  if (x > 1) return x;
  return x * 100;
}

function useMlbGameFeed(gamePk, enabled, poll = true) {
  const [data, setData] = useState(null);
  useEffect(() => {
    if (!enabled || !gamePk) {
      queueMicrotask(() => setData(null));
      return;
    }
    let cancelled = false;
    const load = () => {
      fetch(`${MLB_API}/${gamePk}/feed/live`)
        .then(r => r.json())
        .then((d) => {
          if (cancelled) return;
          const ls = d?.liveData?.linescore;
          const box = d?.liveData?.boxscore;
          const decisions = d?.liveData?.decisions;
          setData({gamePk,feed:parseGameFeed(ls, box, decisions)});
        })
        .catch(() => {});
    };
    load();
    if (!poll) return () => { cancelled = true; };
    const id = setInterval(load, 30000);
    return () => { cancelled = true; clearInterval(id); };
  }, [gamePk, enabled, poll]);
  return enabled && data?.gamePk===gamePk ? data?.feed : null;
}

/**
 * Live current at-bat with pitch-by-pitch data (MLB Stats API).
 * Polls every ~10s while `enabled` is true.
 */
function useLiveAtBat(gamePk, enabled) {
  const [atBat, setAtBat] = useState(null);
  useEffect(() => {
    if (!enabled || !gamePk) {
      setAtBat(null);
      return;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const r = await fetch(`${MLB_API}/${gamePk}/feed/live`);
        const d = await r.json();
        if (cancelled) return;
        const cp = d?.liveData?.plays?.currentPlay;
        if (!cp) {
          setAtBat(null);
          return;
        }
        const matchup = cp.matchup || {};
        const events = Array.isArray(cp.playEvents) ? cp.playEvents : [];
        const pitches = events
          .filter((ev) => ev?.isPitch || ev?.type === "pitch")
          .map((ev) => {
            const pd = ev.pitchData || {};
            const coords = pd.coordinates || {};
            return {
              pitchNumber: ev.pitchNumber ?? null,
              pX: typeof coords.pX === "number" ? coords.pX : null,
              pZ: typeof coords.pZ === "number" ? coords.pZ : null,
              zoneTop: typeof pd.strikeZoneTop === "number" ? pd.strikeZoneTop : null,
              zoneBottom: typeof pd.strikeZoneBottom === "number" ? pd.strikeZoneBottom : null,
              startSpeed: typeof pd.startSpeed === "number" ? pd.startSpeed : null,
              typeCode: ev.details?.type?.code || null,
              typeDesc: ev.details?.type?.description || null,
              callCode: ev.details?.call?.code || null,
              callDesc: ev.details?.call?.description || null,
              isBall: !!ev.details?.isBall,
              isStrike: !!ev.details?.isStrike,
              isInPlay: !!ev.details?.isInPlay,
            };
          });
        setAtBat({
          batter: matchup.batter?.fullName || null,
          pitcher: matchup.pitcher?.fullName || null,
          batSide: matchup.batSide?.code || null,
          pitchHand: matchup.pitchHand?.code || null,
          balls: cp.count?.balls ?? null,
          strikes: cp.count?.strikes ?? null,
          outs: cp.count?.outs ?? null,
          inning: cp.about?.inning ?? null,
          halfInning: cp.about?.halfInning ?? null,
          pitches,
        });
      } catch {
        if (!cancelled) setAtBat(null);
      }
    };
    load();
    const t = setInterval(load, 10000);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, [gamePk, enabled]);
  return atBat;
}

/**
 * Compact strike-zone SVG with pitch locations (pX/pZ in feet, MLB convention).
 * Pitches are colored by outcome: strike (red), ball (blue), in-play (green).
 */
function StrikeZone({ pitches, zoneTop, zoneBottom, batSide }) {
  const W = 130;
  const H = 160;
  // Feet ranges to visualize (a bit beyond the plate on each side)
  const xMin = -1.4;
  const xMax = 1.4;
  const yMin = 0.3;
  const yMax = 4.8;
  const fx = (x) => ((x - xMin) / (xMax - xMin)) * W;
  const fy = (z) => H - ((z - yMin) / (yMax - yMin)) * H;

  const zt = typeof zoneTop === "number" ? zoneTop : 3.4;
  const zb = typeof zoneBottom === "number" ? zoneBottom : 1.5;
  const zoneX1 = fx(-0.83);
  const zoneX2 = fx(0.83);
  const zoneY1 = fy(zt);
  const zoneY2 = fy(zb);

  const pitchColor = (p) => {
    if (p.isInPlay) return "var(--color-positive)";
    if (p.isStrike) return "var(--color-negative)";
    if (p.isBall) return COL.market;
    return "#64748B";
  };

  return (
    <svg
      width={W}
      height={H}
      viewBox={`0 0 ${W} ${H}`}
      style={{ display: "block", flexShrink: 0 }}
      role="img"
      aria-label="Current at-bat strike zone"
    >
      <rect x={0} y={0} width={W} height={H} rx={8} fill={PANEL_BG} stroke={PANEL_BORDER} />

      <line x1={0} y1={fy(0)} x2={W} y2={fy(0)} stroke="rgba(15,23,42,0.18)" strokeWidth={1} />

      <rect
        x={zoneX1}
        y={zoneY1}
        width={zoneX2 - zoneX1}
        height={zoneY2 - zoneY1}
        fill="rgba(15,23,42,0.04)"
        stroke="#0F172A"
        strokeWidth={1.2}
      />
      {[1, 2].map((i) => (
        <line
          key={`v${i}`}
          x1={zoneX1 + ((zoneX2 - zoneX1) * i) / 3}
          y1={zoneY1}
          x2={zoneX1 + ((zoneX2 - zoneX1) * i) / 3}
          y2={zoneY2}
          stroke="rgba(15,23,42,0.18)"
          strokeWidth={0.8}
          strokeDasharray="2 2"
        />
      ))}
      {[1, 2].map((i) => (
        <line
          key={`h${i}`}
          x1={zoneX1}
          y1={zoneY1 + ((zoneY2 - zoneY1) * i) / 3}
          x2={zoneX2}
          y2={zoneY1 + ((zoneY2 - zoneY1) * i) / 3}
          stroke="rgba(15,23,42,0.18)"
          strokeWidth={0.8}
          strokeDasharray="2 2"
        />
      ))}

      {batSide && (
        <text
          x={batSide === "L" ? W - 6 : 6}
          y={H - 6}
          textAnchor={batSide === "L" ? "end" : "start"}
          fontSize={8}
          fontWeight={800}
          fill="rgba(15,23,42,0.5)"
          letterSpacing="0.08em"
        >{batSide}HB
        </text>
      )}

      {pitches.map((p, i) => {
        if (p.pX == null || p.pZ == null) return null;
        const cx = fx(p.pX);
        const cy = fy(p.pZ);
        const isLast = i === pitches.length - 1;
        const c = pitchColor(p);
        return (
          <g key={i}>
            <circle
              cx={cx}
              cy={cy}
              r={isLast ? 8 : 6}
              fill={c}
              fillOpacity={isLast ? 0.9 : 0.55}
              stroke={isLast ? "#0F172A" : "#FFFFFF"}
              strokeWidth={isLast ? 1.5 : 1}
            />
            <text
              x={cx}
              y={cy + 3}
              textAnchor="middle"
              fontSize={isLast ? 9 : 8}
              fontWeight={800}
              fill="#FFFFFF"
            >{p.pitchNumber ?? i + 1}</text>
          </g>
        );
      })}
    </svg>
  );
}

function parseBattersSide(teamBox) {
  const batters = teamBox?.batters || [];
  const players = teamBox?.players || {};
  const rows = [];
  for (const id of batters) {
    const p = players[`ID${id}`];
    if (!p) continue;
    const gb = p.stats?.batting || {};
    const sb = p.seasonStats?.batting || {};
    const pos = p.position?.abbreviation || p.allPositions?.[0]?.position?.abbreviation || "";
    const name = p.person?.fullName || "";
    rows.push({
      id,
      name,
      pos,
      ab: gb.atBats,
      r: gb.runs,
      h: gb.hits,
      hr: gb.homeRuns,
      d: gb.doubles,
      t: gb.triples,
      rbi: gb.rbi,
      bb: gb.baseOnBalls,
      k: gb.strikeOuts,
      avg: sb.avg,
      ops: sb.ops,
    });
  }
  const ts = teamBox?.teamStats?.batting;
  if (ts) {
    rows.push({
      isTotal: true,
      id: "totals",
      name: "Totals",
      pos: "",
      ab: ts.atBats,
      r: ts.runs,
      h: ts.hits,
      rbi: ts.rbi,
      bb: ts.baseOnBalls,
      k: ts.strikeOuts,
      avg: null,
      ops: null,
    });
  }
  return rows;
}

function parsePitchersSide(teamBox) {
  const pitchers = teamBox?.pitchers || [];
  const players = teamBox?.players || {};
  const rows = [];
  for (const id of pitchers) {
    const p = players[`ID${id}`];
    if (!p) continue;
    const gp = p.stats?.pitching || {};
    rows.push({
      id,
      name: p.person?.fullName || "",
      k: Number(gp.strikeOuts ?? 0),
      bb: Number(gp.baseOnBalls ?? 0),
      h: Number(gp.hits ?? 0),
      er: gp.earnedRuns != null ? Number(gp.earnedRuns) : Number(gp.runs ?? 0),
      ip: gp.inningsPitched ?? null,
    });
  }
  return rows;
}

function batterFeedToGameLine(row) {
  if (!row || row.isTotal) return null;
  return formatGameBattingLine({
    atBats: row.ab,
    hits: row.h,
    homeRuns: row.hr,
    doubles: row.d,
    triples: row.t,
    baseOnBalls: row.bb,
    strikeOuts: row.k,
    rbi: row.rbi,
    runs: row.r,
  });
}

function findFeedBatterGameLine(feedBatters, batterName) {
  if (!feedBatters?.length || !batterName) return null;
  const row = feedBatters.find((r) => !r.isTotal && lineupBatterMatches(r.name, batterName));
  return row ? batterFeedToGameLine(row) : null;
}

function findFeedPitcher(feedPitchers, pitcherName, pitcherId) {
  if (!feedPitchers?.length) return null;
  let row = null;
  if (pitcherId != null) {
    row = feedPitchers.find((p) => String(p.id) === String(pitcherId));
  }
  if (!row && pitcherName) {
    row = feedPitchers.find((p) => lineupBatterMatches(p.name, pitcherName));
  }
  return row || null;
}

function findFeedPitcherKs(feedPitchers, pitcherName, pitcherId) {
  const row = findFeedPitcher(feedPitchers, pitcherName, pitcherId);
  if (!row) return null;
  return Number.isFinite(row.k) ? row.k : null;
}

function findFeedPitcherActuals(feedPitchers, pitcherName, pitcherId) {
  const row = findFeedPitcher(feedPitchers, pitcherName, pitcherId);
  if (!row) return null;
  return {
    k: Number.isFinite(row.k) ? row.k : null,
    bb: Number.isFinite(row.bb) ? row.bb : null,
    hits: Number.isFinite(row.h) ? row.h : null,
    er: Number.isFinite(row.er) ? row.er : null,
    ip: parsePitcherIp(row.ip),
  };
}

function parsePitchingDecisions(decisions, awayBox, homeBox) {
  if (!decisions) return null;
  const players = { ...(awayBox?.players || {}), ...(homeBox?.players || {}) };
  const pick = (d) => {
    if (!d?.id) return null;
    const p = players[`ID${d.id}`];
    const ss = p?.seasonStats?.pitching;
    const last = (d.fullName || "").split(" ").pop() || d.fullName;
    return {
      label: last,
      fullName: d.fullName,
      wins: ss?.wins,
      losses: ss?.losses,
      saves: ss?.saves,
      era: ss?.era != null ? Number(ss.era).toFixed(2) : null,
    };
  };
  return {
    win: pick(decisions.winner),
    loss: pick(decisions.loser),
    save: decisions.save ? pick(decisions.save) : null,
  };
}

function parseGameFeed(linescore, box, decisions) {
  if (!box?.teams) return null;
  const innArr = linescore?.innings || [];
  const innings = innArr.map((inn) => ({
    num: inn.num,
    away: inn.away?.runs,
    home: inn.home?.runs,
  }));
  const awayBox = box.teams.away;
  const homeBox = box.teams.home;
  const rhe = {
    away: {
      r: linescore?.teams?.away?.runs,
      h: linescore?.teams?.away?.hits,
      e: linescore?.teams?.away?.errors,
    },
    home: {
      r: linescore?.teams?.home?.runs,
      h: linescore?.teams?.home?.hits,
      e: linescore?.teams?.home?.errors,
    },
  };
  return {
    innings,
    rhe,
    awayBatters: parseBattersSide(awayBox),
    homeBatters: parseBattersSide(homeBox),
    awayPitchers: parsePitchersSide(awayBox),
    homePitchers: parsePitchersSide(homeBox),
    pitching: parsePitchingDecisions(decisions, awayBox, homeBox),
  };
}

function homePlateUmpireFromBox(box) {
  const lists = [box?.officials, box?.gameData?.officials].filter(Boolean);
  for (const officials of lists) {
    if (!Array.isArray(officials)) continue;
    for (const o of officials) {
      const typ = o?.officialType ?? o?.official?.officialType;
      const name = o?.official?.fullName ?? o?.official?.name ?? o?.name;
      if (name && (typ === "Home Plate" || typ === "Home plate")) return String(name);
    }
  }
  return null;
}

function useGameEnrichment(gameIds, seasonYear, refreshKey = 0, slateDate = null) {
  const [data, setData] = useState({});

  useEffect(() => {
    if (!gameIds.length) return;
    let cancelled = false;

    const range = slateDate && slateDate <= pacificTodayStr()
      ? `type=[byDateRange],startDate=${seasonYear}-01-01,endDate=${shiftDay(slateDate,-1)},gameType=[R]`
      : `type=[season],season=[${seasonYear}]`;
    async function fetchProbablePitchersByGame(dateStr) {
      if (!dateStr) return {};
      const url = `${MLB_SCHEDULE}?sportId=1&date=${dateStr}&gameTypes=R&hydrate=probablePitcher`;
      try {
        const r = await fetch(url);
        if (!r.ok) return {};
        const j = await r.json();
        const out = {};
        for (const d of j.dates || []) {
          for (const g of d.games || []) {
            const pk = g.gamePk;
            if (!pk) continue;
            out[pk] = {
              away: g.teams?.away?.probablePitcher || null,
              home: g.teams?.home?.probablePitcher || null,
            };
          }
        }
        return out;
      } catch {
        return {};
      }
    }

    async function fetchBox(pk) {
      const r = await fetch(`${MLB_BOX}/${pk}/boxscore?hydrate=officials`);
      if (!r.ok) return null;
      return r.json();
    }

    function venueNameFromBox(box) {
      if (!box) return null;
      return (
        box.venues?.[0]?.name
        || box.gameData?.venue?.name
        || box.gameData?.venues?.[0]?.name
        || null
      );
    }

    /** MLB battingOrder: e.g. 100=slot1, 301=slot3 1st sub (same slot stacked in UI) */
    function slotSeqFromBattingOrder(bo) {
      if (bo == null || bo === "") return null;
      const n = parseInt(String(bo), 10);
      if (!Number.isFinite(n)) return null;
      const slot = Math.floor(n / 100);
      const seq = n % 100;
      if (slot < 1 || slot > 9) return null;
      return { slot, seq };
    }

    function parseLineup(side, box) {
      const t = box?.teams?.[side];
      if (!t) return { lineup: [], spId: null, spName: null, spStatus: null };
      const batters = t.batters || [];
      const players = t.players || {};
      const rows = [];
      for (const id of batters) {
        const key = `ID${id}`;
        const pl = players[key];
        if (!pl) continue;
        const ss = slotSeqFromBattingOrder(pl.battingOrder);
        if (!ss) continue;
        const bat = pl?.stats?.batting;
        const gameLine = formatGameBattingLine(bat);
        rows.push({
          id,
          name: pl?.person?.fullName || `#${id}`,
          gameLine,
          battingOrder: pl.battingOrder,
          slot: ss.slot,
          seq: ss.seq,
        });
      }
      const bySlot = Array.from({ length: 9 }, () => []);
      for (const r of rows) {
        bySlot[r.slot - 1].push(r);
      }
      for (const arr of bySlot) {
        arr.sort((a, b) => a.seq - b.seq);
      }
      const lineup = bySlot.map((arr, i) => ({
        order: i + 1,
        entries: arr.map((r) => ({
          id: r.id,
          name: r.name,
          gameLine: r.gameLine,
          isSub: r.seq > 0,
        })),
      }));
      const pitchers = t.pitchers || [];
      const spId = pitchers[0] ?? null;
      let spName = null;
      if (spId) {
        const pk = `ID${spId}`;
        spName = players[pk]?.person?.fullName || null;
      }
      return { lineup, spId, spName, spStatus: spId ? "confirmed" : null };
    }

    function resolveStarter(parsedSide, probableSide) {
      if (parsedSide.spId) {
        return {
          ...parsedSide,
          spStatus: "confirmed",
        };
      }
      const prob = probableSide;
      if (prob?.id) {
        return {
          ...parsedSide,
          spId: prob.id,
          spName: prob.fullName || parsedSide.spName,
          spStatus: "probable",
        };
      }
      return { ...parsedSide, spStatus: null };
    }

    async function fetchHitterAvgs(personIds) {
      const ids = [...new Set(personIds.filter(Boolean))];
      if (!ids.length) return {};
      const out = {};
      for (let i = 0; i < ids.length; i += 40) {
        const chunk = ids.slice(i, i + 40);
        const url = `${MLB_PEOPLE}?personIds=${chunk.join(",")}&hydrate=stats(group=[hitting],${range},sportId=1)`;
        const r = await fetch(url);
        if (!r.ok) continue;
        const j = await r.json();
        for (const p of j.people || []) {
          const splits = p.stats?.[0]?.splits || [];
          const st = splits[0]?.stat;
          if (st?.avg != null) {
            const a = Number(st.avg);
            out[p.id] = Number.isFinite(a) ? a.toFixed(3).replace(/^0/, "") : "—";
          }
        }
      }
      return out;
    }

    async function fetchPitcherLine(personIds) {
      const ids = [...new Set(personIds.filter(Boolean))];
      if (!ids.length) return {};
      const url = `${MLB_PEOPLE}?personIds=${ids.join(",")}&hydrate=stats(group=[pitching],${range},sportId=1)`;
      const r = await fetch(url);
      if (!r.ok) return {};
      const j = await r.json();
      const out = {};
      for (const p of j.people || []) {
        const pid = p.id;
        const splits = p.stats?.[0]?.splits || [];
        const st = splits[0]?.stat;
        const hand = {L:"LHP",R:"RHP",S:"SHP"}[p.pitchHand?.code];
        if (hand) out[pid]={hand};
        if (st) {
          // Baseball IP notation counts outs after the decimal.
          const [whole,outs=0] = String(st.inningsPitched??0).split(".").map(Number);
          const ip = whole + outs/3;
          const k = Number(st.strikeOuts) || 0;
          const k9 = ip > 0 ? ((k / ip) * 9).toFixed(1) : "—";
          out[pid] = {
            hand, era: displayNum(st.era,2),
            whip: displayNum(st.whip,2),
            k9: st.strikeOuts==null?null:k9,
            bb9: ip>0 && st.baseOnBalls!=null ? displayNum(9*Number(st.baseOnBalls)/ip) : null,
            innings: st.inningsPitched,
            record: st.wins!=null && st.losses!=null ? st.wins+"–"+st.losses : null,
            gs: st.gamesStarted ?? st.gamesPlayed ?? "—",
            wins: st.wins != null ? Number(st.wins) : null,
            losses: st.losses != null ? Number(st.losses) : null,
          };
        }
      }
      return out;
    }

    (async () => {
      const probableByPk = await fetchProbablePitchersByGame(slateDate);
      if (cancelled) return;
      const chunks = [];
      for (let i = 0; i < gameIds.length; i += 4) {
        chunks.push(gameIds.slice(i, i + 4));
      }
      const boxByPk = {};
      for (const chunk of chunks) {
        await Promise.all(
          chunk.map(async pk => {
            const box = await fetchBox(pk);
            if (box && !cancelled) boxByPk[pk] = box;
          })
        );
      }
      if (cancelled) return;
      const spIds = [];
      const batterIds = [];
      const parsed = {};
      for (const pk of gameIds) {
        const box = boxByPk[pk];
        const prob = probableByPk[pk];
        if (!box && !prob) continue;
        const awayRaw = box ? parseLineup("away", box) : { lineup: [], spId: null, spName: null, spStatus: null };
        const homeRaw = box ? parseLineup("home", box) : { lineup: [], spId: null, spName: null, spStatus: null };
        const away = resolveStarter(awayRaw, prob?.away);
        const home = resolveStarter(homeRaw, prob?.home);
        if (away.spId) spIds.push(away.spId);
        if (home.spId) spIds.push(home.spId);
        for (const slot of away.lineup) {
          for (const e of slot.entries || []) batterIds.push(e.id);
        }
        for (const slot of home.lineup) {
          for (const e of slot.entries || []) batterIds.push(e.id);
        }
        parsed[pk] = {
          away,
          home,
          venueName: box ? venueNameFromBox(box) : null,
          umpireName: box ? homePlateUmpireFromBox(box) : null,
        };
      }
      const [pStats, avgs] = await Promise.all([
        fetchPitcherLine(spIds),
        fetchHitterAvgs(batterIds),
      ]);
      if (cancelled) return;
      for (const pk of Object.keys(parsed)) {
        const a = parsed[pk].away;
        const h = parsed[pk].home;
        const vnu = parsed[pk].venueName;
        const ump = parsed[pk].umpireName;
        parsed[pk] = {
          venueName: vnu,
          umpireName: ump,
          away: {
            ...a,
            stats: a.spId ? pStats[a.spId] : null,
            lineup: a.lineup.map(slot => ({
              ...slot,
              entries: slot.entries.map(en => ({ ...en, avg: avgs[en.id] ?? null })),
            })),
          },
          home: {
            ...h,
            stats: h.spId ? pStats[h.spId] : null,
            lineup: h.lineup.map(slot => ({
              ...slot,
              entries: slot.entries.map(en => ({ ...en, avg: avgs[en.id] ?? null })),
            })),
          },
        };
      }
      setData(parsed);
    })();

    return () => { cancelled = true; };
  // eslint-disable-next-line react-hooks/exhaustive-deps -- stable when id list or season changes
  }, [gameIds.join(","), seasonYear, refreshKey, slateDate]);

  return data;
}

/** Actual total equals betting line (integer lines; .5 lines rarely push). */
function isTotalsPush(totalRuns, line) {
  const t = Number(totalRuns);
  const L = Number(line);
  if (!Number.isFinite(t) || !Number.isFinite(L)) return false;
  return Math.abs(t - L) < 0.001;
}

/** Finished game: 'hit' | 'miss' | 'push' (market push: show dash, exclude from hit/miss) | null */
function gradeOuResult(ouRec, totalRuns, line) {
  if (ouRec == null || line == null || totalRuns == null) return null;
  const r = String(ouRec).toLowerCase();
  if (r === "push") return null;
  const t = Number(totalRuns);
  const L = Number(line);
  if (!Number.isFinite(t) || !Number.isFinite(L)) return null;
  const linePush = isTotalsPush(t, L);
  if (r === "over") {
    if (linePush) return "push";
    return t > L ? "hit" : "miss";
  }
  if (r === "under") {
    if (linePush) return "push";
    return t < L ? "hit" : "miss";
  }
  return null;
}

const LINEUP_CELL_FS = 12;

function LineupTableHalf({ slots, teamTitle, fullTeam = null, theme = null, showScorecardBatting, atBatName = null, compactRows = false, maxSlots = null }) {
  const cellFs = compactRows ? 10 : LINEUP_CELL_FS;
  const padY = compactRows ? 3 : 5;
  const displaySlots = maxSlots != null && maxSlots > 0 ? (slots || []).slice(0, maxSlots) : (slots || []);
  const th = theme || { primary: COL.model, soft: COL.cardInner, stroke: COL.border, onPrimary: "#FFFFFF" };
  const accent = th.primary;
  const onHeader = th.onPrimary || "#FFFFFF";
  const cellBorder = "rgba(15, 23, 42, 0.075)";
  const useThemedCard = !!(fullTeam && theme);
  const rowBd = useThemedCard ? cellBorder : COL.border;

  const inner = (
    <table
      style={{
        width: "100%",
        borderCollapse: "collapse",
        tableLayout: "fixed",
        fontSize: cellFs,
      }}
    >
      <colgroup>
        <col style={{ width: 22 }} />
        <col />
        <col style={{ width: "40%" }} />
      </colgroup>
      <thead>
        <tr>
          <th
            colSpan={3}
            style={useThemedCard ? {
              textAlign: "left",
              fontSize: 11,
              fontWeight: 800,
              color: onHeader,
              padding: "11px 12px",
              background: `linear-gradient(135deg, ${accent} 0%, ${accent}CC 100%)`,
              borderBottom: `1px solid ${th.stroke}`,
            } : {
              textAlign: "left",
              fontSize: 11,
              fontWeight: 700,
              color: COL.textSecondary,
              padding: "0 0 8px",
              borderBottom: `1px solid ${COL.border}`,
            }}
          >
            {useThemedCard ? (
              <div style={{ display: "flex", alignItems: "center", gap: 10, minWidth: 0 }}>
                <Logo team={fullTeam} size={26} />
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", letterSpacing: "0.02em" }}>
                  {fullTeam}
                </span>
              </div>
            ) : (
              teamTitle
            )}
          </th>
        </tr>
      </thead>
      <tbody style={useThemedCard ? { background: th.soft } : undefined}>
        {displaySlots.flatMap((slot) => {
          const entries = slot.entries || [];
          if (!entries.length) {
            return [(
              <tr key={`empty-${slot.order}`}>
                <td style={{ color: COL.textMuted, fontVariantNumeric: "tabular-nums", verticalAlign: "top", padding: `${padY}px 6px ${padY}px 0`, borderBottom: `1px solid ${rowBd}`, fontSize: cellFs }}>{slot.order}</td>
                <td style={{ color: COL.textMuted, verticalAlign: "top", padding: `${padY}px 8px ${padY}px 0`, borderBottom: `1px solid ${rowBd}`, fontSize: cellFs }}>—</td>
                <td style={{ color: COL.textMuted, borderBottom: `1px solid ${rowBd}`, fontSize: cellFs }}>—</td>
              </tr>
            )];
          }
          const rs = entries.length;
          return entries.map((row, ei) => {
            const cell = showScorecardBatting && row.gameLine
              ? row.gameLine
              : (row.avg != null ? row.avg : "—");
            const sub = row.isSub;
            const statColor = showScorecardBatting && row.gameLine ? COL.model : (useThemedCard && row.avg != null && row.avg !== "—" ? accent : COL.textSecondary);
            return (
              <tr key={`${slot.order}-${row.id}-${ei}`}>
                {ei === 0 && (
                  <td
                    rowSpan={rs}
                    style={{
                      color: COL.textMuted,
                      fontVariantNumeric: "tabular-nums",
                      verticalAlign: "top",
                      padding: `${padY}px 6px ${padY}px 0`,
                      borderBottom: `1px solid ${rowBd}`,
                      fontSize: cellFs,
                    }}
                  >
                    {slot.order}
                  </td>
                )}
                <td
                  style={{
                    color: COL.text,
                    fontWeight: sub ? 500 : 600,
                    verticalAlign: "top",
                    padding: sub ? `${Math.max(2, padY - 1)}px 8px ${Math.max(2, padY - 1)}px 10px` : `${padY}px 8px ${padY}px 0`,
                    borderBottom: `1px solid ${rowBd}`,
                    fontSize: cellFs,
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {sub ? <span style={{ color: COL.textMuted, marginRight: 5, fontWeight: 600 }}>↳</span> : null}
                  {atBatName && lineupBatterMatches(row.name, atBatName) ? (
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 3, maxWidth: "100%" }}>
                      <BatIcon size={compactRows ? 12 : 13} />
                      <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{row.name}</span>
                    </span>
                  ) : (
                    row.name
                  )}
                </td>
                <td
                  style={{
                    color: statColor,
                    fontVariantNumeric: "tabular-nums",
                    textAlign: "right",
                    verticalAlign: "top",
                    padding: sub ? `${Math.max(2, padY - 1)}px 0` : `${padY}px 0`,
                    borderBottom: `1px solid ${rowBd}`,
                    lineHeight: 1.35,
                    whiteSpace: "normal",
                    wordBreak: "break-word",
                    fontSize: cellFs,
                  }}
                >
                  {cell}
                </td>
              </tr>
            );
          });
        })}
      </tbody>
    </table>
  );

  if (!useThemedCard) return inner;

  return (
    <div style={{
      borderRadius: 12,
      overflow: "hidden",
      border: `1px solid ${th.stroke}`,
      boxShadow: "0 2px 10px rgba(15, 23, 42, 0.08)",
      background: CSS_CARD,
    }}
    >
      <div style={{ overflowX: "auto", WebkitOverflowScrolling: "touch" }}>
        {inner}
      </div>
    </div>
  );
}

function RecResultMark({ ok }) {
  if (ok === null || ok === undefined) return null;
  return (
    <span
      aria-label={ok ? "Recommendation hit" : "Recommendation missed"}
      style={{ fontSize: 14, fontWeight: 800, color: ok ? COL.positive : COL.negative, lineHeight: 1, marginLeft: 2 }}
    >
      {ok ? "✓" : "✗"}
    </span>
  );
}

/** O/U: push on actual total = line → muted dash, not ✗ */
function OuRecommendationMark({ result }) {
  if (result == null) return null;
  if (result === "push") {
    return (
      <span aria-label="Push" style={{ fontSize: 14, fontWeight: 600, color: COL.textMuted, lineHeight: 1, marginLeft: 2 }}>
        —
      </span>
    );
  }
  return <RecResultMark ok={result === "hit"} />;
}

function PitcherLastStartsTable({ loading, rows }) {
  if (loading) {
    return <div style={{ fontSize: 12, color: COL.textMuted, marginTop: 8 }}>Loading last starts…</div>;
  }
  if (!rows?.length) {
    return <div style={{ fontSize: 12, color: COL.textMuted, marginTop: 8 }}>No recent starts available</div>;
  }
  return (
    <div style={{ overflowX: "auto", marginTop: 8, WebkitOverflowScrolling: "touch" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11, fontFamily: PITCHER_MONO }}>
        <thead>
          <tr style={{ color: COL.textMuted, textAlign: "left" }}>
            <th style={{ padding: "4px 8px 6px 0", fontWeight: 700 }}>Date</th>
            <th style={{ padding: "4px 8px", fontWeight: 700 }}>Opp</th>
            <th style={{ padding: "4px 6px", fontWeight: 700 }}>IP</th>
            <th style={{ padding: "4px 6px", fontWeight: 700 }}>ER</th>
            <th style={{ padding: "4px 6px", fontWeight: 700 }}>H</th>
            <th style={{ padding: "4px 6px", fontWeight: 700 }}>BB</th>
            <th style={{ padding: "4px 6px", fontWeight: 700 }}>SO</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={`${r.date}-${i}`} style={{ borderTop: `1px solid ${COL.border}` }}>
              <td style={{ padding: "7px 8px 7px 0", color: COL.textSecondary, whiteSpace: "nowrap" }}>{r.date}</td>
              <td style={{ padding: "7px 8px", color: COL.text, maxWidth: 140 }}>
                {r.isHome ? "vs" : "@"}{" "}
                {teamAbbr(r.opponent)}
              </td>
              <td style={{ padding: "7px 6px", color: COL.text, fontVariantNumeric: "tabular-nums" }}>{r.ip ?? "—"}</td>
              <td style={{ padding: "7px 6px", color: COL.text, fontVariantNumeric: "tabular-nums" }}>{r.er != null ? r.er : "—"}</td>
              <td style={{ padding: "7px 6px", color: COL.text, fontVariantNumeric: "tabular-nums" }}>{r.h != null ? r.h : "—"}</td>
              <td style={{ padding: "7px 6px", color: COL.text, fontVariantNumeric: "tabular-nums" }}>{r.bb != null ? r.bb : "—"}</td>
              <td style={{ padding: "7px 6px", color: COL.text, fontVariantNumeric: "tabular-nums" }}>{r.so != null ? r.so : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const DETAIL_NAV = [
  ["overview","Overview"],["pitching","Pitching"],["lineup","Lineups"],
  ["props","Player props"],["last10","Last 10"],["weather","Conditions"],["moneyline","Odds & totals"]
];

function MatchupOverview({row,feed,standings,venue,onBack,cutoff}) {
  const {g,teams,status,state}=row;
  const score=state==="live" || state==="completed";
  const meta=[formatGameDateLong(g.first_pitch_utc),venue, state!=="upcoming" && formatFirstPitchET(g.first_pitch_utc)].filter(Boolean);
  const colors = teams.map(t=>TEAM_BADGE_COLORS[t.name]);
  const contrast = colors.every(Boolean) && Math.abs(hexLuminance(colors[0])-hexLuminance(colors[1]))>.32;
  const team=t=>{
    const s=standings?.[t.side];
    return <div className="gm-club" style={{"--club":TEAM_BADGE_COLORS[t.name]}} data-won={row.actual!=null && t.score>row.actual/2}>
      <Logo team={t.name} size={60}/>
      <strong>{t.name}</strong>
      <small>{[t.record,s?.divisionLabel].filter(Boolean).join(" · ")}</small>
      {s && <small>{s.rg} R/G · {s.rag} RA/G</small>}
    </div>;
  };
  return <section id="detail-section-overview">
    <div className="gm-meta"><button onClick={onBack}>← All games</button><span>{meta.join(" · ")}</span></div>
    <div className="hc-panel gm-hero">
      <div className="gm-versus">
        {team(teams[0])}
        <div className="gm-center"><span data-state={state}>{status}</span>
          <strong>{score ? <>{teams.map((t,i)=><Fragment key={t.side}>{i===1 && <span className="gm-dash">–</span>}<span className={row.actual!=null && t.score<teams[1-i].score?"gm-loser":""}>{t.score??"—"}</span></Fragment>)}</> : "at"}</strong>
          {state==="upcoming" && [1,true,"true"].includes(g.lineup_pending) && <small>Lineup pending</small>}
        </div>
        {team(teams[1])}
      </div>
      <div className="gm-prob">
        <div><b>{pctText(teams[0].model)}</b>Pregame win probability<b>{pctText(teams[1].model)}</b></div>
        {teams.every(t=>t.model!=null) && <div className="gm-bar">{teams.map(t=><i key={t.side} style={{flex:t.model,backgroundColor:contrast?TEAM_BADGE_COLORS[t.name]:undefined}}/>)}</div>}
        <div><b>{displayNum(teams[0].runs,2)}</b>Projected runs<b>{displayNum(teams[1].runs,2)}</b></div>
      </div>
      {score && feed?.innings?.length>0 && <div className="gm-scroll">
        <table aria-label="Inning scores"><thead><tr><th>Team</th>{feed.innings.map(i=><th key={i.num}>{i.num}</th>)}<th>R</th><th>H</th><th>E</th></tr></thead>
          <tbody>{teams.map(t=><tr key={t.side}><th>{teamAbbr(t.name)}</th>
            {feed.innings.map(i=><td key={i.num}>{i[t.side]??"–"}</td>)}
            <td><b>{t.score??"—"}</b></td><td>{feed.rhe?.[t.side]?.h??"—"}</td><td>{feed.rhe?.[t.side]?.e??"—"}</td></tr>)}</tbody>
        </table>
      </div>}
      {feed?.pitching && <div className="gm-decisions">{["win","loss","save"].map(k=>{
        const p=feed.pitching[k];
        return p && <span key={k}><b>{k}</b> {p.label} {p.era!=null && " · "+p.era+" ERA"}</span>;
      })}</div>}
    </div>
    <p className="gm-note">Pregame statistics through {new Date(shiftDay(cutoff,-1)+"T12:00:00Z").toLocaleDateString("en-US",{dateStyle:"long",timeZone:"UTC"})}
      {snapshotDay(g) && <span> · Moneyline snapshot {
      new Date(g.prediction_as_of).toLocaleString("en-US",{timeZone:"America/Los_Angeles",timeZoneName:"short"})}</span>}
      {snapshotDay(g) && Date.parse(g.prediction_as_of)>=Date.parse(g.first_pitch_utc) && " · Recorded at or after scheduled first pitch"}</p>
  </section>;
}

function Grade({value}) {
  if (!value) return null;
  return <b className="gm-grade" data-grade={value}>
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
      <path d={{hit:"M2 8l4 4 8-8",miss:"M4 4l8 8M4 12l8-8",push:"M3 6h10M3 10h10"}[value]}/>
    </svg>{{hit:"Hit",miss:"Miss",push:"Push"}[value]}
  </b>;
}

function FinalReview({row,compact}) {
  const [a,b]=row.teams;
  const leader=key=>a[key]==null || b[key]==null ? "—" :
    a[key]===b[key] ? (key==="score"?"Tie":"Even") : teamAbbr(a[key]>b[key]?a.name:b.name);
  const Wrapper=compact?"details":"section";
  return <Wrapper className="gm-review hc-panel">
    {compact?<summary>Pregame vs. final · {displayNum(row.total,2)} vs. {row.actual} runs</summary>:<h3>Pregame vs. final</h3>}
    <table><thead><tr><th>Metric</th><th>Pregame</th><th>Final</th></tr></thead>
      <tbody>
        {row.teams.map(t=><tr key={t.side}><th>{teamAbbr(t.name)} runs</th><td>{displayNum(t.runs,2)}</td><td>{t.score}</td></tr>)}
        <tr><th>Total runs</th><td>{displayNum(row.total,2)}</td><td>{row.actual}</td></tr>
        <tr><th>Winner</th><td>{leader("model")}</td><td>{leader("score")}</td></tr>
        {row.signal && <tr><th>Totals signal</th><td>{row.signal} {displayNum(row.line)}</td><td><Grade value={row.outcome}/></td></tr>}
      </tbody>
    </table>
  </Wrapper>;
}

function Comparison({row,metrics,head}) {
  return <div className="hc-panel gm-compare"><table><thead><tr>
    <th>{head(row.teams[0])}</th><th>Metric</th><th>{head(row.teams[1])}</th>
  </tr></thead><tbody>{metrics.map(([label,fn,dir])=>{
    const values=row.teams.map(fn);
    const valid=dir && values.every(v=>gameNum(v)!=null);
    const cell=i=><td data-best={valid && dir*values[i]>dir*values[1-i]}>
      {values[i]??"—"}
      {valid && <span aria-hidden="true" className="gm-meter"><i style={{backgroundColor:TEAM_BADGE_COLORS[row.teams[i].name],
        width:100*(dir<0 ? 1/(1+Number(values[i])) : Number(values[i])) /
          (dir<0 ? 1/(1+Math.min(...values)) : Math.max(...values,0.01))+"%"}}/></span>}
    </td>;
    return <tr key={label}>{cell(0)}<th>{label}</th>{cell(1)}</tr>;
  })}</tbody></table></div>;
}

function MarketComparison({row}) {
  const {g}=row;
  const price=v=>gameNum(v)==null?"—":fmt(v);
  return <>
    <Comparison row={row} head={t=>teamAbbr(t.name)} metrics={[
      ["Model win",t=>pctText(t.model)],["Market win",t=>pctText(t.market)],
      ["Edge (pp)",t=>signedText(t.edge)],["Morning",t=>price(g["morning_"+t.side+"_price"])],
      ["Closing",t=>price(g["closing_"+t.side+"_price"])]
    ]}/>
    <div className="gm-totals hc-panel">{["Total","Line","Gap","Signal","Actual","Outcome"].map(k=>
      <div key={k}><small>{k==="Total"?"Projection":k==="Line"?"Morning line":k}</small>
        <b data-grade={k==="Outcome"?row.outcome:undefined}>{boardCell(row,k,"Results")}</b></div>)}</div>
  </>;
}

const BATTER_H = { fontSize: 9, fontWeight: 700, color: COL.textMuted, textTransform: "uppercase", padding: "6px 4px", textAlign: "center" };
const BATTER_CELL = { fontSize: 11, padding: "5px 4px", textAlign: "center", fontVariantNumeric: "tabular-nums" };

/** Drop pitcher-only batting rows; keep team totals. */
function filterBattersOnly(rows) {
  if (!rows?.length) return [];
  return rows.filter((r) => r.isTotal || String(r.pos || "").toUpperCase() !== "P");
}

function BattersBoxGrid({ awayAbbr, homeAbbr, awayRows, homeRows, themeAway, themeHome, awayTeamName, homeTeamName }) {
  const cols = [
    { key: "ab", label: "AB" },
    { key: "r", label: "R" },
    { key: "h", label: "H" },
    { key: "rbi", label: "RBI" },
    { key: "bb", label: "BB" },
    { key: "k", label: "K" },
    { key: "avg", label: "AVG" },
    { key: "ops", label: "OPS" },
  ];
  const awayF = filterBattersOnly(awayRows);
  const homeF = filterBattersOnly(homeRows);

  const renderTable = (abbr, teamName, rows, theme) => {
    const th = theme || { primary: COL.border, soft: COL.cardInner, stroke: COL.border, onPrimary: "#FFFFFF" };
    return (
      <div style={{
        minWidth: 0,
        overflowX: "auto",
        borderRadius: 12,
        border: `1px solid ${COL.border}`,
        background: COL.card,
        boxShadow: `0 4px 16px rgba(15,23,42,0.07), 0 0 0 1px ${th.stroke}`,
        overflowY: "hidden",
      }}
      >
        <div style={{ height: 4, background: th.primary }} />
        <div style={{
          padding: "12px 14px",
          background: `linear-gradient(135deg, ${th.soft} 0%, ${CSS_CARD} 100%)`,
          display: "flex",
          alignItems: "center",
          gap: 10,
          borderBottom: `1px solid ${COL.border}`,
        }}
        >
          {teamName ? <Logo team={teamName} size={24} /> : null}
          <div style={{ display: "flex", flexDirection: "column", lineHeight: 1.1 }}>
            <span style={{
              fontSize: 10,
              fontWeight: 800,
              color: COL.textMuted,
              letterSpacing: "0.08em",
            }}
            >BATTERS
            </span>
            <span style={{
              fontSize: 14,
              fontWeight: 800,
              color: COL.text,
              letterSpacing: "-0.01em",
              marginTop: 2,
            }}
            >
              {teamName || abbr}
            </span>
          </div>
          <span style={{
            marginLeft: "auto",
            fontSize: 10,
            fontWeight: 900,
            color: th.onPrimary,
            background: th.primary,
            padding: "3px 10px",
            borderRadius: 999,
            letterSpacing: "0.08em",
            boxShadow: `0 1px 3px ${th.stroke}`,
          }}
          >{abbr}</span>
        </div>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
          <thead>
            <tr style={{ background: th.soft, borderBottom: `2px solid ${th.primary}` }}>
              <th style={{
                ...BATTER_H,
                textAlign: "left",
                minWidth: 140,
                color: CSS_TEXT,
                letterSpacing: "0.06em",
              }}
              >Player</th>
              {cols.map((c) => (
                <th
                  key={c.key}
                  style={{
                    ...BATTER_H,
                    color: CSS_TEXT,
                    letterSpacing: "0.06em",
                  }}
                >{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, ri) => {
              const isTotal = !!row.isTotal;
              return (
                <tr
                  key={row.id || row.name}
                  style={{
                    borderBottom: isTotal ? `2px solid ${th.primary}` : `1px solid ${COL.border}`,
                    background: isTotal
                      ? `${th.soft}`
                      : ri % 2 === 1
                        ? CSS_CARD_ALT
                        : CSS_CARD,
                  }}
                >
                  <td style={{
                    ...BATTER_CELL,
                    textAlign: "left",
                    fontWeight: isTotal ? 900 : 700,
                    color: COL.text,
                    whiteSpace: "nowrap",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    maxWidth: 200,
                    borderLeft: isTotal ? `3px solid ${th.primary}` : "3px solid transparent",
                    paddingLeft: 12,
                  }}
                  >
                    {row.pos ? (
                      <>
                        {row.name}
                        <span style={{
                          marginLeft: 6,
                          fontSize: 9,
                          fontWeight: 800,
                          color: COL.text,
                          background: th.soft,
                          border: `1px solid ${th.stroke}`,
                          padding: "1px 5px",
                          borderRadius: 4,
                          letterSpacing: "0.04em",
                        }}
                        >{row.pos}</span>
                      </>
                    ) : row.name}
                  </td>
                  {cols.map((c) => (
                    <td
                      key={c.key}
                      style={{
                        ...BATTER_CELL,
                        fontWeight: isTotal ? 900 : 500,
                        color: isTotal ? COL.text : COL.textSecondary,
                        fontVariantNumeric: "tabular-nums",
                      }}
                    >
                      {row[c.key] != null && row[c.key] !== "" ? row[c.key] : "—"}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%,320px), 1fr))", gap: 20 }}>
      {renderTable(awayAbbr, awayTeamName, awayF, themeAway)}
      {renderTable(homeAbbr, homeTeamName, homeF, themeHome)}
    </div>
  );
}

const TAB_ACCENT = COL.model;

function formatShortGameDate(isoDate) {
  if (!isoDate || !/^\d{4}-\d{2}-\d{2}$/.test(isoDate)) return isoDate || "—";
  const d = new Date(`${isoDate}T12:00:00`);
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

function TeamRecentFormColumn({ teamName, seasonYear, excludeGamePk, cutoff, theme }) {
  const rows = useTeamRecentForm(teamName, seasonYear, excludeGamePk, cutoff);
  const th = theme ?? getTeamTheme(teamName);

  const wins = rows ? rows.filter((r) => r.result === "W").length : 0;
  const losses = rows ? rows.filter((r) => r.result === "L").length : 0;

  return (
    <div style={{
      borderRadius: 12,
      border: `1px solid ${COL.border}`,
      background: COL.card,
      boxShadow: `0 4px 16px rgba(15,23,42,0.07), 0 0 0 1px ${th.stroke}`,
      minWidth: 0,
      overflow: "hidden",
    }}
    >
      <div style={{ height: 4, background: th.primary }} />
      <div style={{
        padding: "12px 14px",
        background: `linear-gradient(135deg, ${th.soft} 0%, ${CSS_CARD} 100%)`,
        display: "flex",
        alignItems: "center",
        gap: 10,
        borderBottom: `1px solid ${COL.border}`,
      }}
      >
        <Logo team={teamName} size={26} />
        <div style={{ display: "flex", flexDirection: "column", lineHeight: 1.1, minWidth: 0, flex: 1 }}>
          <span style={{ fontSize: 10, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em" }}>LAST 10</span>
          <span style={{
            fontSize: 14,
            fontWeight: 800,
            color: COL.text,
            letterSpacing: "-0.01em",
            marginTop: 2,
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
          >{teamName}</span>
        </div>
        {rows && rows.length > 0 && (
          <span style={{
            fontSize: 11,
            fontWeight: 900,
            color: th.onPrimary,
            background: th.primary,
            padding: "4px 10px",
            borderRadius: 999,
            letterSpacing: "0.04em",
            fontVariantNumeric: "tabular-nums",
            boxShadow: `0 1px 3px ${th.stroke}`,
          }}
          >{wins}-{losses}</span>
        )}
      </div>

      {rows === null && (
        <div style={{ padding: "14px 16px", fontSize: 12, color: COL.textMuted }}>Loading…</div>
      )}
      {rows && rows.length === 0 && (
        <div style={{ padding: "14px 16px", fontSize: 12, color: COL.textMuted }}>No recent final games found.</div>
      )}
      {rows && rows.length > 0 && (
        <div>
          {rows.map((gr, i) => {
            const isW = gr.result === "W";
            const isL = gr.result === "L";
            const resultColor = isW ? COL.positive : isL ? COL.negative : COL.textMuted;
            const resultBg = isW ? "rgba(22,163,74,0.12)" : isL ? "rgba(220,38,38,0.1)" : "rgba(15,23,42,0.06)";
            const resultBorder = isW ? "rgba(22,163,74,0.35)" : isL ? "rgba(220,38,38,0.32)" : "rgba(15,23,42,0.15)";
            return (
              <div
                key={gr.gamePk}
                style={{
                  display: "grid",
                  gridTemplateColumns: "76px 1fr auto auto",
                  alignItems: "center",
                  gap: 10,
                  fontSize: 12,
                  padding: "10px 14px",
                  background: i % 2 === 1 ? CSS_CARD_ALT : CSS_CARD,
                  borderTop: i === 0 ? "none" : `1px solid ${COL.border}`,
                }}
              >
                <span style={{
                  color: COL.textSecondary,
                  fontWeight: 700,
                  fontSize: 11,
                  letterSpacing: "0.02em",
                }}
                >{formatShortGameDate(gr.date)}</span>
                <span style={{
                  color: COL.text,
                  fontWeight: 700,
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
                >
                  <span style={{ color: COL.textMuted, fontWeight: 600, marginRight: 4 }}>vs</span>
                  {gr.oppAbbr || "—"}
                </span>
                <span style={{
                  fontSize: 11,
                  fontWeight: 900,
                  color: resultColor,
                  background: resultBg,
                  border: `1px solid ${resultBorder}`,
                  padding: "2px 8px",
                  borderRadius: 6,
                  minWidth: 22,
                  textAlign: "center",
                  letterSpacing: "0.04em",
                }}
                >{gr.result}</span>
                <span style={{
                  color: COL.text,
                  fontVariantNumeric: "tabular-nums",
                  fontWeight: 800,
                  fontSize: 12,
                  minWidth: 40,
                  textAlign: "right",
                }}
                >
                  {gr.myRuns != null && gr.oppRuns != null ? `${gr.myRuns}–${gr.oppRuns}` : "—"}
                </span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** Probability implied by an American price (no devig, just inversion). */
function americanImpliedProb(price) {
  if (price == null || price === "") return null;
  const n = Number(price);
  if (!Number.isFinite(n) || n === 0) return null;
  return n > 0 ? 100 / (n + 100) : (-n) / (-n + 100);
}

function SteamMoveCallout({ g, themeAway, themeHome }) {
  const rows = [];
  const push = (team, theme, morning, closing) => {
    if (morning == null || closing == null) return;
    const m = Number(morning);
    const c = Number(closing);
    if (!Number.isFinite(m) || !Number.isFinite(c) || m === c) return;
    const pM = americanImpliedProb(m);
    const pC = americanImpliedProb(c);
    const shortened = pM != null && pC != null ? pC > pM : null;
    rows.push({
      team,
      theme,
      from: m,
      to: c,
      deltaProb: pM != null && pC != null ? (pC - pM) * 100 : null,
      shortened,
    });
  };
  push(g.away_team, themeAway, g.morning_away_price, g.closing_away_price);
  push(g.home_team, themeHome, g.morning_home_price, g.closing_home_price);
  if (!rows.length) return null;

  return (
    <div style={{
      border: `1px solid ${COL.border}`,
      borderRadius: 12,
      overflow: "hidden",
      background: COL.card,
      boxShadow: `0 4px 14px rgba(15,23,42,0.07)`,
      marginTop: 14,
    }}
    >
      <div style={{
        ...GP_STAT_HEADER,
        textAlign: "left",
        padding: "10px 14px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 8,
      }}
      >
        <span>Latest ML move</span>
        <span style={{
          fontSize: 9,
          fontWeight: 700,
          color: COL.textSecondary,
          letterSpacing: "0.08em",
        }}
        >MORNING → CLOSING</span>
      </div>
      <div style={{ padding: "6px 0" }}>
        {rows.map((row, i) => {
          const arrowColor = row.shortened ? COL.positive : COL.negative;
          const toBg = row.shortened ? "rgba(22,163,74,0.1)" : "rgba(220,38,38,0.08)";
          const toBorder = row.shortened ? "rgba(22,163,74,0.35)" : "rgba(220,38,38,0.32)";
          return (
            <div
              key={row.team}
              style={{
                display: "grid",
                gridTemplateColumns: "4px 28px 1fr auto auto auto auto",
                alignItems: "center",
                gap: 10,
                padding: "10px 14px",
                borderTop: i === 0 ? "none" : `1px solid ${COL.border}`,
              }}
            >
              <div style={{
                width: 4,
                height: 22,
                borderRadius: 2,
                background: row.theme.primary,
              }}
              />
              <Logo team={row.team} size={22} />
              <span style={{ fontSize: 13, fontWeight: 800, color: COL.text, letterSpacing: "-0.01em" }}>
                {row.team}
                <span style={{ fontWeight: 600, color: COL.textMuted, marginLeft: 6, fontSize: 11 }}>ML</span>
              </span>
              <span style={{
                fontSize: 13,
                fontWeight: 700,
                fontVariantNumeric: "tabular-nums",
                color: COL.textSecondary,
                padding: "3px 8px",
                borderRadius: 6,
                background: "rgba(15,23,42,0.05)",
              }}
              >{fmt(row.from)}</span>
              <span style={{ color: arrowColor, fontWeight: 900, fontSize: 14, lineHeight: 1 }}>→</span>
              <span style={{
                fontSize: 14,
                fontWeight: 800,
                fontVariantNumeric: "tabular-nums",
                color: COL.text,
                padding: "3px 10px",
                borderRadius: 6,
                background: toBg,
                border: `1px solid ${toBorder}`,
              }}
              >{fmt(row.to)}</span>
              <span style={{
                fontSize: 11,
                fontWeight: 800,
                color: arrowColor,
                fontVariantNumeric: "tabular-nums",
                minWidth: 44,
                textAlign: "right",
              }}
              >
                {row.deltaProb != null
                  ? `${row.deltaProb > 0 ? "+" : ""}${row.deltaProb.toFixed(1)}%`
                  : ""}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function PregameMoneylineSummary({ g, themeAway, themeHome }) {
  const morningH = g.morning_home_price ?? null;
  const morningA = g.morning_away_price ?? null;
  const closingH = g.closing_home_price ?? morningH;
  const closingA = g.closing_away_price ?? morningA;

  const side = (team, theme, morning, closing, alignRight) => (
    <div style={{
      padding: "14px 16px",
      background: `linear-gradient(${alignRight ? "225deg" : "135deg"}, ${theme.soft} 0%, ${CSS_CARD} 70%)`,
      display: "flex",
      flexDirection: alignRight ? "row-reverse" : "row",
      gap: 12,
      alignItems: "center",
      minWidth: 0,
    }}
    >
      <Logo team={team} size={34} />
      <div style={{ minWidth: 0, flex: 1, textAlign: alignRight ? "right" : "left" }}>
        <div style={{ fontSize: 13, fontWeight: 800, color: COL.text, letterSpacing: "-0.01em", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
          {team}
        </div>
        <div style={{
          display: "flex",
          flexDirection: alignRight ? "row-reverse" : "row",
          gap: 8,
          marginTop: 6,
          flexWrap: "wrap",
        }}
        >
          <span style={{
            fontSize: 10,
            fontWeight: 800,
            color: COL.textMuted,
            background: "rgba(15,23,42,0.05)",
            padding: "3px 8px",
            borderRadius: 999,
            letterSpacing: "0.04em",
            fontVariantNumeric: "tabular-nums",
          }}
          >OPEN {morning != null ? fmt(morning) : "—"}</span>
          <span style={{
            fontSize: 11,
            fontWeight: 900,
            color: theme.onPrimary,
            background: theme.primary,
            padding: "3px 10px",
            borderRadius: 999,
            letterSpacing: "0.04em",
            fontVariantNumeric: "tabular-nums",
            boxShadow: `0 1px 3px ${theme.stroke}`,
          }}
          >CLOSE {closing != null ? fmt(closing) : "—"}</span>
        </div>
      </div>
    </div>
  );

  return (
    <div style={{
      border: `1px solid ${COL.border}`,
      borderRadius: 12,
      overflow: "hidden",
      boxShadow: `0 4px 16px rgba(15,23,42,0.07), 0 0 0 1px ${themeAway.stroke}`,
      background: COL.card,
    }}
    >
      <div style={{
        height: 4,
        background: `linear-gradient(90deg, ${themeAway.primary} 0%, ${themeAway.primary} 50%, ${themeHome.primary} 50%, ${themeHome.primary} 100%)`,
      }}
      />
      <div style={{ ...GP_STAT_HEADER, textAlign: "left", padding: "10px 14px" }}>Pregame moneylines</div>
      <div style={{
        display: "grid",
        gridTemplateColumns: "1fr 1px 1fr",
        minHeight: 92,
      }}
      >
        {side(g.away_team, themeAway, morningA, closingA, false)}
        <div style={{ background: COL.border }} />
        {side(g.home_team, themeHome, morningH, closingH, true)}
      </div>
    </div>
  );
}

function historyDay(g) {
  const day = g.game_date || pacificDay(g.first_pitch_utc) || pacificTodayStr();
  const snapshot = snapshotDay(g);
  return snapshot && snapshot < day ? snapshot : day;
}

function snapshotDay(g) {
  const stamp = g.prediction_as_of;
  return /(?:Z|[+-]\d{2}:?\d{2})$/.test(stamp) ? pacificDay(stamp) : null;
}

function GameDetailPage({
  g,
  liveRow,
  enrich,
  seasonYear,
  onBack,
  mlbStatus,
  gameLive,
  gameFinished,
  gamePostponed,
  lastUpdatedAt,
  propsBatters,
  propsPitchers,
  propsLoading,
}) {
  const isMobile = useIsMobile();
  const [activeNav, setActiveNav] = useState("overview");
  const sectionNav = useRef(null);
  useEffect(()=>{
    const bar=sectionNav.current;
    const item=bar?.querySelector("[aria-current]");
    if (!item) return;
    const left=item.getBoundingClientRect().left-bar.getBoundingClientRect().left;
    if (left<0 || left+item.offsetWidth>bar.clientWidth) bar.scrollLeft+=left-12;
  },[activeNav]);
  const [expandedBatterId, setExpandedBatterId] = useState(null);
  const feed = useMlbGameFeed(g.game_id, gameLive || gameFinished, gameLive);
  const weather = useGameWeather(g.game_id);
  const weatherForecast = useBallparkForecast(weather?.lat, weather?.lng, weather?.startUtc ?? g.first_pitch_utc, 4);
  const cutoff = historyDay(g);
  const awayStarts = usePitcherLastStarts(enrich?.away?.spId, seasonYear, cutoff);
  const homeStarts = usePitcherLastStarts(enrich?.home?.spId, seasonYear, cutoff);
  const standings = useTeamStandingsForGame(g.away_team, g.home_team, seasonYear, cutoff);
  const themeAway = getTeamTheme(g.away_team);
  const themeHome = getTeamTheme(g.home_team);
  const showScorecardBatting = shouldShowGameBattingLine(mlbStatus);
  const e = enrich;
  const hasLineupData = !!(e && (e.away?.lineup?.some(s => s.entries?.length > 0) || e.home?.lineup?.some(s => s.entries?.length > 0)));
  const venueLabel = liveRow?.venueName || e?.venueName || null;
  const row=gameView(g,gameLive ? {...liveRow,awayRuns:liveRow?.awayRuns??feed?.rhe?.away?.r,homeRuns:liveRow?.homeRuns??feed?.rhe?.home?.r} : liveRow,{[g.away_team]:standings?.away,[g.home_team]:standings?.home},e);
  const abA = teamAbbr(g.away_team);
  const abH = teamAbbr(g.home_team);
  const { home: homeBatters, away: awayBatters, all: gameBatters } = useMemo(
    () => prepareGameBatterLineups(propsBatters, g.game_id),
    [propsBatters, g.game_id],
  );
  const gamePitchers = useMemo(
    () => (propsPitchers || []).filter((p) => String(p.game_id) === String(g.game_id)),
    [propsPitchers, g.game_id],
  );
  const homePitcher = resolveGamePitcher(gamePitchers, g, "home");
  const awayPitcher = resolveGamePitcher(gamePitchers, g, "away");
  const showPitcherLiveStats = gameLive || gameFinished;
  const homePitcherLive = showPitcherLiveStats
    ? findFeedPitcherActuals(feed?.homePitchers, homePitcher?.pitcher_name, homePitcher?.pitcher_id)
    : null;
  const awayPitcherLive = showPitcherLiveStats
    ? findFeedPitcherActuals(feed?.awayPitchers, awayPitcher?.pitcher_name, awayPitcher?.pitcher_id)
    : null;

  const hasFeedBatters = !!(feed?.awayBatters?.length || feed?.homeBatters?.length);

  const scrollToSection = (id) => {
    setActiveNav(id);
    const el = document.getElementById(`detail-section-${id}`);
    if (el) el.scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
  };

  const placeholder = (msg) => (
    <div style={{
      border: `1px dashed ${COL.border}`,
      borderRadius: 12,
      padding: 28,
      color: COL.textMuted,
      fontSize: 14,
      textAlign: "center",
      background: COL.card,
    }}>{msg}</div>
  );

  const sectionStyle = { marginBottom: 32 };
  const sectionTitle = text => <h2>{text}</h2>;
  useEffect(()=>{
    const update=()=>{
      const sections=DETAIL_NAV.filter(([id])=>document.getElementById("detail-section-"+id)?.getBoundingClientRect().top<=144);
      setActiveNav(window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-2 ? "moneyline" : sections.at(-1)?.[0]??"overview");
    };
    update();
    window.addEventListener("scroll",update,{passive:true});
    return ()=>window.removeEventListener("scroll",update);
  },[]);
  return (
    <div className="gm-detail">
      <MatchupOverview row={row} feed={feed} standings={standings} venue={venueLabel} onBack={onBack} cutoff={cutoff}/>
      {row.actual!=null && <FinalReview row={row} compact={isMobile}/>}
      {gameLive && <LiveGameBanner g={g} liveRow={liveRow}/>}
      <nav ref={sectionNav} aria-label="Game sections" className="gm-nav">
        {isMobile?<label className="gm-jump">Game section
          <select value="" onChange={e=>scrollToSection(e.target.value)}>
            <option value="" disabled hidden>{DETAIL_NAV.find(([id])=>id===activeNav)?.[1]}</option>
            {DETAIL_NAV.map(([id,name])=><option key={id} value={id}>{name}</option>)}
          </select>
        </label>:DETAIL_NAV.map(([id,name])=><button key={id} aria-current={activeNav===id?"location":undefined}
           onClick={()=>scrollToSection(id)}>{name}</button>)}
      </nav>
      <section id="detail-section-pitching" style={sectionStyle}>
        {sectionTitle("Starting pitchers")}
        <Comparison row={row} head={t=>{
          const pitcher=e?.[t.side];
          return <>
            <div className="eb-club"><Logo team={t.name} size={42}/></div>
            {t.starter}<small>{[teamAbbr(t.name),pitcher?.stats?.hand,pitcher?.spStatus||"Starter"].filter(Boolean).join(" · ")}</small>
          </>;
        }}
          metrics={[["ERA","era",-1],["WHIP","whip",-1],["K/9","k9",1],["BB/9","bb9",-1],["Innings","innings"],["Starts","gs"],["Record","record"]].map(([label,key,dir])=>
            [label,t=>e?.[t.side]?.stats?.[key],dir])}/>
        <div className="gm-logs">{[awayStarts,homeStarts].map((starts,i)=>
          <div className="hc-panel" key={i}><strong>{row.teams[i].starter} · Last 3 starts</strong>
            <PitcherLastStartsTable loading={starts.loading} rows={starts.rows}/></div>)}</div>
      </section>
          <section id="detail-section-lineup" style={sectionStyle}>
            {sectionTitle(hasFeedBatters?"Batting box score":"Lineups")}
            {hasFeedBatters ? (
              <BattersBoxGrid
                awayAbbr={abA}
                homeAbbr={abH}
                awayTeamName={g.away_team}
                homeTeamName={g.home_team}
                awayRows={feed.awayBatters}
                homeRows={feed.homeBatters}
                themeAway={themeAway}
                themeHome={themeHome}
              />
            ) : hasLineupData ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 300px), 1fr))", gap: 16 }}>
                {["away", "home"].map((side) => {
                  const slots = e[side]?.lineup || [];
                  const title = side === "away" ? g.away_team : g.home_team;
                  const abbr = side === "away" ? abA : abH;
                  const th = (side === "away" ? themeAway : themeHome) || { primary: COL.model, soft: COL.cardInner, stroke: COL.border, onPrimary: "#fff" };
                  const BATTER_H_PREGAME = { padding: "7px 10px", fontWeight: 800, fontSize: 10.5, letterSpacing: "0.06em", color: CSS_TEXT, textTransform: "uppercase", whiteSpace: "nowrap", background: th.soft };
                  const rows = slots.flatMap((slot) =>
                    (slot.entries || []).map((row, ei) => ({
                      order: ei === 0 ? slot.order : null,
                      name: row.name,
                      avg: row.avg,
                      isSub: row.isSub,
                      atBat: !!(liveRow?.batterName && lineupBatterMatches(row.name, liveRow.batterName)),
                    }))
                  );
                  return (
                    <div key={side} style={{ minWidth: 0, borderRadius: 12, border: `1px solid ${COL.border}`, background: COL.card, boxShadow: `0 4px 16px rgba(15,23,42,0.07), 0 0 0 1px ${th.stroke}`, overflow: "hidden" }}>
                      <div style={{ height: 4, background: th.primary }} />
                      <div style={{ padding: "12px 14px", background: `linear-gradient(135deg, ${th.soft} 0%, ${CSS_CARD} 100%)`, display: "flex", alignItems: "center", gap: 10, borderBottom: `1px solid ${COL.border}` }}>
                        <Logo team={title} size={24} />
                        <div style={{ display: "flex", flexDirection: "column", lineHeight: 1.1 }}>
                          <span style={{ fontSize: 10, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em" }}>BATTERS</span>
                          <span style={{ fontSize: 14, fontWeight: 800, color: COL.text, letterSpacing: "-0.01em", marginTop: 2 }}>{title}</span>
                        </div>
                        <span style={{ marginLeft: "auto", fontSize: 10, fontWeight: 900, color: th.onPrimary, background: th.primary, padding: "3px 10px", borderRadius: 999, letterSpacing: "0.08em", boxShadow: `0 1px 3px ${th.stroke}` }}>{abbr}</span>
                      </div>
                      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                        <thead>
                          <tr style={{ background: th.soft, borderBottom: `2px solid ${th.primary}` }}>
                            <th style={{ ...BATTER_H_PREGAME, textAlign: "left", width: 28 }}>#</th>
                            <th style={{ ...BATTER_H_PREGAME, textAlign: "left" }}>PLAYER</th>
                            <th style={{ ...BATTER_H_PREGAME, textAlign: "right", width: 52 }}>AVG</th>
                          </tr>
                        </thead>
                        <tbody>
                          {rows.map((row, i) => (
                            <tr key={i} style={{ background: i % 2 === 0 ? CSS_CARD : CSS_CARD_ALT, borderBottom: `1px solid ${COL.border}` }}>
                              <td style={{ padding: "7px 10px", color: COL.textMuted, fontVariantNumeric: "tabular-nums", fontSize: 11, fontWeight: 700 }}>
                                {row.order != null ? row.order : ""}
                              </td>
                              <td style={{ padding: "7px 10px", color: CSS_TEXT, fontWeight: row.isSub ? 500 : 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", maxWidth: 180 }}>
                                {row.isSub && <span style={{ color: COL.textMuted, marginRight: 5 }}>↳</span>}
                                {row.atBat ? (
                                  <span style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
                                    <BatIcon size={12} />
                                    {row.name}
                                  </span>
                                ) : row.name}
                              </td>
                              <td style={{ padding: "7px 10px", textAlign: "right", fontVariantNumeric: "tabular-nums", color: COL.text, fontWeight: 700, fontSize: 12 }}>
                                {row.avg != null && row.avg !== "—" ? row.avg : <span style={{ color: COL.textMuted }}>—</span>}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  );
                })}
              </div>
            ) : (
              placeholder(gameFinished ? "Box score batting lines load when the MLB feed is available." : "Lineups appear when projected or announced lineups are available.")
            )}
          </section>

          <section id="detail-section-props" style={sectionStyle}>
            {sectionTitle("Player props")}
            {propsLoading ? (
              placeholder("Loading player prop predictions…")
            ) : !gameBatters.length && !gamePitchers.length ? (
              placeholder(
                hasLineupData
                  ? "No player projections are available for this matchup."
                  : "Player props appear once lineups are confirmed and morning inference has run.",
              )
            ) : (
              <>
                <div style={{ fontSize: 11, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em", marginBottom: 10 }}>STARTING PITCHERS</div>
                <div style={{ display: "flex", flexDirection: isMobile ? "column" : "row", gap: 16, flexWrap: isMobile ? "nowrap" : "wrap", marginBottom: 24 }}>
                  <div style={{ flex: isMobile ? "none" : 1, minWidth: 0, width: isMobile ? "100%" : undefined }}>
                    <PitcherPropCard gameFinished={gameFinished} pitcher={awayPitcher} teamName={g.away_team} theme={themeAway} oppSpName={homePitcher?.pitcher_name} liveActuals={awayPitcherLive} />
                  </div>
                  <div style={{ flex: isMobile ? "none" : 1, minWidth: 0, width: isMobile ? "100%" : undefined }}>
                    <PitcherPropCard gameFinished={gameFinished} pitcher={homePitcher} teamName={g.home_team} theme={themeHome} oppSpName={awayPitcher?.pitcher_name} liveActuals={homePitcherLive} />
                  </div>
                </div>
                <div style={{ fontSize: 11, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em", marginBottom: 10 }}>BATTING LINEUPS</div>
                <BatterPropLineupPair
                  homeTeam={g.home_team}
                  awayTeam={g.away_team}
                  homeBatters={homeBatters}
                  awayBatters={awayBatters}
                  {...starters(g,homePitcher,awayPitcher)}
                  Logo={Logo}
                  themeHome={themeHome}
                  themeAway={themeAway}
                  expandedBatterId={expandedBatterId}
                  onToggleBatter={(id) => setExpandedBatterId((cur) => (cur === id ? null : id))}
                  findGameLine={findFeedBatterGameLine}
                  feedHomeBatters={feed?.homeBatters}
                  feedAwayBatters={feed?.awayBatters}
                  showBoxScore={gameLive || gameFinished}
                  gameFinished={gameFinished}
                  renderExpanded={(batter, teamTitle, opponent) => (
                    <ExpandedBatterCard batter={batter} teamTitle={teamTitle} opponent={opponent} />
                  )}
                />
              </>
            )}
          </section>

          <section id="detail-section-last10" style={sectionStyle}>
            {sectionTitle("Last 10 games")}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 12 }}>
              <TeamRecentFormColumn
                teamName={g.away_team}
                seasonYear={seasonYear}
                excludeGamePk={g.game_id} cutoff={cutoff}
                theme={themeAway}
              />
              <TeamRecentFormColumn
                teamName={g.home_team}
                seasonYear={seasonYear}
                excludeGamePk={g.game_id} cutoff={cutoff}
                theme={themeHome}
              />
            </div>
          </section>

          <section id="detail-section-weather" style={sectionStyle}>
            {sectionTitle("Game conditions")}
            <GameWeatherSection
              weather={weather}
              forecast={weatherForecast}
              themeAway={themeAway}
              themeHome={themeHome}
            />
          </section>

          <p className="gm-ump">Home plate umpire · <b>{e?.umpireName || "Unavailable"}</b></p>
          <section id="detail-section-moneyline" style={sectionStyle}>
            {sectionTitle("Odds & totals")}
            <MarketComparison row={row}/>
            <SteamMoveCallout g={g} themeAway={themeAway} themeHome={themeHome}/>
          </section>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Weather section (dark banner + hourly forecast)                   */
/* ------------------------------------------------------------------ */

function WindArrowBadge({ deg, size = 44 }) {
  // Points in the direction the wind is going. Open-Meteo wind_direction is "where it comes from",
  // so we add 180° for visual flow. If deg is null, show a simple compass dot.
  const rotation = deg != null && Number.isFinite(Number(deg)) ? (Number(deg) + 180) % 360 : null;
  return (
    <div
      style={{
        width: size,
        height: size,
        borderRadius: 10,
        background: "linear-gradient(135deg, #22C55E 0%, #34D399 100%)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        boxShadow: "0 2px 6px rgba(34,197,94,0.35)",
        flexShrink: 0,
        position: "relative",
      }}
      aria-hidden
    >
      <svg
        width={size * 0.55}
        height={size * 0.55}
        viewBox="0 0 24 24"
        style={{ transform: rotation != null ? `rotate(${rotation}deg)` : "none", transition: "transform 0.3s ease" }}
      >
        <path d="M12 2 L6 20 L12 16 L18 20 Z" fill="#FFFFFF" stroke="#FFFFFF" strokeWidth="1" strokeLinejoin="round" />
      </svg>
    </div>
  );
}

// Open-Meteo timezone=auto returns stadium wall time, already converted.
function formatForecastHourLabel(isoLocal) {
  const h = Number(isoLocal.slice(11, 13));
  return `${h % 12 || 12}:${isoLocal.slice(14,16)} ${h < 12 ? "AM" : "PM"}`;
}

function GameWeatherSection({ weather, forecast, themeAway, themeHome }) {
  if (!weather && !forecast) {
    return (
      <div
        style={{
          border: `1px dashed ${COL.border}`,
          borderRadius: 12,
          padding: 24,
          color: COL.textMuted,
          fontSize: 13,
          textAlign: "center",
          background: COL.card,
        }}
      >
        Weather data isn't available for this game yet.
      </div>
    );
  }

  const parsed = parseMlbWind(weather?.wind);
  const headerPrimaryDeg = forecast?.rows?.[0]?.windDeg ?? null;
  const headerCompass = degreesToCompass(headerPrimaryDeg);
  const headerMph = parsed?.mph ?? forecast?.rows?.[0]?.windMph ?? null;
  const headerDirLabel = (() => {
    if (parsed?.dir) return parsed.dir;
    if (headerCompass) return headerCompass;
    return "Calm";
  })();
  const ballparkDir = prettifyBallparkDir(parsed?.ballpark);
  const ouEffect = parsed?.ou || "Neutral";

  const locationLine = (() => {
    const parts = [];
    if (weather?.venueName) parts.push(weather.venueName);
    if (weather?.city) parts.push(weather.city + (weather.state ? `, ${weather.state}` : ""));
    else if (weather?.state) parts.push(weather.state);
    return parts.join(", ");
  })();

  const rows = forecast?.rows || [];
  const timezone = forecast?.timezone || "UTC";
  const fallbackSingleRow = !rows.length && (weather?.temp || weather?.wind || weather?.condition)
    ? [{
      timeLocal: null,
      tempF: weather.temp ? Number(String(weather.temp).replace(/[^\d.-]/g, "")) : null,
      humidity: null,
      precipProb: null,
      code: null,
      windMph: parsed?.mph ?? null,
      windDeg: null,
      conditionLabel: weather.condition || null,
    }]
    : null;
  const tableRows = fallbackSingleRow || rows;

  const ouEffectColor = (() => {
    if (ouEffect === "High on Over" || ouEffect === "Slight Over") return "#86EFAC";
    if (ouEffect === "Suppresses Offense" || ouEffect === "Slight Under") return "#FCA5A5";
    if (ouEffect === "Blustery") return "#FBBF24";
    return "#CBD5E1";
  })();

  const numFmt = (v, suffix = "") => (v != null ? `${v}${suffix}` : "—");

  return (
    <div
      style={{
        border: `1px solid ${COL.border}`,
        borderRadius: 14,
        overflow: "hidden",
        background: CSS_CARD,
        boxShadow: `0 4px 18px rgba(15,23,42,0.08), 0 0 0 1px ${themeAway?.stroke || COL.border}`,
      }}
    >
      <div
        style={{
          background: "linear-gradient(135deg, #0F172A 0%, #1E293B 100%)",
          padding: "18px 20px",
          color: "#F1F5F9",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 20,
          flexWrap: "wrap",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 14, minWidth: 0, flex: "1 1 260px" }}>
          <WindArrowBadge deg={headerPrimaryDeg} size={48} />
          <div style={{ minWidth: 0 }}>
            <div
              style={{
                fontSize: 22,
                fontWeight: 900,
                letterSpacing: "-0.01em",
                lineHeight: 1.1,
                whiteSpace: "nowrap",
                overflow: "hidden",
                textOverflow: "ellipsis",
              }}
            >
              {headerDirLabel === "Calm" ? "Calm" : `${headerDirLabel} ${headerMph ?? ""}${headerMph != null ? " mph" : ""}`.trim()}
            </div>
            {locationLine && (
              <div
                style={{
                  fontSize: 13,
                  color: "rgba(226,232,240,0.75)",
                  fontWeight: 600,
                  marginTop: 2,
                  whiteSpace: "nowrap",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                }}
              >
                {locationLine}
              </div>
            )}
          </div>
        </div>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "1fr 1fr",
            columnGap: 36,
            flex: "0 1 auto",
            minWidth: 260,
            borderLeft: "1px solid rgba(255,255,255,0.12)",
            paddingLeft: 24,
          }}
        >
          <div style={{ textAlign: "center" }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "rgba(226,232,240,0.65)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
              Wind
            </div>
            <div style={{ fontSize: 14, fontWeight: 800, color: "#F1F5F9", marginTop: 6 }}>
              {ballparkDir || headerCompass || "—"}
            </div>
          </div>
          <div style={{ textAlign: "center" }}>
            <div style={{ fontSize: 11, fontWeight: 700, color: "rgba(226,232,240,0.65)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
              O/U Effect
            </div>
            <div style={{ fontSize: 14, fontWeight: 800, color: ouEffectColor, marginTop: 6 }}>
              {ouEffect}
            </div>
          </div>
        </div>
      </div>

      <p style={{fontSize: 13, color: COL.textMuted}}>
        {rows.length ? `Hourly forecast · ${timezone}` : "Hourly forecast unavailable for this game."}
      </p>
      {tableRows.length > 0 && (
        <div style={{ overflowX: "auto" }}>
          <table
            style={{
              width: "100%",
              minWidth: 520,
              borderCollapse: "collapse",
              fontFamily: "inherit",
            }}
          >
            <thead>
              <tr>
                <th
                  style={{
                    padding: "12px 16px",
                    width: 140,
                    textAlign: "left",
                    borderBottom: `1px solid ${COL.border}`,
                    background: CSS_CARD,
                  }}
                />
                {tableRows.map((r, i) => (
                  <th
                    key={i}
                    style={{
                      padding: "12px 8px",
                      textAlign: "center",
                      fontSize: 12.5,
                      fontWeight: 700,
                      color: COL.textSecondary,
                      borderBottom: `1px solid ${COL.border}`,
                      background: CSS_CARD,
                    }}
                  >
                    {r.timeLocal ? formatForecastHourLabel(r.timeLocal) : "MLB report"}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {[
                { label: "Temp (°F)", render: (r) => numFmt(r.tempF, "°") },
                { label: "Humidity", render: (r) => numFmt(r.humidity, "%") },
                { label: "Precipitation", render: (r) => numFmt(r.precipProb, "%") },
                {
                  label: "Condition",
                  render: (r) => r.conditionLabel ?? WEATHER_CODE_LABEL[r.code] ?? "—",
                },
                {
                  label: "Wind",
                  render: (r) => {
                    const c = degreesToCompass(r.windDeg);
                    if (r.windMph == null && !c) return "—";
                    if (r.windMph == null) return c || "—";
                    return `${c ? c + " " : ""}${r.windMph} mph`;
                  },
                },
              ].map((row, rowIdx) => (
                <tr
                  key={row.label}
                  style={{
                    background: rowIdx % 2 === 0 ? CSS_CARD : CSS_CARD_ALT,
                  }}
                >
                  <td
                    style={{
                      padding: "12px 16px",
                      fontSize: 13,
                      fontWeight: 800,
                      color: COL.text,
                      whiteSpace: "nowrap",
                    }}
                  >
                    {row.label}
                  </td>
                  {tableRows.map((r, i) => (
                    <td
                      key={i}
                      style={{
                        padding: "12px 8px",
                        textAlign: "center",
                        fontSize: 13,
                        color: COL.textSecondary,
                        fontWeight: 600,
                        fontVariantNumeric: "tabular-nums",
                      }}
                    >
                      {row.render(r)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/*  Inning-by-inning linescore table                                  */
/* ------------------------------------------------------------------ */

function LiveGameBanner({ g, liveRow }) {
  const atBat = useLiveAtBat(g.game_id, true);
  if (!liveRow) return null;
  return (
    <div className="hc-panel gm-live">
      {liveRow && (
        <div
          style={{
            padding: "12px 16px",
            display: "flex",
            alignItems: "stretch",
            gap: 14,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, flex: 1, minWidth: 0, flexWrap: "wrap" }}>
            {(atBat?.pitches?.length > 0 || atBat?.batter) ? (
              <div
                style={{
                  background: PANEL_BG,
                  border: `1px solid ${PANEL_BORDER}`,
                  borderRadius: 10,
                  padding: 4,
                  flexShrink: 0,
                }}
              >
                <StrikeZone
                  pitches={atBat?.pitches || []}
                  zoneTop={atBat?.pitches?.find((p) => p.zoneTop != null)?.zoneTop}
                  zoneBottom={atBat?.pitches?.find((p) => p.zoneBottom != null)?.zoneBottom}
                  batSide={atBat?.batSide || null}
                />
              </div>
            ) : null}
            <div style={{ display: "flex", flexDirection: "column", gap: 8, minWidth: 0, flex: 1 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <BaseDiamond
                  onFirst={!!liveRow.onFirst}
                  onSecond={!!liveRow.onSecond}
                  onThird={!!liveRow.onThird}
                />
                <div
                  style={{
                    background: PANEL_BG,
                    border: `1px solid ${PANEL_BORDER}`,
                    borderRadius: 10,
                    padding: "6px 12px",
                    display: "flex",
                    alignItems: "center",
                    gap: 12,
                  }}
                >
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
                    <span style={{ fontSize: 9, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em" }}>COUNT</span>
                    <span style={{ fontSize: 18, fontWeight: 900, color: COL.text, fontVariantNumeric: "tabular-nums", fontFamily: FONT_MONO, lineHeight: 1.1 }}>
                      {formatPitchCount(liveRow.balls, liveRow.strikes)}
                    </span>
                  </div>
                  <div style={{ width: 1, alignSelf: "stretch", background: PANEL_BORDER }} />
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
                    <span style={{ fontSize: 9, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em" }}>OUTS</span>
                    <span style={{ fontSize: 18, fontWeight: 900, color: COL.text, fontVariantNumeric: "tabular-nums", fontFamily: FONT_MONO, lineHeight: 1.1 }}>
                      {liveRow.outs ?? 0}
                    </span>
                  </div>
                </div>
              </div>
              <div
                style={{
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                  fontSize: 12.5,
                  lineHeight: 1.3,
                }}
              >
                <div style={{ color: COL.text }}>
                  <span style={{ fontSize: 10, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em", marginRight: 6 }}>AT BAT</span>
                  <span style={{ fontWeight: 800 }}>{liveRow.batterName ?? atBat?.batter ?? "—"}</span>
                  {atBat?.batSide && (
                    <span style={{ color: COL.textMuted, fontWeight: 700, marginLeft: 6, fontSize: 10.5 }}>({atBat.batSide}HB)</span>
                  )}
                </div>
                <div style={{ color: COL.text }}>
                  <span style={{ fontSize: 10, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em", marginRight: 6 }}>PITCHING</span>
                  <span style={{ fontWeight: 800 }}>{liveRow.pitcherName ?? atBat?.pitcher ?? "—"}</span>
                  {atBat?.pitchHand && (
                    <span style={{ color: COL.textMuted, fontWeight: 700, marginLeft: 6, fontSize: 10.5 }}>({atBat.pitchHand}HP)</span>
                  )}
                </div>
                {atBat?.pitches?.length > 0 && (() => {
                  const last = atBat.pitches[atBat.pitches.length - 1];
                  const parts = [];
                  if (last.pitchNumber != null) parts.push(`#${last.pitchNumber}`);
                  if (last.typeDesc) parts.push(last.typeDesc);
                  if (last.startSpeed != null) parts.push(`${Math.round(last.startSpeed)} mph`);
                  if (last.callDesc) parts.push(last.callDesc);
                  if (!parts.length) return null;
                  return (
                    <div style={{ color: COL.textSecondary, fontSize: 11.5 }}>
                      <span style={{ fontSize: 10, fontWeight: 800, color: COL.textMuted, letterSpacing: "0.08em", marginRight: 6 }}>LAST PITCH</span>
                      <span style={{ fontWeight: 700, color: COL.text }}>{parts.join(" · ")}</span>
                    </div>
                  );
                })()}
              </div>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}

const gameNum = n => n == null || n === "" || !Number.isFinite(+n) ? null : +n;
const displayNum = (n,d=1,suffix="") => gameNum(n)==null ? "—" : Number(n).toFixed(d)+suffix;
const pctText = n => displayNum(n,1,"%");
const signedText = (n,d=1) => n==null ? "—" : (n>0?"+":"")+displayNum(n,d);
const statusLabels = {live:"Live", upcoming:"Upcoming", completed:"Final", postponed:"Postponed / canceled"};
const boardModes = {
  Overview:["Model","Market","Edge (pp)","Proj. runs","Total / line","Signal"],
  Moneyline:["Model","Market","Edge (pp)","Fair odds","Book odds"],
  Totals:["Proj. runs","Total","Line","Gap","Signal","Actual"],
  Results:["Model","Proj. runs","Actual total","Line","Signal","Outcome"],
};

function gameView(g,liveRow,standingsMap,enrich) {
  const lr=liveRow || {};
  const state=isPostponedOrCancelled(lr.status ?? g.status,lr.abstractGameState)
    ? "postponed" : getHomepageGameSection(g,{[g.game_id]:lr});
  const prices=pickPregameMlPrices(g);
  const market=pickPregameMarketPct(g);
  const fallback=deviggedMarketPct(prices.home,prices.away);
  const teams=["away","home"].map(side=>{
    const name=g[side+"_team"];
    const model=winProbPercent(g["p_win_"+side]);
    const prob=market[side] ?? fallback[side];
    const rec=standingsMap?.[name];
    return {name,side,model,market:prob,price:prices[side],
      record:rec?.wins!=null && rec?.losses!=null ? rec.wins+"–"+rec.losses : lr[side+"Record"],
      starter:enrich?.[side]?.spName || g[side+"_sp_name"] || "Starter TBD",
      runs:gameNum(g[side+"_runs_pred"]),
      edge:model!=null && prob!=null ? model-prob : null,
      score:state==="completed" ? pickFinishedGameRuns(lr[side+"Runs"],g[side+"_runs"]) :
        state==="live" ? gameNum(lr[side+"Runs"]) : null};
  });
  const [away,home]=teams;
  const actual=state==="completed" && away.score!=null && home.score!=null ? away.score+home.score : null;
  const total=gameNum(g.total_runs_pred), line=gameNum(g.morning_ou_line);
  const gap=total!=null && line!=null ? total-line : null;
  const call=state==="postponed"?null:computeOU(total,line);
  const signal=call==="over"?"Over":call==="under"?"Under":null;
  const outcome=gradeOuResult(call,actual,line);
  const status=state==="live" && /warmup|delayed/i.test(lr.status??g.status) ? lr.status??g.status : state==="live" ? (lr.currentInning ? (lr.inningState||"Live")+" "+ordinal(lr.currentInning) : "Live")
    : state==="upcoming" ? formatFirstPitchET(g.first_pitch_utc)||"TBD"
    : state==="postponed" ? lr.status||g.status||"Postponed" : "Final";
  return {g,state,teams,actual,total,line,gap,signal,outcome,status,edge:away.edge??home.edge};
}

function boardCell(row,key,mode) {
  const pair=fn=>row.teams.map(t=><span data-team={teamAbbr(t.name)} key={t.side}>{fn(t)}</span>);
  switch(key) {
    case "Model":return pair(t=><b className="gm-blue">{pctText(t.model)}{t.model!=null && <span className="gm-meter" aria-hidden="true"><i style={{width:t.model+"%"}}/></span>}</b>);
    case "Market":return pair(t=>pctText(t.market));
    case "Edge (pp)":return pair(t=><span className={t.edge>0?"gm-positive":t.edge<0?"gm-negative":""}>{signedText(t.edge)}</span>);
    case "Proj. runs":return pair(t=>displayNum(t.runs,2));
    case "Book odds":return pair(t=>t.price==null?"—":fmt(t.price));
    case "Fair odds":return pair(t=>t.model>0 && t.model<100 ? toAmerican(t.model/100) : "—");
    case "Total / line":return <span><b>{displayNum(row.total,2)}</b> / {displayNum(row.line)}</span>;
    case "Total":return displayNum(row.total,2);
    case "Line":return displayNum(row.line);
    case "Gap":return signedText(row.gap,2);
    case "Signal":return row.signal ? <><b className="gm-pick" data-call={row.signal}>{row.signal}</b>{mode!=="Results" && <Grade value={row.outcome}/>}</> : "—";
    case "Outcome":return row.outcome ? <Grade value={row.outcome}/> : "—";
    default:return row.actual??"—";
  }
}

function GamesTable({ sortedGames, live, enrich, onOpenDetail, standingsMap, options, setOptions }) {
  const compact=useIsMobile(940);
  const phone=useIsMobile(600);
  const [filters,setFilters]=useState(false);
  const {mode,query,status,sort,signals}=options;
  const change=patch=>setOptions(prev=>({...prev,...patch}));
  const all=sortedGames.map(g=>gameView(g,live[g.game_id],standingsMap,enrich?.[g.game_id]));
  const rows=all.filter(row=>(status==="all"||status===row.state) && (!signals||row.signal) &&
    row.teams.some(t=>[t.name,teamAbbr(t.name),t.starter].join(" ").toLowerCase().includes(query.toLowerCase().trim())));
  const value=r=>sort==="edge"?Math.abs(r.edge??0):sort==="model"?Math.max(...r.teams.map(t=>t.model??0)):r.total??-1;
  if(sort!=="time" && sort!=="slate")rows.sort((a,b)=>value(b)-value(a));
  else if(sort==="time") rows.sort((a,b)=>(Date.parse(a.g.first_pitch_utc)||Infinity)-(Date.parse(b.g.first_pitch_utc)||Infinity));
  const cols=boardModes[mode];
  const count=kind=>all.filter(r=>r.outcome===kind).length;
  return <div className="gm-board">
    <div className="gm-controls" data-phone={phone}>
      <div className="gm-switch" role="group" aria-label="Game view">{Object.keys(boardModes).map(m=>
        <button key={m} aria-pressed={mode===m} onClick={()=>change({mode:m})}>{m}</button>)}</div>
      <input aria-label="Search teams or starters" type="search" placeholder="Team or starter" value={query} onChange={e=>change({query:e.target.value})}/>
      {phone&&<button className="hc-control gm-filter-toggle" aria-expanded={filters} onClick={()=>setFilters(v=>!v)}>
        {filters?"Hide filters":"Filters"}{(status!=="all"||sort!=="slate")?" •":""}
      </button>}
      {(!phone||filters)&&<>
      <select aria-label="Game status" value={status} onChange={e=>change({status:e.target.value})}>
        <option value="all">All games</option>{Object.entries(statusLabels).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select>
      <select aria-label="Sort games" value={sort} onChange={e=>change({sort:e.target.value})}>
        <option value="slate">Game status</option><option value="time">First pitch</option><option value="edge">Largest edge</option>
        <option value="model">Highest win %</option><option value="total">Highest total</option>
      </select>
      </>}
    </div>
    <div className="gm-summary">
      <button aria-pressed={signals} onClick={()=>change({signals:!signals})}>Totals signals · {all.filter(r=>r.signal).length}</button>
      {rows.length!==all.length && <span role="status">{rows.length} shown</span>}
      {all.some(r=>r.outcome)&&<span className="gm-grades"><b>{count("hit")} hit</b><b>{count("miss")} missed</b><span>{count("push")} pushed</span></span>}
    </div>
    {!rows.length ? <Notice title="No games match your filters" retry={null}>
      <button className="hc-control" onClick={()=>change({query:"",status:"all",signals:false})}>Clear filters</button>
    </Notice> :
    <div className="gm-list" style={{"--count":cols.length}}>
      <div className="gm-grid gm-labels"><span>Status</span><span>Matchup / starter</span><span>Score</span>{cols.map(c=><span key={c}>{c}</span>)}</div>
      {rows.map(row=><button className="gm-grid gm-row" key={row.g.game_id} onClick={()=>onOpenDetail(row.g.game_id)}>
        <span className="gm-status" data-state={row.state}>{row.status}
          {row.state==="upcoming" && [true,"true",1].includes(row.g.lineup_pending) && <small>Lineup pending</small>}
        </span>
        <span className="gm-team">{row.teams.map(t=><span key={t.side}>
          <Logo team={t.name} size={31}/><span><b>{t.name}</b> <small className="gm-record">{t.record}</small><small>{t.starter}</small></span>
        </span>)}</span>
        <span className="gm-score">{row.teams.map((t,i)=><span key={t.side} data-winner={row.actual!=null && t.score>row.teams[1-i].score}>{t.score??"—"}</span>)}</span>
        {compact&&mode==="Overview"?<>
          <span className="gm-matrix">
            <span><small>Team</small>{row.teams.map(t=><b key={t.side}>{teamAbbr(t.name)}</b>)}</span>
            {cols.slice(0,4).map(c=><span key={c}><small>{c}</small>{boardCell(row,c,mode)}</span>)}
          </span>
          <span className="gm-bottom"><span>Total / line</span>{boardCell(row,"Total / line",mode)}
            <span>{row.signal?boardCell(row,"Signal",mode):"—"}</span>
          </span>
        </>:cols.map(c=><span className="gm-cell" key={c} data-field={c} data-grade={c==="Outcome"?row.outcome:undefined}>
          <small>{c}</small>{boardCell(row,c,mode)}</span>)}
        <span className="gm-arrow" aria-hidden="true">›</span>
      </button>)}
    </div>}
    <p className="gm-note">Away team first. Paired values follow the same order. Edge is model minus market in percentage points.
      Totals signals use the morning line and a minimum gap of {OU_LINE_GAP_THRESHOLD} runs. A dash means no signal or unavailable data.</p>
  </div>;
}

function GameDetailRoute({ g, live, enrich, seasonYear, onBack, lastUpdatedAt, propsBatters, propsPitchers, propsLoading }) {
  const liveRow = live[g.game_id];
  const detailed = liveRow?.status ?? g.status ?? "";
  const abstract = liveRow?.abstractGameState ?? null;
  const coded = liveRow?.codedGameState ?? null;
  const mlbStatus = detailed;
  const gamePostponed = isPostponedOrCancelled(detailed, abstract);
  const gameFinished = !gamePostponed && isMlbGameFinished(detailed, abstract, coded);
  const gameLive = !gameFinished && !gamePostponed && (isLiveStatus(mlbStatus) || isLiveStatus(g.status));
  return (
    <GameDetailPage key={g.game_id + ":" + historyDay(g)}
      g={g}
      liveRow={liveRow}
      enrich={enrich[g.game_id]}
      seasonYear={seasonYear}
      onBack={onBack}
      mlbStatus={mlbStatus}
      gameLive={gameLive}
      gameFinished={gameFinished}
      gamePostponed={gamePostponed}
      lastUpdatedAt={lastUpdatedAt}
      propsBatters={propsBatters}
      propsPitchers={propsPitchers}
      propsLoading={propsLoading}
    />
  );
}

const ACCURACY_POLL_MS = 90_000; // while Model Accuracy tab is open

function parseAccuracyResponse(r) {
  return r.text().then((bodyText) => {
    let parsed = null;
    try { parsed = bodyText ? JSON.parse(bodyText) : null; } catch { /* ignore */ }
    if (!r.ok) {
      const msg = (parsed && (parsed.message || parsed.error)) || bodyText?.slice(0, 200) || `HTTP ${r.status}`;
      throw new Error(msg);
    }
    return parsed;
  });
}

function useAccuracyData(enabled, refreshKey) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(()=>{
    if(!enabled)return;
    const controller=new AbortController();
    let timer;
    async function load(){
      try {
        const response=await fetch(API+"?view=accuracy",{signal:controller.signal});
        const report=await parseAccuracyResponse(response);
        if(!report?.headline)throw new Error("Missing performance report");
        if(!controller.signal.aborted){setData(report);setError(null)}
      } catch(err){
        if(!controller.signal.aborted)setError(String(err?.message||err));
      } finally {
        if(!controller.signal.aborted){
          setLoading(false);
          timer=setTimeout(load,ACCURACY_POLL_MS);
        }
      }
    }
    setLoading(true);
    load();
    return ()=>{controller.abort();clearTimeout(timer)};
  },[enabled,refreshKey]);

  return { data, error, loading };
}

function useEdgesData(enabled, date, refreshKey) {
  const [data, setData] = useState(() => (
    edgesCache && edgesCacheDate === date ? edgesCache : null
  ));
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(() => !(edgesCache && edgesCacheDate === date));

  useEffect(() => {
    if (!enabled || !date) return;
    let cancelled = false;
    const cached = edgesCache && edgesCacheDate === date;
    if (cached && !refreshKey) {
      setData(edgesCache);
      setError(null);
      setLoading(false);
      return undefined;
    }
    setError(null);
    if (!cached) setLoading(true);
    fetchEdgesData(date, { force: Boolean(refreshKey) })
      .then((j) => { if (!cancelled) { setData(j); setLoading(false); } })
      .catch((e) => { if (!cancelled) { setError(String(e?.message || e)); setLoading(false); } });
    return () => { cancelled = true; };
  }, [enabled, date, refreshKey]);

  return { data, error, loading };
}

function useTrendsData(enabled, date, refreshKey) {
  const d = date || pacificTodayStr();
  const [data, setData] = useState(() => (
    trendsCache && trendsCacheDate === d ? trendsCache : null
  ));
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(() => !(trendsCache && trendsCacheDate === d));

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    const cached = trendsCache && trendsCacheDate === d;
    if (cached && !refreshKey) {
      setData(trendsCache);
      setError(null);
      setLoading(false);
      return undefined;
    }
    setError(null);
    if (!cached) setLoading(true);
    fetchTrendsData({ force: Boolean(refreshKey), date: d })
      .then((j) => { if (!cancelled) { setData(j); setLoading(false); } })
      .catch((e) => { if (!cancelled) { setError(String(e?.message || e)); setLoading(false); } });
    return () => { cancelled = true; };
  }, [enabled, refreshKey, d]);

  return { data, error, loading };
}

function useStandingsData(enabled, date, refreshKey) {
  const d = date || pacificTodayStr();
  const [data, setData] = useState(() => (
    standingsCache && standingsCacheDate === d ? standingsCache : null
  ));
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(() => !(standingsCache && standingsCacheDate === d));

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    const cached = standingsCache && standingsCacheDate === d;
    if (cached && !refreshKey) {
      setData(standingsCache);
      setError(null);
      setLoading(false);
      return undefined;
    }
    setError(null);
    if (!cached) setLoading(true);
    fetchStandingsData(d, { force: Boolean(refreshKey) })
      .then((j) => { if (!cancelled) { setData(j); setLoading(false); } })
      .catch((e) => { if (!cancelled) { setError(String(e?.message || e)); setLoading(false); } });
    return () => { cancelled = true; };
  }, [enabled, d, refreshKey]);

  return { data, error, loading };
}

function useTransactionsData(enabled, date, days, refreshKey) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    const d = date || pacificTodayStr();
    setLoading(true);
    setError(null);
    fetchTransactionsData(d, days, { force: Boolean(refreshKey) })
      .then((payload) => {
        if (!cancelled) setData(payload);
      })
      .catch((err) => {
        if (!cancelled) setError(err.message || "Failed to load transactions");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [enabled, date, days, refreshKey]);

  return { data, error, loading };
}

const EDGE_CARD_BG = COL.card;
const EDGE_CARD_BORDER = COL.border;

const blankEdges={q:"",min:"",low:"",high:"",status:""};
function TopEdgesPanel({enabled,date,refreshKey,games,live}) {
  const {data,error,loading}=useEdgesData(enabled,date,refreshKey);
  const [market,choose]=useState("market");
  const [f,set]=useState(blankEdges);
  const bind=k=>({value:f[k],onChange:event=>set({...f,[k]:event.target.value})});
  const index=new Map(games.filter(g=>!g.game_date || g.game_date===date).map(g=>{
    const r=gameView(g,live?.[g.game_id]);
    return [String(g.game_id),{state:r.state,status:r.status,actual:r.actual,
      away_team:g.away_team,home_team:g.home_team,away:r.teams[0].score,home:r.teams[1].score,
      abbr:r.teams.map(t=>teamAbbr(t.name)).join(" ")}];
  }));
  const edges=rankedEdges(data?.edges||[],market);
  const rows=edges.map(e=>edgeRow(e,index.get(String(e.game_id)))).filter(r=>matchesEdge(r,f));
  const gaps=rows.filter(r=>r.gap!=null).map(r=>Math.abs(r.gap));
  const graded=rows.filter(r=>r.grade);
  const priced=graded.filter(r=>r.units!=null);
  const unit=rows[0]?.unit;
  const playerView=!["market","ml","total"].includes(market);
  const ml=market==="ml", mixed=market==="market";
  const value=(n,pct)=>displayNum(n,pct?1:2,pct?"%":"");
  const summary=(label,v)=><div><small>{label}</small><strong>{v}</strong></div>;
  const field=(label,v)=><div><small>{label}</small>{v}</div>;
  const changeMarket=key=>{choose(key);set({...f,min:"",low:"",high:""})};
  if(loading&&!data)return <p role="status">Loading top edges…</p>;
  return <section className="eb">
    <div className="hc-title"><h1>Top Edges</h1><span>{new Date(date+"T12:00:00Z").toLocaleDateString("en-US",{dateStyle:"long",timeZone:"UTC"})}</span></div>
    {error && <p role="alert">{data?"Refresh failed. Showing the last available rankings.":"Rankings unavailable. Try refreshing the slate."}</p>}
    <label className="eb-mobile">Market
      <select value={market} onChange={e=>changeMarket(e.target.value)}>
        {Object.entries(markets).map(([key,label])=><option key={key} value={key}>{label}</option>)}
      </select>
    </label>
    <div className="eb-tabs" role="group" aria-label="Edge markets">
      {Object.entries(markets).map(([key,label])=><button key={key} aria-pressed={market===key}
        onClick={()=>changeMarket(key)}>{label}</button>)}
    </div>
    <div className="eb-stats hc-panel" aria-live="polite">
      {summary("Showing",rows.length+" of "+edges.length)}
      {mixed ? <>
        {summary("Moneylines",rows.filter(r=>r.e.type==="ml").length)}
        {summary("Totals",rows.filter(r=>r.e.type==="total").length)}
        {summary("Pitcher props",rows.filter(r=>r.e.player_id!=null && !["ml","total"].includes(r.e.type)).length)}
      </> : <>
        {summary("Largest gap",gaps.length?Math.max(...gaps).toFixed(2)+" "+unit:"—")}
        {summary("Average gap",gaps.length?(gaps.reduce((a,b)=>a+b,0)/gaps.length).toFixed(2)+" "+unit:"—")}
      </>}
      {(mixed||ml||market==="total")&&summary("Wins · losses · pushes",graded.length?["hit","miss","push"].map(k=>graded.filter(r=>r.grade===k).length).join(" · "):"—")}
      {ml&&summary("Net units · "+priced.length+" priced finals",priced.length?signedText(priced.reduce((a,r)=>a+r.units,0),2):"—")}
    </div>
    <div className="eb-controls">
      <input type="search" aria-label="Team or player" placeholder="Team or player" {...bind("q")}/>
      <select aria-label="Game status" {...bind("status")}><option value="">All statuses</option>
        {Object.entries(statusLabels).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>
      {!mixed&&<input type="number" min="0" step="any" aria-label="Minimum absolute gap" placeholder={"Min gap "+(unit||"")} {...bind("min")}/>}
      {ml&&["low","high"].map((k,i)=><input key={k} type="number" aria-label={i?"Maximum odds":"Minimum odds"} placeholder={i?"Max odds":"Min odds"} {...bind(k)}/>)}
      <button onClick={()=>set(blankEdges)}>Reset filters</button>
      <details><summary>How rankings work</summary>
        <p>Ranks follow the daily model order and renumber after filtering. Gaps show model minus comparison. Filters and averages use absolute gaps within one market. Moneylines use percentage points (pp), totals use runs, and pitcher props compare expected counts with posted lines. Batter baselines compare historical rates.</p>
        <p>EV is expected profit per unit as a percentage, using the model probability and recorded American odds. Net units assume one unit per priced final, with pushes returning zero profit. Only matched final moneylines and totals are graded. A dash means unavailable or ungraded.</p>
      </details>
    </div>
    {!rows.length ? <p className="hc-panel eb-empty">{error&&!data?"No rankings loaded.":edges.length?"No matches. Reset filters to see the full list.":"No qualifying entries for this market on "+date+"."}</p> :
      <div className="hc-panel eb-list">
        <div className="eb-head" aria-hidden="true">
          <span>{playerView?"Rank · Player":"Rank · Selection"}</span><span>{playerView && market!=="prop"?"Expected":"Model"}</span>
          <span>{mixed?"Market / line":ml?"Market":market==="prop"?"Baseline":"Line"}</span>
          <span>Gap</span>{(mixed||ml)&&<span>Odds / EV</span>}<span>{playerView?"Event":"Result"}</span>
        </div>
        {rows.map((r,i)=>{
          const {e,game}=r;
          const pitcher=!r.pct&&e.type!=="total";
          const matchup=game?teamAbbr(game.away_team)+" @ "+teamAbbr(game.home_team):r.context;
          return <article key={e.type+"-"+e.rank+"-"+e.title}>
            <div className="eb-pick"><span>{i+1}</span>
              <div className="eb-mark">{r.team?<Logo team={r.team} size={32}/>:
                game?<><Logo team={game.away_team} size={22}/><Logo team={game.home_team} size={22}/></>:null}</div>
              <div><small>{r.player && r.team ? teamAbbr(r.team) : markets[e.type]}{matchup && (game || !r.player)?" · "+matchup:""}</small>
                <strong>{r.player||r.pick}{r.player && !playerView && " · "+r.event}</strong>
                <small>{game?.status||""}{game?.actual!=null&&
                  " · "+teamAbbr(game.away_team)+" "+game.away+"–"+game.home+" "+teamAbbr(game.home_team)}{pitcher&&e.model_prob_pct!=null?" · "+pctText(e.model_prob_pct)+" model probability":""}</small>
                {(e.detail||e.rate_detail)&&<details><summary>Details</summary>{[e.detail,e.rate_detail].filter(Boolean).join(" · ")}</details>}
              </div>
            </div>
            {field(pitcher?"Expected":"Model",<b className="gm-blue">{value(r.model,r.pct)}</b>)}
            {field(r.pct?(e.type==="prop"?"Baseline":"Market"):"Line",value(r.line,r.pct))}
            {field("Gap",<b>{r.gap==null?"—":signedText(r.gap,r.pct?1:2)+" "+r.unit}</b>)}
            {(mixed||ml)&&field("Odds / EV",r.odds==null?"—":<>{signedText(r.odds,0)}<small>{r.ev==null?"—":signedText(r.ev)+"%"}</small></>)}
            {playerView?field("Event",<b>{r.event}</b>):field("Result",r.grade?<><Grade value={r.grade}/>{e.type==="total"&&<small>{game.actual} runs</small>}{r.units!=null&&<small>{signedText(r.units,2)} u</small>}</>:"—")}
          </article>;
        })}
      </div>}
    <p className="gm-note">Past performance does not predict future results. Please wager responsibly.</p>
  </section>;
}

function TrendBoardCard({metric,rows,chart,expanded,toggle,onGoToEdges}) {
  const {id,title,period,field}=metric;
  const edges=id==="model_edges";
  const bars=chart&&field;
  return <section className="hc-panel tr-card">
    <header><div><h2>{title}</h2><small>{period}</small></div>
      {edges?<button onClick={onGoToEdges}>Top Edges →</button>:rows.length>4 &&
        <button aria-expanded={expanded} aria-label={(expanded?"Collapse ":"Show all ")+title} onClick={toggle}>
          {expanded?"Show less":"All "+rows.length+" ↓"}</button>}
    </header>
    {(expanded?rows:rows.slice(0,4)).map(({r,rank,name,team,value,meta,width})=>
      <div className="tr-row" key={rank+"-"+name}>
        <span className="tr-rank">{rank}</span>
        {team&&team!=="—"&&<Logo team={team} size={26}/>}
        <div className="tr-person"><strong>{name}</strong>{meta&&<small>{meta}</small>}</div>
        {bars&&width!=null&&<span className="tr-track" aria-hidden="true"><i style={{width:width+"%"}}/></span>}
        {edges?<div className="tr-quote">
          <b>{r.stat_value||"—"}</b><small>{r.edge_label} {r.edge_value??"—"}</small>
          {r.grade&&<Grade value={r.grade}/>}
        </div>:field?<b className="tr-value">{value}</b>:
          <b className="tr-value">{r.direction==="up"?"↑ ":r.direction==="down"?"↓ ":""}{r.magnitude??"—"}</b>}
      </div>)}
  </section>;
}

function TrendsPanel({enabled,refreshKey,onGoToEdges,games=[],live={},date}){
  const slateDate=date||pacificTodayStr();
  const {data,error,loading}=useTrendsData(enabled,slateDate,refreshKey);
  const fallback=!!data&&!data.model_edges;
  const {data:edgesData}=useEdgesData(enabled&&fallback,slateDate,refreshKey);
  const [group,setGroup]=useState("Overview");
  const [query,setQuery]=useState("");
  const [chart,setChart]=useState(true);
  const [open,setOpen]=useState({});
  if(loading&&!data)return <p role="status">Loading trends…</p>;
  if(!data || (data.meta?.date && data.meta.date!==slateDate))
    return <p role="alert">Trends unavailable for {slateDate}. Try refreshing the slate.</p>;
  const edges=rankedEdges(data.model_edges??edgesData?.edges??[],"market").slice(0,3).map(r=>{
    const game=games.find(g=>String(g.game_id)===String(r.game_id)&&(!g.game_date||g.game_date===slateDate));
    const view=game&&gameView(game,live[game.game_id]);
    const result=edgeRow(r,view&&{...game,state:view.state,actual:view.actual,away:view.teams[0].score,home:view.teams[1].score});
    return {...r,grade:result.grade};
  });
  const cards=trendMetrics.filter(m=>group==="Overview"||group===m.group||
    (group==="Pitching"&&m.id==="best_bullpens_last7")).map(metric=>({
      metric,rows:trendRows(metric,metric.id==="model_edges"?edges:data[metric.id]||[],query)
    })).filter(c=>c.rows.length);
  return <div className="tr-board">
    <div className="hc-title"><h1>Trends</h1><span>{new Date(slateDate+"T12:00:00Z").toLocaleDateString("en-US",{dateStyle:"long",timeZone:"UTC"})}</span></div>
    {error&&<p role="alert">Refresh failed. Showing the last available snapshot.</p>}
    <div className="pl-tools">
      <div role="group" aria-label="Trend categories">{trendGroups.map(g=>
        <button key={g} aria-pressed={group===g} onClick={()=>{setGroup(g);setOpen({})}}>{g}</button>)}</div>
      <input type="search" aria-label="Search trend leaders" placeholder="Player or team" value={query} onChange={e=>setQuery(e.target.value)}/>
    </div>
    <div className="tr-options">
      <span role="status">{cards.length} {cards.length===1?"ranking":"rankings"} · {query.trim()?"Original ranks retained":"Selected date"}</span>
      {query&&<button onClick={()=>setQuery("")}>Clear search</button>}
      {group!=="Markets"&&<button aria-pressed={chart} onClick={()=>setChart(!chart)}>{chart?"Hide bars":"Show bars"}</button>}
      {cards.some(c=>c.rows.length>4)&&<button onClick={()=>setOpen(cards.every(c=>c.rows.length<=4||open[c.metric.id])?{}:Object.fromEntries(cards.map(c=>[c.metric.id,true])))}>
        {cards.every(c=>c.rows.length<=4||open[c.metric.id])?"Collapse all":"Expand all"}</button>}
    </div>
    {!cards.length?<div className="hc-panel pl-empty">{query.trim()?"No matching leaders in this category.":"No rankings available for this category on the selected date."}</div>:
      <div className="tr-grid">{cards.map(({metric,rows})=>
        <TrendBoardCard key={metric.id} {...{metric,rows,chart,onGoToEdges}} expanded={!!open[metric.id]}
          toggle={()=>setOpen(prev=>({...prev,[metric.id]:!prev[metric.id]}))}/>
      )}</div>}
    <details className="tr-help"><summary>How to read these rankings</summary>
      <p>Bars start at zero and scale to the largest reported value in each ranking. Longer bars mean larger values. Lower ERA is better. Search covers the published leaders only.</p>
      <p>xwOBA estimates offensive production using quality of contact and plate appearance outcomes. PA means plate appearances. ERA is earned runs per nine innings. IP means innings pitched.</p>
      <p>Team records use up to ten games, with run differential breaking ties. W followed by a number indicates an active winning streak. Market movement uses the selected slate’s recorded changes.</p>
    </details>
  </div>;
}

function ModelPerformancePanel({enabled,refreshKey}){
  const {data,error}=useAccuracyData(enabled,refreshKey);
  if(!data)return error?<p role="alert">Performance unavailable. Please refresh the page.</p>:<p role="status">Loading performance…</p>;
  return <>
    {error&&<p role="alert">Refresh failed. Showing the last available report.</p>}
    <Performance data={data}/>
  </>;
}

function divisionDisplayName(name) {
  const s = name || "";
  return s.replace("American League", "AL").replace("National League", "NL");
}

function leagueDate(day){
  return new Date(day+"T12:00:00Z").toLocaleDateString("en-US",{month:"short",day:"numeric",year:"numeric",timeZone:"UTC"});
}

function LeagueSwitch({label,options,value,set}){
  return <div role="group" aria-label={label}>{options.map(v=>
    <button key={v} aria-pressed={v===value} onClick={()=>set(v)}>{v}</button>)}</div>;
}

function playoffLabel(p){
  if(p==null||p<0||p>1)return "—";
  const pct=p*100;
  return pct>0&&pct<.1?"<0.1%":pct<100&&pct>99.9?">99.9%":pct.toFixed(1)+"%";
}

function StandingTable({entries,view,projected,scale}){
  const compact=useIsMobile(820);
  const first=entries[0].r;
  const division=view==="Division",wild=view==="Wild card";
  const league=first.league_name||({"103":"American League","104":"National League"})[first.league_id];
  const title=division?divisionDisplayName(first.division_name_short||first.division_name):league;
  return <section className="hc-panel lg-panel">
    <h2>{title}{wild?" · Wild card":""}</h2>
    {compact?<div className="lg-phone" key={view+projected}>
      <div className="lg-line"><span>Team</span><span>{projected?"Proj. W–L":"W–L"}</span>
        <span>{projected?"Playoffs":"PCT"}</span><span>{wild?"WC GB":"GB"}</span></div>
      {entries.map(({r,place,rate,position,behind},i)=>{
        const odds=numberOrNull(r.playoff_odds);
        const gamesBack=behind==null||behind===""||behind==="-"?"—":division?behind:
          behind===0?"—":behind<0?"+"+Math.abs(behind):behind;
        const record=r.wins!=null&&r.losses!=null?r.wins+"–"+r.losses:"—";
        const pct=rate==null?"—":rate.toFixed(3).replace(/^0/,"");
        const stats=[["Streak",r.streak],["Last 10",r.last_10],["Run diff",signedText(numberOrNull(r.run_diff),0)],
          ["Scored",r.runs_scored],["Allowed",r.runs_allowed],["PCT",pct]];
        return <details key={r.team_id??r.team_name} className={wild&&i===3?"lg-break":""}>
          <summary className="lg-line">
            <span><span>{place??"—"}</span><Logo team={r.team_name} size={22}/>
              <strong aria-label={r.team_name}>{teamAbbr(r.team_name)}</strong></span>
            <span className={projected?"lg-blue":""}>{projected?r.projected_record||"—":record}</span>
            <span>{projected?playoffLabel(odds):pct}</span><span>{gamesBack}</span>
          </summary>
          <div className="lg-extra"><strong>{r.team_name} · {record}</strong>{position&&<div>{position}</div>}
            <dl>{stats.map(([label,value])=><div key={label}><dt>{label}</dt><dd>{value??"—"}</dd></div>)}</dl>
          </div>
        </details>;
      })}
    </div>:<div className="lg-scroll" role="region" aria-label={title+" standings"} tabIndex={0}>
      <table className={projected?"lg-projected":""}>
        <thead><tr><th scope="col">Team</th><th>W–L</th><th>PCT</th>
          <th title={wild?"Games behind the third wild card":"Games behind leader"}>{wild?"WC GB":"GB"}</th>
          <th>Streak</th><th>Last 10</th><th>RS</th><th>RA</th><th>Run diff</th>
          {projected&&<><th>Proj. W–L</th><th>Playoff odds</th></>}
        </tr></thead>
        <tbody>{entries.map(({r,rate,place,position,behind},i)=>{
          const diff=numberOrNull(r.run_diff);
          const p=numberOrNull(r.playoff_odds);
          const valid=p!=null&&p>=0&&p<=1;
          const streak=r.streak||"—";
          const pct=valid?p*100:null;
          const gb=behind==null||behind===""||behind==="-"?"—":
            division?behind:behind===0?"—":behind<0?"+"+Math.abs(behind):behind;
          return <tr key={r.team_id??r.team_name} className={wild&&i===3?"lg-cut":""}>
            <th scope="row"><div className="lg-club"><span>{place??"—"}</span>
              <Logo team={r.team_name} size={26}/><strong>{teamNickname(r.team_name)}</strong>
              {position&&<small>{position}</small>}</div></th>
            <td>{r.wins!=null&&r.losses!=null?r.wins+"–"+r.losses:"—"}</td>
            <td>{rate==null?"—":rate.toFixed(3).replace(/^0/,"")}</td><td>{gb}</td>
            <td className={/^W/.test(streak)?"gm-positive":/^L/.test(streak)?"gm-negative":""}>{streak}</td>
            <td>{r.last_10||"—"}</td><td>{r.runs_scored??"—"}</td><td>{r.runs_allowed??"—"}</td>
            <td><div className={"lg-diff "+(diff>0?"gm-positive":diff<0?"gm-negative":"")}>
              {diff!=null&&<span aria-hidden="true"><i style={{width:50*Math.abs(diff)/scale+"%",[diff<0?"right":"left"]:"50%"}}/></span>}
              {signedText(diff,0)}</div></td>
            {projected&&<><td className="lg-blue">{r.projected_record||"—"}</td>
              <td>{valid?<div className="lg-odds"><span aria-hidden="true"><i style={{width:pct+"%"}}/></span>
                {playoffLabel(p)}</div>:"—"}</td></>}
          </tr>;
        })}</tbody>
      </table>
    </div>}
  </section>;
}

function StandingsPanel({enabled,date,refreshKey}){
  const {data,error,loading}=useStandingsData(enabled,date,refreshKey);
  const [view,setView]=useState("Division");
  const [mode,setMode]=useState("Current");
  const [league,setLeague]=useState("");
  const rows=data?.standings||[];
  const groups=standingGroups(rows,view,league);
  const projected=mode==="Projected";
  const scale=Math.max(1,...rows.map(r=>Math.abs(numberOrNull(r.run_diff)??0)));
  return <div className="lg-page">
    <div className="hc-title"><h1>Standings</h1><span>Snapshot · {leagueDate(date)}</span></div>
    <div className="pl-tools lg-switches">
      <LeagueSwitch label="Standings view" options={["Division","League","Wild card"]} value={view} set={setView}/>
      <select aria-label="League" value={league} onChange={e=>setLeague(e.target.value)}>
        <option value="">Both leagues</option><option value="103">American League</option><option value="104">National League</option>
      </select>
      <LeagueSwitch label="Projection columns" options={["Current","Projected"]} value={mode} set={setMode}/>
    </div>
    {loading?<p role="status">Loading standings…</p>:error||data?.date&&data.date!==date?
      <p role="alert">Standings unavailable for this date. Try refreshing.</p>:!groups.length?
      <p className="hc-panel pl-empty">No standings available for this selection.</p>:<>
        {view==="Wild card"&&<p className="lg-help">Estimated positions by winning percentage, excluding division leaders. The line follows third place. Plus signs show games ahead of third. Official tiebreakers and clinches are unavailable.</p>}
        {projected&&<p className="lg-help">Current order with projected final records and playoff probabilities.
          {data.meta?.simulations>0&&" Based on "+Number(data.meta.simulations).toLocaleString("en-US")+" simulations."} A dash indicates missing projections.</p>}
        {groups.map(g=><StandingTable key={g.key} entries={g.entries} {...{scale,view,projected}}/>)}
        <p className="lg-help">RS = runs scored · RA = runs allowed · GB = games behind. <span className="lg-wide-note">Run differential bars share one scale across both leagues.</span><span className="lg-tap">Tap a team for more stats. GB uses current records.</span></p>
      </>}
  </div>;
}

function transactionCategoryLabel(category) {
  if (category === "rehab") return "Rehab";
  if (category === "assignment") return "Assignment";
  if (category === "injury") return "Injuries";
  if (category === "callup") return "Callups";
  if (category === "trade") return "Trades";
  if (category === "signing") return "Signings";
  if (category === "dfa") return "DFA";
  return "Other";
}

function TransactionsPanel({enabled,date,refreshKey}){
  const [days,setDays]=useState(14);
  const [query,setQuery]=useState("");
  const [team,setTeam]=useState("");
  const [category,setCategory]=useState("");
  const {data,error,loading}=useTransactionsData(enabled,date,days,refreshKey);
  const waiting=loading||(!error&&(!data||Number(data.days)!==days));
  const moves=matchingMoves(data?.transactions||[],{query,team,category});
  const dates=new Map();
  for(const move of moves){
    const day=move.transaction_date;
    if(!dates.has(day))dates.set(day,[]);
    dates.get(day).push(move);
  }
  const reset=()=>{setQuery("");setTeam("");setCategory("")};
  const changeDays=n=>{setDays(n);setTeam("")};
  return <div className="lg-page">
    <div className="hc-title"><h1>Transactions</h1><span>{leagueDate(shiftDay(date,1-days))} – {leagueDate(date)}</span></div>
    <div className="pr-filter lg-filter" role="group" aria-label="Transaction filters">
      <input type="search" aria-label="Search transactions" placeholder="Player, team or move" value={query} onChange={e=>setQuery(e.target.value)}/>
      <select aria-label="Team" value={team} onChange={e=>setTeam(e.target.value)}>
        <option value="">All teams</option>{data?.teams?.map(t=><option key={t.team_id} value={t.team_id}>{t.team_name}</option>)}
      </select>
      <select aria-label="Move type" value={category} onChange={e=>setCategory(e.target.value)}>
        <option value="">All moves</option>{["injury","callup","trade","signing","rehab","assignment","dfa","other"].map(c=>
          <option key={c} value={c}>{transactionCategoryLabel(c)}</option>)}
      </select>
      <select aria-label="Date range" value={days} onChange={e=>changeDays(+e.target.value)}>
        {[1,7,14,30,60].map(n=><option key={n} value={n}>{n===1?"Selected date":"Last "+n+" days"}</option>)}
      </select>
      <button onClick={reset}>Reset filters</button>
    </div>
    {waiting?<p role="status">Loading moves…</p>:error||data.date!==date?<p role="alert">Could not load transactions for this period.</p>:<>
      <p className="lg-help" aria-live="polite">{moves.length!==data.transactions.length && moves.length+" of "}{data.transactions.length} {data.transactions.length===1?"move":"moves"} · Newest first</p>
      {!moves.length&&<p className="hc-panel pl-empty">{data.transactions.length?"No matches. Try resetting the filters.":"No transactions recorded for this period."}</p>}
      {[...dates].map(([day,items])=><section className="hc-panel lg-panel" key={day}>
        <h2>{day?leagueDate(day):"Undated"} <small>{items.length} {items.length===1?"move":"moves"}</small></h2>
        {items.map((m,i)=><article className="lg-move" key={m.transaction_id??i}>
          <div>{m.team_name&&<Logo team={m.team_name} size={30}/>}<span>{m.team_name?teamNickname(m.team_name):"MLB"}</span></div>
          <span data-type={m.category}>{transactionCategoryLabel(m.category)}</span>
          <div><strong>{m.player_name||m.transaction_type||"Roster move"}</strong>
            <p>{m.description||m.transaction_type||"No details available"}</p></div>
        </article>)}
      </section>)}
      {days<60&&<button className="lg-more" onClick={()=>setDays(days<7?7:days<14?14:days<30?30:60)}>Show older moves ↓</button>}
    </>}
  </div>;
}

function AuthorCredit({ style = {} }) {
  const linkStyle = {
    color: "var(--hc-muted)",
    textDecoration: "none",
    fontWeight: 500,
  };
  return (
    <span style={{ fontSize: 12, color: "var(--hc-muted)", lineHeight: 1.5, ...style }}>
      Built by{" "}
      <a
        href="https://www.linkedin.com/in/rodrigo-cuadra/"
        target="_blank"
        rel="noopener noreferrer"
        style={linkStyle}
      >
        Rodrigo Cuadra
      </a>
      <span style={{ color: COL.border }}> · </span>
      <a
        href="https://github.com/rcuadra27"
        target="_blank"
        rel="noopener noreferrer"
        style={linkStyle}
      >
        GitHub
      </a>
    </span>
  );
}

/* ------------------------------------------------------------------ */
/*  Agent Chat Widget (Claude-powered assistant, bottom-right popup)  */
/* ------------------------------------------------------------------ */

const CHAT_SUGGESTIONS = [
  "Who does the model favor on this slate?",
  "How is the model doing this week?",
  "Explain this game",
  "Which games have the biggest edges?",
];

/** Tiny inline markdown renderer: **bold**, *italic*, `code`. Safe: no HTML, no links. */
function renderChatMarkdown(text) {
  if (!text) return null;
  // Split on paragraph boundaries to preserve line structure; keep trailing empty lines.
  const lines = String(text).split(/\n/);
  const nodes = [];
  lines.forEach((line, i) => {
    nodes.push(...renderInline(line, i));
    if (i < lines.length - 1) nodes.push(<br key={`br-${i}`} />);
  });
  return nodes;
}

function renderInline(line, lineIndex) {
  // Regex matches **bold**, *italic* (not preceded by alnum), or `code`.
  const re = /(\*\*([^*\n]+)\*\*)|(?:(?<![A-Za-z0-9])\*([^*\n]+)\*(?![A-Za-z0-9]))|(`([^`\n]+)`)/g;
  const out = [];
  let lastIdx = 0;
  let key = 0;
  let m;
  while ((m = re.exec(line)) !== null) {
    if (m.index > lastIdx) out.push(line.slice(lastIdx, m.index));
    if (m[2] != null) {
      out.push(<strong key={`l${lineIndex}-b-${key++}`} style={{ fontWeight: 800 }}>{m[2]}</strong>);
    } else if (m[3] != null) {
      out.push(<em key={`l${lineIndex}-i-${key++}`}>{m[3]}</em>);
    } else if (m[5] != null) {
      out.push(
        <code key={`l${lineIndex}-c-${key++}`} style={{
          background: "rgba(15,23,42,0.06)",
          padding: "1px 5px",
          borderRadius: 4,
          fontSize: "0.92em",
          fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        }}>{m[5]}</code>
      );
    }
    lastIdx = m.index + m[0].length;
  }
  if (lastIdx < line.length) out.push(line.slice(lastIdx));
  return out;
}

function AgentChatWidget({ context, open, setOpen }) {
  const isMobile = useIsMobile();
  const [messages, setMessages] = useState(() => [
    {
      role: "assistant",
      content: "Hi! I'm The Hot Corner assistant. Ask me about the selected slate, why the model favors a team, or how it's been doing lately.\n\n*These are model outputs, not guaranteed picks — please wager responsibly.*",
    },
  ]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);

  const listRef = useCallback((node) => {
    if (node) node.scrollTop = node.scrollHeight;
  }, []);

  const sendMessage = async (textOverride) => {
    const text = (textOverride ?? input).trim();
    if (!text || sending) return;
    const nextMessages = [...messages, { role: "user", content: text }];
    setMessages(nextMessages);
    setInput("");
    setSending(true);
    setError(null);
    try {
      const body = {
        messages: nextMessages.map(m => ({ role: m.role, content: m.content })),
        context,
      };
      const r = await fetch(CHAT_API, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (r.status === 429) {
        setError("You've hit today's message limit. Please try again tomorrow.");
        setSending(false);
        return;
      }
      if (!r.ok) {
        let detail = "";
        try { detail = (await r.json())?.message || ""; } catch {}
        throw new Error(`HTTP ${r.status}${detail ? `: ${detail}` : ""}`);
      }
      const data = await r.json();
      setMessages([...nextMessages, { role: "assistant", content: data.reply || "(no reply)" }]);
    } catch (e) {
      setError(String(e.message || e));
    } finally {
      setSending(false);
    }
  };

  return (
    <>
      {/* Floating launcher */}
      {!isMobile && <button
        type="button"
        aria-label={open ? "Close Hot Corner assistant" : "Open Hot Corner assistant"}
        onClick={() => setOpen(v => !v)}
        style={{
          position: "fixed",
          bottom: isMobile ? 16 : 20,
          right: isMobile ? 12 : 20,
          zIndex: 2147483000,
          width: isMobile ? 52 : 58,
          height: isMobile ? 52 : 58,
          borderRadius: "50%",
          border: "none",
          background: "#0B162B", display:"grid", placeItems:"center",
          color: "#0B1120",
          boxShadow: "0 4px 16px rgba(11,22,43,.22)", outlineOffset: 3,
          cursor: "pointer",
          fontSize: 26,
          fontFamily: "inherit",
          transition: "transform 0.15s ease",
          transform: open ? "scale(0.95)" : "scale(1)",
        }}
      >
        {open ? <span style={{color:"white"}}>×</span> :
          <svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">
            <path d="M7 4h18a4 4 0 0 1 4 4v12a4 4 0 0 1-4 4H15l-8 5v-5a4 4 0 0 1-4-4V8a4 4 0 0 1 4-4Z" stroke="#fff" strokeWidth="1.8" strokeLinejoin="round"/>
            <path d="M16 7.5 23 14l-7 6.5L9 14Z" fill="#F5A623"/><path d="M16 7.5v13L9 14Z" fill="#FDE0A3"/>
          </svg>}
      </button>}

      {open && (
        <div role="region" aria-label="Hot Corner assistant" onKeyDown={e=>{if(e.key==="Escape")setOpen(false)}}
          style={{
            position: "fixed",
            bottom: isMobile ? "max(12px, env(safe-area-inset-bottom))" : 90,
            right: isMobile ? 12 : 20,
            zIndex: 2147482999,
            width: 380,
            maxWidth: "calc(100vw - 32px)",
            height: 560,
            maxHeight: isMobile ? "calc(100dvh - 84px - env(safe-area-inset-bottom))" : "calc(100vh - 120px)",
            background: COL.card,
            borderRadius: 16,
            boxShadow: "0 24px 60px rgba(0,0,0,0.45)",
            border: `1px solid ${COL.border}`,
            display: "flex",
            flexDirection: "column",
            overflow: "hidden",
            fontFamily: "inherit",
          }}
        >
          <div style={{
            background: `linear-gradient(135deg, ${COL.bg} 0%, ${COL.card} 100%)`,
            padding: "14px 18px",
            color: COL.text,
            display: "flex",
            alignItems: "center",
            gap: 10,
          }}
          >
            <img
              src="/the-hot-corner-mark.svg"
              alt=""
              width={34}
              height={34}
              style={{ display: "block", borderRadius: 8, flexShrink: 0 }}
            />
            <div style={{ flex: 1, minWidth: 0 }}>
              <div style={{ fontSize: 14, fontWeight: 800, letterSpacing: 0.2, fontFamily: FONT_DISPLAY }}>The Hot Corner</div>
              <div style={{ fontSize: 11, fontWeight: 500, color: COL.textMuted }}>
                {context?.game_id ? "Viewing game" : (context?.date ? `Slate ${context.date}` : "Today")}
              </div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close"
              style={{
                background: "transparent",
                border: "none",
                color: COL.textSecondary,
                fontSize: 22,
                cursor: "pointer",
                padding: "0 4px",
              }}
            >×</button>
          </div>

          <div
            ref={listRef}
            style={{
              flex: 1,
              overflowY: "auto",
              padding: 14,
              background: COL.cardInner,
              display: "flex",
              flexDirection: "column",
              gap: 10,
            }}
          >
            {messages.map((m, i) => (
              <div
                key={i}
                style={{
                  alignSelf: m.role === "user" ? "flex-end" : "flex-start",
                  maxWidth: "88%",
                  padding: "10px 13px",
                  borderRadius: m.role === "user" ? "14px 14px 4px 14px" : "14px 14px 14px 4px",
                  background: m.role === "user" ? "var(--color-accent-primary)" : COL.card,
                  color: m.role === "user" ? "#0B1120" : COL.text,
                  border: m.role === "user" ? "none" : `1px solid ${COL.border}`,
                  fontSize: 13.5,
                  lineHeight: 1.5,
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  boxShadow: m.role === "assistant" ? "0 1px 2px rgba(15,23,42,0.04)" : "none",
                }}
              >
                {m.role === "assistant" ? renderChatMarkdown(m.content) : m.content}
              </div>
            ))}
            {sending && (
              <div style={{
                alignSelf: "flex-start",
                padding: "10px 13px",
                borderRadius: "14px 14px 14px 4px",
                background: COL.card,
                border: `1px solid ${COL.border}`,
                fontSize: 13,
                color: COL.textMuted,
                fontStyle: "italic",
              }}>
                Thinking…
              </div>
            )}
            {error && (
              <div style={{
                alignSelf: "stretch",
                padding: "8px 10px",
                borderRadius: 8,
                background: "rgba(239,68,68,0.08)",
                border: "1px solid rgba(239,68,68,0.25)",
                fontSize: 12,
                color: COL.negative,
              }}>
                {error}
              </div>
            )}
            {messages.length <= 1 && !sending && (
              <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 6 }}>
                {CHAT_SUGGESTIONS.map(s => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => sendMessage(s)}
                    style={{
                      textAlign: "left",
                      padding: "8px 12px",
                      borderRadius: 10,
                      border: `1px solid ${COL.border}`,
                      background: COL.card,
                      color: COL.text,
                      fontSize: 12.5,
                      fontWeight: 600,
                      cursor: "pointer",
                      fontFamily: "inherit",
                    }}
                  >{s}</button>
                ))}
              </div>
            )}
          </div>

          <form
            onSubmit={(e) => { e.preventDefault(); sendMessage(); }}
            style={{
              display: "flex",
              gap: 8,
              padding: 10,
              borderTop: `1px solid ${COL.border}`,
              background: COL.card,
            }}
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about the model…"
              disabled={sending}
              style={{
                flex: 1,
                border: `1px solid ${COL.border}`,
                borderRadius: 10,
                padding: "9px 12px",
                fontSize: 13.5,
                outline: "none",
                fontFamily: "inherit",
                color: COL.text,
              }}
            />
            <button
              type="submit"
              disabled={sending || !input.trim()}
              style={{
                background: "var(--color-accent-primary)",
                color: "#0B162B",
                border: "none",
                borderRadius: 10,
                padding: "0 14px",
                fontWeight: 700,
                fontSize: 13,
                cursor: sending || !input.trim() ? "not-allowed" : "pointer",
                opacity: sending || !input.trim() ? 0.55 : 1,
                fontFamily: "inherit",
              }}
            >Send</button>
          </form>
          <div style={{ padding: "4px 12px 8px", background: COL.card, fontSize: 11, color: COL.textMuted, textAlign: "center" }}>
            Replies are model outputs, not betting advice.
          </div>
        </div>
      )}
    </>
  );
}

/* ── Players tab ─────────────────────────────────────────────────────── */

function normalizePitcherName(name) {
  if (!name) return "";
  return String(name).trim().toLowerCase();
}

function pitcherNameMatches(a, b) {
  const na = normalizePitcherName(a);
  const nb = normalizePitcherName(b);
  if (!na || !nb) return false;
  if (na === nb) return true;
  const lastA = na.split(/\s+/).pop();
  const lastB = nb.split(/\s+/).pop();
  return lastA === lastB && lastA.length > 2;
}

/** Match starter to home/away using game SP names (avoids stale inverted is_home flags). */
function resolveGamePitcher(gamePitchers, game, side) {
  const spName = side === "home" ? game?.home_sp_name : game?.away_sp_name;
  if (spName) {
    const byName = gamePitchers.find((p) => pitcherNameMatches(p.pitcher_name, spName));
    if (byName) return byName;
  }
  const wantHome = side === "home";
  return gamePitchers.find((p) => {
    const isHome = p.is_home === true || p.is_home === "true";
    return wantHome ? isHome : !isHome;
  });
}


function propPctNum(p) {
  if (p == null || Number.isNaN(Number(p))) return null;
  return Number(p) * 100;
}

function hitCellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 68) return COL.positive;
  if (pct <= 52) return COL.negative;
  return COL.text;
}

function hits2CellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 28) return COL.positive;
  if (pct <= 16) return COL.negative;
  return COL.text;
}

function hrCellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 18) return COL.positive;
  if (pct <= 8) return COL.negative;
  return COL.text;
}

function kCellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 65) return COL.negative;
  if (pct <= 48) return COL.positive;
  return COL.text;
}

function bbCellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 35) return COL.positive;
  if (pct <= 22) return COL.negative;
  return COL.text;
}

function tbCellColor(pct) {
  if (pct == null) return COL.text;
  if (pct >= 42) return COL.positive;
  if (pct <= 26) return COL.negative;
  return COL.text;
}

function ouLineColor(pct) {
  if (pct == null) return COL.text;
  if (pct > 60) return COL.positive;
  if (pct < 40) return COL.negative;
  return COL.text;
}

const BATTER_PROP_LEAGUE_AVG = {
  p_hit: 61,
  p_2plus_hits: 22,
  p_hr: 12,
  p_k: 61,
  p_2plus_bases: 34,
  p_walk: 30,
};

const BATTER_PROP_DEFS = [
  { key: "p_hit", label: "Hit" },
  { key: "p_2plus_hits", label: "2+ Hits" },
  { key: "p_hr", label: "Home Run" },
  { key: "p_k", label: "Strikeout", invertColor: true },
  { key: "p_2plus_bases", label: "2+ Total Bases" },
  { key: "p_walk", label: "Walk" },
];

function ExpandedBatterCard({batter,teamTitle,opponent}) {
  const platoon=Number(batter.platoon_advantage);
  return <section className="pl-profile">
    <strong>{batter.batter_name} · {teamTitle} · #{displayBattingOrder(batter)}</strong>
    <p>Facing {opponent || batter.sp_name || "TBD"}
      {platoon===1?" · Platoon advantage":platoon===-1?" · Platoon disadvantage":""}</p>
    <dl>{[["Season xwOBA",batter.batter_xwoba_season],["30-day hit rate",batter.batter_hit_rate_30d],
      ["Matchup score",batter.matchup_score]].map(([label,v])=>
      <div key={label}><dt>{label}</dt><dd>{displayNum(v,3)}</dd></div>)}</dl>
    <div className="pl-prob"><span>Event</span><span>Model</span><span>Reference</span><span>Gap</span></div>
    {BATTER_PROP_DEFS.map(({key,label})=>{
      const pct=gameNum(batter[key])==null?null:propPctNum(batter[key]);
      const ref=BATTER_PROP_LEAGUE_AVG[key];
      return <div className="pl-prob" key={key}><span>{label}</span><b>{pctText(pct)}</b>
        <span>{ref}%</span><span>{pct==null?"—":signedText(pct-ref)+" pp"}</span></div>;
    })}
    <p>Reference percentages are fixed benchmarks. Gaps are in percentage points.</p>
  </section>;
}

function parsePitcherIp(ip) {
  if (ip == null || ip === "") return null;
  if (typeof ip === "number" && Number.isFinite(ip)) return ip;
  const s = String(ip).trim();
  if (!s) return null;
  if (s.includes(".")) {
    const [whole, frac] = s.split(".");
    const outs = Number(frac) || 0;
    return Number(whole) + outs / 3;
  }
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function formatPitcherStatActual(value, label) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (label === "IP") {
    const whole = Math.floor(n);
    const outs = Math.round((n - whole) * 3);
    return outs > 0 ? `${whole}.${outs}` : String(whole);
  }
  return Number.isInteger(n) ? String(n) : n.toFixed(1);
}

function PitcherPropCard({ pitcher, teamName, oppSpName, liveActuals, gameFinished, projectionOnly=false }) {
  if(!pitcher) return <div className="hc-panel pl-empty">{teamName} · No starter projections</div>;
  const kRows = [
    { label: "Over 3.5", key: "p_over_3_5" },
    { label: "Over 4.5", key: "p_over_4_5" },
    { label: "Over 5.5", key: "p_over_5_5" },
    { label: "Over 6.5", key: "p_over_6_5" },
    { label: "Over 7.5", key: "p_over_7_5" },
  ];
  const walkRows = [
    { label: "Over 0.5", key: "p_walks_over_0_5" },
    { label: "Over 1.5", key: "p_walks_over_1_5" },
    { label: "Over 2.5", key: "p_walks_over_2_5" },
    { label: "Over 3.5", key: "p_walks_over_3_5" },
    { label: "Over 4.5", key: "p_walks_over_4_5" },
  ];
  const hitRows = [
    { label: "Over 3.5", key: "p_hits_over_3_5" },
    { label: "Over 4.5", key: "p_hits_over_4_5" },
    { label: "Over 5.5", key: "p_hits_over_5_5" },
    { label: "Over 6.5", key: "p_hits_over_6_5" },
    { label: "Over 7.5", key: "p_hits_over_7_5" },
  ];
  const erRows = [
    { label: "Over 1.5", key: "p_er_over_1_5" },
    { label: "Over 2.5", key: "p_er_over_2_5" },
    { label: "Over 3.5", key: "p_er_over_3_5" },
    { label: "Over 4.5", key: "p_er_over_4_5" },
    { label: "Over 5.5", key: "p_er_over_5_5" },
  ];


  const ip=gameNum(pitcher.expected_ip);
  const stats=[
    ["IP","Innings pitched",ip,"ip",[]],
    ["K","Strikeouts",pitcher.lambda_k,"k",kRows],
    ["BB","Walks",pitcher.lambda_walks,"bb",walkRows],
    ["H","Hits allowed",pitcher.lambda_hits,"hits",hitRows],
    ["ER","Earned runs",pitcher.lambda_er,"er",erRows]
  ];
  const bar=({label,prob})=><span className="pl-bar" key={label}>
    <span>{label}</span><span aria-hidden="true"><i style={{width:prob*100+"%"}}/></span>
    <b>{Math.round(prob*100)}%</b>
  </span>;
  return <section className="hc-panel pl-starter" tabIndex={-1} id={"pl-p-"+pitcher.game_id+"-"+pitcher.pitcher_name}>
    <header><Logo team={teamName} size={38}/><div><strong>{pitcher.pitcher_name}</strong>
      <small>{teamName}{oppSpName && " · Opposing starter: "+oppSpName}</small></div></header>
    <table><thead><tr><th>Stat</th><th>Projected</th>{!projectionOnly&&<th>Actual</th>}<th>Model probability</th></tr></thead>
      <tbody>{stats.map(([key,label,v,actual,rows])=>{
        const [main,...others]=availableLines(pitcher,rows);
        const result=liveActuals?.[actual];
        return <tr key={key}><th><abbr title={label}>{key}</abbr></th>
          <td>{displayNum(v)}{key==="IP"&&v!=null&&<small>decimal</small>}</td>
          {!projectionOnly&&<td>{result==null?"—":formatPitcherStatActual(result,key)}
            {main&&<small>{lineOutcome(main.label,result,gameFinished)}</small>}</td>}
          <td>{!others.length?(main?bar(main):"—"):<details><summary aria-label={label+" probability lines"}>{bar(main)}</summary>
              {others.sort((a,b)=>parseFloat(a.label.slice(5))-parseFloat(b.label.slice(5))).map(bar)}
            </details>}
          </td></tr>;
      })}</tbody>
    </table>
    <details className="pl-more"><summary>Pitcher profile · Rates per nine innings</summary>
      <div>{stats.slice(1).map(([key,,v])=><span key={key}>{key}/9 <b>{ip>0 && gameNum(v)!=null?displayNum(9*v/ip):"—"}</b></span>)}</div>
      <p>Projected IP uses decimal innings. Actual IP uses baseball notation. Each main line has the available probability closest to 50%.</p>
    </details>
  </section>;
}

function formatScrollerDateLabel(dateStr) {
  if (!dateStr) return null;
  const d = new Date(`${dateStr}T12:00:00`);
  return {
    month: d.toLocaleDateString("en-US", { month: "short", timeZone: "America/Los_Angeles" }).toUpperCase(),
    day: d.toLocaleDateString("en-US", { day: "numeric", timeZone: "America/Los_Angeles" }),
  };
}

function playersScrollerInningLabel(liveRow) {
  if (!liveRow?.inningState || liveRow?.currentInning == null) return null;
  const s = liveRow.inningState.toUpperCase();
  let prefix = "MID";
  if (s.includes("TOP")) prefix = "TOP";
  else if (s.includes("BOT")) prefix = "BOT";
  else if (s.includes("MID")) prefix = "MID";
  return `${prefix} ${liveRow.currentInning}`;
}

function playersScrollerStatus(g, liveRow) {
  const detailed = liveRow?.status ?? g.status ?? "";
  const abstract = liveRow?.abstractGameState ?? null;
  const coded = liveRow?.codedGameState ?? null;
  const gamePostponed = isPostponedOrCancelled(detailed, abstract);
  const gameFinished = !gamePostponed && isMlbGameFinished(detailed, abstract, coded);
  const gameLive = !gameFinished && !gamePostponed && (isLiveStatus(detailed) || isLiveStatus(g.status));

  if (gamePostponed) return { label: "PPD", color: COL.textMuted, live: false };
  if (gameFinished) return { label: "FINAL", color: "var(--hc-muted)", live: false };
  if (gameLive) {
    const inn = playersScrollerInningLabel(liveRow);
    return { label: inn || "LIVE", color: COL.negative, live: true };
  }
  if (detailed.toLowerCase().includes("warmup")) {
    return { label: "WARMUP", color: "var(--hc-muted)", live: false };
  }
  if (detailed.toLowerCase().includes("delayed")) {
    return { label: "DELAY", color: COL.model, live: false };
  }
  const parts = formatFirstPitchParts(g.first_pitch_utc);
  if (parts?.et) {
    return { label: parts.et.toUpperCase(), color: "var(--hc-muted)", live: false };
  }
  return { label: "TBD", color: COL.textMuted, live: false };
}

function scrollerFinalScores(g, liveRow) {
  const detailed = liveRow?.status ?? g.status ?? "";
  const abstract = liveRow?.abstractGameState ?? null;
  const coded = liveRow?.codedGameState ?? null;
  if (!isMlbGameFinished(detailed, abstract, coded)) return null;
  const away = pickFinishedGameRuns(liveRow?.awayRuns, g.away_runs);
  const home = pickFinishedGameRuns(liveRow?.homeRuns, g.home_runs);
  if (away == null || home == null) return null;
  return { away: Number(away), home: Number(home) };
}

function PlayersGameScroller({ games, live, selectedGameId, onSelectGame, scheduleDate }) {
  const dateLabel = formatScrollerDateLabel(scheduleDate);

  useEffect(() => {
    const id = "mlb-live-pulse-kf";
    if (typeof document === "undefined" || document.getElementById(id)) return;
    const s = document.createElement("style");
    s.id = id;
    s.textContent = `@keyframes mlbLivePulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }`;
    document.head.appendChild(s);
  }, []);

  return (
    <div
      style={{
        display: "flex",
        alignItems: "stretch",
        marginBottom: 20,
        border: `1px solid ${COL.border}`,
        borderRadius: 10,
        overflow: "hidden",
        background: COL.card,
        boxShadow: "0 2px 8px rgba(0,0,0,0.15)",
      }}
    >
      {dateLabel && (
        <div
          style={{
            flexShrink: 0,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            padding: "10px 12px",
            borderRight: `1px solid ${COL.border}`,
            background: "var(--hc-stripe)",
            minWidth: 52,
          }}
        >
          <span style={{ fontSize: 10, fontWeight: 800, color: COL.model, letterSpacing: "0.08em", lineHeight: 1.2 }}>
            {dateLabel.month}
          </span>
          <span style={{ fontSize: 20, fontWeight: 900, color: COL.text, lineHeight: 1.1, marginTop: 2 }}>
            {dateLabel.day}
          </span>
        </div>
      )}
      <div
        style={{
          display: "flex",
          overflowX: "auto",
          flex: 1,
          scrollbarWidth: "thin",
        }}
      >
        {games.map((g, i) => {
          const active = String(g.game_id) === String(selectedGameId);
          const liveRow = live?.[g.game_id];
          const status = playersScrollerStatus(g, liveRow);
          const abA = teamAbbr(g.away_team);
          const abH = teamAbbr(g.home_team);
          const finalScores = scrollerFinalScores(g, liveRow);

          const teamRow = (team, abbr, score, isWinner) => (
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, width: "100%" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
                <Logo team={team} size={20} />
                <span style={{ fontSize: 13, fontWeight: 800, color: COL.text, letterSpacing: "0.04em" }}>{abbr}</span>
              </div>
              {score != null && (
                <span style={{
                  fontFamily: FONT_MONO,
                  fontSize: 13,
                  fontWeight: 800,
                  fontVariantNumeric: "tabular-nums",
                  color: isWinner ? COL.positive : COL.textMuted,
                  flexShrink: 0,
                }}>
                  {score}
                </span>
              )}
            </div>
          );

          return (
            <button
              key={g.game_id}
              type="button"
              onClick={() => onSelectGame(g.game_id)}
              title={`${g.away_team} @ ${g.home_team}`}
              style={{
                flexShrink: 0,
                fontFamily: "inherit",
                cursor: "pointer",
                padding: "10px 14px",
                minWidth: finalScores ? 118 : 108,
                border: "none",
                borderRight: i < games.length - 1 ? `1px solid ${COL.border}` : "none",
                borderBottom: active ? `3px solid ${COL.model}` : "3px solid transparent",
                background: active ? "rgba(245,158,11,0.08)" : COL.card,
                transition: "background 0.12s ease, border-color 0.12s ease",
              }}
            >
              <div
                style={{
                  fontSize: 10,
                  fontWeight: 800,
                  color: status.color,
                  textTransform: "uppercase",
                  letterSpacing: "0.06em",
                  textAlign: "center",
                  marginBottom: 8,
                  minHeight: 14,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: 4,
                }}
              >
                {status.live && (
                  <span
                    style={{
                      width: 5,
                      height: 5,
                      borderRadius: "50%",
                      background: COL.negative,
                      flexShrink: 0,
                      animation: "mlbLivePulse 1.6s ease-in-out infinite",
                    }}
                  />
                )}
                {status.label}
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                {teamRow(
                  g.away_team,
                  abA,
                  finalScores?.away,
                  finalScores && finalScores.away > finalScores.home,
                )}
                {teamRow(
                  g.home_team,
                  abH,
                  finalScores?.home,
                  finalScores && finalScores.home > finalScores.away,
                )}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}

const pitcherColumns=[
  ["lambda_k","K","Strikeouts"],["expected_ip","IP","Decimal innings"],
  ["lambda_walks","BB","Walks"],["lambda_hits","H","Hits allowed"],["lambda_er","ER","Earned runs"]
];
const batterColumns=BATTER_PROP_DEFS.map(({key,label},i)=>[key,["Hit","2+ H","HR","K","2+ TB","BB"][i],label]);

function PlayerRankings({games,batters,pitchers,pitching,onMatchup}){
  const compact=useIsMobile(820);
  const columns=pitching?pitcherColumns:batterColumns;
  const [sort,setSort]=useState({stat:columns[0][0],asc:false});
  const [filters,setFilters]=useState({query:"",team:"",status:""});
  const [selected,select]=useState(null);
  const bind=k=>({value:filters[k],onChange:event=>setFilters({...filters,[k]:event.target.value})});
  const entries=useMemo(()=>games.flatMap(g=>{
    const staff=pitchers.filter(p=>String(p.game_id)===String(g.game_id));
    const lineup=prepareGameBatterLineups(batters,g.game_id);
    const sp={home:resolveGamePitcher(staff,g,"home"),away:resolveGamePitcher(staff,g,"away")};
    return ["away","home"].flatMap(side=>{
      const opp=side==="away"?"home":"away";
      return (pitching?[sp[side]].filter(Boolean):lineup[side]).map(p=>({
        id:[g.game_id,side,p.pitcher_id??p.batter_id??p.pitcher_name??p.batter_name].join("/"),
        player:p,name:(pitching?p.pitcher_name:p.batter_name)||"Unknown",
        team:g[side+"_team"],opponent:sp[opp]?.pitcher_name||g[opp+"_sp_name"],
        status:isLineupConfirmed(p)?"Confirmed":"Projected",game:g
      }));
    });
  }),[games,batters,pitchers,pitching]);
  const rows=rankedPlayers(entries,{...filters,...sort});
  const teams=[...new Set(entries.map(r=>r.team))].sort();
  const ranking=columns.find(c=>c[0]===sort.stat)[2];
  const visible=compact?columns.filter(([key])=>key===sort.stat):columns;
  const chosen=rows.find(r=>r.id===selected);
  const format=v=>gameNum(v)==null?"—":pitching?displayNum(v):pctText(v*100);
  return <section className="pr-board">
    <div className="pr-filter">
      <input type="search" placeholder="Search players" aria-label="Search rankings" {...bind("query")}/>
      <select aria-label="Team" {...bind("team")}><option value="">All teams</option>
        {teams.map(t=><option key={t}>{t}</option>)}</select>
      {!pitching&&<select aria-label="Lineup status" {...bind("status")}><option value="">All lineups</option>
        <option>Confirmed</option><option>Projected</option></select>}
      <button onClick={()=>setFilters({team:"",query:"",status:""})}>Reset filters</button>
    </div>
    {compact&&<div className="pr-sort">
      <select aria-label="Rank players by" value={sort.stat} onChange={e=>setSort({stat:e.target.value,asc:false})}>
        {columns.map(([key,label,title])=><option key={key} value={key}>{title}</option>)}
      </select>
      <button onClick={()=>setSort({...sort,asc:!sort.asc})}>{sort.asc?"Lowest ↑":"Highest ↓"}</button>
    </div>}
    <p className="pl-hint" aria-live="polite">{rows.length} of {entries.length} projections · {ranking}, {sort.asc?"lowest":"highest"} first · Select a player for their profile</p>
    {chosen&&<div className="pr-detail hc-panel">
      <div><button onClick={()=>onMatchup(chosen)}>View matchup →</button>
        <button onClick={()=>select(null)}>Close profile</button></div>
      {pitching?<PitcherPropCard key={chosen.id} pitcher={chosen.player} teamName={chosen.team} oppSpName={chosen.opponent} projectionOnly/>:
        <ExpandedBatterCard batter={chosen.player} teamTitle={chosen.team} opponent={chosen.opponent}/>}
    </div>}
    {!rows.length?<p className="hc-panel pl-empty">{entries.length?"No matches. Try changing the filters.":"No projections available for this date."}</p>:
      <div className="hc-panel pr-scroll" tabIndex={0} role="region" aria-label="Sortable player rankings">
        <table><thead><tr><th>#</th><th>Player</th>{!compact&&<th>Matchup</th>}
          {visible.map(([key,label,title])=><th key={key} aria-sort={sort.stat===key?(sort.asc?"ascending":"descending"):"none"}>
            <button title={title} aria-label={"Sort by "+title} onClick={()=>setSort({stat:key,asc:key===sort.stat&&!sort.asc})}>
              {label} {sort.stat===key?(sort.asc?"↑":"↓"):"↕"}</button></th>)}</tr></thead>
          <tbody>{rows.map((r,i)=><tr key={r.id} data-open={r===chosen}>
            <td>{gameNum(r.player[sort.stat])==null?"—":i+1}</td>
            <th scope="row"><button aria-expanded={r===chosen} onClick={()=>{
              select(r===chosen?null:r.id);
              if(r!==chosen)requestAnimationFrame(()=>document.querySelector(".pr-detail")?.scrollIntoView({block:"nearest"}));
            }}><Logo team={r.team} size={28}/><span>{r.name}<small>{teamAbbr(r.team)} · {pitching?"Starter":r.status}</small>
              {compact&&<small>{teamAbbr(r.game.away_team)} @ {teamAbbr(r.game.home_team)} · {formatFirstPitchET(r.game.first_pitch_utc)}</small>}</span> ›</button></th>
            {!compact&&<td>{teamAbbr(r.game.away_team)} @ {teamAbbr(r.game.home_team)}<small>{formatFirstPitchET(r.game.first_pitch_utc)}</small></td>}
            {visible.map(([key])=><td key={key} data-sorted={sort.stat===key}>{format(r.player[key])}</td>)}
          </tr>)}</tbody>
        </table>
      </div>}
  </section>;
}

function playerRows(rows) {
  return Array.isArray(rows) ? rows.filter(row => row?.game_id != null) : [];
}

class PlayersBoundary extends Component {
  state = { error: null };
  static getDerivedStateFromError(error) {
    return { error: String(error?.message || error || "Unknown render error") };
  }
  render() {
    if (!this.state.error) return this.props.children;
    return <Notice title="Couldn’t display player projections" retry={() => {
      this.props.reload();
      this.setState({error:null});
    }}>
      <span style={{overflowWrap:"anywhere"}}>Error details · {this.state.error}</span>
    </Notice>;
  }
}

function PlayersTab(props) {
  if (props.loading) return <p role="status">Loading player projections…</p>;
  if (!props.games?.length) return <p role="status">No games scheduled for this date.</p>;
  return <PlayerContent {...props} batters={playerRows(props.batters)} pitchers={playerRows(props.pitchers)}/>;
}

function PlayerContent({ games, batters, pitchers, loading, selectedGameId, onSelectGame, live, scheduleDate }) {
  const isMobile = useIsMobile(1060);
  const [expandedBatterId, setExpandedBatterId] = useState(null);

  const [query,setQuery]=useState("");
  const [view,setView]=useState("All");
  const [mode,setMode]=useState("Game matchups");
  const activeGameId=games.find(g=>String(g.game_id)===String(selectedGameId))?.game_id ?? games[0]?.game_id ?? null;
  const activeGame = games.find((g) => String(g.game_id) === String(activeGameId));

  const { home: homeBatters, away: awayBatters } = useMemo(
    () => prepareGameBatterLineups(batters, activeGameId),
    [batters, activeGameId],
  );
  const gamePitchers = useMemo(
    () => pitchers.filter((p) => String(p.game_id) === String(activeGameId)),
    [pitchers, activeGameId],
  );

  const homePitcher = resolveGamePitcher(gamePitchers, activeGame, "home");
  const awayPitcher = resolveGamePitcher(gamePitchers, activeGame, "away");

  const homeTeam = activeGame?.home_team || homePitcher?.home_team || homeBatters[0]?.home_team || "Home";
  const awayTeam = activeGame?.away_team || awayPitcher?.away_team || awayBatters[0]?.away_team || "Away";
  const themeHome = getTeamTheme(homeTeam);
  const themeAway = getTeamTheme(awayTeam);

  const liveRow = live?.[activeGameId];
  const detailed = liveRow?.status ?? activeGame?.status ?? "";
  const abstract = liveRow?.abstractGameState ?? null;
  const coded = liveRow?.codedGameState ?? null;
  const gamePostponed = isPostponedOrCancelled(detailed, abstract);
  const gameFinished = !gamePostponed && isMlbGameFinished(detailed, abstract, coded);
  const gameLive = !gameFinished && !gamePostponed && (isLiveStatus(detailed) || isLiveStatus(activeGame?.status));
  const showBoxScore = gameLive || gameFinished;
  const gameFeed = useMlbGameFeed(activeGameId, showBoxScore, gameLive);

  const homePitcherLive = showBoxScore
    ? findFeedPitcherActuals(gameFeed?.homePitchers, homePitcher?.pitcher_name, homePitcher?.pitcher_id)
    : null;
  const awayPitcherLive = showBoxScore
    ? findFeedPitcherActuals(gameFeed?.awayPitchers, awayPitcher?.pitcher_name, awayPitcher?.pitcher_id)
    : null;

  if (loading) {
    return <p style={{ color: COL.textSecondary, fontSize: 14, textAlign: "center", marginTop: "3rem" }}>Loading player props…</p>;
  }

  if (!games.length) {
    return (
      <p style={{ color: COL.textSecondary, fontSize: 14, textAlign: "center", marginTop: "3rem" }}>
        No games scheduled for this date.
      </p>
    );
  }

  const [jump,setJump]=useState(null);
  useEffect(()=>{
    if(!jump || loading || String(activeGameId)!==String(jump.game))return;
    const target=document.getElementById(jump.id);
    if(target){target.focus({preventScroll:true});target.scrollIntoView({block:"center"})}
  },[jump,activeGameId,loading]);
  const results=query.trim()?games.flatMap(game=>{
    const lineup=prepareGameBatterLineups(batters,game.game_id).all;
    const staff=pitchers.filter(p=>String(p.game_id)===String(game.game_id));
    return [...staff,...lineup].filter(p=>playerMatches(p.pitcher_name||p.batter_name,query))
      .map(p=>({game,p}));
  }):[];
  const chooseGame=id=>{setJump(null);onSelectGame(id);setExpandedBatterId(null);setQuery("")};
  return (
    <div className="pl-page">
      <div className="hc-title"><h1>Players</h1><span>{games.length} {games.length===1?"game":"games"}</span></div>
      <div className="pl-tools"><div>{["Game matchups","Batter rankings","Pitcher rankings"].map(m=>
        <button key={m} aria-pressed={mode===m} onClick={()=>{setJump(null);setMode(m)}}>{m}</button>)}</div></div>
      {mode!=="Game matchups"?<PlayerRankings key={mode} games={games} batters={batters} pitchers={pitchers}
        pitching={mode==="Pitcher rankings"} onMatchup={({game,player:p})=>{
          chooseGame(game.game_id);
          setView("All"); setMode("Game matchups");
          if(p.batter_name)setExpandedBatterId(p.game_id+"-"+p.batter_id);
          setJump({game:game.game_id,id:p.pitcher_name?"pl-p-"+game.game_id+"-"+p.pitcher_name:"pl-b-"+game.game_id+"-"+p.batter_id});
        }}/> : <>
      <div className="pl-tools pl-sub">
        <div>{["All","Pitchers","Batters"].map(v=><button key={v} aria-pressed={view===v} onClick={()=>setView(v)}>{v}</button>)}</div>
        <input type="search" placeholder="Search all players" aria-label="Search players across games" value={query} onChange={e=>setQuery(e.target.value)} onKeyDown={e=>{if(e.key==="Escape")setQuery("")}}/>
      </div>
      {query.trim() && <div className="pl-results hc-panel">
        {!results.length && <p>No matching player projections for this date.</p>}
        {results.map(({game,p},i)=><button key={i} onClick={()=>{
          chooseGame(game.game_id);
          setJump({game:game.game_id,id:p.pitcher_name?"pl-p-"+game.game_id+"-"+p.pitcher_name:"pl-b-"+game.game_id+"-"+p.batter_id});
          setView(p.pitcher_name?"Pitchers":"Batters");
          if(p.batter_name)setExpandedBatterId(p.game_id+"-"+p.batter_id);
        }}><strong>{p.pitcher_name||p.batter_name}</strong>
        <span>{p.pitcher_name?"Pitcher":"Batter"} · {teamAbbr(game.away_team)} @ {teamAbbr(game.home_team)} · {formatFirstPitchET(game.first_pitch_utc)}</span></button>)}
      </div>}
      <PlayersGameScroller
        games={games}
        live={live}
        selectedGameId={activeGameId}
        onSelectGame={chooseGame}
        scheduleDate={scheduleDate}
      />

      <div className="pl-match"><Logo team={awayTeam} size={28}/>{awayTeam} @ {homeTeam}<Logo team={homeTeam} size={28}/></div>
      {view!=="Batters" && <><h2>Starting pitchers</h2>
      <div style={{ display: "flex", flexDirection: isMobile ? "column" : "row", gap: 16, flexWrap: isMobile ? "nowrap" : "wrap", marginBottom: 24 }}>
        <div style={{ flex: isMobile ? "none" : 1, minWidth: 0, width: isMobile ? "100%" : undefined }}>
          <PitcherPropCard gameFinished={gameFinished} key={activeGameId} pitcher={awayPitcher} teamName={awayTeam} oppSpName={homePitcher?.pitcher_name} liveActuals={awayPitcherLive} />
        </div>
        <div style={{ flex: isMobile ? "none" : 1, minWidth: 0, width: isMobile ? "100%" : undefined }}>
          <PitcherPropCard gameFinished={gameFinished} key={activeGameId} pitcher={homePitcher} teamName={homeTeam} oppSpName={awayPitcher?.pitcher_name} liveActuals={homePitcherLive} />
        </div>
      </div>

      </>}
      {view!=="Pitchers" && <><h2>Batting lineups</h2>
      <p className="pl-hint">Select a batter for their projections and recent statistics.</p>
      <BatterPropLineupPair
        homeTeam={homeTeam}
        awayTeam={awayTeam}
        homeBatters={homeBatters}
        awayBatters={awayBatters}
        {...starters(activeGame,homePitcher,awayPitcher)}
                  Logo={Logo}
        themeHome={themeHome}
        themeAway={themeAway}
        expandedBatterId={expandedBatterId}
        onToggleBatter={(id) => setExpandedBatterId((cur) => (cur === id ? null : id))}
        findGameLine={findFeedBatterGameLine}
        feedHomeBatters={gameFeed?.homeBatters}
        feedAwayBatters={gameFeed?.awayBatters}
        showBoxScore={showBoxScore}
        gameFinished={gameFinished}
        renderExpanded={(batter, teamTitle, opponent) => (
          <ExpandedBatterCard batter={batter} teamTitle={teamTitle} opponent={opponent} />
        )}
      /></>}
      </>}
    </div>
  );
}

export default function App() {
  const [games, setGames] = useState([]);
  const [loading, setLoading] = useState(true);
  const [date, setDate] = useState(getInitialDateFromUrl);
  const [detailGameId, setDetailGameId] = useState(readHashGameId);
  const [lastUpdated, setLastUpdated] = useState(null);
  const [refreshing, setRefreshing] = useState(false);
  const [board,setBoard]=useState({mode:"Overview",query:"",status:"all",sort:"slate",signals:false});
  const [mainTab, setMainTab] = useState("games");
  const [chatOpen,setChatOpen] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const isMobile = useIsMobile();
  const [accuracyRefreshKey, setAccuracyRefreshKey] = useState(0);
  const [playersError,setPlayersError] = useState(false);
  const [playersBatters, setPlayersBatters] = useState([]);
  const [playersPitchers, setPlayersPitchers] = useState([]);
  const [playersLoading, setPlayersLoading] = useState(false);
  const [selectedPlayerGameId, setSelectedPlayerGameId] = useState(null);
  const prevMainTabRef = useRef(null);
  const prevFinalGameIdsRef = useRef(null);

  const seasonYear = useMemo(() => parseInt(date.slice(0, 4), 10) || new Date().getFullYear(), [date]);

  const gameIds = useMemo(() => games.map(g => g.game_id).filter(Boolean), [games]);
  const live = useLiveScores(date);

  const needsBoxscorePoll = useMemo(() => games.some(g => {
    const lr = live[g.game_id];
    const detailed = lr?.status ?? g.status ?? "";
    const abstract = lr?.abstractGameState ?? null;
    const coded = lr?.codedGameState ?? null;
    if (isPostponedOrCancelled(detailed, abstract)) return false;
    if (isMlbGameFinished(detailed, abstract, coded)) return false;
    const st = detailed.toLowerCase();
    return st.includes("progress") || st === "live" || st.includes("in progress");
  }), [games, live]);

  const sortedGames = useMemo(() => {
    if (!games.length) return [];
    return [...games].sort((a, b) => {
      const ka = dashboardSortKey(a, live);
      const kb = dashboardSortKey(b, live);
      if (ka !== kb) return ka - kb;
      const ta = a.first_pitch_utc ? new Date(a.first_pitch_utc).getTime() : 0;
      const tb = b.first_pitch_utc ? new Date(b.first_pitch_utc).getTime() : 0;
      return ta - tb;
    });
  }, [games, live]);

  const [boxRefresh, setBoxRefresh] = useState(0);
  useEffect(() => {
    if (!needsBoxscorePoll) return;
    const id = setInterval(() => setBoxRefresh(x => x + 1), 30000);
    return () => clearInterval(id);
  }, [needsBoxscorePoll]);

  const enrich = useGameEnrichment(gameIds, seasonYear, boxRefresh, date);
  const allStandings = useAllTeamStandings(seasonYear, date, games.length > 0);

  const [scheduleError,setScheduleError] = useState(false);
  const gamesRequest = useRef(0);
  const propsRequest = useRef(0);
  const fetchGames = useCallback((showRefreshing = false) => {
    const id = ++gamesRequest.current;
    setScheduleError(false);
    if (showRefreshing) setRefreshing(true);
    fetch(`${API}?date=${date}`)
      .then(r => { if(!r.ok) throw Error("Schedule unavailable"); return r.json(); })
      .then(d => {
        if (id !== gamesRequest.current) return;
        if(!Array.isArray(d.games)) throw Error("Missing games");
        setGames(d.games || []);
        setLastUpdated(new Date());
        setLoading(false);
        setRefreshing(false);
      })
      .catch(() => { if (id === gamesRequest.current) { setScheduleError(true); setLoading(false); setRefreshing(false); } });
  }, [date]);

  const fetchPlayers = useCallback((force = false) => {
    const id = ++propsRequest.current;
    setPlayersError(false);
    setPlayersLoading(true);
    fetchPlayersData(date, { force })
      .then(d => {
        if (id !== propsRequest.current) return;
        if (!Array.isArray(d?.batters) && !Array.isArray(d?.pitchers)) throw new Error("Missing player data");
        setPlayersBatters(filterBattersForDisplay(playerRows(d.batters)));
        setPlayersPitchers(playerRows(d.pitchers));
        setLastUpdated(new Date());
      })
      .catch(() => {
        if (id !== propsRequest.current) return;
        playersCache.delete(date);
        setPlayersError(true);
      })
      .finally(() => { if (id === propsRequest.current) setPlayersLoading(false); });
  }, [date]);

  // eslint-disable-next-line react-hooks/set-state-in-effect -- reset loading then async fetch
  useEffect(() => {
    setLoading(true);
    setGames([]);
    setPlayersBatters([]);
    setPlayersPitchers([]);
    setLastUpdated(null);
    fetchGames();
    return () => { gamesRequest.current++; propsRequest.current++; };
  }, [date, fetchGames]);

  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => { setSelectedPlayerGameId(null); }, [date]);

  useEffect(() => {
    if (mainTab === "players" || detailGameId) fetchPlayers();
  }, [mainTab, detailGameId, date, fetchPlayers]);

  useEffect(() => {
    if (mainTab !== "players" || !sortedGames.length || selectedPlayerGameId != null) return;
    setSelectedPlayerGameId(sortedGames[0].game_id);
  }, [mainTab, sortedGames, selectedPlayerGameId]);

  // Reset “new final” detection when the displayed date changes
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => { prevFinalGameIdsRef.current = null; }, [date]);

  // Re-fetch model accuracy when any slate game is newly final (MLB live feed or game status in API)
  useEffect(() => {
    if (!games.length) return;
    const nowFinal = new Set();
    for (const g of games) {
      if (g == null || g.game_id == null) continue;
      const lr = live?.[g.game_id];
      const detailed = lr?.status ?? g.status ?? "";
      const abstract = lr?.abstractGameState ?? null;
      const coded = lr?.codedGameState ?? null;
      if (isMlbGameFinished(detailed, abstract, coded)) {
        nowFinal.add(String(g.game_id));
      }
    }
    if (prevFinalGameIdsRef.current == null) {
      prevFinalGameIdsRef.current = nowFinal;
      return;
    }
    for (const id of nowFinal) {
      if (!prevFinalGameIdsRef.current.has(id)) {
        setAccuracyRefreshKey((k) => k + 1);
        break;
      }
    }
    prevFinalGameIdsRef.current = nowFinal;
  }, [live, games]);

  // Fresh accuracy pull when user opens the Model Accuracy tab
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => {
    if (mainTab === "accuracy" && prevMainTabRef.current !== "accuracy" && !detailGameId) {
      setAccuracyRefreshKey((k) => k + 1);
    }
    prevMainTabRef.current = mainTab;
  }, [mainTab, detailGameId]);

  useEffect(() => {
    const interval = setInterval(() => {
      if (date === pacificTodayStr() && isGameHours()) fetchGames(true);
    }, REFRESH_INTERVAL);
    return () => clearInterval(interval);
  }, [fetchGames, date]);

  const detailGame = useMemo(
    () => sortedGames.find((x) => String(x.game_id) === String(detailGameId)),
    [sortedGames, detailGameId],
  );

  const openGameDetail = useCallback((pk) => {
    const url = new URL(window.location.href);
    url.searchParams.set("date", date);
    url.hash = `game=${pk}`;
    window.history.pushState({}, "", url);
    setDetailGameId(String(pk));
    window.scrollTo(0,0);
  }, [date]);

  const closeGameDetail = useCallback(() => {
    window.scrollTo(0,0);
    const url = new URL(window.location.href);
    url.hash = "";
    window.history.pushState({}, "", url);
    setDetailGameId(null);
  }, []);

  const navigateToTab = useCallback((tabId) => {
    if (detailGameId) closeGameDetail();
    setMainTab(tabId);
    setMenuOpen(false);
  }, [detailGameId, closeGameDetail]);

  useEffect(() => {
    const onHash = () => setDetailGameId(readHashGameId());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    let title = "The Hot Corner — MLB Predictions";
    if (detailGameId) {
      const label = detailGame
        ? `${detailGame.away_team} @ ${detailGame.home_team}`
        : `Game ${detailGameId}`;
      title = `The Hot Corner — ${label}`;
    } else if (mainTab === "edges") {
      title = "The Hot Corner — Top Edges";
    } else if (mainTab === "trends") {
      title = "The Hot Corner — Trends";
    } else if (mainTab === "standings") {
      title = "The Hot Corner — Standings";
    } else if (mainTab === "transactions") {
      title = "The Hot Corner — Transactions";
    } else if (mainTab === "accuracy") {
      title = "The Hot Corner — Model Performance";
    } else if (mainTab === "players") {
      title = "The Hot Corner — Players";
    } else if (mainTab === "about") {
      title = "The Hot Corner — About";
    }
    document.title = title;
  }, [mainTab, detailGameId, detailGame]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.gtag !== "function") return;
    let title = "The Hot Corner — MLB Predictions";
    let path = "/";
    if (detailGameId) {
      const label = detailGame
        ? `${detailGame.away_team} @ ${detailGame.home_team}`
        : `Game ${detailGameId}`;
      title = `The Hot Corner — ${label}`;
      path = `/game/${detailGameId}`;
    } else if (mainTab === "edges") {
      title = "The Hot Corner — Top Edges";
      path = "/edges";
    } else if (mainTab === "trends") {
      title = "The Hot Corner — Trends";
      path = "/trends";
    } else if (mainTab === "standings") {
      title = "The Hot Corner — Standings";
      path = "/standings";
    } else if (mainTab === "transactions") {
      title = "The Hot Corner — Transactions";
      path = "/transactions";
    } else if (mainTab === "accuracy") {
      title = "The Hot Corner — Model Performance";
      path = "/accuracy";
    } else if (mainTab === "players") {
      title = "The Hot Corner — Players";
      path = "/players";
    } else if (mainTab === "about") {
      title = "The Hot Corner — About";
      path = "/about";
    }
    window.gtag("event", "page_view", {
      page_title: title,
      page_location: window.location.href,
      page_path: path,
    });
  }, [mainTab, detailGameId, detailGame]);

  useEffect(() => {
    const onPop = () => {
      setDetailGameId(readHashGameId());
      try {
        const p = new URLSearchParams(window.location.search).get("date");
        if (p && /^\d{4}-\d{2}-\d{2}$/.test(p)) setDate(p);
      } catch {
        /* ignore */
      }
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const applyDate = useCallback((d) => {
    setDate(d);
    setDetailGameId(null);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("date", d);
      url.hash = "";
      window.history.replaceState({}, "", url);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    if (!isMobile) setMenuOpen(false);
  }, [isMobile]);

  useEffect(() => {
    setMenuOpen(false);
  }, [detailGameId]);

  const headerDateLabel = new Date(date + "T12:00:00Z").toLocaleDateString("en-US", {
    timeZone: "America/Los_Angeles",
    month: "long",
    day: "numeric",
    year: "numeric",
  });

  return (
    <div className="hc-app" style={{ background: COL.bg, minHeight: "100vh", width: "100%", fontFamily: FONT_BODY, color: COL.text }}>
      <Masthead tabs={NAV_TABS} active={detailGameId ? "games" : mainTab}
        open={menuOpen} setOpen={v=>{setMenuOpen(v);if(v)setChatOpen(false)}}
        chatOpen={chatOpen} toggleChat={()=>{setMenuOpen(false);setChatOpen(v=>!v)}}
        choose={id=>{navigateToTab(id);window.scrollTo(0,0);}}
        preload={id=>{
          if(id==="trends") prefetchTrends(date);
          if(id==="edges") prefetchEdges(date);
          if(id==="players") prefetchPlayers(date);
          if(id==="standings") prefetchStandings(date);
          if(id==="transactions") prefetchTransactions(date);
        }}/>
      {(detailGameId || !["accuracy","about"].includes(mainTab)) &&
        <SlateBar day={date} today={pacificTodayStr()} label={headerDateLabel}
          pick={d=>{if(d===date)return; if(detailGameId)setMainTab("games");applyDate(d);window.scrollTo(0,0);}}
          busy={refreshing || (mainTab==="players" && playersLoading)}
          refresh={detailGameId || mainTab==="games" ? ()=>fetchGames(true)
            : mainTab==="players" ? ()=>fetchPlayers(true) : null}
          updated={lastUpdated && (detailGameId || ["games","players"].includes(mainTab)) ? "Fetched "+formatTime(lastUpdated) : null}/>}
      <main className="hc-width hc-main">
        {!detailGameId && mainTab==="games" &&
          <div className="hc-title"><h1>MLB Games</h1>
          {!loading && !scheduleError && <span>{games.length} {games.length===1?"game":"games"}</span>}</div>}
        {scheduleError && (detailGameId || ["games","players"].includes(mainTab)) &&
          <Notice title="Couldn’t refresh the schedule" retry={()=>fetchGames(true)}>
            {games.length?"Showing previously loaded games.":"Check your connection and try again."}
          </Notice>}
        {detailGameId && loading && (
          <p style={{ color: COL.textSecondary, fontSize: 14, textAlign: "center", marginTop: "2rem" }}>Loading…</p>
        )}
        {detailGameId && !loading && !scheduleError && !detailGame && (
          <div style={{ padding: "24px 0 8px", textAlign: "center" }}>
            <p style={{ color: COL.textSecondary, fontSize: 14, marginBottom: 16 }}>No game <code style={{ fontSize: 13 }}>{detailGameId}</code> on {date}. Try another date.</p>
            <button
              type="button"
              onClick={closeGameDetail}
              style={{
                fontSize: 13,
                fontWeight: 600,
                color: COL.model,
                background: COL.controlBg,
                border: `1px solid ${COL.controlBorder}`,
                borderRadius: 10,
                padding: "8px 16px",
                cursor: "pointer",
                fontFamily: "inherit",
              }}
            >
              ← Back to schedule
            </button>
          </div>
        )}
        {detailGameId && !loading && detailGame && (
          <GameDetailRoute
            g={detailGame}
            live={live}
            enrich={enrich}
            seasonYear={seasonYear}
            onBack={closeGameDetail}
            lastUpdatedAt={lastUpdated}
            propsBatters={playersBatters}
            propsPitchers={playersPitchers}
            propsLoading={playersLoading}
          />
        )}
        {!detailGameId && mainTab === "games" && loading && (
          <Notice title="Loading games…">{headerDateLabel}</Notice>
        )}
        {!detailGameId && mainTab === "games" && !loading && !scheduleError && games.length === 0 &&
          <Notice title="No predictions available">
            {date < pacificTodayStr() ? "There are no archived predictions for this date." : "Try another date or check back after the next update."}
          </Notice>}
        {!detailGameId && mainTab === "games" && !loading && games.length > 0 && (
          <GamesTable options={board} setOptions={setBoard}
            sortedGames={sortedGames}
            live={live}
            enrich={enrich}
            onOpenDetail={openGameDetail}
            standingsMap={allStandings}
            scheduleDate={date}
          />
        )}
        {!detailGameId && mainTab === "players" && (
          <PlayersBoundary key={date} reload={()=>fetchPlayers(true)}>
          {playersError && <Notice title="Couldn’t load player projections" retry={()=>fetchPlayers(true)}>Some projections may be missing or out of date.</Notice>}
          <PlayersTab key={date}
            games={sortedGames}
            batters={playersBatters}
            pitchers={playersPitchers}
            loading={playersLoading || loading}
            selectedGameId={selectedPlayerGameId}
            onSelectGame={setSelectedPlayerGameId}
            live={live}
            scheduleDate={date}
          />
          </PlayersBoundary>
        )}
        {!detailGameId && mainTab === "edges" && (
          <TopEdgesPanel games={sortedGames} live={live} key={date} enabled date={date} refreshKey={accuracyRefreshKey} />
        )}
        {!detailGameId && mainTab === "trends" && (
          <TrendsPanel key={date}
            enabled
            refreshKey={accuracyRefreshKey}
            onGoToEdges={() => setMainTab("edges")}
            games={sortedGames}
            live={live}
            date={date}
          />
        )}
        {!detailGameId && mainTab === "standings" && (
          <StandingsPanel key={date} enabled date={date} refreshKey={accuracyRefreshKey} />
        )}
        {!detailGameId && mainTab === "transactions" && (
          <TransactionsPanel key={date} enabled date={date} refreshKey={accuracyRefreshKey} />
        )}
        {!detailGameId && mainTab === "accuracy" && (
          <ModelPerformancePanel enabled refreshKey={accuracyRefreshKey} />
        )}
        {!detailGameId && mainTab === "about" && (
          <About navigate={navigateToTab} />
        )}

        <footer><span>© 2026 The Hot Corner</span><AuthorCredit /></footer>
      </main>
      <AgentChatWidget open={chatOpen} setOpen={setChatOpen}
        context={{
          date,
          game_id: detailGameId ? Number(detailGameId) : undefined,
          away_team: detailGame?.away_team,
          home_team: detailGame?.home_team,
        }}
      />
    </div>
  );
}
