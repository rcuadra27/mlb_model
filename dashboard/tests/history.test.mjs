import test from 'node:test';
import assert from 'node:assert/strict';
import {priorStarts,priorGame,forecastWindow,shiftDay,pacificDay,loadSlate,rankedEdges} from '../src/history.mjs';
const day='2026-09-08';
test('September 8 CLE/BAL: exclude later starts, same-day games and relief before taking three',()=>{
  const log=[26,19,13,8,7,2,6,4,1].map(n=>({date:'2026-09-'+String(n).padStart(2,'0'),stat:{gamesStarted:n===7?0:1}}));
  assert.deepEqual(priorStarts(log,day,3).map(x=>x.date),['2026-09-06','2026-09-04','2026-09-02']);
});
test('form rejects missing, future and subsequently resumed games',()=>{
  for(const officialDate of [day,'2026-10-19',null]) assert.equal(priorGame({officialDate},day),false);
  const prior={officialDate:'2026-09-07'};
  assert.ok(priorGame(prior,day));
  assert.equal(priorGame({...prior,resumeDate:'2026-09-10'},day),false);
});
test('stadium wall time and absent archived forecast',()=>{
  const rows=[18,19,20,21].map(h=>({timeLocal:day+'T'+h+':00'}));
  assert.deepEqual(forecastWindow(rows,day+'T22:35:00Z','America/New_York',4),rows);
  assert.deepEqual(forecastWindow(rows,'2026-12-30T22:35:00Z','America/New_York',4),[]);
});
test('Pacific date and leap day',()=>{
  assert.equal(pacificDay('2026-09-09T02:00:00Z'),day);
  assert.equal(shiftDay('2024-03-01',-1),'2024-02-29');
});
test('visible ranking resets without mutating raw ranks',()=>{
  const raw=[{type:'prop',rank:1},{type:'ml',rank:14},{type:'ml',rank:15}];
  assert.deepEqual(rankedEdges(raw,'market').map(e=>e.rank),[1,2]);
  assert.equal(rankedEdges(raw,'prop').length,1);
  assert.equal(raw[1].rank,14);
});
test('changing date or forcing refresh never reuses an unrelated response',async()=>{
  const writes=[];
  const save=x=>writes.push(x);
  const first=loadSlate('players:8',false,()=>8,save);
  assert.equal(loadSlate('players:8',false,()=>0,save),first);
  const other=loadSlate('players:9',false,()=>9,save);
  const latest=loadSlate('players:8',true,()=>88,save);
  assert.deepEqual(await Promise.all([first,other,latest]),[8,9,88]);
  assert.deepEqual(writes,[9,88]);
});
