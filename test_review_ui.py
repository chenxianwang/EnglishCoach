#!/usr/bin/env python3
"""Exercise the generated review JavaScript without touching saved progress.

    python3 test_review_ui.py

Requires Node.js. The DOM stub records rendered cards, input events, and grades;
the production queue, retirement rules, and review actions run unchanged.
"""

import json
import shutil
import subprocess
import sys

from english_coach import _DICTATION_PROGRESS_JS, _VOCAB_JS


CHECKS = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
let checks = 0;
function check(name, got, want) {
  assert.deepEqual(got, want, name); checks++;
}
function card(id, example = '') {
  return {id, headword:'WORD_'+id, definition:'meaning', example,
          type:'single_word', srs:null};
}
function fixture(deck, retired = [], dict = true) {
  let data = {lex_items:deck, lex_dict:dict}, histories = {}, plays = [], keys = [];
  retired.forEach(k => histories['dictw:'+k] = [
    {s:100,d:'2026-10-10'}, {s:100,d:'2026-10-11'}]);
  const inputs = {};
  const el = {innerHTML:'', addEventListener(type,fn){this['on'+type]=fn;}, querySelectorAll(selector) {
    if (selector!=='.ssgrades .btn') return [];
    return [0,1,2,3].map(g => ({getAttribute:()=>String(g),
      addEventListener:(_,fn)=>this['grade'+g]=fn}));
  }};
  const doc = {readyState:'loading', querySelectorAll:()=>[],
    addEventListener:(type,fn)=>{if(type==='keydown') keys.push(fn);},
    getElementById(id) {
      if(id==='vx-body') return el;
      if(id==='vx-show-meaning' && el.innerHTML.includes("id='vx-show-meaning'"))
        return {getClientRects:()=>[{}],click:()=>context.VX.flip()};
      if(!id.startsWith('vxd-') || !el.innerHTML.includes("id='"+id+"'")) return null;
      return inputs[id] || (inputs[id] = {value:'',focus(){},setSelectionRange(){},
        addEventListener:(type,fn)=>{inputs[id][type]=fn;}});
    }
  };
  const store = {get:(k,d)=>k==='ec_scores'?histories:data[k]===undefined?d:data[k],set:(k,v)=>data[k]=v,
    today:()=> '2026-10-12',scores:k=>histories[k]||[],
    esc:s=>String(s||''),speak:text=>plays.push(text),
    schedule:()=>({due:'2026-10-13'}),
    logScore:(k,s)=>{(histories[k]||(histories[k]=[])).push({s,d:'2026-10-12'});},
    logHeardErrors(){}};
  const math = Object.create(Math); math.random = ()=>0;
  const context = {SkillStore:store, document:doc, Math:math,
    FormData:class {append(){}},
    fetch:()=>Promise.resolve({json:()=>Promise.resolve({score:100,perfect:true,
      total:1,correct:1,ops:[]})})};
  context.window=context;
  vm.runInNewContext(source, context);
  function review(){context.vxMode({getAttribute:()=> 'review',classList:{add(){}}});}
  review();
  return {ui:context.VX,el,plays,data,histories,review,chart:context.dictationProgressHtml,
    enter(id) {
      let e={key:'Enter',target:{},preventDefault(){this.defaultPrevented=true;}};
      if(typeof id==='string') {e.target=doc.getElementById(id);e.target.keydown(e);}
      else if(id) e.target=id;
      keys.forEach(fn=>fn(e));
    }, input:(id)=>doc.getElementById(id)};
}
async function main() {
  let f=fixture([card('a'),card('b'),card('c')],[],false);
  check('Seeded shuffle changes stored order',f.el.innerHTML.includes('WORD_b'),true);
  f.ui.flip();
  check('Reveal keeps the current card',f.el.innerHTML.includes('WORD_b'),true);
  f.el.grade2();
  check('Grading advances through shuffled queue',f.el.innerHTML.includes('WORD_c'),true);
  check('Graded card keeps its SRS due date',f.data.lex_items[1].srs.due,'2026-10-13');
  check('Shuffle does not rearrange stored deck',f.data.lex_items.map(x=>x.id),['a','b','c']);
  f=fixture([card('later'),{...card('future'),srs:{due:'2026-10-20'}}],[],false);
  f.ui.flip();f.el.grade2();
  check('Future cards stay out of random review',f.el.innerHTML.includes('All caught up'),true);

  f=fixture([card('ret')],['ret:head']);
  check('Fully retired card hidden by default',f.el.innerHTML.includes('WORD_ret'),false);
  check('Empty active queue still offers Show retired',f.el.innerHTML.includes('Show retired'),true);
  f.ui.rRetired();
  check('Show retired includes retired card',f.el.innerHTML.includes('WORD_ret'),true);
  check('Show retired does not automatically dictate it',f.plays.length,0);
  f.ui.dAgain('head');
  check('Dictate it again explicitly starts retired audio',f.plays,['WORD_ret']);
  check('Replay preserves retirement history',f.histories['dictw:ret:head'].length,2);
  f.ui.rRetired();
  check('Hide retired removes retired card again',f.el.innerHTML.includes('All caught up'),true);

  f=fixture([card('partial','SENTENCE_partial')],['partial:head']);
  check('Retired word content withheld',f.el.innerHTML.includes('WORD_partial'),false);
  check('Retired word has explicit reveal',f.el.innerHTML.includes('Show retired word / phrase'),true);
  f.enter();
  check('Enter opens the active sentence',f.plays,['SENTENCE_partial']);
  check('Retired word stays hidden during sentence dictation',f.el.innerHTML.includes('WORD_partial'),false);
  f.ui.dShow('head');
  check('Individual reveal shows retired word',f.el.innerHTML.includes('WORD_partial'),true);
  check('Reveal does not replay sentence',f.plays.length,1);

  f=fixture([card('partial','SENTENCE_partial')],['partial:ex']);
  f.ui.dSkip('head');f.ui.flip();
  check('Retired sentence content withheld',f.el.innerHTML.includes('SENTENCE_partial'),false);
  check('Retired sentence has explicit reveal',f.el.innerHTML.includes('Show retired sentence'),true);
  f.ui.dShow('ex');
  check('Individual reveal shows retired sentence',f.el.innerHTML.includes('SENTENCE_partial'),true);

  f=fixture([card('ret','SENTENCE_ret')],['ret:head','ret:ex'],false);
  check('Retirement also hides cards with dictation off',f.el.innerHTML.includes('All caught up'),true);
  f.ui.rRetired();f.enter();
  check('Enter still reveals meaning with retired content enabled',f.el.innerHTML.includes("display:block"),true);
  f.ui.dToggle();f.ui.rRetired();
  check('Turning dictation on does not keep a hidden retired card',f.el.innerHTML.includes('All caught up'),true);

  f=fixture([card('partial','SENTENCE_partial')],['partial:head'],false);
  f.ui.dToggle();
  check('Dictation toggle does not reveal a retired word',f.el.innerHTML.includes('WORD_partial'),false);

  f=fixture([card('new')]);
  f.histories['dictw:new:head']=[{s:100,d:'2026-10-11'}];
  f.input('vxd-head').value='WORD_new';f.enter('vxd-head');
  await new Promise(resolve=>setImmediate(resolve));
  check('Checking can retire a word without losing its result',f.el.innerHTML.includes('100/100'),true);
  check('Checking Enter does not also reveal meaning',f.el.innerHTML.includes("id='vx-show-meaning'"),true);
  f.enter();
  check('Next Enter reveals meaning',f.el.innerHTML.includes('display:block'),true);
  f.el.grade2();
  check('Newly retired card leaves normal queue after grading',f.el.innerHTML.includes('All caught up'),true);

  function progressRow(f, n) {
    const row=f.el.innerHTML.match(new RegExp("<tr data-practices='"+n+"'>([\\s\\S]*?)</tr>"));
    return [...row[1].matchAll(/<(?:th|td)\b[^>]*>([\s\S]*?)<\/(?:th|td)>/g)].map(x=>x[1]);
  }
  f=fixture([card('a','A sentence'),{...card('b','B sentence'),type:'collocation'},
    {...card('c'),srs:{due:'2026-10-20'}},{...card('d','  '),type:'idiom'},card('e')]);
  check('New deck has all seven listening parts unpracticed',progressRow(f,0),
    ['0 times','3','2','2','7','&#8212;','&#8212;']);
  const scores = {'a:head':[40], 'a:ex':[30,90], 'b:head':[0,50,100],
    'b:ex':[10,20,30,80], 'd:head':[100,80,100,100,60], 'e:head':[0]};
  Object.entries(scores).forEach(([k,values])=>f.histories['dictw:'+k]=values.map(s=>({s})));
  f.histories['dictw:a:head'].push(null,{t:60},{s:'100'},{s:NaN},{s:Infinity},{s:101},{s:-1});
  f.histories['word:unrelated']=[{s:100}];
  f.histories['dictw:deleted:head']=[{s:100}];
  f.review();
  check('Unpracticed includes future cards and has no invented accuracy',progressRow(f,0),
    ['0 times','1','0','0','1','&#8212;','&#8212;']);
  check('Zero scores are real attempts; invalid entries are excluded',progressRow(f,1),
    ['1 time','2','0','0','2','20%','0/2 (0%)']);
  check('Twice-practiced sentence uses its latest score',progressRow(f,2),
    ['2 times','0','0','1','1','90%','0/1 (0%)']);
  check('Three practices show latest perfect rate',progressRow(f,3),
    ['3 times','0','1','0','1','100%','1/1 (100%)']);
  check('Four-plus groups longer histories without losing attempts',progressRow(f,4),
    ['4+ times','0','1','1','2','70%','0/2 (0%)']);
  check('Progress counts distinct listening parts',f.el.innerHTML.includes('6 / 7 practiced'),true);
  check('All checked attempts contribute to total',f.el.innerHTML.includes('16 checked attempts'),true);
  check('Overall latest accuracy weights each practiced item equally',f.el.innerHTML.includes('61.7% latest accuracy'),true);
  f.ui.dSkip('head');
  check('Skipping does not change practice counts',progressRow(f,1)[4],'2');
  f.ui.dPlay('head');
  check('Playing audio does not change practice counts',progressRow(f,1)[4],'2');

  f=fixture([card('ret')],['ret:head']);
  check('Retired content remains in progress counts',progressRow(f,2),
    ['2 times','1','0','0','1','100%','1/1 (100%)']);
  f.ui.rRetired();
  check('Showing retired content does not alter progress',progressRow(f,2)[4],'1');
  f.ui.dToggle();
  check('Progress remains available with dictation off',f.el.innerHTML.includes('Practice progress'),true);
  check('Review chart stays visible with dictation off',f.el.innerHTML.includes('Dictation progress'),true);
  f.histories['dictw:ret:head'].push({d:'2026-10-11',s:10});
  f.histories['dictw:other:ex']=[{d:'2026-10-11',s:40},{d:'2026-02-30',s:100}];
  f.histories['dict:clip']=[{d:'2026-10-12',s:0}];
  f.review();
  check('Chart counts distinct prompts and averages all checks on the date',
    f.el.innerHTML.includes('2026-10-11 · Review prompts checked 2 · 3 scored attempts · Average accuracy 50.0%'),true);
  check('Chart keeps clip scores out of vocabulary history',
    f.el.innerHTML.includes('Latest practice on 2026-10-12'),false);
  const accuracyTicks = html => [...html.matchAll(/fill='var\(--good\)'>([\d.]+)%<\/text>/g)]
    .map(tick => Number(tick[1]));
  f=fixture([card('a')],[],false);
  f.histories['dictw:a:head']=[{d:'2026-10-10',s:90},{d:'2026-10-11',s:95}];
  f.review();
  check('Review uses tighter accuracy ticks around the daily values',
    accuracyTicks(f.el.innerHTML),[88,90,92,94,96]);
  f.histories['dict:clip']=[{d:'2026-10-10',s:90},{d:'2026-10-11',s:95}];
  const chartHtml=f.chart('dict:','Clips checked');
  check('Listening uses the same tight accuracy scale',accuracyTicks(chartHtml),[88,90,92,94,96]);
  const dotYs=[...chartHtml.matchAll(/<circle cx='[^']+' cy='([^']+)'/g)].map(dot=>Number(dot[1]));
  check('Accuracy dots use the tighter scale',dotYs,[148.75,38.125]);
  check('Count ticks still start at zero',
    [...chartHtml.matchAll(/fill='var\(--accent\)'>(\d+)<\/text>/g)].map(tick=>Number(tick[1])),
    [0,1,2,3,4]);
  f.histories['dict:clip']=[{d:'2026-10-10',s:100}];
  check('A flat perfect score still has a bounded scale',
    accuracyTicks(f.chart('dict:','Clips checked')),[96,97,98,99,100]);
  f.histories['dict:clip'].push({d:'2026-10-11',s:0});
  check('Wide histories keep both endpoints visible',
    accuracyTicks(f.chart('dict:','Clips checked')),[0,25,50,75,100]);
  f=fixture([card('a')],[],false);
  check('Chart explains how to start with an empty history',
    f.el.innerHTML.includes('Check an answer to start tracking daily progress.'),true);
  f.enter({closest(selector){return selector.split(', ').includes('summary')?this:null;}});
  check('Enter on progress summary does not reveal meaning',f.el.innerHTML.includes("id='vx-show-meaning'"),true);
  f.el.ontoggle({target:{id:'vx-progress',open:false}});f.review();
  check('Progress stays collapsed when card is re-rendered',f.el.innerHTML.includes("id='vx-progress' class='card' open"),false);
  console.log('all '+checks+' review UI checks passed');
}
main().catch(error=>{console.error(error);process.exit(1);});
"""


if __name__ == "__main__":
    node = shutil.which("node")
    if not node:
        print("Node.js is required for the review UI checks.")
        sys.exit(1)
    result = subprocess.run(
        [node, "-e", "const source=" + json.dumps(_DICTATION_PROGRESS_JS + _VOCAB_JS) + ";\n" + CHECKS]
    )
    sys.exit(result.returncode)
