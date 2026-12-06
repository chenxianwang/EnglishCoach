"""Run the word recorder/player JavaScript with fake audio and no network."""
import ast
import json
from pathlib import Path
import subprocess
import unittest


CHECKS = r"""
const assert=require('node:assert/strict'), vm=require('node:vm');
let source=''; process.stdin.setEncoding('utf8');
process.stdin.on('data',s=>source+=s);
process.stdin.on('end',async()=>{
  let clicks=[],load,requests=[],revoked=[],stored={},plays=0,paused=0,spokenStops=0;
  const el={};
  ['pw-body','pw-status','pw-playback','pw-own-label','pw-own-note','pw-own-audio'].forEach(id=>el[id]={innerHTML:'',textContent:'',hidden:true});
  Object.assign(el['pw-own-audio'],{pause(){paused++;},removeAttribute(){this.src='';},load(){},
    play(){plays++;return this.rejectPlay?Promise.reject(Error('gesture')):Promise.resolve();}});
  const doc={getElementById:id=>el[id]||null,addEventListener:(name,fn)=>{if(name==='click')clicks.push(fn);}};
  const store={get:(k,d)=>stored[k]===undefined?d:stored[k],set:(k,v)=>stored[k]=v,
    practiceAllowed:w=>!['ballon','ballons'].includes(w.trim().toLowerCase()),
    esc:s=>String(s).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;'),
    stopSpeak(){spokenStops++;},
    logScore(k,s,ph){((stored.ec_scores||(stored.ec_scores={}))[k]||((stored.ec_scores)[k]=[])).push({s,ph});}};
  class Recorder {constructor(stream){this.mimeType='audio/mp4';} start(){} stop(){this.onstop();}}
  const ctx={document:doc,console,Blob,FormData,Date,Math,MediaRecorder:Recorder,
    navigator:{mediaDevices:{getUserMedia:()=>Promise.resolve({getTracks:()=>[{stop(){}}]})}},
    SkillStore:store,PRACTICE_WORDS:['depth',"don't"],PRACTICE_IPA:{depth:'/dɛpθ/',"don't":'/doʊnt/'},
    addEventListener:(name,fn)=>{if(name==='load')load=fn;},
    URL:{createObjectURL:()=> 'blob:clip-'+plays,revokeObjectURL:u=>revoked.push(u)},
    fetch:(url,opts)=>new Promise(resolve=>requests.push({url,opts,resolve}))};
  stored.pw_custom=[' Ballon ', 'BALLONS'];
  ctx.window=ctx;vm.runInNewContext(source,ctx);load();
  assert(!/\bballons?\b/i.test(el['pw-body'].innerHTML));
  const tick=()=>new Promise(r=>setImmediate(r));
  function button(cls,word){return {getAttribute:()=>word,classList:{add(){},remove(){}}};}
  function click(cls,word,b=button(cls,word)){
    clicks.forEach(fn=>fn({target:{closest:sel=>sel===cls?b:null}}));return b;
  }
  function reply(status=200){requests.at(-1).resolve({status,ok:status===200,blob:()=>Promise.resolve(new Blob(['audio']))});}
  assert(el['pw-body'].innerHTML.includes('▶ My sound'));
  assert(el['pw-body'].innerHTML.includes('data-say="depth"'));
  click('.pwmy',"don't");assert(requests.at(-1).url.includes("word=don't"));
  reply(404);await tick();
  assert(el['pw-own-note'].textContent.includes('Earlier attempts kept scores only'));
  assert.equal(el['pw-own-audio'].hidden,true);
  click('.pwmy','depth');reply();await tick();
  assert.equal(plays,1);assert.equal(el['pw-own-audio'].hidden,false);
  assert(el['pw-own-label'].textContent.includes('depth'));
  assert.equal(requests.at(-1).opts.cache,'no-store');
  // Slow old responses must not replace a more recently requested word.
  click('.pwmy','depth');const old=requests.at(-1);
  click('.pwmy',"don't");reply();await tick();const latest=el['pw-own-audio'].src;
  old.resolve({ok:true,status:200,blob:()=>Promise.resolve(new Blob(['old']))});await tick();
  assert.equal(el['pw-own-audio'].src,latest);assert.equal(plays,2);
  assert(el['pw-own-label'].textContent.includes("don't"));
  // Browsers that require a second gesture retain the native Play control.
  el['pw-own-audio'].rejectPlay=true;
  click('.pwmy','depth');reply();await tick();
  assert(el['pw-own-note'].textContent.includes('Press Play'));
  assert.equal(el['pw-own-audio'].hidden,false);
  ctx.PW.closeOwn();assert.equal(el['pw-playback'].hidden,true);
  assert(revoked.length>=3);assert(paused>=4);assert(spokenStops>=4);
  // A recording uses the real browser MIME type, logs its score as before,
  // and leaves the replay button available after the table is rebuilt.
  const b=click('.pwrec','depth');await tick();b.__t0-=1000;
  b.__mr.ondataavailable({data:new Blob(['x'.repeat(2000)],{type:'audio/mp4'})});
  click('.pwrec','depth',b);
  const sent=requests.at(-1);assert.equal(sent.url,'/practice');
  assert.equal(sent.opts.body.get('audio').type,'audio/mp4');
  sent.resolve({json:()=>Promise.resolve({score:79,phones:[{p:'θ',s:51}]})});await tick();
  assert.equal(stored.ec_scores['word:depth'][0].s,79);
  assert(el['pw-body'].innerHTML.includes('▶ My sound'));
  console.log('Playback, missing audio, racing requests, close, autoplay fallback and recording checks passed.');
});
"""


class PlaybackUITests(unittest.TestCase):
    def test_panel_includes_native_player(self):
        tree = ast.parse(Path(__file__).with_name("english_coach_web.py").read_text())
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "_practice_panel")
        ns = dict(json=json, word_ipa=lambda w: "", _PRACTICE_JS="",
                  _PRACTICE_SEED=[], _PHONE_TIPS={})
        exec(compile(ast.Module(body=[node], type_ignores=[]), "panel", "exec"), ns)
        html = ns["_practice_panel"]([])
        self.assertIn("id='pw-own-audio' controls", html)
        self.assertIn("style='width:100%'", html)

    def test_player_and_recorder(self):
        tree = ast.parse(Path(__file__).with_name("english_coach_web.py").read_text())
        js = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "_PRACTICE_JS" for t in n.targets))
        result = subprocess.run(["node", "-e", CHECKS], input=js, text=True,
                                capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
