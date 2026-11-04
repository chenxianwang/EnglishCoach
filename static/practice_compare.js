/* Local acoustic measurements plus cached Azure sound boundaries for word practice. */
(function(root){
  'use strict';
  var RATE=16000, FFT_SIZE=512;

  function mono(buffer){
    var length=Math.round(buffer.duration*RATE), out=new Float32Array(length);
    for(var ch=0;ch<buffer.numberOfChannels;ch++){
      var input=buffer.getChannelData(ch), ratio=buffer.sampleRate/RATE;
      for(var i=0;i<length;i++){
        var at=i*ratio, a=Math.min(input.length-1,Math.floor(at)), b=Math.min(input.length-1,a+1);
        out[i]+=(input[a]+(input[b]-input[a])*(at-a))/buffer.numberOfChannels;
      }
    }
    return out;
  }
  function bounds(samples,trim){
    if(!trim) return [0,samples.length];
    var step=160, levels=[], peak=0;
    for(var i=0;i<samples.length;i+=step){
      var sum=0,end=Math.min(samples.length,i+step);
      for(var j=i;j<end;j++) sum+=samples[j]*samples[j];
      var rms=Math.sqrt(sum/(end-i)); levels.push(rms); peak=Math.max(peak,rms);
    }
    // A conservative gate plus 60 ms padding preserves weak consonant edges.
    // This is a display aid, not phoneme alignment; full audio is always available.
    var threshold=Math.max(0.0005,peak*0.02), first=0,last=levels.length-1;
    while(first<levels.length && levels[first]<threshold) first++;
    if(first===levels.length) return [0,samples.length];
    while(last>first && levels[last]<threshold) last--;
    return [Math.max(0,first*step-960),Math.min(samples.length,(last+1)*step+960)];
  }
  function fftPower(input,start){
    var re=new Float64Array(FFT_SIZE), im=new Float64Array(FFT_SIZE);
    for(var i=0;i<FFT_SIZE;i++){
      re[i]=(input[start+i]||0)*(0.5-0.5*Math.cos(2*Math.PI*i/(FFT_SIZE-1)));
    }
    for(var i=1,j=0;i<FFT_SIZE;i++){
      var bit=FFT_SIZE>>1;
      for(;j&bit;bit>>=1) j^=bit;
      j^=bit;
      if(i<j){ var tmp=re[i]; re[i]=re[j]; re[j]=tmp; }
    }
    for(var size=2;size<=FFT_SIZE;size*=2){
      var angle=-2*Math.PI/size, wr=Math.cos(angle),wi=Math.sin(angle);
      for(var block=0;block<FFT_SIZE;block+=size){
        var ur=1,ui=0;
        for(var k=0;k<size/2;k++){
          var a=block+k,b=a+size/2,tr=ur*re[b]-ui*im[b],ti=ur*im[b]+ui*re[b];
          re[b]=re[a]-tr; im[b]=im[a]-ti; re[a]+=tr; im[a]+=ti;
          var next=ur*wr-ui*wi; ui=ur*wi+ui*wr; ur=next;
        }
      }
    }
    var power=new Float32Array(FFT_SIZE/2);
    for(var i=0;i<power.length;i++) power[i]=re[i]*re[i]+im[i]*im[i];
    return power;
  }
  function spectrum(samples){
    var frames=[], peak=1e-12, hop=Math.max(128,Math.ceil(samples.length/600));
    // Include short clips and tail consonants; zero-pad incomplete windows.
    for(var i=0;i<samples.length;i+=hop){
      var p=fftPower(samples,i);
      for(var k=0;k<p.length;k++) peak=Math.max(peak,p[k]);
      frames.push(p);
    }
    return {frames:frames,peak:peak,hop:hop};
  }
  function rms(samples,start,end){
    var a=Math.max(0,Math.floor(start*RATE)),b=Math.min(samples.length,Math.ceil(end*RATE)),sum=0;
    for(var i=a;i<b;i++)sum+=samples[i]*samples[i];
    return b>a?Math.sqrt(sum/(b-a)):0;
  }
  function validPhones(phones,duration){
    return (phones||[]).filter(function(p){return p.p && Number.isFinite(p.start) && Number.isFinite(p.end)
      && p.start>=0 && p.end>p.start && p.start<duration;}).map(function(p){
        return Object.assign({},p,{end:Math.min(duration,p.end)});
      }).sort(function(a,b){return a.start-b.start;});
  }
  function level(samples,phones){
    var values=[];
    if(!phones.length)return 0;
    for(var at=phones[0].start;at<phones[phones.length-1].end;at+=0.01)values.push(rms(samples,at,at+0.02));
    values.sort(function(a,b){return a-b;});return values[Math.floor(values.length*0.9)]||0;
  }
  function pairPhones(own,ref){
    var n=own.length,m=ref.length,dp=Array.from({length:n+1},function(){return new Uint16Array(m+1);});
    for(var i=n-1;i>=0;i--)for(var j=m-1;j>=0;j--)
      dp[i][j]=own[i].p===ref[j].p?1+dp[i+1][j+1]:Math.max(dp[i+1][j],dp[i][j+1]);
    var pairs=[],i=0,j=0;
    while(i<n||j<m){
      if(i<n&&j<m&&own[i].p===ref[j].p)pairs.push({own:own[i++],reference:ref[j++]});
      else if(i<n&&(j===m||dp[i+1][j]>=dp[i][j+1]))pairs.push({own:own[i++],reference:null});
      else pairs.push({own:null,reference:ref[j++]});
    }
    return pairs;
  }
  function voiced(samples,seconds){
    var at=Math.floor(seconds*RATE),n=640;
    if(at<0 || at+n>samples.length)return false;
    var mean=0;for(var i=0;i<n;i++)mean+=samples[at+i]/n;
    var best=0;
    for(var lag=40;lag<=200;lag+=4){
      var xy=0,xx=0,yy=0;
      for(var i=0;i<n-lag;i++){
        var x=samples[at+i]-mean,y=samples[at+i+lag]-mean;xy+=x*y;xx+=x*x;yy+=y*y;
      }
      if(xx*yy>1e-16)best=Math.max(best,xy/Math.sqrt(xx*yy));
    }
    return best>0.65;
  }
  function extraRegions(samples,phones,baseline){
    if(!phones.length||baseline<0.0001)return [];
    var regions=[],start=null;
    for(var at=0;at<samples.length/RATE;at+=0.01){
      var covered=phones.some(function(p){return at+0.04>p.start-0.025 && at<p.end+0.025;});
      var active=!covered&&rms(samples,at,at+0.04)>baseline*0.16&&voiced(samples,at);
      if(active && start===null)start=at;
      if(!active && start!==null){if(at-start>=0.08)regions.push({start:start,end:at+0.02});start=null;}
    }
    if(start!==null&&samples.length/RATE-start>=0.08)regions.push({start:start,end:samples.length/RATE});
    return regions;
  }
  function compareSounds(ownSamples,refSamples,ownInput,refInput){
    var own=validPhones(ownInput,ownSamples.length/RATE),ref=validPhones(refInput,refSamples.length/RATE);
    if(!own.length||!ref.length)return {rows:[],extras:[],own:own,reference:ref};
    var ownSpan=own[own.length-1].end-own[0].start,refSpan=ref[ref.length-1].end-ref[0].start;
    var pace=ownSpan/refSpan,ownLevel=level(ownSamples,own),refLevel=level(refSamples,ref);
    var rows=pairPhones(own,ref).map(function(pair){
      var a=pair.own,b=pair.reference,row={own:a,reference:b,p:(a||b).p,flags:[]};
      if(a && typeof a.s==='number' && a.s>=0 && a.s<85)row.flags.push(a.s<70?'Focus sound':'Needs practice');
      if(!a||!b){row.flags.push('Different target sequence');return row;}
      var ad=a.end-a.start,bd=b.end-b.start,expected=bd*pace;
      row.durationOwn=ad;row.durationReference=bd;
      if(ad>expected*1.6 && ad-expected>0.04)row.flags.push('Longer than expected for your pace');
      if(ad<expected*0.6 && expected-ad>0.03)row.flags.push('Shorter than expected for your pace');
      var av=rms(ownSamples,a.start,a.end),bv=rms(refSamples,b.start,b.end);
      if(ownLevel>0.0001 && refLevel>0.0001 && av>1e-7 && bv>1e-7){
        row.relativeDb=20*Math.log10((av/ownLevel)/(bv/refLevel));
        if(row.relativeDb<-6)row.flags.push('Quieter within the word');
      }
      return row;
    });
    return {rows:rows,extras:extraRegions(ownSamples,own,ownLevel),own:own,reference:ref,
      ownSpan:ownSpan,referenceSpan:refSpan,pace:pace};
  }
  var api={mono:mono,bounds:bounds,fftPower:fftPower,spectrum:spectrum,compareSounds:compareSounds,
    pairPhones:pairPhones,extraRegions:extraRegions};
  if(typeof module!=='undefined' && module.exports) module.exports=api;
  if(!root.document) return;

  var doc=root.document, current=null, generation=0;
  function element(tag,cls,text){
    var el=doc.createElement(tag); if(cls)el.className=cls;
    if(text!==undefined)el.textContent=text; return el;
  }
  function pause(){
    if(current){
      if(current.source){try{current.source.stop();}catch(_){}current.source=null;}
      current.tracks.forEach(function(t){ if(t.audio)t.audio.pause(); });
    }
  }
  function close(){
    generation++;
    if(!current)return;
    pause(); current.abort.abort();
    current.tracks.forEach(function(t){
      if(t.audio){t.audio.removeAttribute('src');t.audio.load();}
      if(t.url)root.URL.revokeObjectURL(t.url);
    });
    if(current.ctx)current.ctx.close().catch(function(){});
    if(current.replayCtx)current.replayCtx.close().catch(function(){});
    if(current.resize)current.resize.disconnect();
    current.host.remove(); current=null;
  }
  function mount(slot){
    if(!current)return;
    var state=current;slot.appendChild(state.host);
    if(state.resize)state.resize.disconnect();
    var wrap=slot.closest('.pwtwrap');
    if(wrap){
      var fit=function(){state.host.style.width=Math.max(260,wrap.clientWidth-2)+'px';};
      fit();
      if(root.ResizeObserver){state.resize=new root.ResizeObserver(fit);state.resize.observe(wrap);}
    }
  }
  function playerStopOthers(track){
    if(current && current.source){try{current.source.stop();}catch(_){}current.source=null;}
    if(root.SkillStore && root.SkillStore.stopSpeak)root.SkillStore.stopSpeak();
    if(root.PW && root.PW.closeOwn)root.PW.closeOwn();
    if(current)current.tracks.forEach(function(t){if(t!==track && t.audio)t.audio.pause();});
  }
  function highlight(state){
    state.tracks.forEach(function(t){
      if(!t.range)return;
      var segment=state.selection && state.selection[t.kind];
      t.plots.querySelectorAll('.pwc-selection').forEach(function(el){
        var start=segment?Math.max(t.range[0]/RATE,segment.start):0;
        var end=segment?Math.min(t.range[1]/RATE,segment.end):0;
        el.hidden=!segment||end<=start;
        el.style.left=(100*(start-t.range[0]/RATE)/state.span)+'%';
        el.style.width=(100*(end-start)/state.span)+'%';
      });
    });
  }
  async function replay(state,kind,region,selection){
    if(current!==state || !region)return;
    pause();
    var track=state.tracks.find(function(t){return t.kind===kind;});
    if(!track||!track.buffer)return;
    playerStopOthers(track);state.selection=selection||{};state.selection[kind]=region;highlight(state);
    var Ctx=root.AudioContext||root.webkitAudioContext;
    try{
      if(!state.replayCtx)state.replayCtx=new Ctx({sampleRate:RATE});
      var context=state.replayCtx,source=context.createBufferSource();
      source.buffer=track.buffer;source.playbackRate.value=Number(state.speed.value);source.connect(context.destination);
      state.source=source;
      // Call resume during the button gesture; a later click/close invalidates
      // this source even if the audio device takes time to become available.
      await context.resume();
      if(current!==state || state.source!==source)return;
      var start=Math.max(0,region.start-0.02),end=Math.min(track.buffer.duration,region.end+0.02);
      source.start(0,start,Math.max(0.01,end-start));
    }catch(e){if(current===state)state.feedbackNote.textContent='Could not replay the selection. Use the full audio players.';}
  }
  function replayButton(state,kind,region,selection,label){
    var button=element('button','btn small pwc-replay',label|| (kind==='own'?'▶ Yours':'▶ Reference'));
    button.type='button';button.disabled=!region;
    button.addEventListener('click',function(){replay(state,kind,region,selection);});return button;
  }
  function tip(phone){
    var tips=root.PRACTICE_TIPS||{},info=tips[phone];
    return info && info[1] || 'Listen to this sound in both clips, then repeat the whole word with the same mouth position.';
  }
  function milliseconds(value){return Math.round(value*1000)+' ms';}
  function renderFeedback(state,data){
    var result=compareSounds(state.tracks[0].samples,state.tracks[1].samples,data.own.phones,data.reference.phones);
    state.comparison=result;state.feedback.replaceChildren();
    if(!result.rows.length){state.feedback.textContent='Azure did not return usable sound boundaries for both recordings.';return;}
    state.feedback.appendChild(element('h4','','Additional sound-by-sound feedback'));
    state.feedback.appendChild(element('p','hint','Accuracy is Azure’s en-US pronunciation assessment, not a similarity score against this voice. “Quieter” compares a sound’s level within its own word. Neither loudness nor duration alone means incorrect pronunciation.'));
    if(data.target_warning)state.feedback.appendChild(element('p','hint',data.target_warning));
    if(data.own.note)state.feedback.appendChild(element('p','hint',data.own.note));
    var totals='Spoken span: yours '+milliseconds(result.ownSpan)+' · reference '+milliseconds(result.referenceSpan)+'. ';
    if(result.pace>1.15)totals+='Your word is '+Math.round((result.pace-1)*100)+'% longer overall. Sound-length flags below account for this overall pace.';
    else if(result.pace<0.85)totals+='Your word is '+Math.round((1-result.pace)*100)+'% shorter overall. Sound-length flags below account for this overall pace.';
    else totals+='Your overall timing is close to the reference.';
    state.feedback.appendChild(element('p','',totals));
    var weak=result.rows.filter(function(r){return r.own&&typeof r.own.s==='number'&&r.own.s>=0&&r.own.s<85;})
      .sort(function(a,b){return a.own.s-b.own.s;});
    if(weak.length){
      var first=weak[0],focus=element('div','pwc-focus');
      focus.appendChild(element('strong','','Start with /'+first.p+'/ · '+first.own.s+'/100'));
      focus.appendChild(element('p','',tip(first.p)));
      focus.appendChild(replayButton(state,'own',first.own,first));
      focus.appendChild(replayButton(state,'reference',first.reference,first));state.feedback.appendChild(focus);
    }
    var scroll=element('div','pwc-feedback-scroll'),table=element('table','pwc-feedback-table');
    var head=element('tr');['Sound','Accuracy','Yours / reference','Relative level','What to check','Listen'].forEach(function(s){head.appendChild(element('th','',s));});
    var thead=element('thead');thead.appendChild(head);table.appendChild(thead);var tbody=element('tbody');
    result.rows.forEach(function(row){
      var tr=element('tr'),score=row.own&&row.own.s;
      tr.appendChild(element('td','pwc-phone','/'+row.p+'/'));
      tr.appendChild(element('td',typeof score==='number'&&score>=0&&score<70?'pwc-low':'',typeof score==='number'&&score>=0?score+'/100':'—'));
      tr.appendChild(element('td','',row.own&&row.reference?milliseconds(row.durationOwn)+' / '+milliseconds(row.durationReference):'Not paired'));
      tr.appendChild(element('td','',Number.isFinite(row.relativeDb)?(row.relativeDb>=0?'+':'')+row.relativeDb.toFixed(1)+' dB':'—'));
      var text=row.flags.length?row.flags.join(' · '):'No flag';
      var detail=element('td','',text);
      if(row.own&&score>=0&&score<85)detail.appendChild(element('p','hint',tip(row.p)));
      if(row.flags.some(function(f){return f.indexOf('Longer')===0;}))detail.appendChild(element('p','hint','Replay this part. Keep the target sound clear, and check that you are not adding an “uh” while moving to the next sound.'));
      tr.appendChild(detail);
      var controls=element('td','pwc-feedback-actions');controls.appendChild(replayButton(state,'own',row.own,row));
      controls.appendChild(replayButton(state,'reference',row.reference,row));
      if(row.own)controls.appendChild(element('div','hint','Yours '+milliseconds(row.own.start)+'–'+milliseconds(row.own.end)));
      if(row.reference)controls.appendChild(element('div','hint','Reference '+milliseconds(row.reference.start)+'–'+milliseconds(row.reference.end)));
      tr.appendChild(controls);tbody.appendChild(tr);
    });
    table.appendChild(tbody);scroll.appendChild(table);state.feedback.appendChild(scroll);
    var extra=element('div','pwc-extra');extra.appendChild(element('strong','','Possible extra or missing sounds'));
    if(result.extras.length){
      extra.appendChild(element('p','hint','Voiced audio was found outside Azure’s expected sound boundaries. Listen to check for an added vowel or syllable; background voices or imperfect boundaries can also cause this flag.'));
      result.extras.slice(0,5).forEach(function(region){
        var row=element('div','pwc-extra-row','Unassigned voiced section · '+milliseconds(region.start)+'–'+milliseconds(region.end)+' in your full recording ');
        row.appendChild(replayButton(state,'own',region,{own:region},'▶ Check this section'));extra.appendChild(row);
      });
    }else extra.appendChild(element('p','hint','No clear voiced section outside the expected sound boundaries was detected. This does not rule out an extra vowel inside a sound or a missing consonant. Use low accuracy and unusually short/long sections as listening clues.'));
    extra.appendChild(element('p','hint','These boundaries align the expected sounds; they cannot confirm a phoneme was inserted or omitted. Different target sequences can also reflect a pronunciation variant.'));
    state.feedback.appendChild(extra);
    state.tracks[0].phones=result.own;state.tracks[1].phones=result.reference;
    state.feedbackNote.textContent='Select a sound to hear it with 20 ms of context. Highlighted regions show where to listen; sound boundaries are approximate.';
    draw(state);
  }
  async function analyze(state){
    if(state.analysisStarted||current!==state||!state.tracks.every(function(t){return t.samples;}))return;
    if(!state.tracks.every(function(t){return t.hash;})){
      state.feedback.textContent='Sound-by-sound analysis needs HTTPS or localhost. The audio charts remain available.';return;
    }
    state.analysisStarted=true;state.feedback.textContent='Locating sounds in both recordings with Azure…';
    try{
      var response=await root.fetch('/practice_compare',{method:'POST',cache:'no-store',signal:state.abort.signal,
        headers:{'Content-Type':'application/json'},body:JSON.stringify({word:state.word,voice:state.tracks[1].voice,
          own_sha256:state.tracks[0].hash,reference_sha256:state.tracks[1].hash})});
      if(current!==state)return;
      if(response.redirected)throw Error('Session expired. Refresh the page and sign in again.');
      var data=await response.json();if(!response.ok)throw Error(data.error||'Sound analysis unavailable.');
      if(current!==state)return;
      if(data.own_sha256!==state.tracks[0].hash||data.reference_sha256!==state.tracks[1].hash)throw Error('The recording changed. Click Retry to compare the latest clips.');
      renderFeedback(state,data);
    }catch(e){if(current===state&&e.name!=='AbortError')state.feedback.textContent=e.message+' The charts remain available.';}
  }
  function makeTrack(state,kind,title){
    var t={kind:kind}, box=element('section','pwc-track');
    t.box=box;
    var heading=element('div','pwc-track-head');
    heading.appendChild(element('strong','',title));
    t.detail=element('span','hint','Loading audio…'); heading.appendChild(t.detail);
    box.appendChild(heading);
    t.status=element('p','hint'); t.status.setAttribute('role','status');box.appendChild(t.status);
    t.audio=element('audio');t.audio.controls=true;t.audio.preload='metadata';t.audio.hidden=true;
    t.audio.setAttribute('aria-label',title+' for '+state.word);box.appendChild(t.audio);
    t.audio.addEventListener('play',function(){playerStopOthers(t);});
    t.plots=element('div','pwc-plots');t.plots.hidden=true;box.appendChild(t.plots);
    t.band=element('div','pwc-sound-strip');t.band.hidden=true;t.plots.appendChild(t.band);
    ['Waveform','Spectrogram'].forEach(function(label,index){
      t.plots.appendChild(element('div','pwc-chart-label',label));
      var row=element('div','pwc-plot-row'),axis=element('div','pwc-yaxis');
      (index?['8 kHz','4','0']:['+','0','−']).forEach(function(value){axis.appendChild(element('span','',value));});
      row.appendChild(axis);
      var plot=element('div','pwc-plot'),canvas=element('canvas');
      if(index)canvas.className='pwc-spectrogram';
      canvas.width=1024;canvas.height=index?180:68;
      canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title+' '+label.toLowerCase());
      canvas.title='Click to seek in this recording';
      canvas.addEventListener('click',function(e){
        if(!t.range)return;
        var rect=canvas.getBoundingClientRect(),seconds=(e.clientX-rect.left)/rect.width*state.span;
        t.audio.currentTime=Math.min(t.range[1]/RATE,t.range[0]/RATE+Math.max(0,seconds));
      });
      var cursor=element('span','pwc-cursor');cursor.hidden=true;
      var selection=element('span','pwc-selection');selection.hidden=true;
      plot.appendChild(canvas);plot.appendChild(selection);plot.appendChild(cursor);row.appendChild(plot);t.plots.appendChild(row);
      if(index)t.spec=canvas;else t.wave=canvas;
    });
    t.axis=element('div','pwc-time');t.plots.appendChild(t.axis);
    t.audio.addEventListener('timeupdate',function(){
      if(!t.range)return;
      var time=t.audio.currentTime-t.range[0]/RATE;
      t.plots.querySelectorAll('.pwc-cursor').forEach(function(c){
        c.hidden=time<0||time>(t.range[1]-t.range[0])/RATE;
        c.style.left=(100*time/state.span)+'%';
      });
    });
    state.host.appendChild(box);state.tracks.push(t);return t;
  }
  function drawWave(t,state){
    var ctx=t.wave.getContext('2d'),w=t.wave.width,h=t.wave.height;
    ctx.fillStyle='#0b1720';ctx.fillRect(0,0,w,h);
    ctx.strokeStyle='#27404c';ctx.beginPath();ctx.moveTo(0,h/2);ctx.lineTo(w,h/2);ctx.stroke();
    var samples=t.samples.subarray(t.range[0],t.range[1]),peak=0.001;
    for(var i=0;i<samples.length;i++)peak=Math.max(peak,Math.abs(samples[i]));
    ctx.strokeStyle=t.kind==='own'?'#45c6de':'#ffc078';ctx.beginPath();
    var perPixel=state.span*RATE/w;
    for(var x=0;x<w && x*perPixel<samples.length;x++){
      var a=Math.floor(x*perPixel),b=Math.min(samples.length,Math.max(a+1,Math.floor((x+1)*perPixel)));
      var lo=0,hi=0;
      for(var j=a;j<b;j++){lo=Math.min(lo,samples[j]);hi=Math.max(hi,samples[j]);}
      ctx.moveTo(x,h/2-hi/peak*(h/2-3));ctx.lineTo(x,h/2-lo/peak*(h/2-3));
    }
    ctx.stroke();
  }
  function drawSpectrum(t,state){
    var ctx=t.spec.getContext('2d'),w=t.spec.width,h=t.spec.height;
    var samples=t.samples.subarray(t.range[0],t.range[1]);
    if(!t.analysis || t.analysisStart!==t.range[0] || t.analysisEnd!==t.range[1]){
      t.analysis=spectrum(samples);t.analysisStart=t.range[0];t.analysisEnd=t.range[1];
    }
    var data=t.analysis, bitmap=ctx.createImageData(w,h), pixels=bitmap.data;
    for(var x=0;x<w;x++){
      var sample=x/w*state.span*RATE,frame=data.frames[Math.floor(sample/data.hop)];
      for(var y=0;y<h;y++){
        var bin=Math.min(255,Math.floor((h-1-y)/h*256));
        var db=(frame && sample<samples.length)?10*Math.log10(Math.max(1e-20,frame[bin])/data.peak):-70;
        var v=Math.max(0,Math.min(1,(db+70)/70)),at=(y*w+x)*4;
        // Common palette and 70 dB relative range; each recording is normalized.
        pixels[at]=Math.round(10+245*Math.pow(v,2));
        pixels[at+1]=Math.round(20+206*Math.pow(v,1.3));
        pixels[at+2]=Math.round(29+100*Math.sin(v*Math.PI));pixels[at+3]=255;
      }
    }
    ctx.putImageData(bitmap,0,0);
  }
  function draw(state){
    if(current!==state)return;
    var ready=state.tracks.filter(function(t){return !!t.samples;});
    ready.forEach(function(t){t.range=bounds(t.samples,state.trim.checked);});
    state.span=Math.max(0.1,...ready.map(function(t){return (t.range[1]-t.range[0])/RATE;}));
    ready.forEach(function(t){
      drawWave(t,state);drawSpectrum(t,state);t.plots.hidden=false;
      var shown=(t.range[1]-t.range[0])/RATE;
      t.detail.textContent=(t.kind==='reference'?t.voice+' · 95% speed · ':'')+
        Math.round(shown*1000)+' ms shown / '+Math.round(t.samples.length/RATE*1000)+' ms total';
      t.axis.replaceChildren();
      for(var i=0;i<=4;i++)t.axis.appendChild(element('span','',Math.round(state.span*1000*i/4)+' ms'));
      t.band.replaceChildren();t.band.hidden=!t.phones;
      (t.phones||[]).forEach(function(phone){
        var start=Math.max(phone.start,t.range[0]/RATE),end=Math.min(phone.end,t.range[1]/RATE);
        if(end<=start)return;
        var button=element('button','pwc-phone-region',phone.p);button.type='button';
        button.title='/'+phone.p+'/ · '+milliseconds(phone.start)+'–'+milliseconds(phone.end)+' in full recording';
        button.style.left=(100*(start-t.range[0]/RATE)/state.span)+'%';
        button.style.width=(100*(end-start)/state.span)+'%';
        button.addEventListener('click',function(){
          var pair=state.comparison.rows.find(function(row){return row[t.kind]===phone;});
          replay(state,t.kind,phone,pair);
        });t.band.appendChild(button);
      });
    });
    highlight(state);
  }
  async function loadTrack(state,t,url){
    var token=state.token;
    try{
      var response=await root.fetch(url,{cache:'no-store',signal:state.abort.signal});
      if(token!==generation)return;
      if(response.redirected)throw Error('Session expired. Refresh the page and sign in again.');
      if(!response.ok){
        if(t.kind==='own' && response.status===404)
          throw Error('No saved recording yet. Record this word again, then click Retry. Earlier attempts kept scores only.');
        var error=await response.json().catch(function(){return {};});
        throw Error(error.error||'Could not load audio. Check your connection and retry.');
      }
      t.voice=response.headers.get('X-Speech-Voice')||'Microsoft';
      var blob=await response.blob();
      if(token!==generation)return;
      var bytes=await blob.arrayBuffer();
      if(root.crypto && root.crypto.subtle){
        var hash=await root.crypto.subtle.digest('SHA-256',bytes);
        t.hash=Array.from(new Uint8Array(hash)).map(function(b){return b.toString(16).padStart(2,'0');}).join('');
      }
      if(token!==generation)return;
      var buffer=await state.ctx.decodeAudioData(bytes);
      if(token!==generation)return;
      if(!buffer.length || buffer.duration>30)throw Error('Please record a shorter clip (up to 30 seconds) for word comparison.');
      t.buffer=buffer;t.samples=mono(buffer);t.url=root.URL.createObjectURL(blob);t.audio.src=t.url;t.audio.hidden=false;
      t.status.textContent='';draw(state);analyze(state);
    }catch(e){
      if(token===generation && e.name!=='AbortError'){
        t.detail.textContent='Audio unavailable';
        t.status.textContent=e.message||'This browser could not decode the audio. Try recording again.';
      }
    }
  }
  function open(word){
    close();
    var state={word:word,tracks:[],token:generation,abort:new root.AbortController()};
    current=state;state.host=element('div','pw-compare');
    var header=element('div','pwc-header');
    header.appendChild(element('h3','','Sound comparison · '+word));
    var retry=element('button','btn small','Retry');retry.type='button';
    retry.addEventListener('click',function(){var parent=state.host.parentNode;open(word);if(parent)mount(parent);});
    header.appendChild(retry);
    var dismiss=element('button','btn small','✕');dismiss.type='button';
    dismiss.setAttribute('aria-label','Close sound comparison');
    dismiss.addEventListener('click',function(){root.PW.closeCompare();});header.appendChild(dismiss);
    state.host.appendChild(header);
    state.feedback=element('div','pwc-feedback','Load both recordings to see sound-by-sound feedback.');
    state.feedback.setAttribute('aria-live','polite');
    var replayOptions=element('label','pwc-options','Replay speed ');state.speed=element('select');
    [['1','Normal'],['0.75','0.75×'],['0.5','0.5×']].forEach(function(v){var option=element('option','',v[1]);option.value=v[0];state.speed.appendChild(option);});
    state.speed.addEventListener('change',function(){
      state.tracks.forEach(function(t){t.audio.playbackRate=Number(state.speed.value);});
      if(state.source)state.source.playbackRate.value=Number(state.speed.value);
    });
    replayOptions.appendChild(state.speed);state.host.appendChild(replayOptions);
    state.feedbackNote=element('p','hint');
    state.host.appendChild(element('p','hint','Compare the timing in the waveforms and sound detail in the spectrograms. Brighter areas show stronger frequencies; vowels often form bands, while sounds like /s/ and /θ/ show noise.'));
    var options=element('label','pwc-options');state.trim=element('input');state.trim.type='checkbox';state.trim.checked=true;
    state.trim.addEventListener('change',function(){draw(state);});options.appendChild(state.trim);
    options.appendChild(doc.createTextNode(' Hide quiet edges in charts'));state.host.appendChild(options);
    state.host.appendChild(element('p','hint','Same time scale · each clip starts at its own visible beginning · loudness and spectral brightness normalized per clip. Full recordings remain in the players. Click a chart to seek. Differences are clues, not pronunciation scores.'));
    var own=makeTrack(state,'own','Your latest recording'),ref=makeTrack(state,'reference','Microsoft reference');
    // Preserve the original visual comparison as the first content. Feedback
    // is additive and cannot push either recording's charts out of this view.
    state.host.appendChild(state.feedback);
    state.host.appendChild(state.feedbackNote);
    state.host.appendChild(element('p','hint','Sound locations use Azure speech assessment once per new clip and are cached. Existing practice assessments are reused when available.'));
    var Ctx=root.AudioContext||root.webkitAudioContext;
    if(!Ctx){own.status.textContent=ref.status.textContent='Audio visualization needs a browser with Web Audio support.';return;}
    // decodeAudioData resamples with the browser's audio resampler. Using a
    // 16 kHz context avoids aliasing high-frequency input into our 0–8 kHz view.
    try{state.ctx=new Ctx({sampleRate:RATE});}catch(e){own.status.textContent=ref.status.textContent='Could not open the audio analyzer. Close other audio tabs and retry.';return;}
    // Decode locally and close the context after both tracks have settled.
    Promise.allSettled([
      loadTrack(state,own,'/practice_audio?word='+encodeURIComponent(word)),
      loadTrack(state,ref,'/practice_reference?word='+encodeURIComponent(word))
    ]).then(function(){if(current===state && state.ctx){state.ctx.close().catch(function(){});state.ctx=null;}});
  }
  root.PracticeCompare={open:open,mount:mount,close:close,pause:pause};
  root.addEventListener('pagehide',function(e){if(e.persisted)pause();else close();});
  var practice=doc.getElementById('practice');
  if(practice && root.MutationObserver)new root.MutationObserver(function(){
    if(practice.classList.contains('hidden'))pause();
  }).observe(practice,{attributes:true,attributeFilter:['class']});
})(typeof window!=='undefined'?window:globalThis);
