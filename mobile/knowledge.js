const EN_STOP = new Set(['what','is','the','of','in','a','an','to','and','how','many','which','who','are','does','do','on','for','was','were','when','where','did','at','that','this','it','its','be','by','with','from','as','or','can','you','i','we','they','he','she','there','about','tell','me','please','s','special','planet','body']);
const FA_STOP = new Set(['چیست','کجاست','کدام','چند','است','هستند','هست','بود','که','چه','را','از','در','به','با','برای','این','آن','آیا','های','ها','می','هم','تا','بر','و','یا','من','تو','او','ما','شما','آنها','خود','هر','همه','لطفا','بگو','درباره','ویژگی','دارد','دارند','زمانی','چقدر','چگونه','کجا','شود','میشود']);

function normChar(c){
  if (/\s/.test(c)) return ' ';
  if (c==='\u200C'||c==='\u200D'||c==='\u200E'||c==='\u200F') return ' ';
  if (c==='\u0640') return null;
  const code = c.charCodeAt(0);
  if ((code>=0x064B && code<=0x065F) || code===0x0670) return null;
  if (code>=0x06F0 && code<=0x06F9) return String.fromCharCode(0x0030 + (code-0x06F0));
  if (code>=0x0660 && code<=0x0669) return String.fromCharCode(0x0030 + (code-0x0660));
  if (c==='ي'||c==='ئ') return 'ی';
  if (c==='ك') return 'ک';
  if (c==='أ'||c==='إ'||c==='آ'||c==='ٱ') return 'ا';
  if (c==='ة') return 'ه';
  if (c==='ؤ') return 'و';
  if (c==='ء') return null;
  const lower=c.toLowerCase();
  let out=null;
  for (const lc of lower){
    if (/\p{L}|\p{N}/u.test(lc)) out=lc;
  }
  return out;
}
function normalize(s){
  let out='';
  for (const c of s){
    const r=normChar(c);
    if (r===' '){ if(!out.endsWith(' ')) out+=' '; }
    else if (r!==null) out+=r;
  }
  return out;
}
function tokens(s){ return normalize(s).split(/\s+/).filter(Boolean); }
function isStop(t){ return EN_STOP.has(t) || FA_STOP.has(t); }
function stemToken(t){
  const isFa = /[؀-ۿ]/.test(t);
  if (isFa){
    const chars=[...t];
    const n=chars.length;
    if (n>=4 && chars[n-2]==='ا' && chars[n-1]==='ی'){
      return chars.slice(0,n-1).join('');
    }
  }
  return t;
}
function contentTokens(s){
  return tokens(s).filter(t=>t.length>1 && !isStop(t)).map(stemToken);
}
function detectLang(s){ return /[؀-ۿ]/.test(s)?'fa':'en'; }

export class KnowledgeBase {
  constructor(){ this.entries=[]; this.df=new Map(); this.avgLen=1; }
  insert(d){
    const tf=new Map();
    let len=0;
    for (let i=0;i<2;i++){
      for (const t of contentTokens(d.title)){ tf.set(t,(tf.get(t)||0)+1); len++; }
    }
    for (const t of contentTokens(d.text)){ tf.set(t,(tf.get(t)||0)+1); len++; }
    this.entries.push({id:d.id||'', title:d.title, lang:d.lang, text:d.text, source:d.source||'', tf, len});
  }
  finish(){
    this.df.clear();
    let total=0;
    for (const e of this.entries){
      total+=e.len;
      for (const t of e.tf.keys()){ this.df.set(t,(this.df.get(t)||0)+1); }
    }
    this.avgLen = this.entries.length? Math.max(1, total/this.entries.length) : 1;
  }
  search(query, max=3){
    let q=contentTokens(query);
    if (q.length===0) q=tokens(query).map(stemToken);
    if (q.length===0 || !this.entries.length) return [];
    const qlang=detectLang(query);
    const n=this.entries.length;
    const k1=1.2, b=0.75;
    const uniq=[]; for (const t of q){ if(!uniq.includes(t)) uniq.push(t); }
    const hits=[];
    for (const e of this.entries){
      let score=0, matched=0;
      for (const t of uniq){
        const f=e.tf.get(t)||0;
        if (f>0){
          matched++;
          const df=this.df.get(t)||1;
          const idf=Math.log(((n-df+0.5)/(df+0.5))+1);
          score += idf * (f*(k1+1))/(f + k1*(1-b + b*e.len/this.avgLen));
        }
      }
      if (matched===0) continue;
      const coverage=matched/uniq.length;
      let s=score;
      if (e.lang===qlang) s*=1.25;
      hits.push({id:e.id,title:e.title,lang:e.lang,text:e.text,source:e.source,score:s,coverage,matched});
    }
    hits.sort((a,b)=>b.score-a.score);
    return hits.slice(0,max);
  }
  static isStrong(h){ return h.coverage>=0.66 && h.matched>=1; }
}

export async function loadKnowledge(candidates){
  const kb=new KnowledgeBase();
  let last=null;
  for (const url of candidates){
    try{
      const r=await fetch(url,{cache:'no-store'});
      if(!r.ok){ last=new Error('kb fetch '+r.status); continue; }
      const txt=await r.text();
      for (const line of txt.split(/\n/)){
        const s=line.trim();
        if(!s) continue;
        try{
          const d=JSON.parse(s);
          if (!d.title || !d.text) continue;
          if (!d.lang) d.lang=detectLang(d.title);
          if (!d.id) d.id='';
          if (!d.source) d.source='kb';
          kb.insert(d);
        }catch(e){ /* skip */ }
      }
      kb.finish();
      if (kb.entries.length>0) return kb;
    }catch(e){ last=e; }
  }
  // XHR fallback
  for (const url of candidates){
    try{
      const txt=await new Promise((resolve,reject)=>{
        const x=new XMLHttpRequest();
        x.open('GET',url,true);
        x.onload=()=>{ if(x.status===0||x.status===200) resolve(x.responseText); else reject(new Error('xhr '+x.status)); };
        x.onerror=()=>reject(new Error('xhr error'));
        x.send();
      });
      for (const line of txt.split(/\n/)){
        const s=line.trim();
        if(!s) continue;
        try{
          const d=JSON.parse(s);
          if (!d.title || !d.text) continue;
          if (!d.lang) d.lang=detectLang(d.title);
          if (!d.id) d.id='';
          if (!d.source) d.source='kb';
          kb.insert(d);
        }catch(e){}
      }
      kb.finish();
      if (kb.entries.length>0) return kb;
    }catch(e){ last=e; }
  }
  return kb;
}
