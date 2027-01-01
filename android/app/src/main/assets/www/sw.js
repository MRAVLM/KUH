const CACHE = 'kuh-v8';
const STATIC = ['./index.html','./manifest.json','./favicon.svg','./wasm/kuh_wasm.js','./wasm/kuh_wasm_bg.wasm','./model.kuh','./knowledge/kuh-facts.jsonl','./knowledge.js','./icon-192.jpg','./icon-512.jpg'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(STATIC).catch(()=>{})));
  self.skipWaiting();
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k=>k!==CACHE).map(k=>caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', e => {
  const url = new URL(e.request.url);
  const path = url.pathname;
  const netFirst = path.endsWith('.kuh') || path.endsWith('.wasm') || path.endsWith('.js');
  if (netFirst) {
    e.respondWith(
      fetch(e.request).then(r => {
        const clone = r.clone();
        caches.open(CACHE).then(c => c.put(e.request, clone)).catch(()=>{});
        return r;
      }).catch(() => caches.match(e.request))
    );
    return;
  }
  e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
});
