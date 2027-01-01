const CACHE = 'kuh-v7';
const STATIC = ['/mobile/index.html','/mobile/manifest.json','/mobile/favicon.svg','/mobile/wasm/kuh_wasm.js','/mobile/wasm/kuh_wasm_bg.wasm','/mobile/model.kuh','/mobile/icon-192.jpg','/mobile/icon-512.jpg'];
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
