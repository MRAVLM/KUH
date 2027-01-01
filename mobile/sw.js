const CACHE = 'kuh-v2';
const ASSETS = ['/mobile/index.html','/mobile/manifest.json','/mobile/wasm/kuh_wasm.js','/mobile/wasm/kuh_wasm_bg.wasm','/mobile/model.kuh'];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS).catch(()=>{})));
  self.skipWaiting();
});
self.addEventListener('activate', e => { e.waitUntil(self.clients.claim()); });
self.addEventListener('fetch', e => {
  e.respondWith(caches.match(e.request).then(r => r || fetch(e.request)));
});