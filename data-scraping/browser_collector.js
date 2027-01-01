/*
 * Browser version of stages 1 and 2. This is what collected the saved data on 28 December 2026.
 *
 * Use it if Python requests are blocked by a network: open any page on https://www.parliament.lk,
 * open the developer console, paste this file and press Enter. Progress is in window.__apl.
 * When window.__apl.finished is true, run downloadRecords() and save the file as
 * data/raw/questions_raw.jsonl, then run: python run_pipeline.py --offline
 *
 * The original run had up to three requests in flight: this collector, plus small helpers with the
 * same logic for the Eighth, Tenth and Seventh Parliament links. Pauses were 0.5 to 0.7 seconds.
 */
async function askParliamentCollector(cfg) {
  // One listing request and one detail request at a time.
  const S = (window.__apl = { log: [], failed: [], links: {}, done: 0, stop: false, listDone: false, finished: false, t0: Date.now() });
  const BASE = 'https://www.parliament.lk/en/business-of-parliament/parliamentary-questions';
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const parse = (h) => new DOMParser().parseFromString(h, 'text/html');

  // IndexedDB keeps every finished record, so a restart resumes where it stopped.
  const db = await new Promise((ok, no) => {
    const q = indexedDB.open('askparliament', 1);
    q.onupgradeneeded = () => { q.result.createObjectStore('records', { keyPath: 'source_id' }); q.result.createObjectStore('links', { keyPath: 'source_id' }); };
    q.onsuccess = () => ok(q.result); q.onerror = () => no(q.error);
  });
  const op = (store, mode, fn) => new Promise((ok, no) => { const r = fn(db.transaction(store, mode).objectStore(store)); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
  S.db = op;
  const have = new Set(await op('records', 'readonly', (s) => s.getAllKeys()));
  for (const l of await op('links', 'readonly', (s) => s.getAll())) S.links[l.source_id] = l;

  async function get(url) {
    for (let attempt = 1; attempt <= 4 && !S.stop; attempt++) {
      try {
        const r = await fetch(url, { credentials: 'omit' });
        if (r.ok) return await r.text();
        S.log.push(`${r.status} ${url}`);
        if (r.status === 403 || r.status === 401) { S.stop = true; return null; } // access refused: stop
        if (r.status === 404) return null;
      } catch (e) { S.log.push(`${e} ${url}`); }
      await sleep(cfg.backoffMs * attempt);
    }
    return null;
  }
  async function addLink(url, found_in) {
    const id = url.split('/details/')[1].split('/')[0];
    if (!S.links[id]) { S.links[id] = { source_id: id, url, found_in }; await op('links', 'readwrite', (s) => s.put(S.links[id])); }
  }

  // Stage 1a: links published in the official sitemap, limited to the chosen ID ranges.
  const xml = await get('https://www.parliament.lk/sitemap.xml');
  for (const m of (xml || '').matchAll(/<loc>([^<]*\/en\/business-of-parliament\/parliamentary-questions\/details\/(\d+)\/[^<]+)<\/loc>/g))
    if (cfg.idRanges.some(([a, b]) => +m[2] >= a && +m[2] <= b)) await addLink(m[1], 'sitemap');

  // Stage 1b: links on the public listing pages.
  const listing = (async () => {
    for (const { query, pages, step } of cfg.listings)
      for (let p = 1; p <= pages && !S.stop; p += step) {
        const key = `${query}&page=${p}`;
        if (localStorage.getItem('apl:' + key)) continue;
        const h = await get(`${BASE}?${query}&itemCount=16&page=${p}`);
        const a = h ? [...parse(h).querySelectorAll('.news_box a[href*="/details/"]')] : [];
        for (const x of a) await addLink(x.href, 'listing');
        if (a.length) localStorage.setItem('apl:' + key, '1'); else S.failed.push(key);
        S.listAt = key;
        await sleep(cfg.delayMs);
      }
    S.listDone = true;
  })();

  // Stage 2: question pages. Only the question and answer blocks are kept, not the whole page.
  while (!S.stop) {
    const next = Object.values(S.links).find((l) => !have.has(l.source_id));
    if (!next) { if (S.listDone) break; await sleep(2000); continue; }
    have.add(next.source_id);
    const h = await get(next.url);
    const boxes = h ? [...parse(h).querySelectorAll('.container.white_box')] : [];
    if (boxes.length) {
      await op('records', 'readwrite', (s) => s.put({ ...next, retrieved_at: new Date().toISOString(), html: boxes.map((b) => b.outerHTML.replace(/\s+/g, ' ')).join('\n') }));
      S.done++;
    } else S.failed.push(next.url);
    await sleep(cfg.delayMs);
  }
  await listing;
  S.finished = true;
}


async function downloadRecords() {
  const rows = await window.__apl.db('records', 'readonly', (s) => s.getAll());
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.map((r) => JSON.stringify(r)).join('\n') + '\n']));
  a.download = 'questions_raw.jsonl';
  a.click();
}

askParliamentCollector({
  delayMs: 700,
  backoffMs: 15000,
  idRanges: [[403, 6556], [6557, 9489], [30463, 99999]],
  listings: [
    { query: 'legislatureNo=993', pages: 102, step: 1 },
    { query: 'legislatureNo=995&status=2', pages: 95, step: 1 },
    { query: 'legislatureNo=992', pages: 242, step: 3 },
  ],
}).catch((error) => console.error('Collection stopped:', error));
