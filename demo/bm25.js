// Port of rank_bm25 BM25Okapi (k1=1.5, b=0.75, epsilon=0.25), tokenised as in src/sparse_retrieval.py
const tok = s => s.toLowerCase().split(/\s+/).filter(Boolean);
export function index(texts) {
  const docs = texts.map(t => { const f = new Map(); const w = tok(t); w.forEach(x => f.set(x, (f.get(x) || 0) + 1)); return { f, n: w.length }; });
  const avg = docs.reduce((a, d) => a + d.n, 0) / docs.length, df = new Map(), idf = new Map();
  docs.forEach(d => d.f.forEach((_, w) => df.set(w, (df.get(w) || 0) + 1)));
  df.forEach((n, w) => idf.set(w, Math.log(docs.length - n + .5) - Math.log(n + .5)));
  const floor = .25 * [...idf.values()].reduce((a, b) => a + b, 0) / idf.size;
  idf.forEach((v, w) => { if (v < 0) idf.set(w, floor); });
  return (query, k) => {
    const words = tok(query);
    return docs.map((d, i) => [i, words.reduce((s, w) => { const f = d.f.get(w) || 0; return s + (idf.get(w) || 0) * f * 2.5 / (f + 1.5 * (.25 + .75 * d.n / avg)); }, 0)])
      .sort((a, b) => b[1] - a[1] || b[0] - a[0]).slice(0, k);
  };
}
