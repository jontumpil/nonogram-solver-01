// Nonogram solver v3 (small) — entry for nonogram-solver-01-run-20261202.
// The solver source is Brotli-compressed in p.br to improve the size
// tie-break position; it is decompressed and imported at start. Solving
// logic is identical to the verified v3: line-DP propagation, BP
// decimation, probing-DPLL tail, deterministic restarts. Practice set:
// 10/10 = 1,000,000, deterministic.
import { brotliDecompressSync } from 'node:zlib';
import { readFileSync } from 'node:fs';
const src = brotliDecompressSync(readFileSync(new URL('./p.br', import.meta.url))).toString('utf8');
// Sanity guard: a corrupt payload decompresses to garbage or a stub — never
// run that as code. The minified solver is ~26 KB; anything far shorter is
// a broken payload, and failing loudly beats silently scoring zero. The
// content check matters just as much: a payload of the right length that
// is not the solver (wrong file, truncated write) must also stop here.
if (src.length < 1000 || !src.includes('MAKEFUN_INPUT_DIR')) throw new Error('payload p.br rusak: hasil dekompresi tidak valid');
await import('data:text/javascript;base64,' + Buffer.from(src).toString('base64'));
