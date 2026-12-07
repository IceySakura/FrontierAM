# Fetched sources (the proxy needed working around)

## `NN12` full text is here

- `NN12_2012_SISC.pdf` — Napov & Notay, *An Algebraic Multigrid Method with Guaranteed
  Convergence Rate*, SISC 34(2) 2012. 31 pages, 2532009 bytes, complete and verified openable.
- `NN12_2012_SISC.txt` — extracted text, 92365 chars. `Theorem 3.2` is at char ~21739,
  `Proposition 5.1` at ~65389. Use the text file for searching, the PDF for formulas.

Source: `https://agmg.eu/YvanNotay/PDF/2012_SISC_1.pdf` (the author's own site; reachable).
`epubs.siam.org` is blocked 403, and `dipot.ulb.ac.be` serves the same file but refuses
byte ranges, so it cannot be completed.

## Two more full texts, fetched 2026-12-07

- `BCKZ13_arXiv_1204.4072v1.pdf` / `.txt` — Brannick, Chen, Kraus, Zikatanov, *Algebraic
  multilevel preconditioners for the graph Laplacian based on matching in graphs*.
  21 pages, 52888 chars. Theorem 4.5 at char ~23565; the $A_c \neq P^TAP$ sentence is in §4.2
  just before (4.8). **The paper contains zero numbered Algorithm blocks** — the method is
  specified by (4.4)–(4.9) and §5.1.
- `XZ17_arXiv_1611.01917v1.pdf` / `.txt` — Xu & Zikatanov, *Algebraic multigrid methods*,
  the Acta Numerica version. 128 pages, 249617 chars. Theorem 5.2 at ~55845,
  Theorem 4.5 at ~43770, the Galerkin coarse operator $A_c = P'AP$ at ~51824.

Note the id: `arxiv.org/pdf/1204.4072v2` returns an HTML "No document" page with HTTP 200, so
`curl` succeeds and you get a 6 KB file. Always check the byte count and the page count.

## The proxy truncates a single request at roughly 2.2 MB

A plain `curl` of this 2.5 MB file stalls near 2.1–2.2 MB and times out no matter how long
you wait. The fix, when the host sends `Accept-Ranges: bytes`:

```bash
U=...; T=<content-length>; C=800000; s=0; i=0
while [ $s -lt $T ]; do e=$((s+C-1)); [ $e -ge $T ] && e=$((T-1)); i=$((i+1))
  curl -s --max-time 100 -r $s-$e -o /tmp/chunk.$i "$U"; cat /tmp/chunk.$i >> /tmp/out; s=$((e+1)); done
```

Check `curl -sI <url>` for `accept-ranges` first. `agmg.eu` supports it; `dipot.ulb.ac.be` does not.

## Reachability, checked 2026-12-07

arxiv.org 200 · api.openalex.org 200 · api.semanticscholar.org 200 · agmg.eu 200 · dml.cz 200
· zenodo.org 403 · epubs.siam.org 403 · researchgate.net 403

`pypdf` and `fitz` (pymupdf) are installed; `PyPDF2` and `pdfminer` are not.

`pdftotext` and the rest of `poppler-utils` are NOT installed. Use `pymupdf`.
