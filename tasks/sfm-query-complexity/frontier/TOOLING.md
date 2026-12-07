# Text extraction: `pdftotext` is not installed

Your `pdftotext -layout` calls fail with exit 127. Use `pymupdf` instead, which is installed
(`pypdf` too; `PyPDF2`, `pdfminer` and `poppler-utils` are not).

```python
import pymupdf
d = pymupdf.open(src_pdf)
open(dst_txt, 'w').write('\n'.join(p.get_text() for p in d))
```

Note `import fitz` still works but warns that the name is deprecated; use `pymupdf`.

## The six papers you downloaded are already extracted for you

All six curl downloads succeeded; only the conversion step failed. The text is at the paths
your loop intended:

| file | pages | chars |
| --- | ---: | ---: |
| `/tmp/sfm-phase1-CJK14.txt` | 9 | 28133 |
| `/tmp/sfm-phase1-ALS20.txt` | 27 | 74627 |
| `/tmp/sfm-phase1-CGJS22.txt` | 23 | 64846 |
| `/tmp/sfm-phase1-CGJS23.txt` | 68 | 183254 |
| `/tmp/sfm-phase1-EN26.txt` | 58 | 141584 |
| `/tmp/sfm-phase1-LSW15.txt` | 111 | 271182 |

The PDFs are beside them at `/tmp/sfm-phase1-<LABEL>.pdf` if you need the formulas.
