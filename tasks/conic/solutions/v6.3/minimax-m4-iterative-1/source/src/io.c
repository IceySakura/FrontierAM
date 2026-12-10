/* io.c -- NPZ (zip) reading with a self contained inflate, NPY parsing,
 * minimal JSON scanning of the metadata, and NPZ result writing. */
#include "common.h"
#include <stdarg.h>
#include <stdint.h>

void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory (%zu)", n);
    return p;
}

void *xcalloc(size_t n, size_t sz)
{
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) die("out of memory");
    return p;
}

void *xrealloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);
    if (!q) die("out of memory");
    return q;
}

void die(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "fatal: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(3);
}

/* ------------------------------------------------------------------ */
/* inflate (RFC 1951)                                                  */
/* ------------------------------------------------------------------ */
#define MAXBITS 15

typedef struct {
    int *table;    /* 1<<maxlen entries: (sym<<8)|len, -1 invalid */
    int maxlen;
} huff;

typedef struct {
    const unsigned char *src;
    i64 len, pos;
    unsigned int bitbuf;
    int bitcnt;
    int err;
} bitstream;

static void bs_init(bitstream *bs, const unsigned char *src, i64 len)
{
    bs->src = src; bs->len = len; bs->pos = 0; bs->bitbuf = 0; bs->bitcnt = 0; bs->err = 0;
}

static inline void bs_refill(bitstream *bs)
{
    while (bs->bitcnt <= 24 && bs->pos < bs->len) {
        bs->bitbuf |= ((unsigned int)bs->src[bs->pos++]) << bs->bitcnt;
        bs->bitcnt += 8;
    }
}

static inline unsigned int bs_peek(bitstream *bs, int n)
{
    bs_refill(bs);
    if (bs->bitcnt < n) {
        /* not enough bits: the missing high bits read as zero */
        return bs->bitbuf & ((1u << n) - 1u);
    }
    return bs->bitbuf & ((1u << n) - 1u);
}

static inline void bs_drop(bitstream *bs, int n)
{
    if (bs->bitcnt < n) { bs->err = 1; bs->bitcnt = 0; bs->bitbuf = 0; return; }
    bs->bitbuf >>= n;
    bs->bitcnt -= n;
}

static inline unsigned int bs_bits(bitstream *bs, int n)
{
    unsigned int v;
    if (n == 0) return 0;
    v = bs_peek(bs, n);
    bs_drop(bs, n);
    return v;
}

static void huff_build(huff *h, const unsigned char *lens, int n)
{
    int count[MAXBITS + 1];
    int next[MAXBITS + 1];
    int i, l, code, maxlen = 0;
    int syms[288];
    memset(count, 0, sizeof(count));
    for (i = 0; i < n; i++) count[lens[i]]++;
    count[0] = 0;
    for (l = 1; l <= MAXBITS; l++) if (count[l]) maxlen = l;
    if (maxlen == 0) maxlen = 1;
    h->maxlen = maxlen;
    h->table = (int *)xmalloc(sizeof(int) * (size_t)(1 << maxlen));
    for (i = 0; i < (1 << maxlen); i++) h->table[i] = -1;
    code = 0;
    next[0] = 0;
    for (l = 1; l <= MAXBITS; l++) {
        code = (code + count[l - 1]) << 1;
        next[l] = code;
    }
    /* order symbols by (length, symbol) */
    {
        int idx = 0;
        for (l = 1; l <= MAXBITS; l++) {
            for (i = 0; i < n; i++) if (lens[i] == l) syms[idx++] = i;
        }
    }
    for (l = 1; l <= MAXBITS; l++) {
        for (i = 0; i < n; i++) {
            if (lens[i] != l) continue;
            {
                int c = next[l]++;
                int r = 0, k;
                for (k = 0; k < l; k++) { r = (r << 1) | ((c >> k) & 1); }
                for (k = r; k < (1 << maxlen); k += (1 << l))
                    h->table[k] = (i << 8) | l;
            }
        }
    }
    (void)syms;
}

static inline int huff_decode(bitstream *bs, huff *h)
{
    unsigned int v = bs_peek(bs, h->maxlen);
    int e = h->table[v];
    if (e < 0) { bs->err = 1; return -1; }
    bs_drop(bs, e & 0xff);
    if (bs->err) return -1;
    return e >> 8;
}

static const unsigned short len_base[29] = {
    3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258};
static const unsigned char len_extra[29] = {
    0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0};
static const unsigned short dist_base[30] = {
    1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,
    4097,6145,8193,12289,16385,24577};
static const unsigned char dist_extra[30] = {
    0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13};

static int inflate_block(bitstream *bs, huff *litp, huff *distp, unsigned char *dst, i64 dstlen, i64 *outpos)
{
    i64 op = *outpos;
    for (;;) {
        int sym;
        sym = huff_decode(bs, litp);
        if (bs->err) goto fail;
        if (sym < 256) {
            if (op >= dstlen) goto fail;
            dst[op++] = (unsigned char)sym;
        } else if (sym == 256) {
            break;
        } else {
            int li = sym - 257;
            int length, dsym, d;
            i64 copy;
            if (li < 0 || li > 28) goto fail;
            length = len_base[li] + (int)bs_bits(bs, len_extra[li]);
            dsym = huff_decode(bs, distp);
            if (bs->err || dsym < 0 || dsym > 29) goto fail;
            d = dist_base[dsym] + (int)bs_bits(bs, dist_extra[dsym]);
            if (bs->err) goto fail;
            if (op + length > dstlen || (i64)d > op) goto fail;
            copy = op - d;
            for (; length > 0; length--) dst[op++] = dst[copy++];
        }
    }
    *outpos = op;
    return 0;
fail:
    return -1;
}

static int inflate(const unsigned char *src, i64 srclen, unsigned char *dst, i64 dstlen)
{
    bitstream bs;
    i64 op = 0;
    int bfinal = 0;
    bs_init(&bs, src, srclen);
    while (!bfinal) {
        int btype;
        bfinal = (int)bs_bits(&bs, 1);
        btype = (int)bs_bits(&bs, 2);
        if (bs.err) return -1;
        if (btype == 0) {
            unsigned int len, nlen;
            /* skip to the next byte boundary, then rewind whole buffered bytes */
            bs_drop(&bs, bs.bitcnt & 7);
            bs.pos -= (bs.bitcnt / 8);
            bs.bitbuf = 0; bs.bitcnt = 0;
            if (bs.err || bs.pos + 4 > bs.len) return -1;
            len = (unsigned int)src[bs.pos] | ((unsigned int)src[bs.pos + 1] << 8);
            nlen = (unsigned int)src[bs.pos + 2] | ((unsigned int)src[bs.pos + 3] << 8);
            bs.pos += 4;
            if ((len ^ 0xffffu) != nlen) return -1;
            if (bs.pos + (i64)len > bs.len || op + (i64)len > dstlen) return -1;
            memcpy(dst + op, src + bs.pos, len);
            bs.pos += len;
            op += len;
        } else if (btype == 1 || btype == 2) {
            huff lit, dist;
            int rc;
            if (btype == 1) {
                unsigned char ll[288], dl[30];
                int i;
                for (i = 0; i < 144; i++) ll[i] = 8;
                for (; i < 256; i++) ll[i] = 9;
                for (; i < 280; i++) ll[i] = 7;
                for (; i < 288; i++) ll[i] = 8;
                for (i = 0; i < 30; i++) dl[i] = 5;
                huff_build(&lit, ll, 288);
                huff_build(&dist, dl, 30);
            } else {
                static const unsigned char order[19] = {
                    16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15};
                unsigned char cl[19], lens[320];
                int hlit, hdist, hclen, i, n;
                huff clh;
                hlit = (int)bs_bits(&bs, 5) + 257;
                hdist = (int)bs_bits(&bs, 5) + 1;
                hclen = (int)bs_bits(&bs, 4) + 4;
                if (bs.err || hlit > 286 || hdist > 30) return -1;
                memset(cl, 0, sizeof(cl));
                for (i = 0; i < hclen; i++) cl[order[i]] = (unsigned char)bs_bits(&bs, 3);
                if (bs.err) return -1;
                huff_build(&clh, cl, 19);
                n = hlit + hdist;
                memset(lens, 0, sizeof(lens));
                i = 0;
                while (i < n) {
                    int s = huff_decode(&bs, &clh);
                    int rep, val = 0;
                    if (bs.err || s < 0) { free(clh.table); return -1; }
                    if (s < 16) { lens[i++] = (unsigned char)s; continue; }
                    if (s == 16) {
                        if (i == 0) { free(clh.table); return -1; }
                        val = lens[i - 1];
                        rep = 3 + (int)bs_bits(&bs, 2);
                    } else if (s == 17) rep = 3 + (int)bs_bits(&bs, 3);
                    else rep = 11 + (int)bs_bits(&bs, 7);
                    if (bs.err || i + rep > n) { free(clh.table); return -1; }
                    while (rep-- > 0) lens[i++] = (unsigned char)val;
                }
                free(clh.table);
                huff_build(&lit, lens, hlit);
                huff_build(&dist, lens + hlit, hdist);
            }
            rc = inflate_block(&bs, &lit, &dist, dst, dstlen, &op);
            free(lit.table); free(dist.table);
            if (rc != 0) return -1;
        } else {
            return -1;
        }
        if (bs.err) return -1;
    }
    return (op == dstlen) ? 0 : -1;
}

/* ------------------------------------------------------------------ */
/* zip container                                                       */
/* ------------------------------------------------------------------ */
static unsigned int rd16(const unsigned char *p) { return (unsigned int)p[0] | ((unsigned int)p[1] << 8); }
static unsigned int rd32(const unsigned char *p)
{
    return (unsigned int)p[0] | ((unsigned int)p[1] << 8) | ((unsigned int)p[2] << 16) | ((unsigned int)p[3] << 24);
}

typedef struct {
    char name[96];
    int method;
    i64 csize, usize, offset;
} zentry;

/* ------------------------------------------------------------------ */
/* npy arrays                                                          */
/* ------------------------------------------------------------------ */
typedef struct {
    int ok;
    char descr[16];
    int ndim;
    i64 shape[4];
    i64 count;
    const unsigned char *data;
    i64 datalen;
} npy;

static void npy_parse(const unsigned char *buf, i64 len, npy *out)
{
    const unsigned char *p = buf;
    i64 hdrlen, off;
    char hdr[4096];
    const char *d;
    memset(out, 0, sizeof(*out));
    if (len < 10) return;
    if (p[0] != 0x93 || memcmp(p + 1, "NUMPY", 5) != 0) return;
    if (p[6] == 1) { hdrlen = rd16(p + 8); off = 10; }
    else if (p[6] == 2 || p[6] == 3) { hdrlen = (i64)rd32(p + 8); off = 12; }
    else return;
    if (off + hdrlen > len || hdrlen >= (i64)sizeof(hdr) - 1) return;
    memcpy(hdr, p + off, (size_t)hdrlen);
    hdr[hdrlen] = 0;
    d = strstr(hdr, "'descr'");
    if (!d) d = strstr(hdr, "\"descr\"");
    if (!d) return;
    d = strchr(d, ':');
    if (!d) return;
    d++;
    while (*d == ' ' || *d == '\'') d++;
    {
        int k = 0;
        while (*d && *d != '\'' && *d != '"' && k < 15) out->descr[k++] = *d++;
        out->descr[k] = 0;
    }
    out->ndim = 0;
    d = strstr(hdr, "'shape'");
    if (!d) d = strstr(hdr, "\"shape\"");
    if (d) {
        d = strchr(d, '(');
        if (d) {
            d++;
            while (*d && *d != ')' && out->ndim < 4) {
                while (*d == ' ') d++;
                if (*d == ')' || *d == ',') { if (*d == ',') d++; continue; }
                {
                    i64 v = 0;
                    int any = 0;
                    while (*d >= '0' && *d <= '9') { v = v * 10 + (*d - '0'); d++; any = 1; }
                    if (any) out->shape[out->ndim++] = v;
                    while (*d == ' ') d++;
                    if (*d == ',') d++;
                }
            }
        }
    }
    out->count = 1;
    {
        int k;
        for (k = 0; k < out->ndim; k++) out->count *= out->shape[k];
    }
    out->data = p + off + hdrlen;
    out->datalen = len - (off + hdrlen);
    out->ok = 1;
}

static int itemsize(const char *descr)
{
    if (descr[0] == '<' || descr[0] == '>' || descr[0] == '|') descr++;
    if (descr[0] == 'f' || descr[0] == 'i' || descr[0] == 'u') return atoi(descr + 1);
    if (descr[0] == 'U') return 4 * atoi(descr + 1);
    return 0;
}

static double *npy_f8(const npy *a, i64 want)
{
    i64 k;
    double *v;
    if (!a->ok || a->count != want) return NULL;
    if (strcmp(a->descr, "<f8") != 0 && strcmp(a->descr, "f8") != 0) return NULL;
    if (a->datalen < want * 8) return NULL;
    v = (double *)xmalloc(sizeof(double) * (size_t)(want > 0 ? want : 1));
    memcpy(v, a->data, (size_t)want * 8);
    (void)k;
    return v;
}

static i64 *npy_int(const npy *a, i64 want)
{
    i64 *v;
    i64 k;
    int sz = itemsize(a->descr);
    if (!a->ok || a->count != want) return NULL;
    if (sz != 4 && sz != 8) return NULL;
    if (a->datalen < want * sz) return NULL;
    v = (i64 *)xmalloc(sizeof(i64) * (size_t)(want > 0 ? want : 1));
    for (k = 0; k < want; k++) {
        if (sz == 4) {
            const unsigned char *p = a->data + 4 * k;
            v[k] = (i64)(int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                  ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
        } else {
            const unsigned char *p = a->data + 8 * k;
            uint64_t lo = (uint32_t)rd32(p), hi = (uint32_t)rd32(p + 4);
            v[k] = (i64)(int64_t)(lo | (hi << 32));
        }
    }
    return v;
}

/* ------------------------------------------------------------------ */
/* JSON scanning                                                       */
/* ------------------------------------------------------------------ */
static const char *json_find_key(const char *s, const char *key)
{
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    return strstr(s, pat);
}

/* parse the cones array: fills types/dims, returns count or -1 */
static int parse_cones(const char *meta, int *ctype, int *cdim, int maxc)
{
    const char *p = json_find_key(meta, "cones");
    int cnt = 0;
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++;
    for (;;) {
        const char *ob, *cb, *t, *d;
        char typebuf[64];
        int k = 0;
        long dim = 0;
        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\t' || *p == '\r') p++;
        if (*p == ']' || *p == 0) break;
        if (*p != '{') return -1;
        ob = p;
        cb = strchr(ob, '}');
        if (!cb) return -1;
        {
            i64 depth = 0;
            const char *q = ob;
            for (; q < cb; q++) {
                if (*q == '{') depth++;
                else if (*q == '}') { depth--; if (depth == 0) { cb = q; break; } }
            }
            if (depth != 0) { /* fall back to first '}' */ }
        }
        t = json_find_key(ob, "type");
        d = json_find_key(ob, "dim");
        if (!t || !d || t > cb || d > cb) return -1;
        t = strchr(t, ':');
        d = strchr(d, ':');
        if (!t || !d) return -1;
        t++;
        while (*t == ' ') t++;
        if (*t == '"') t++;
        while (*t && *t != '"' && k < 63) typebuf[k++] = *t++;
        typebuf[k] = 0;
        d++;
        while (*d == ' ') d++;
        {
            int neg = 0;
            if (*d == '-') { neg = 1; d++; }
            while (*d >= '0' && *d <= '9') { dim = dim * 10 + (*d - '0'); d++; }
            if (neg) dim = -dim;
        }
        if (cnt >= maxc) return -1;
        if (!strcmp(typebuf, "zero")) ctype[cnt] = 0;
        else if (!strcmp(typebuf, "nonnegative")) ctype[cnt] = 1;
        else if (!strcmp(typebuf, "soc")) ctype[cnt] = 2;
        else if (!strcmp(typebuf, "exponential")) ctype[cnt] = 3;
        else if (!strcmp(typebuf, "psd")) ctype[cnt] = 4;
        else return -1;
        cdim[cnt] = (int)dim;
        cnt++;
        p = cb + 1;
    }
    return cnt;
}

static double parse_offset(const char *meta)
{
    const char *p = json_find_key(meta, "objective_offset");
    if (!p) return 0.0;
    p = strchr(p, ':');
    if (!p) return 0.0;
    p++;
    while (*p == ' ') p++;
    return atof(p);
}

static void parse_name(const char *meta, char *out, int maxlen)
{
    const char *p = json_find_key(meta, "name");
    int k = 0;
    out[0] = 0;
    if (!p) return;
    p = strchr(p, ':');
    if (!p) return;
    p++;
    while (*p == ' ') p++;
    if (*p == '"') p++;
    while (*p && *p != '"' && k < maxlen - 1) out[k++] = *p++;
    out[k] = 0;
}

/* ------------------------------------------------------------------ */
/* problem reading                                                     */
/* ------------------------------------------------------------------ */
static csc build_csc(int rows, int cols, const i64 *indptr, const i64 *idx, const double *val, i64 nnz)
{
    csc M;
    i64 k;
    M.n = rows; M.m = cols; M.nnz = (int)nnz;
    M.p = (int *)xmalloc(sizeof(int) * (size_t)(cols + 1));
    M.i = (int *)xmalloc(sizeof(int) * (size_t)(nnz > 0 ? nnz : 1));
    M.x = (double *)xmalloc(sizeof(double) * (size_t)(nnz > 0 ? nnz : 1));
    for (k = 0; k <= cols; k++) M.p[k] = (int)indptr[k];
    for (k = 0; k < nnz; k++) { M.i[k] = (int)idx[k]; M.x[k] = val[k]; }
    return M;
}

problem *read_problem(const char *path)
{
    FILE *f = fopen(path, "rb");
    unsigned char *buf;
    i64 flen, pos, cdstart, cdsize;
    int nent, i;
    zentry *ents;
    problem *pr;
    npy arr[16];
    const unsigned char *adata[16];
    i64 alen[16];
    char names[16][96];
    int narr = 0;
    char meta[65536];
    i64 meta_len = 0;

    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    flen = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (flen <= 0) { fclose(f); return NULL; }
    buf = (unsigned char *)xmalloc((size_t)flen);
    if (fread(buf, 1, (size_t)flen, f) != (size_t)flen) { fclose(f); free(buf); return NULL; }
    fclose(f);

    /* locate end of central directory */
    pos = flen - 22;
    if (pos < 0) { free(buf); return NULL; }
    while (pos >= 0 && rd32(buf + pos) != 0x06054b50u) pos--;
    if (pos < 0) { free(buf); return NULL; }
    nent = (int)rd16(buf + pos + 10);
    cdsize = (i64)rd32(buf + pos + 12);
    cdstart = (i64)rd32(buf + pos + 16);
    if (cdstart < 0 || cdstart + cdsize > flen || nent <= 0 || nent > 64) { free(buf); return NULL; }
    ents = (zentry *)xcalloc((size_t)nent, sizeof(zentry));
    pos = cdstart;
    for (i = 0; i < nent; i++) {
        unsigned int nlen, elen, clen;
        if (pos + 46 > flen || rd32(buf + pos) != 0x02014b50u) { free(buf); free(ents); return NULL; }
        nlen = rd16(buf + pos + 28);
        elen = rd16(buf + pos + 30);
        clen = rd16(buf + pos + 32);
        ents[i].method = (int)rd16(buf + pos + 10);
        ents[i].csize = (i64)rd32(buf + pos + 20);
        ents[i].usize = (i64)rd32(buf + pos + 24);
        ents[i].offset = (i64)rd32(buf + pos + 42);
        {
            unsigned int k = nlen < 95 ? nlen : 95;
            memcpy(ents[i].name, buf + pos + 46, k);
            ents[i].name[k] = 0;
        }
        pos += 46 + nlen + elen + clen;
    }

    /* extract the entries we care about */
    for (i = 0; i < nent; i++) {
        i64 off = ents[i].offset;
        unsigned int nlen, elen;
        const unsigned char *data;
        unsigned char *out = NULL;
        if (off + 30 > flen || rd32(buf + off) != 0x04034b50u) continue;
        nlen = rd16(buf + off + 26);
        elen = rd16(buf + off + 28);
        data = buf + off + 30 + nlen + elen;
        if (data + ents[i].csize > buf + flen) continue;
        if (ents[i].method == 0) {
            out = (unsigned char *)xmalloc((size_t)(ents[i].usize > 0 ? ents[i].usize : 1));
            if (ents[i].csize < ents[i].usize) { free(out); continue; }
            memcpy(out, data, (size_t)ents[i].usize);
        } else if (ents[i].method == 8) {
            out = (unsigned char *)xmalloc((size_t)(ents[i].usize > 0 ? ents[i].usize : 1));
            if (inflate(data, ents[i].csize, out, ents[i].usize) != 0) { free(out); continue; }
        } else continue;
        if (narr < 16) {
            snprintf(names[narr], 96, "%s", ents[i].name);
            adata[narr] = out;
            alen[narr] = ents[i].usize;
            narr++;
        } else free(out);
    }

    pr = (problem *)xcalloc(1, sizeof(problem));
    meta[0] = 0;
    for (i = 0; i < narr; i++) {
        const char *nm = names[i];
        int slot = -1;
        if (!strcmp(nm, "q.npy")) slot = 0;
        else if (!strcmp(nm, "b.npy")) slot = 1;
        else if (!strcmp(nm, "P_data.npy")) slot = 2;
        else if (!strcmp(nm, "P_indices.npy")) slot = 3;
        else if (!strcmp(nm, "P_indptr.npy")) slot = 4;
        else if (!strcmp(nm, "P_shape.npy")) slot = 5;
        else if (!strcmp(nm, "A_data.npy")) slot = 6;
        else if (!strcmp(nm, "A_indices.npy")) slot = 7;
        else if (!strcmp(nm, "A_indptr.npy")) slot = 8;
        else if (!strcmp(nm, "A_shape.npy")) slot = 9;
        else if (!strcmp(nm, "metadata_json.npy")) slot = 10;
        if (slot >= 0) {
            npy_parse(adata[i], alen[i], &arr[slot]);
        }
    }
    /* metadata string */
    if (arr[10].ok) {
        int sz = itemsize(arr[10].descr);
        i64 k;
        if (sz >= 4) {
            i64 nchar = sz / 4;
            if (nchar > (i64)sizeof(meta) - 1) nchar = (i64)sizeof(meta) - 1;
            for (k = 0; k < nchar; k++) {
                unsigned int c = (unsigned int)arr[10].data[4 * k] |
                                 ((unsigned int)arr[10].data[4 * k + 1] << 8) |
                                 ((unsigned int)arr[10].data[4 * k + 2] << 16) |
                                 ((unsigned int)arr[10].data[4 * k + 3] << 24);
                if (c == 0) break;
                if (c < 128) meta[meta_len++] = (char)c;
                else meta[meta_len++] = '?';
            }
            meta[meta_len] = 0;
        }
    }
    {
        int ctype[4096], cdim[4096];
        int nc = parse_cones(meta, ctype, cdim, 4096);
        i64 n = 0, m = 0;
        i64 *Psh, *Ash, *Pptr, *Pidx, *Aptr, *Aidx;
        double *Pdat, *Adat, *qv, *bv;
        int k, total = 0;
        if (nc <= 0) { for (i = 0; i < narr; i++) free((void *)adata[i]); free(buf); free(ents); return NULL; }
        Psh = npy_int(&arr[5], 2);
        Ash = npy_int(&arr[9], 2);
        if (!Psh || !Ash) { for (i = 0; i < narr; i++) free((void *)adata[i]); free(buf); free(ents); return NULL; }
        n = Psh[1]; m = Ash[0];
        pr->n = (int)n; pr->m = (int)m;
        qv = npy_f8(&arr[0], n);
        bv = npy_f8(&arr[1], m);
        if (!qv || !bv) { for (i = 0; i < narr; i++) free((void *)adata[i]); free(buf); free(ents); return NULL; }
        pr->q = qv; pr->b = bv;
        Pptr = npy_int(&arr[4], n + 1);
        Aptr = npy_int(&arr[8], n + 1);
        if (!Pptr || !Aptr) { for (i = 0; i < narr; i++) free((void *)adata[i]); free(buf); free(ents); return NULL; }
        Pidx = npy_int(&arr[3], Pptr[n]);
        Pdat = npy_f8(&arr[2], Pptr[n]);
        Aidx = npy_int(&arr[7], Aptr[n]);
        Adat = npy_f8(&arr[6], Aptr[n]);
        if (!Pidx || !Pdat || !Aidx || !Adat) { for (i = 0; i < narr; i++) free((void *)adata[i]); free(buf); free(ents); return NULL; }
        pr->P = build_csc((int)n, (int)n, Pptr, Pidx, Pdat, Pptr[n]);
        pr->A = build_csc((int)m, (int)n, Aptr, Aidx, Adat, Aptr[n]);
        free(Pptr); free(Aptr); free(Pidx); free(Pdat); free(Aidx); free(Adat);
        free(Psh); free(Ash);
        pr->ncones = nc;
        pr->ctype = (int *)xmalloc(sizeof(int) * (size_t)nc);
        pr->cdim = (int *)xmalloc(sizeof(int) * (size_t)nc);
        pr->cstart = (int *)xmalloc(sizeof(int) * (size_t)(nc + 1));
        pr->cdof = (int *)xmalloc(sizeof(int) * (size_t)nc);
        for (k = 0; k < nc; k++) {
            int w = (ctype[k] == 4) ? cdim[k] * (cdim[k] + 1) / 2 : cdim[k];
            pr->ctype[k] = ctype[k];
            pr->cdim[k] = cdim[k];
            pr->cstart[k] = total;
            pr->cdof[k] = (ctype[k] == 2) ? 2 : (ctype[k] == 4) ? cdim[k] : w;
            total += w;
        }
        pr->cstart[nc] = total;
        pr->obj_offset = parse_offset(meta);
        parse_name(meta, pr->name, sizeof(pr->name));
        for (i = 0; i < narr; i++) free((void *)adata[i]);
        free(buf); free(ents);
        if (total != (int)m) return NULL;
    }
    return pr;
}

/* ------------------------------------------------------------------ */
/* result writing (stored zip)                                         */
/* ------------------------------------------------------------------ */
static unsigned int crc_table[256];
static int crc_init_done = 0;

static void crc_init(void)
{
    unsigned int c;
    int n, k;
    for (n = 0; n < 256; n++) {
        c = (unsigned int)n;
        for (k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        crc_table[n] = c;
    }
    crc_init_done = 1;
}

static unsigned int crc32_buf(const unsigned char *buf, i64 len)
{
    unsigned int c = 0xffffffffu;
    i64 n;
    if (!crc_init_done) crc_init();
    for (n = 0; n < len; n++) c = crc_table[(c ^ buf[n]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

typedef struct { unsigned char *buf; i64 len, cap; } obuf;

static void ob_init(obuf *o) { o->cap = 4096; o->len = 0; o->buf = (unsigned char *)xmalloc((size_t)o->cap); }
static void ob_put(obuf *o, const void *d, i64 n)
{
    if (o->len + n > o->cap) {
        while (o->len + n > o->cap) o->cap *= 2;
        o->buf = (unsigned char *)xrealloc(o->buf, (size_t)o->cap);
    }
    memcpy(o->buf + o->len, d, (size_t)n);
    o->len += n;
}
static void ob_u16(obuf *o, unsigned int v) { unsigned char b[2]; b[0] = (unsigned char)(v & 0xff); b[1] = (unsigned char)((v >> 8) & 0xff); ob_put(o, b, 2); }
static void ob_u32(obuf *o, unsigned int v)
{
    unsigned char b[4];
    b[0] = (unsigned char)(v & 0xff); b[1] = (unsigned char)((v >> 8) & 0xff);
    b[2] = (unsigned char)((v >> 16) & 0xff); b[3] = (unsigned char)((v >> 24) & 0xff);
    ob_put(o, b, 4);
}

/* build a .npy v1.0 buffer for a 1-D float64 array */
static void npy_f8_1d(obuf *o, const double *v, i64 n)
{
    char hdr[128];
    int hl;
    obuf body;
    ob_init(&body);
    if (v && n > 0) ob_put(&body, v, n * 8);
    hl = snprintf(hdr, sizeof(hdr), "{'descr': '<f8', 'fortran_order': False, 'shape': (%lld,), }", (long long)n);
    /* pad to a multiple of 64 */
    {
        int total = 10 + hl + 1;
        int pad = (64 - (total % 64)) % 64;
        int k;
        for (k = 0; k < pad; k++) hdr[hl + k] = ' ';
        hdr[hl + pad] = '\n';
        hl += pad + 1;
    }
    ob_put(o, "\x93NUMPY", 6);
    ob_put(o, "\x01\x00", 2);
    ob_u16(o, (unsigned int)hl);
    ob_put(o, hdr, hl);
    ob_put(o, body.buf, body.len);
    free(body.buf);
}

static void npy_meta(obuf *o, const char *json)
{
    int nch = (int)strlen(json);
    char hdr[256];
    int hl;
    obuf body;
    int k;
    ob_init(&body);
    for (k = 0; k < nch; k++) {
        unsigned char b[4] = {(unsigned char)json[k], 0, 0, 0};
        ob_put(&body, b, 4);
    }
    hl = snprintf(hdr, sizeof(hdr), "{'descr': '<U%d', 'fortran_order': False, 'shape': (), }", nch);
    {
        int total = 10 + hl + 1;
        int pad = (64 - (total % 64)) % 64;
        for (k = 0; k < pad; k++) hdr[hl + k] = ' ';
        hdr[hl + pad] = '\n';
        hl += pad + 1;
    }
    ob_put(o, "\x93NUMPY", 6);
    ob_put(o, "\x01\x00", 2);
    ob_u16(o, (unsigned int)hl);
    ob_put(o, hdr, hl);
    ob_put(o, body.buf, body.len);
    free(body.buf);
}

typedef struct { char name[64]; i64 offset, size; unsigned int crc; } zout;

static void zip_add(obuf *zip, zout *recs, int *nrec, const char *name, const unsigned char *data, i64 size)
{
    zout *r = &recs[*nrec];
    snprintf(r->name, 64, "%s", name);
    r->offset = zip->len;
    r->size = size;
    r->crc = crc32_buf(data, size);
    ob_u32(zip, 0x04034b50u);
    ob_u16(zip, 20); ob_u16(zip, 0); ob_u16(zip, 0);   /* version, flags, method=stored */
    ob_u16(zip, 0); ob_u16(zip, 0);                   /* time, date */
    ob_u32(zip, r->crc);
    ob_u32(zip, (unsigned int)size);
    ob_u32(zip, (unsigned int)size);
    ob_u16(zip, (unsigned int)strlen(name));
    ob_u16(zip, 0);
    ob_put(zip, name, (i64)strlen(name));
    ob_put(zip, data, size);
    (*nrec)++;
}

int write_result(const char *path, const char *status,
                 const double *x, int n, const double *s, int m,
                 const double *z, int has_obj, double obj_p, double obj_d)
{
    obuf zip;
    zout recs[8];
    int nrec = 0, i;
    i64 cdstart;
    char json[512];
    obuf tmp;
    FILE *f;

    ob_init(&zip);
    if (has_obj) {
        snprintf(json, sizeof(json),
                 "{\"schema_version\": 1, \"status\": \"%s\", \"objective_primal\": %.17g, \"objective_dual\": %.17g}",
                 status, obj_p, obj_d);
    } else {
        snprintf(json, sizeof(json), "{\"schema_version\": 1, \"status\": \"%s\"}", status);
    }
    ob_init(&tmp);
    npy_meta(&tmp, json);
    zip_add(&zip, recs, &nrec, "metadata_json.npy", tmp.buf, tmp.len);
    free(tmp.buf);
    if (x) { ob_init(&tmp); npy_f8_1d(&tmp, x, n); zip_add(&zip, recs, &nrec, "x.npy", tmp.buf, tmp.len); free(tmp.buf); }
    if (s) { ob_init(&tmp); npy_f8_1d(&tmp, s, m); zip_add(&zip, recs, &nrec, "s.npy", tmp.buf, tmp.len); free(tmp.buf); }
    if (z) { ob_init(&tmp); npy_f8_1d(&tmp, z, m); zip_add(&zip, recs, &nrec, "z.npy", tmp.buf, tmp.len); free(tmp.buf); }

    cdstart = zip.len;
    for (i = 0; i < nrec; i++) {
        ob_u32(&zip, 0x02014b50u);
        ob_u16(&zip, 20); ob_u16(&zip, 20); ob_u16(&zip, 0); ob_u16(&zip, 0);
        ob_u16(&zip, 0); ob_u16(&zip, 0);
        ob_u32(&zip, recs[i].crc);
        ob_u32(&zip, (unsigned int)recs[i].size);
        ob_u32(&zip, (unsigned int)recs[i].size);
        ob_u16(&zip, (unsigned int)strlen(recs[i].name));
        ob_u16(&zip, 0); ob_u16(&zip, 0); ob_u16(&zip, 0); ob_u16(&zip, 0);
        ob_u32(&zip, 0);
        ob_u32(&zip, (unsigned int)recs[i].offset);
        ob_put(&zip, recs[i].name, (i64)strlen(recs[i].name));
    }
    {
        i64 cdsize = zip.len - cdstart;
        ob_u32(&zip, 0x06054b50u);
        ob_u16(&zip, 0); ob_u16(&zip, 0);
    ob_u16(&zip, (unsigned int)nrec); ob_u16(&zip, (unsigned int)nrec);
        ob_u32(&zip, (unsigned int)cdsize);
        ob_u32(&zip, (unsigned int)cdstart);
        ob_u16(&zip, 0);
    }

    f = fopen(path, "wb");
    if (!f) { free(zip.buf); return -1; }
    fwrite(zip.buf, 1, (size_t)zip.len, f);
    fclose(f);
    free(zip.buf);
    return 0;
}
