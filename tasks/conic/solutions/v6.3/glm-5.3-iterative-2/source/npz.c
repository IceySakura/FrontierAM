/* npz.c -- minimal reader/writer for .npz (zip) and .npy files.
 *
 * Only the subset needed by this task is supported: 1-d (or 0-d) float64,
 * int32/int64 and unicode arrays, stored or deflated.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <zlib.h>

#include "npz.h"

static unsigned char *g_filebuf = NULL;

static void *xmem(size_t n){
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu)\n", n); exit(2); }
    return p;
}

static int rd16(const unsigned char *p) { return (int)p[0] | ((int)p[1] << 8); }
static long long rd32(const unsigned char *p)
{
    return (long long)(uint32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

/* ------------------------------------------------------------------ read */

static unsigned char *read_file(const char *path, size_t *lenp)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *buf = (unsigned char *)xmem((size_t)sz + 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *lenp = (size_t)sz;
    return buf;
}

static unsigned char *inflate_raw(const unsigned char *src, size_t n, size_t outlen)
{
    unsigned char *out = (unsigned char *)xmem(outlen ? outlen : 1);
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (inflateInit2(&zs, -15) != Z_OK) { free(out); return NULL; }
    zs.next_in = (Bytef *)src;
    zs.avail_in = (uInt)n;
    zs.next_out = out;
    zs.avail_out = (uInt)outlen;
    int rc = inflate(&zs, Z_FINISH);
    inflateEnd(&zs);
    if (rc != Z_STREAM_END && !(rc == Z_OK && zs.total_out == outlen)) { free(out); return NULL; }
    if (zs.total_out != outlen) { free(out); return NULL; }
    return out;
}

/* parse an npy payload (magic .. data).  Returns 0 on success. */
static int parse_npy(const unsigned char *buf, size_t buflen, NpyArr *a)
{
    if (buflen < 11) return -1;
    if (memcmp(buf, "\x93NUMPY", 6) != 0) return -1;
    unsigned maj = buf[6], min = buf[7];
    size_t hlen, off;
    if (maj == 1) { hlen = (size_t)rd16(buf + 8); off = 10; }
    else { hlen = (size_t)rd32(buf + 8); off = 12; }
    if (off + hlen > buflen) return -1;
    const char *h = (const char *)buf + off;
    size_t hl = hlen;
    /* ensure NUL termination for string scanning */
    char *hdr = (char *)xmem(hl + 1);
    memcpy(hdr, h, hl);
    hdr[hl] = 0;

    memset(a, 0, sizeof(*a));
    /* descr */
    char *d = strstr(hdr, "'descr'");
    if (!d) d = strstr(hdr, "\"descr\"");
    if (!d) { free(hdr); return -1; }
    char *q1 = strchr(d + 7, '\'');
    char *q2 = q1 ? strchr(q1 + 1, '\'') : NULL;
    if (!q1 || !q2) { free(hdr); return -1; }
    size_t dl = (size_t)(q2 - q1 - 1);
    char descr[32];
    if (dl > 30) dl = 30;
    memcpy(descr, q1 + 1, dl);
    descr[dl] = 0;
    /* shape */
    char *sh = strstr(hdr, "'shape'");
    if (!sh) sh = strstr(hdr, "\"shape\"");
    if (!sh) { free(hdr); return -1; }
    char *p1 = strchr(sh + 7, '(');
    char *p2 = p1 ? strchr(p1, ')') : NULL;
    if (!p1 || !p2) { free(hdr); return -1; }
    long long dim = 0;
    int ndim = 0;
    long long dims[8];
    for (char *p = p1 + 1; p < p2; ) {
        while (p < p2 && (*p == ' ' || *p == ',')) p++;
        if (p >= p2) break;
        char *e = p;
        while (e < p2 && *e >= '0' && *e <= '9') e++;
        if (e == p) break;
        dims[ndim < 8 ? ndim : 7] = 0;
        for (char *t = p; t < e; t++) dims[ndim < 8 ? ndim : 7] = dims[ndim < 8 ? ndim : 7] * 10 + (*t - '0');
        if (ndim < 8) ndim++;
        p = e;
    }
    (void)min;
    free(hdr);
    if (ndim == 0) { dim = 1; }              /* 0-d array: one element */
    else if (ndim == 1) { dim = dims[0]; }
    else return -1;                          /* only 0/1-d supported */
    if (dim < 0) return -1;

    int esize = 0;
    if (!strcmp(descr, "<f8") || !strcmp(descr, "|f8")) { a->dtype = NPY_F64; esize = 8; }
    else if (!strcmp(descr, "<i8") || !strcmp(descr, "|i8")) { a->dtype = NPY_I64; esize = 8; }
    else if (!strcmp(descr, "<i4") || !strcmp(descr, "|i4")) { a->dtype = NPY_I32; esize = 4; }
    else if (!strcmp(descr, "<i2") || !strcmp(descr, "|i2")) { a->dtype = NPY_I16; esize = 2; }
    else if (descr[0] == '<' && descr[1] == 'U') { a->dtype = NPY_U32; esize = 4; a->strlen = (size_t)atoi(descr + 2); }
    else return -1;
    if (a->dtype == NPY_U32) {
        if ((size_t)dim * (size_t)a->strlen * 4 + off + hlen > buflen) return -1;
    } else {
        if ((size_t)dim * (size_t)esize + off + hlen > buflen) return -1;
    }
    a->data = (unsigned char *)buf + off + hlen;
    a->count = (size_t)dim;
    /* data points into buf or into the inflated buffer */
    return 0;
}

int npz_read(const char *path, NpyArr **out, int *countp)
{
    size_t flen;
    unsigned char *buf = read_file(path, &flen);
    if (!buf) return -1;
    if (flen < 22) { free(buf); return -1; }
    g_filebuf = buf;
    /* find EOCD */
    size_t lim = flen - 22;
    if (lim > 65535) lim = 65535;
    long long eocd = -1;
    for (size_t i = 0; i <= lim; i++) {
        const unsigned char *p = buf + flen - 22 - i;
        if (rd32(p) == 0x06054b50LL) { eocd = (long long)(flen - 22 - i); break; }
    }
    if (eocd < 0) { free(buf); return -1; }
    const unsigned char *ep = buf + eocd;
    int nent = rd16(ep + 10);
    long long cdoff = rd32(ep + 16);
    if (cdoff < 0 || (size_t)cdoff >= flen) { free(buf); return -1; }
    NpyArr *arrs = (NpyArr *)xmem(sizeof(NpyArr) * (size_t)(nent > 0 ? nent : 1));
    int cnt = 0;
    long long pos = cdoff;
    unsigned char *own[512];
    int nown = 0;
    for (int e = 0; e < nent; e++) {
        if (pos + 46 > (long long)flen) break;
        const unsigned char *cp = buf + pos;
        if (rd32(cp) != 0x02014b50LL) break;
        int method = rd16(cp + 10);
        long long csize = rd32(cp + 20);
        long long usize = rd32(cp + 24);
        int naml = rd16(cp + 28), extl = rd16(cp + 30), cmtl = rd16(cp + 32);
        long long lho = rd32(cp + 42);
        pos += 46 + naml + extl + cmtl;
        if (lho < 0 || lho + 30 > (long long)flen) continue;
        const unsigned char *lh = buf + lho;
        if (rd32(lh) != 0x04034b50LL) continue;
        int lnaml = rd16(lh + 26), lextl = rd16(lh + 28);
        long long dstart = lho + 30 + lnaml + lextl;
        if (dstart + csize > (long long)flen) continue;
        if (naml <= 0 || naml >= 100) continue;
        char name[100];
        memcpy(name, lh + 30, (size_t)naml);
        name[naml] = 0;
        if (naml > 4 && !strcmp(name + naml - 4, ".npy")) name[naml - 4] = 0;
        unsigned char *raw;
        int isown = 0;
        if (method == 0) {
            raw = (unsigned char *)buf + dstart;
        } else if (method == 8) {
            raw = inflate_raw(buf + dstart, (size_t)csize, (size_t)usize);
            if (!raw) continue;
            isown = 1;
        } else continue;
        NpyArr a;
        if (parse_npy(raw, (size_t)usize, &a) != 0) {
            if (isown) free(raw);
            continue;
        }
        strncpy(arrs[cnt].name, name, sizeof(arrs[cnt].name) - 1);
        arrs[cnt].dtype = a.dtype;
        arrs[cnt].count = a.count;
        arrs[cnt].strlen = a.strlen;
        arrs[cnt].data = a.data;
        arrs[cnt].own = NULL;
        if (isown) { arrs[cnt].own = raw; if (nown < 512) own[nown++] = raw; }
        cnt++;
    }
    (void)own; (void)nown;
    *out = arrs;
    *countp = cnt;
    return 0;
}


void npz_free(NpyArr *a, int n)
{    for (int i = 0; i < n; i++) {
        int dup = 0;
        for (int j = 0; j < i; j++) if (a[j].own && a[j].own == a[i].own) dup = 1;
        if (!dup && a[i].own) free(a[i].own);
    }
    free(a);
    if (g_filebuf) { free(g_filebuf); g_filebuf = NULL; }
}

/* ------------------------------------------------------------------ write */

typedef struct { const char *name; int dtype; size_t count; const void *data; size_t strlen; } WArr;

static void put16(unsigned char *p, int v) { p[0] = (unsigned char)(v & 0xff); p[1] = (unsigned char)((v >> 8) & 0xff); }
static void put32(unsigned char *p, long long v)
{
    uint32_t u = (uint32_t)v;
    p[0] = (unsigned char)(u & 0xff); p[1] = (unsigned char)((u >> 8) & 0xff);
    p[2] = (unsigned char)((u >> 16) & 0xff); p[3] = (unsigned char)((u >> 24) & 0xff);
}

static size_t wlen(const WArr *a)
{
    if (a->dtype == NPY_U32) return a->count * a->strlen * 4;
    if (a->dtype == NPY_F64 || a->dtype == NPY_I64) return a->count * 8;
    return a->count * 4;
}

/* build the full .npy content for one array into a fresh buffer */
static unsigned char *build_npy(const NpyOut *a, size_t *outlen)
{
    char descr[32], shape[40];
    if (a->dtype == NPY_F64) strcpy(descr, "'<f8'");
    else if (a->dtype == NPY_I64) strcpy(descr, "'<i8'");
    else if (a->dtype == NPY_I32) strcpy(descr, "'<i4'");
    else { snprintf(descr, sizeof(descr), "'<U%zu'", a->strlen); }
    if (a->dtype == NPY_U32 && a->count == 1) strcpy(shape, "()");
    else snprintf(shape, sizeof(shape), "(%zu,)", a->count);
    char hdr[256];
    int hl = snprintf(hdr, sizeof(hdr), "{'descr': %s, 'fortran_order': False, 'shape': %s,}", descr, shape);
    if (hl < 0) return NULL;
    size_t total = 10 + (size_t)hl + 1;
    size_t pad = (64 - (total % 64)) % 64;
    size_t hlenf = (size_t)hl + pad + 1;
    size_t pl;
    if (a->dtype == NPY_U32) pl = a->count * a->strlen * 4;
    else if (a->dtype == NPY_F64 || a->dtype == NPY_I64) pl = a->count * 8;
    else pl = a->count * 4;
    size_t len = 10 + hlenf + pl;
    unsigned char *buf = (unsigned char *)xmem(len);
    buf[0] = 0x93; buf[1] = 'N'; buf[2] = 'U'; buf[3] = 'M'; buf[4] = 'P'; buf[5] = 'Y';
    buf[6] = 1; buf[7] = 0;
    put16(buf + 8, (int)hlenf);
    memcpy(buf + 10, hdr, (size_t)hl);
    memset(buf + 10 + hl, ' ', pad);
    buf[10 + hl + pad] = '\n';
    if (pl) memcpy(buf + 10 + hlenf, a->data, pl);
    *outlen = len;
    return buf;
}

int npz_write(const char *path, const NpyOut *arrs, int n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t *loffs = (size_t *)xmem(sizeof(size_t) * (size_t)n);
    size_t *cszs = (size_t *)xmem(sizeof(size_t) * (size_t)n);
    unsigned long *crcs = (unsigned long *)xmem(sizeof(unsigned long) * (size_t)n);
    char nms[32][100];
    for (int i = 0; i < n; i++) {
        size_t len;
        unsigned char *body = build_npy(&arrs[i], &len);
        if (!body) { fclose(f); return -1; }
        snprintf(nms[i], sizeof(nms[i]), "%s.npy", arrs[i].name);
        unsigned long crc = crc32(0, body, (unsigned int)len);
        loffs[i] = (size_t)ftell(f);
        unsigned char lh[30];
        memset(lh, 0, 30);
        put32(lh, 0x04034b50);
        put16(lh + 8, 0);              /* stored */
        put16(lh + 26, (int)strlen(nms[i]));
        put32(lh + 14, (long long)crc);
        put32(lh + 18, (long long)len);
        put32(lh + 22, (long long)len);
        fwrite(lh, 1, 30, f);
        fwrite(nms[i], 1, strlen(nms[i]), f);
        fwrite(body, 1, len, f);
        free(body);
        cszs[i] = len;
        crcs[i] = crc;
    }
    size_t cdoff = (size_t)ftell(f);
    for (int i = 0; i < n; i++) {
        unsigned char cd[46];
        memset(cd, 0, 46);
        put32(cd, 0x02014b50);
        put16(cd + 10, 0);
        put32(cd + 16, (long long)crcs[i]);
        put32(cd + 20, (long long)cszs[i]);
        put32(cd + 24, (long long)cszs[i]);
        put16(cd + 28, (int)strlen(nms[i]));
        put32(cd + 42, (long long)loffs[i]);
        fwrite(cd, 1, 46, f);
        fwrite(nms[i], 1, strlen(nms[i]), f);
    }
    size_t cdo2 = (size_t)ftell(f);
    unsigned char eo[22];
    memset(eo, 0, 22);
    put32(eo, 0x06054b50);
    put16(eo + 8, n);
    put16(eo + 10, n);
    put32(eo + 12, (long long)(cdo2 - cdoff));
    put32(eo + 16, (long long)cdoff);
    fwrite(eo, 1, 22, f);
    free(loffs); free(cszs); free(crcs);
    if (fclose(f) != 0) return -1;
    return 0;
}
