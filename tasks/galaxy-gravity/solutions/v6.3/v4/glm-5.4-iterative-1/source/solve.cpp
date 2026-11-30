// Gravitational acceleration solver: Cartesian multipole tree code.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <immintrin.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <chrono>

using namespace std;

static int P = 8;
static double EPS2 = 1e-4;
static double THETA = 0.5;
static int LEAF = 32;
static int MAXLEVEL = 21;
static int VERBOSE = 0;

// ---------------- term tables ----------------
static int nT, nM, DIM;
static vector<int> tA, tB, tC;
static vector<int> tPar, tParC;
static vector<int> tGP[3], tGP2[3], tPlus[3];
static vector<double> factSign;
static vector<double> cArr[3], dArr[3];
static vector<int> gpIdx[3], gp2Idx[3];
static vector<int> tIdx;

static void buildTables(int p) {
  P = p;
  int n = P + 1;
  DIM = n + 2;
  tIdx.assign((size_t)DIM * DIM * DIM, -1);
  tA.clear(); tB.clear(); tC.clear();
  for (int deg = 0; deg <= n; deg++)
    for (int a = 0; a <= deg; a++)
      for (int b = 0; b <= deg - a; b++) {
        int c = deg - a - b;
        int id = (int)tA.size();
        tIdx[((size_t)a * DIM + b) * DIM + c] = id;
        tA.push_back(a); tB.push_back(b); tC.push_back(c);
      }
  nT = (int)tA.size();
  nM = 0;
  while (nM < nT && tA[nM] + tB[nM] + tC[nM] <= P) nM++;
  tPar.assign(nT, -1); tParC.assign(nT, -1);
  for (int i = 0; i < nT; i++) {
    int a = tA[i], b = tB[i], c = tC[i];
    int k = -1;
    if (c > 0) k = 2; else if (b > 0) k = 1; else if (a > 0) k = 0;
    if (k >= 0) {
      int f[3] = {a, b, c}; f[k]--;
      tPar[i] = tIdx[((size_t)f[0] * DIM + f[1]) * DIM + f[2]];
      tParC[i] = k;
    }
  }
  factSign.assign(nT, 0.0);
  for (int i = 0; i < nT; i++) {
    int s2 = tA[i] + tB[i] + tC[i];
    double f = 1.0;
    for (int j = 2; j <= tA[i]; j++) f *= j;
    for (int j = 2; j <= tB[i]; j++) f *= j;
    for (int j = 2; j <= tC[i]; j++) f *= j;
    factSign[i] = ((s2 & 1) ? -1.0 : 1.0) / f;
  }
  for (int k = 0; k < 3; k++) { tGP[k].assign(nT, -1); tGP2[k].assign(nT, -1); tPlus[k].assign(nM, -1); cArr[k].assign(nT,0.0); dArr[k].assign(nT,0.0); gpIdx[k].assign(nT,0); gp2Idx[k].assign(nT,0); }
  for (int i = 0; i < nT; i++) {
    int e[3] = {tA[i], tB[i], tC[i]};
    for (int k = 0; k < 3; k++) {
      int f[3] = {e[0], e[1], e[2]};
      if (f[k] >= 1) { f[k]--; tGP[k][i] = tIdx[((size_t)f[0] * DIM + f[1]) * DIM + f[2]]; }
      int g[3] = {e[0], e[1], e[2]};
      if (g[k] >= 2) { g[k] -= 2; tGP2[k][i] = tIdx[((size_t)g[0] * DIM + g[1]) * DIM + g[2]]; }
      int h[3] = {e[0], e[1], e[2]};
      h[k]++;
      if (i < nM) tPlus[k][i] = tIdx[((size_t)h[0] * DIM + h[1]) * DIM + h[2]];
      cArr[k][i] = (k == ((e[2] > 0) ? 2 : (e[1] > 0 ? 1 : 0))) ? -(2.0*e[k]-1.0) : -2.0*e[k];
      dArr[k][i] = (k == ((e[2] > 0) ? 2 : (e[1] > 0 ? 1 : 0))) ? -(double)(e[k]-1)*(e[k]-1) : -(double)e[k]*(e[k]-1);
      gpIdx[k][i] = (e[k] >= 1) ? tIdx[((size_t)(e[0]-(k==0))*DIM + (e[1]-(k==1)))*DIM + (e[2]-(k==2))] : 0;
      gp2Idx[k][i] = (e[k] >= 2) ? tIdx[((size_t)(e[0]-2*(k==0))*DIM + (e[1]-2*(k==1)))*DIM + (e[2]-2*(k==2))] : 0;
    }
  }
}

// ---------------- tree ----------------
struct Node {
  int32_t begin, end;
  int32_t child[8];
  int32_t level;
  double cx, cy, cz, half;
};
static vector<Node> nodes;
static vector<double> mom;
static vector<uint64_t> codes;
static vector<int32_t> perm;
static vector<double> px, py, pz, pm;
static vector<double> accx, accy, accz;
static double rootMin[3], rootSide;
static long long N = 0;

static inline uint64_t part1by2(uint64_t x) {
  x &= 0x1FFFFFULL;
  x = (x | (x << 32)) & 0x1F00000000FFFFULL;
  x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
  x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
  x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
  x = (x | (x << 2)) & 0x1249249249249249ULL;
  return x;
}

static int buildNode(int begin, int end, int level) {
  int id = (int)nodes.size();
  nodes.push_back(Node());
  Node& nd = nodes[id];
  nd.begin = begin; nd.end = end; nd.level = level;
  for (int i = 0; i < 8; i++) nd.child[i] = -1;
  uint64_t code = codes[begin];
  double half = rootSide * ldexp(1.0, -(level + 1));
  double fx = 0, fy = 0, fz = 0;
  for (int l = 0; l < level; l++) {
    int b = (int)((code >> (3 * (MAXLEVEL - 1 - l))) & 7);
    fx += ((b >> 0) & 1) * ldexp(1.0, -(l + 1));
    fy += ((b >> 1) & 1) * ldexp(1.0, -(l + 1));
    fz += ((b >> 2) & 1) * ldexp(1.0, -(l + 1));
  }
  nd.half = half;
  nd.cx = rootMin[0] + fx * rootSide + half;
  nd.cy = rootMin[1] + fy * rootSide + half;
  nd.cz = rootMin[2] + fz * rootSide + half;
  if (end - begin <= LEAF || level >= MAXLEVEL) return id;
  int cnt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int shift = 3 * (MAXLEVEL - 1 - level);
  for (int i = begin; i < end; i++) cnt[(int)((codes[i] >> shift) & 7)]++;
  int pos[8]; int acc = begin;
  for (int k = 0; k < 8; k++) { pos[k] = acc; acc += cnt[k]; }
  for (int k = 0; k < 8; k++)
    if (cnt[k]) {
      int cid = buildNode(pos[k], pos[k] + cnt[k], level + 1);
      nodes[id].child[k] = cid;
    }
  return id;
}

// ---------------- moments ----------------
alignas(32) static double monBufA[40000]; // nM*4
class MonBuf { public: double* p = monBufA; } monBuf;
static void computeMoments() {
  mom.assign((size_t)nodes.size() * nM, 0.0);
  
  for (size_t id = 0; id < nodes.size(); id++) {
    double* M = &mom[id * nM];
    double cx = nodes[id].cx, cy = nodes[id].cy, cz = nodes[id].cz;
    int b = nodes[id].begin, e = nodes[id].end;
    for (int i = b; i < e; i += 4) {
      int m = min(4, e - i);
      double u[3][4];
      for (int j = 0; j < m; j++) { u[0][j] = px[i+j]-cx; u[1][j] = py[i+j]-cy; u[2][j] = pz[i+j]-cz; }
      for (int j = m; j < 4; j++) { u[0][j] = 0; u[1][j] = 0; u[2][j] = 0; }
      for (int j = 0; j < 4; j++) monBuf.p[j] = 1.0;
      for (int t = 1; t < nM; t++) {
        int pt = tPar[t], pc = tParC[t];
        __m256d a = _mm256_load_pd(monBuf.p + (size_t)pt*4);
        __m256d bb = _mm256_loadu_pd(&u[pc][0]);
        _mm256_store_pd(monBuf.p + (size_t)t*4, _mm256_mul_pd(a, bb));
      }
      double mj[4] = {0,0,0,0};
      for (int j = 0; j < m; j++) mj[j] = pm[i+j];
      for (int t = 0; t < nM; t++) {
        double s = 0;
        for (int j = 0; j < 4; j++) s += mj[j] * monBuf.p[(size_t)t*4+j];
        M[t] += factSign[t]*s;
      }
    }
  }
}

// ---------------- multipole evaluation ----------------
alignas(32) static double TbufA[40000];
class TBuf { public: double* p = TbufA; } Tbuf;
static int VERIFY = 0;
static long long nEvalAcc[22*22];
static long long nEval = 0, nDirect = 0, nPairs = 0, nAccept = 0;

static void evalMultipole4(int si, int tb, int te) {
  const Node& S = nodes[si];
  const double* M = &mom[(size_t)si * nM];
  __m256d vcx = _mm256_set1_pd(S.cx), vcy = _mm256_set1_pd(S.cy), vcz = _mm256_set1_pd(S.cz);
  __m256d veps = _mm256_set1_pd(EPS2);
  __m256d one = _mm256_set1_pd(1.0);
  double* Tx = Tbuf.p;
  for (int i = tb; i < te; i += 4) {
    int m = min(4, te - i);
    nEval += m;
    __m256d wx, wy, wz;
    if (m == 4) {
      wx = _mm256_sub_pd(_mm256_loadu_pd(&px[i]), vcx);
      wy = _mm256_sub_pd(_mm256_loadu_pd(&py[i]), vcy);
      wz = _mm256_sub_pd(_mm256_loadu_pd(&pz[i]), vcz);
    } else {
      double sx[4]={0,0,0,0}, sy[4]={0,0,0,0}, sz[4]={0,0,0,0};
      for (int j=0;j<m;j++){sx[j]=px[i+j]-S.cx;sy[j]=py[i+j]-S.cy;sz[j]=pz[i+j]-S.cz;}
      wx=_mm256_loadu_pd(sx); wy=_mm256_loadu_pd(sy); wz=_mm256_loadu_pd(sz);
    }
    __m256d q = _mm256_mul_pd(wx, wx);
    q = _mm256_fmadd_pd(wy, wy, q);
    q = _mm256_fmadd_pd(wz, wz, q);
    q = _mm256_add_pd(q, veps);
    __m256d invq = _mm256_div_pd(one, q);
    __m256d t0 = _mm256_div_pd(one, _mm256_sqrt_pd(q));
    _mm256_store_pd(&Tx[0], t0);
    __m256d wv[3] = {wx, wy, wz};
    for (int g = 1; g < nT; g++) {
      int e[3] = {tA[g], tB[g], tC[g]};
      int k = (e[2] > 0) ? 2 : (e[1] > 0 ? 1 : 0);
      __m256d acc = _mm256_mul_pd(_mm256_set1_pd(-(2.0*e[k]-1.0)),
                                  _mm256_mul_pd(wv[k], _mm256_load_pd(&Tx[(size_t)tGP[k][g]*4])));
      for (int d = 0; d < 3; d++) if (d != k && e[d] > 0)
        acc = _mm256_fnmadd_pd(_mm256_set1_pd(2.0*e[d]),
                               _mm256_mul_pd(wv[d], _mm256_load_pd(&Tx[(size_t)tGP[d][g]*4])), acc);
      double ck = (double)(e[k]-1)*(e[k]-1);
      if (e[k] >= 2) acc = _mm256_fnmadd_pd(_mm256_set1_pd(ck), _mm256_load_pd(&Tx[(size_t)tGP2[k][g]*4]), acc);
      for (int d = 0; d < 3; d++) if (d != k && e[d] >= 2)
        acc = _mm256_fnmadd_pd(_mm256_set1_pd((double)e[d]*(e[d]-1)),
                               _mm256_load_pd(&Tx[(size_t)tGP2[d][g]*4]), acc);
      _mm256_store_pd(&Tx[(size_t)g*4], _mm256_mul_pd(acc, invq));
    }
    __m256d ax = _mm256_setzero_pd(), ay = _mm256_setzero_pd(), az = _mm256_setzero_pd();
    for (int t = 0; t < nM; t++) {
      __m256d mt = _mm256_set1_pd(M[t]);
      ax = _mm256_fmadd_pd(mt, _mm256_load_pd(&Tx[(size_t)tPlus[0][t]*4]), ax);
      ay = _mm256_fmadd_pd(mt, _mm256_load_pd(&Tx[(size_t)tPlus[1][t]*4]), ay);
      az = _mm256_fmadd_pd(mt, _mm256_load_pd(&Tx[(size_t)tPlus[2][t]*4]), az);
    }
    double sax[4], say[4], saz[4];
    _mm256_storeu_pd(sax, ax); _mm256_storeu_pd(say, ay); _mm256_storeu_pd(saz, az);
    for (int j = 0; j < m; j++) { accx[i+j] += sax[j]; accy[i+j] += say[j]; accz[i+j] += saz[j]; }
  }
}

static void evalMultipole16(int si, int tb, int te) {
  const Node& S = nodes[si];
  const double* M = &mom[(size_t)si * nM];
  double scx = S.cx, scy = S.cy, scz = S.cz;
  double* Tx = Tbuf.p;
  int i = tb;
  for (; i + 16 <= te; i += 16) {
    nEval += 16;
    __m256d wx[4], wy[4], wz[4];
    for (int v = 0; v < 4; v++) {
      wx[v] = _mm256_sub_pd(_mm256_loadu_pd(&px[i+4*v]), _mm256_set1_pd(scx));
      wy[v] = _mm256_sub_pd(_mm256_loadu_pd(&py[i+4*v]), _mm256_set1_pd(scy));
      wz[v] = _mm256_sub_pd(_mm256_loadu_pd(&pz[i+4*v]), _mm256_set1_pd(scz));
    }
    __m256d invq[4];
    for (int v = 0; v < 4; v++) {
      __m256d q = _mm256_fmadd_pd(wx[v], wx[v], _mm256_fmadd_pd(wy[v], wy[v], _mm256_fmadd_pd(wz[v], wz[v], _mm256_set1_pd(EPS2))));
      invq[v] = _mm256_div_pd(_mm256_set1_pd(1.0), q);
      __m256d t0 = _mm256_div_pd(_mm256_set1_pd(1.0), _mm256_sqrt_pd(q));
      _mm256_store_pd(&Tx[4*v], t0);
    }
    for (int g = 1; g < nT; g++) {
      double c0 = cArr[0][g], c1 = cArr[1][g], c2 = cArr[2][g];
      double d0 = dArr[0][g], d1 = dArr[1][g], d2 = dArr[2][g];
      const double* p0 = Tx + (size_t)gpIdx[0][g]*16;
      const double* p1 = Tx + (size_t)gpIdx[1][g]*16;
      const double* p2 = Tx + (size_t)gpIdx[2][g]*16;
      const double* r0 = Tx + (size_t)gp2Idx[0][g]*16;
      const double* r1 = Tx + (size_t)gp2Idx[1][g]*16;
      const double* r2 = Tx + (size_t)gp2Idx[2][g]*16;
      double* dst = Tx + (size_t)g*16;
      for (int v = 0; v < 4; v++) {
        __m256d acc = _mm256_mul_pd(_mm256_set1_pd(c0), _mm256_mul_pd(wx[v], _mm256_load_pd(p0+4*v)));
        acc = _mm256_fmadd_pd(_mm256_set1_pd(c1), _mm256_mul_pd(wy[v], _mm256_load_pd(p1+4*v)), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(c2), _mm256_mul_pd(wz[v], _mm256_load_pd(p2+4*v)), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(d0), _mm256_load_pd(r0+4*v), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(d1), _mm256_load_pd(r1+4*v), acc);
        acc = _mm256_fmadd_pd(_mm256_set1_pd(d2), _mm256_load_pd(r2+4*v), acc);
        _mm256_store_pd(dst+4*v, _mm256_mul_pd(acc, invq[v]));
      }
    }
    __m256d ax[4], ay[4], az[4];
    for (int v=0;v<4;v++){ax[v]=_mm256_setzero_pd();ay[v]=_mm256_setzero_pd();az[v]=_mm256_setzero_pd();}
    for (int t = 0; t < nM; t++) {
      __m256d mt = _mm256_set1_pd(M[t]);
      const double* a0 = Tx + (size_t)tPlus[0][t]*16;
      const double* a1 = Tx + (size_t)tPlus[1][t]*16;
      const double* a2 = Tx + (size_t)tPlus[2][t]*16;
      for (int v=0;v<4;v++){
        ax[v] = _mm256_fmadd_pd(mt, _mm256_load_pd(a0+4*v), ax[v]);
        ay[v] = _mm256_fmadd_pd(mt, _mm256_load_pd(a1+4*v), ay[v]);
        az[v] = _mm256_fmadd_pd(mt, _mm256_load_pd(a2+4*v), az[v]);
      }
    }
    for (int v=0;v<4;v++){
      double sx[4],sy[4],sz[4];
      _mm256_storeu_pd(sx,ax[v]);_mm256_storeu_pd(sy,ay[v]);_mm256_storeu_pd(sz,az[v]);
      for(int j=0;j<4;j++){accx[i+4*v+j]+=sx[j];accy[i+4*v+j]+=sy[j];accz[i+4*v+j]+=sz[j];}
    }
  }
  if (i < te) evalMultipole4(si, i, te);
}

static void evalMultipole(int si, int tb, int te) {
  if (te - tb >= 16) evalMultipole16(si, tb, te);
  else evalMultipole4(si, tb, te);
}

static void directSum(int tb, int te, int sb, int se) {
  __m256d veps = _mm256_set1_pd(EPS2);
  __m256d one = _mm256_set1_pd(1.0);
  for (int i = tb; i < te; i++) {
    __m256d xi = _mm256_set1_pd(px[i]), yi = _mm256_set1_pd(py[i]), zi = _mm256_set1_pd(pz[i]);
    __m256d ax = _mm256_setzero_pd(), ay = _mm256_setzero_pd(), az = _mm256_setzero_pd();
    int j = sb;
    for (; j + 4 <= se; j += 4) {
      __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(&px[j]), xi);
      __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(&py[j]), yi);
      __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(&pz[j]), zi);
      __m256d r2 = _mm256_fmadd_pd(dx, dx, _mm256_fmadd_pd(dy, dy, _mm256_fmadd_pd(dz, dz, veps)));
      __m256d inv = _mm256_div_pd(one, _mm256_mul_pd(r2, _mm256_sqrt_pd(r2)));
      __m256d f = _mm256_mul_pd(_mm256_loadu_pd(&pm[j]), inv);
      ax = _mm256_fmadd_pd(dx, f, ax);
      ay = _mm256_fmadd_pd(dy, f, ay);
      az = _mm256_fmadd_pd(dz, f, az);
    }
    for (; j < se; j++) {
      double dx = px[j]-px[i], dy = py[j]-py[i], dz = pz[j]-pz[i];
      double r2 = dx*dx+dy*dy+dz*dz+EPS2;
      double f = pm[j] / (r2*sqrt(r2));
      ax[0] += dx*f; ay[0] += dy*f; az[0] += dz*f;
    }
    double sx[4], sy[4], sz[4];
    _mm256_storeu_pd(sx, ax); _mm256_storeu_pd(sy, ay); _mm256_storeu_pd(sz, az);
    accx[i] += sx[0]+sx[1]+sx[2]+sx[3];
    accy[i] += sy[0]+sy[1]+sy[2]+sy[3];
    accz[i] += sz[0]+sz[1]+sz[2]+sz[3];
  }
  nDirect += (long long)(te-tb)*(se-sb);
}

struct SE { int t, s; };
static vector<SE> stk;

static void traverse() {
  stk.clear(); stk.reserve(1 << 20);
  stk.push_back({0, 0});
  double th = THETA;
  while (!stk.empty()) {
    SE e = stk.back(); stk.pop_back();
    int ti = e.t, si = e.s;
    const Node& T = nodes[ti];
    const Node& S = nodes[si];
    nPairs++;
    bool tLeaf = T.child[0] < 0, sLeaf = S.child[0] < 0;
    if (tLeaf && sLeaf) { directSum(T.begin, T.end, S.begin, S.end); continue; }
    double dx = T.cx - S.cx, dy = T.cy - S.cy, dz = T.cz - S.cz;
    double d2 = dx*dx + dy*dy + dz*dz;
    double sep = 1.7320508075688772 * (T.half + S.half) / th;
    if (d2 > sep*sep) { evalMultipole(si, T.begin, T.end); nAccept++; nEvalAcc[(int)nodes[si].level*22+nodes[ti].level]++; continue; }
    if (!sLeaf && (tLeaf || S.half > T.half)) {
      for (int k = 0; k < 8; k++) if (S.child[k] >= 0) stk.push_back({ti, S.child[k]});
    } else if (!tLeaf) {
      for (int k = 0; k < 8; k++) if (T.child[k] >= 0) stk.push_back({T.child[k], si});
    } else {
      directSum(T.begin, T.end, S.begin, S.end);
    }
  }
}

// ---------------- io ----------------
static double* readFile(const char* path, size_t& bytes) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  struct stat st; fstat(fd, &st);
  bytes = st.st_size;
  void* p = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  if (p == MAP_FAILED) { fprintf(stderr, "mmap failed\n"); exit(1); }
  madvise(p, bytes, MADV_SEQUENTIAL | MADV_WILLNEED);
  return (double*)p;
}

int main(int argc, char** argv) {
  auto t0 = chrono::steady_clock::now();
  const char* inPath = argv[1];
  const char* outPath = argv[2];
  size_t bytes; double* raw = readFile(inPath, bytes);
  N = bytes / 32;
  double cmx=0,cmy=0,cmz=0;
  for (long long i = 0; i < N; i++) { cmx+=raw[4*i+1]; cmy+=raw[4*i+2]; cmz+=raw[4*i+3]; }
  cmx/=(double)N; cmy/=(double)N; cmz/=(double)N;
  double mn[3] = {1e300,1e300,1e300}, mx[3] = {-1e300,-1e300,-1e300};
  for (long long i = 0; i < N; i++) {
    double x = raw[4*i+1], y = raw[4*i+2], z = raw[4*i+3];
    if (x<mn[0]) mn[0]=x; if (y<mn[1]) mn[1]=y; if (z<mn[2]) mn[2]=z;
    if (x>mx[0]) mx[0]=x; if (y>mx[1]) mx[1]=y; if (z>mx[2]) mx[2]=z;
  }
  double cxx=0,cyy=0,czz=0,cxy=0,cxz=0,cyz=0;
  for (long long i = 0; i < N; i++) {
    double dx=raw[4*i+1]-cmx, dy=raw[4*i+2]-cmy, dz=raw[4*i+3]-cmz;
    cxx+=dx*dx; cyy+=dy*dy; czz+=dz*dz; cxy+=dx*dy; cxz+=dx*dz; cyz+=dy*dz;
  }
  cxx/=N; cyy/=N; czz/=N; cxy/=N; cxz/=N; cyz/=N;
  double q1 = (cxx+cyy+czz)/3.0;
  double p1 = cxy*cxy+cxz*cxz+cyz*cyz;
  double p2 = (cxx-q1)*(cxx-q1)+(cyy-q1)*(cyy-q1)+(czz-q1)*(czz-q1)+2*p1;
  double pp = sqrt(max(1e-300, p2/6.0));
  double bxx=(cxx-q1)/pp, byy=(cyy-q1)/pp, bzz=(czz-q1)/pp;
  double bxy=cxy/pp, bxz=cxz/pp, byz=cyz/pp;
  double detB = bxx*(byy*bzz-byz*byz) - bxy*(bxy*bzz-byz*bxz) + bxz*(bxy*byz-byy*bxz);
  double rr = detB/2.0; if (rr>1) rr=1; if (rr<-1) rr=-1;
  double phi = acos(rr)/3.0;
  double e1 = q1 + 2*pp*cos(phi);
  double e3 = q1 + 2*pp*cos(phi + 2.0943951023931953);
  double e2 = 3*q1 - e1 - e3;
  double emin = min(e1,min(e2,e3)), emax = max(e1,max(e2,e3));
  double flat = (emax > 0) ? sqrt(max(0.0, emin/emax)) : 1.0;

  P = 2; LEAF = 128;
  double lim = 0;
  if (const char* s = getenv("GALAXY_CPU_LIMIT_S")) lim = atof(s);
  if (const char* s = getenv("GAL_P")) P = atoi(s);
  if (const char* s = getenv("GAL_THETA")) THETA = atof(s);
  if (const char* s = getenv("GAL_LEAF")) LEAF = atoi(s);
  if (const char* s = getenv("GAL_VERBOSE")) VERBOSE = atoi(s);
  THETA = 1.2;
  if (lim > 0 && !getenv("GAL_THETA")) {
    double perUs = 0.30 * lim / (double)N * 1e6;
    double lf = log(max(1.0, (double)N / 65536.0)) / log(8.0);
    double C4 = 19.0 * (1.0 + 0.90*lf);
    double C2 = 14.4 * (1.0 + 0.25*lf);
    double th4 = pow(C4 / max(1.0, perUs), 1.0/3.0);
    double th2 = pow(C2 / max(1.0, perUs), 1.0/3.0);
    P = 4; THETA = th4;
    if (THETA > 1.10) { P = 2; THETA = th2; }
    if (THETA < 0.60) THETA = 0.60;
    if (THETA > 1.2) THETA = 1.2;
  }
  buildTables(P);
  
  if (N <= 0) { FILE* f = fopen(outPath, "wb"); fclose(f); return 0; }
  double side = max(mx[0]-mn[0], max(mx[1]-mn[1], mx[2]-mn[2]));
  if (side <= 0) side = 1;
  rootSide = side * 1.0000001;
  rootMin[0] = 0.5*(mn[0]+mx[0]) - 0.5*rootSide;
  rootMin[1] = 0.5*(mn[1]+mx[1]) - 0.5*rootSide;
  rootMin[2] = 0.5*(mn[2]+mx[2]) - 0.5*rootSide;
  double scale = 2097151.0 / rootSide;
  codes.resize(N); perm.resize(N);
  for (long long i = 0; i < N; i++) {
    uint64_t ix = (uint64_t)min(2097151.0, max(0.0, (raw[4*i+1]-rootMin[0])*scale));
    uint64_t iy = (uint64_t)min(2097151.0, max(0.0, (raw[4*i+2]-rootMin[1])*scale));
    uint64_t iz = (uint64_t)min(2097151.0, max(0.0, (raw[4*i+3]-rootMin[2])*scale));
    codes[i] = part1by2(ix) | (part1by2(iy) << 1) | (part1by2(iz) << 2);
    perm[i] = (int32_t)i;
  }
  // radix sort perm by codes (3 passes of 11 bits)
  {
    vector<int32_t> tmp(N); vector<uint64_t> tmpc(N);
    const int BITS = 11, BUCKETS = 1 << BITS;
    vector<int32_t> cnt(BUCKETS);
    for (int pass = 0; pass < 6; pass++) {
      int sh = pass*BITS;
      fill(cnt.begin(), cnt.end(), 0);
      for (long long i = 0; i < N; i++) cnt[(codes[i] >> sh) & (BUCKETS-1)]++;
      int32_t acc = 0;
      for (int b = 0; b < BUCKETS; b++) { int32_t c = cnt[b]; cnt[b] = acc; acc += c; }
      for (long long i = 0; i < N; i++) {
        int b = (int)((codes[i] >> sh) & (BUCKETS-1));
        int32_t dst = cnt[b]++;
        tmp[dst] = perm[i]; tmpc[dst] = codes[i];
      }
      perm.swap(tmp); codes.swap(tmpc);
    }
  }
  px.resize(N); py.resize(N); pz.resize(N); pm.resize(N);
  for (long long i = 0; i < N; i++) {
    long long j = perm[i];
    px[i] = raw[4*j+1]; py[i] = raw[4*j+2]; pz[i] = raw[4*j+3]; pm[i] = raw[4*j];
  }
  munmap(raw, bytes);
  accx.assign(N, 0.0); accy.assign(N, 0.0); accz.assign(N, 0.0);
  nodes.reserve((size_t)2*(N/LEAF+2));
  buildNode(0, (int)N, 0);
  auto t1 = chrono::steady_clock::now();
  if (VERBOSE >= 2) {
    double worst = 0; int worstid = -1;
    for (size_t id = 0; id < nodes.size(); id++) {
      if (nodes[id].child[0] >= 0) continue;
      double h = nodes[id].half;
      for (int i = nodes[id].begin; i < nodes[id].end; i++) {
        double ex = max(fabs(px[i]-nodes[id].cx), max(fabs(py[i]-nodes[id].cy), fabs(pz[i]-nodes[id].cz)));
        if (ex > worst) { worst = ex; worstid = (int)id; }
      }
    }
    fprintf(stderr, "worst leaf excursion %.3g (half=%g) id=%d level=%d\n", worst, nodes[worstid].half, worstid, nodes[worstid].level);
    // check node ranges
    int64_t tot = 0; bool ok = true;
    for (size_t id = 0; id < nodes.size(); id++) if (nodes[id].child[0] < 0) tot += nodes[id].end - nodes[id].begin;
    for (size_t id = 0; id < nodes.size(); id++) if (nodes[id].child[0] < 0) {
      int b = nodes[id].begin, e = nodes[id].end;
      for (int i = b; i < e; i++) if (perm[i] < 0) ok = false;
    }
    fprintf(stderr, "leaf particle total=%lld ok=%d\n", (long long)tot, (int)ok);
  }
  computeMoments();
  if (VERBOSE >= 2) {
    double s0 = 0; for (long long i = 0; i < N; i++) s0 += pm[i];
    fprintf(stderr, "root M0=%.15g total mass=%.15g\n", mom[0], s0);
    // check dipole: M[1] should be -sum m (x-cx) etc
    double dpx=0,dpy=0,dpz=0;
    for (long long i = 0; i < N; i++){ dpx += pm[i]*(px[i]-nodes[0].cx); dpy += pm[i]*(py[i]-nodes[0].cy); dpz += pm[i]*(pz[i]-nodes[0].cz); }
    int i1 = tIdx[((size_t)1*DIM+0)*DIM+0], i2 = tIdx[((size_t)0*DIM+1)*DIM+0], i3 = tIdx[((size_t)0*DIM+0)*DIM+1];
    fprintf(stderr, "dipole M=%.15g %.15g %.15g  direct(-)=%.15g %.15g %.15g\n", mom[i1],mom[i2],mom[i3],-dpx,-dpy,-dpz);
  }
  auto t2 = chrono::steady_clock::now();
  traverse();
  auto t3 = chrono::steady_clock::now();
  // write output
  {
    FILE* f = fopen(outPath, "wb");
    if (!f) { fprintf(stderr, "cannot open output\n"); return 1; }
    vector<double> out(3*N);
    for (long long i = 0; i < N; i++) {
      long long j = perm[i];
      out[3*j] = accx[i]; out[3*j+1] = accy[i]; out[3*j+2] = accz[i];
    }
    fwrite(out.data(), 24, N, f);
    fclose(f);
  }
  auto t4 = chrono::steady_clock::now();
  if (VERBOSE) {
    double a = chrono::duration<double>(t1-t0).count();
    double b = chrono::duration<double>(t2-t1).count();
    double c = chrono::duration<double>(t3-t2).count();
    double d = chrono::duration<double>(t4-t3).count();
    fprintf(stderr, "N=%lld P=%d theta=%.3f leaf=%d nodes=%zu nT=%d nM=%d\n", N,P,THETA,LEAF,nodes.size(),nT,nM);
    fprintf(stderr, "time: setup %.3f moments %.3f traverse %.3f write %.3f total %.3f\n", a,b,c,d,a+b+c+d);
    fprintf(stderr, "pairs %lld accept %lld direct %lld neval %lld neval/target %.2f\n", nPairs, nAccept, nDirect, nEval, (double)nEval/N);
    for (int l = 0; l <= MAXLEVEL; l++) { long long sm=0; for (int m=0;m<=MAXLEVEL;m++) sm+=nEvalAcc[l*22+m]; if (sm) fprintf(stderr, "  srclevel %d: %lld\n", l, sm); }
    int maxlev=0; for (size_t id=0;id<nodes.size();id++) maxlev=max(maxlev,(int)nodes[id].level); fprintf(stderr,"maxlevel %d\n",maxlev);
  }
  return 0;
}
