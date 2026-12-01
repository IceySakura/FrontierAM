// Cartesian fast multipole solver for gravitational acceleration.
// Dehnen-style symmetric Cartesian tensors, dual tree walk.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vector>
#include <algorithm>
using namespace std;

static double cpu_now() {
  struct timespec ts;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

// ---------------- symmetric tensor tables ----------------
static int P;                 // expansion order
static int NALL;              // number of components (rank<=P)
static int base[40], ncompr[40];
static int idx3[34][34][34];
static vector<int> c0v, c1v, c2v;
static vector<int> rem1;      // 3*NALL
static vector<double> scaleF; // pifact * (-1)^rank
static vector<double> pifact;
static vector<uint16_t> mtab; // merged index table
static vector<int> mrow;      // row offsets per rank
static int Llen[40];
static double fact[80];

// derivative-tensor machinery
static double ccoef[40][40];
static int Soff[40][40];
static vector<double> Sbuf;
static int SbufSize;

static void buildTables(int order) {
  P = order;
  fact[0] = 1;
  for (int i = 1; i < 80; i++) fact[i] = fact[i-1]*i;
  base[0] = 0;
  for (int n = 0; n <= P; n++) { ncompr[n] = (n+1)*(n+2)/2; base[n+1] = base[n] + ncompr[n]; }
  NALL = base[P+1];
  c0v.assign(NALL, 0); c1v.assign(NALL, 0); c2v.assign(NALL, 0);
  rem1.assign(3*NALL, -1);
  pifact.assign(NALL, 0.0);
  scaleF.assign(NALL, 0.0);
  int k = 0;
  for (int n = 0; n <= P; n++)
    for (int a = n; a >= 0; a--)
      for (int b = n-a; b >= 0; b--) {
        int c = n-a-b;
        c0v[k] = a; c1v[k] = b; c2v[k] = c;
        idx3[a][b][c] = k;
        k++;
      }
  for (int f = 0; f < NALL; f++) {
    int a = c0v[f], b = c1v[f], c = c2v[f];
    if (a > 0) rem1[3*f+0] = idx3[a-1][b][c];
    if (b > 0) rem1[3*f+1] = idx3[a][b-1][c];
    if (c > 0) rem1[3*f+2] = idx3[a][b][c-1];
    double t = fact[a]*fact[b]*fact[c];
    pifact[f] = 1.0/t;
    double sg = (n0(f) & 1) ? -1.0 : 1.0;
    scaleF[f] = pifact[f]*sg;
  }
  // merged table
  mrow.assign(P+2, 0);
  for (int m = 0; m <= P; m++) Llen[m] = base[P-m+1];
  for (int m = 0; m <= P; m++) mrow[m+1] = mrow[m] + ncompr[m]*Llen[m];
  mtab.resize(mrow[P+1]);
  for (int m = 0; m <= P; m++)
    for (int jj = 0; jj < ncompr[m]; jj++) {
      int jf = base[m]+jj;
      uint16_t* row = &mtab[mrow[m] + (size_t)jj*Llen[m]];
      int a = c0v[jf], b = c1v[jf], c = c2v[jf];
      for (int i = 0; i < Llen[m]; i++)
        row[i] = (uint16_t)idx3[a+c0v[i]][b+c1v[i]][c+c2v[i]];
    }
  // S offsets
  int off = 0;
  for (int n = 0; n <= P; n++)
    for (int d = 0; d <= n/2; d++) {
      int m = n - 2*d;
      Soff[m][d] = off;
      off += ncompr[n];
    }
  SbufSize = off;
  Sbuf.assign(SbufSize, 0.0);
  // c coefficients
  for (int n = 0; n < 40; n++) for (int d = 0; d < 40; d++) ccoef[n][d] = 0;
  ccoef[0][0] = 1;
  for (int n = 0; n < P; n++)
    for (int d = 0; d <= n/2; d++) {
      double c = ccoef[n][d];
      if (c == 0) continue;
      int m = n - 2*d;
      double Nar1 = fact[n+1]/(fact[m+1]*ldexp(1.0,d)*fact[d]);
      ccoef[n+1][d] += -(2*n+1-2*d)*c/Nar1;
      if (m > 0) {
        double Nar2 = fact[n+1]/(fact[m-1]*ldexp(1.0,d+1)*fact[d+1]);
        ccoef[n+1][d+1] += m*c/Nar2;
      }
    }
}
