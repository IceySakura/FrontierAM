// Species tree inference from noisy gene trees.
// Weighted quartet-score optimisation (coalescent ML with per-edge accuracy
// weights) : DP over candidate clades + NNI/SPR local search.
#include <bits/stdc++.h>
using namespace std;
typedef uint64_t u64;

static const int NW = 4;                 // supports up to 256 leaves
struct BS {
    u64 w[NW];
    void clr() { memset(w, 0, sizeof w); }
    void set(int i) { w[i >> 6] |= (u64)1 << (i & 63); }
    bool get(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
    bool operator==(const BS &o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
    int pop() const {
        return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
               __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
    }
    bool subset(const BS &o) const {
        for (int i = 0; i < NW; i++) if (w[i] & ~o.w[i]) return false;
        return true;
    }
};
static inline BS bsand(const BS &a, const BS &b) { BS r; for (int i = 0; i < NW; i++) r.w[i] = a.w[i] & b.w[i]; return r; }
static inline BS bsor(const BS &a, const BS &b) { BS r; for (int i = 0; i < NW; i++) r.w[i] = a.w[i] | b.w[i]; return r; }
static inline BS bsdiff(const BS &a, const BS &b) { BS r; for (int i = 0; i < NW; i++) r.w[i] = a.w[i] & ~b.w[i]; return r; }
static inline int popand(const BS &a, const BS &b) {
    return __builtin_popcountll(a.w[0] & b.w[0]) + __builtin_popcountll(a.w[1] & b.w[1]) +
           __builtin_popcountll(a.w[2] & b.w[2]) + __builtin_popcountll(a.w[3] & b.w[3]);
}
struct BSH {
    size_t operator()(const BS &b) const {
        size_t h = 0;
        for (int i = 0; i < NW; i++) {
            u64 x = b.w[i];
            x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
            h = h * 1000003 ^ (size_t)x;
        }
        return h;
    }
};

static int N;                       // number of leaves
static vector<string> labels;       // index -> label
static unordered_map<string, int> lab2idx;
static int OG;                      // outgroup leaf index

// ---------------------------------------------------------------- parsing
struct PN {
    int par = -1; vector<int> ch; int leaf = -1;
    double sup = 0; bool hasSup = false;
    double len = 0; bool hasLen = false;
    BS cl;
};
struct GT { vector<PN> nd; int root = -1; };

static vector<string> tk; static int tp;
static void tokenize(const string &s) {
    tk.clear();
    for (size_t i = 0; i < s.size();) {
        char c = s[i];
        if (isspace((unsigned char)c)) { i++; continue; }
        if (c == '[') { while (i < s.size() && s[i] != ']') i++; if (i < s.size()) i++; continue; }
        if (c == '\'') {
            string t = "'"; i++;
            while (i < s.size()) {
                if (s[i] == '\'') { if (i + 1 < s.size() && s[i + 1] == '\'') { t += "''"; i += 2; continue; } i++; break; }
                t += s[i++];
            }
            tk.push_back(t); continue;
        }
        if (strchr("(),:;", c)) { tk.push_back(string(1, c)); i++; continue; }
        string t;
        while (i < s.size() && !isspace((unsigned char)s[i]) && !strchr("(),:;[]'", s[i])) t += s[i++];
        tk.push_back(t);
    }
    tp = 0;
}
static GT g_cur;
static int parseSub() {
    int id = (int)g_cur.nd.size();
    g_cur.nd.push_back(PN());
    if (tk[tp] == "(") {
        tp++;
        while (true) {
            int c = parseSub();
            g_cur.nd[c].par = id;
            g_cur.nd[id].ch.push_back(c);
            if (tp < (int)tk.size() && tk[tp] == ",") { tp++; continue; }
            break;
        }
        if (tp >= (int)tk.size() || tk[tp] != ")") { fprintf(stderr, "parse error\n"); exit(1); }
        tp++;
        if (tp < (int)tk.size() && tk[tp] != ":" && tk[tp] != "," && tk[tp] != ")" && tk[tp] != "(" && tk[tp] != ";") {
            const string &t = tk[tp];
            char *end = 0;
            double v = strtod(t.c_str(), &end);
            if (end && *end == 0 && !t.empty()) { g_cur.nd[id].sup = v; g_cur.nd[id].hasSup = true; }
            tp++;
        }
        if (tp < (int)tk.size() && tk[tp] == ":") {
            tp++;
            if (tp < (int)tk.size()) { g_cur.nd[id].len = atof(tk[tp].c_str()); g_cur.nd[id].hasLen = true; tp++; }
        }
    } else {
        string lab = tk[tp++];
        if (lab.size() >= 2 && lab[0] == '\'' && lab.back() == '\'')
            lab = lab.substr(1, lab.size() - 2);
        auto it = lab2idx.find(lab);
        int li;
        if (it == lab2idx.end()) {
            if ((int)labels.size() >= 256) { fprintf(stderr, "too many taxa\n"); exit(1); }
            lab2idx[lab] = (int)labels.size(); labels.push_back(lab);
            li = (int)labels.size() - 1;
        } else li = it->second;
        g_cur.nd[id].leaf = li;
        if (tp < (int)tk.size() && tk[tp] == ":") {
            tp++;
            if (tp < (int)tk.size()) { g_cur.nd[id].len = atof(tk[tp].c_str()); g_cur.nd[id].hasLen = true; tp++; }
        }
    }
    return id;
}
static GT parseNewick(const string &s) {
    tokenize(s);
    g_cur.nd.clear();
    int r = parseSub();
    g_cur.root = r;
    return g_cur;
}
// fill clades
static void fillClades(GT &t, int v) {
    if (t.nd[v].leaf >= 0) { t.nd[v].cl.clr(); t.nd[v].cl.set(t.nd[v].leaf); return; }
    t.nd[v].cl.clr();
    for (int c : t.nd[v].ch) { fillClades(t, c); t.nd[v].cl = bsor(t.nd[v].cl, t.nd[c].cl); }
}

// ---------------------------------------------------------------- gene splits
struct GS { BS x; int sz; double w; int tree; double sup; double len; bool hasSup, hasLen; };
static vector<GS> gs;
static int M;                        // number of gene splits
static vector<u64> gxw;              // flat bitsets M*NW
static vector<double> gw;
static vector<int> gsz;
static double C2[300];

static double edgeScore(const BS &A, int sA) {
    const u64 *a = A.w;
    double s = 0;
    const u64 *X = gxw.data();
    int nB = N - sA;
    for (int j = 0; j < M; j++) {
        int aa = __builtin_popcountll(a[0] & X[0]) + __builtin_popcountll(a[1] & X[1]) +
                 __builtin_popcountll(a[2] & X[2]) + __builtin_popcountll(a[3] & X[3]);
        X += NW;
        int b = gsz[j] - aa;
        s += gw[j] * (C2[aa] * C2[nB - b] + C2[sA - aa] * C2[b]);
    }
    return s;
}

// ---------------------------------------------------------------- weight model
// p(support, length) = P(a quartet induced by the split is correct in the species tree)
// w = log(2p/(1-p))  (ML weight for a noisy 3-state observation)
static double PW[8][8];
static double PWL[8];       // length only
static double PWS[8];       // support only
static const int NSB = 6, NLB = 7;
static double supBin(double s) {
    if (s < 0.4) return 0;
    if (s < 0.5) return 1;
    if (s < 0.7) return 2;
    if (s < 0.9) return 3;
    if (s < 0.99) return 4;
    return 5;
}
static double lenBin(double l) {
    if (l < 2e-6) return 0;
    if (l < 5e-6) return 1;
    if (l < 0.005) return 2;
    if (l < 0.012) return 3;
    if (l < 0.025) return 4;
    if (l < 0.06) return 5;
    return 6;
}
static double wof(double p) {
    if (p < 0.02) p = 0.02;
    if (p > 0.98) p = 0.98;
    return log(2 * p / (1 - p));
}

// ---------------------------------------------------------------- tree struct
struct UTree {
    vector<array<int, 3>> nb;     // node id -> up to 3 neighbours
    int n;                        // leaves are 0..n-1, internals n..2n-3
};
static UTree T;

// compute leaf set of component containing x when edge (p,x) is cut
static void compSet(int p, int x, BS &out) {
    out.clr();
    if (x < T.n) { out.set(x); return; }
    // iterative
    vector<int> st; st.push_back(x);
    vector<int> seen;
    static vector<char> mark;
    mark.assign(2 * T.n, 0);
    mark[x] = 1;
    while (!st.empty()) {
        int v = st.back(); st.pop_back();
        if (v < T.n) { out.set(v); continue; }
        for (int i = 0; i < 3; i++) {
            int y = T.nb[v][i];
            if (y == p && v == x) continue;
            if (y == p) continue;
            if (mark[y]) continue;
            mark[y] = 1; st.push_back(y);
        }
    }
}
static BS sideOf(int p, int x) { BS b; compSet(p, x, b); return b; }

static void setNb(int x, int old, int nw) {
    for (int i = 0; i < 3; i++) if (T.nb[x][i] == old) { T.nb[x][i] = nw; return; }
    fprintf(stderr, "setNb failed\n"); exit(1);
}

// ---------------------------------------------------------------- output
static void newickRec(int p, int x, string &out) {
    if (x < T.n) { out += labels[x]; return; }
    out += "(";
    bool first = true;
    for (int i = 0; i < 3; i++) {
        int y = T.nb[x][i];
        if (y == p) continue;
        if (!first) out += ",";
        first = false;
        newickRec(x, y, out);
    }
    out += ")";
}
static string toNewick() {
    string out;
    int r = T.n;                  // an internal node -> trifurcation root
    out += "(";
    for (int i = 0; i < 3; i++) {
        if (i) out += ",";
        newickRec(r, T.nb[r][i], out);
    }
    out += ");";
    return out;
}

// ---------------------------------------------------------------- objective
static BS fullSet;
static unordered_map<BS, double, BSH> escache;
static void rebuildCache() {
    escache.clear();
    for (int v = T.n; v < 2 * T.n - 2; v++)
        for (int i = 0; i < 3; i++) {
            int y = T.nb[v][i];
            if (y < T.n) continue;
            if (y < v) continue;           // each internal edge once
            BS s = sideOf(v, y);
            if (s.get(OG)) s = bsdiff(fullSet, s);
            escache[s] = edgeScore(s, s.pop());
        }
}


// convert a parsed rooted tree into UTree (suppressing a degree-2 root)
static UTree fromParsed(GT &t, int n) {
    vector<int> idOf(t.nd.size(), -1);
    int c = n;
    bool skipRoot = (t.nd[t.root].ch.size() == 2);
    for (size_t v = 0; v < t.nd.size(); v++) {
        if (t.nd[v].leaf >= 0) idOf[v] = t.nd[v].leaf;
        else if ((int)v == t.root && skipRoot) idOf[v] = -1;
        else idOf[v] = c++;
    }
    UTree u; u.n = n; u.nb.assign(2 * n - 2, {-1, -1, -1});
    vector<vector<int>> adj(2 * n - 2);
    for (size_t v = 0; v < t.nd.size(); v++) {
        if (t.nd[v].leaf >= 0 || idOf[v] < 0) continue;
        for (int ch : t.nd[v].ch) { adj[idOf[v]].push_back(idOf[ch]); adj[idOf[ch]].push_back(idOf[v]); }
    }
    if (skipRoot) {
        int a = idOf[t.nd[t.root].ch[0]], b = idOf[t.nd[t.root].ch[1]];
        adj[a].push_back(b); adj[b].push_back(a);
    }
    for (int v = 0; v < 2 * n - 2; v++)
        for (size_t i = 0; i < adj[v].size() && i < 3; i++) u.nb[v][i] = adj[v][i];
    return u;
}
static double totalScore() {
    double s = 0;
    for (int v = T.n; v < 2 * T.n - 2; v++) for (int i = 0; i < 3; i++) {
        int y = T.nb[v][i];
        if (y < T.n || y < v) continue;
        BS b = sideOf(v, y);
        s += edgeScore(b, b.pop());
    }
    return s;
}

// ---------------------------------------------------------------- NJ
static UTree njTree(const vector<double> &D, int n) {
    vector<vector<double>> d(2 * n, vector<double>(2 * n, 0.0));
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) d[i][j] = D[i * n + j];
    vector<int> active; for (int i = 0; i < n; i++) active.push_back(i);
    vector<vector<int>> adj(2 * n);
    int nextId = n;
    while ((int)active.size() > 2) {
        int m = (int)active.size();
        vector<double> rr(m, 0.0);
        for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) if (i != j) rr[i] += d[active[i]][active[j]];
        double best = 1e300; int bi = 0, bj = 1;
        for (int i = 0; i < m; i++) for (int j = i + 1; j < m; j++) {
            double q = (m - 2) * d[active[i]][active[j]] - rr[i] - rr[j];
            if (q < best) { best = q; bi = i; bj = j; }
        }
        int a = active[bi], b = active[bj];
        double dab = d[a][b];
        int nn = nextId++;
        adj[nn].push_back(a); adj[nn].push_back(b);
        adj[a].push_back(nn); adj[b].push_back(nn);
        for (int k = 0; k < m; k++) {
            int c = active[k];
            if (c == a || c == b) continue;
            double nd = 0.5 * (d[a][c] + d[b][c] - dab);
            d[nn][c] = nd; d[c][nn] = nd;
        }
        vector<int> na;
        for (int k = 0; k < m; k++) if (k != bi && k != bj) na.push_back(active[k]);
        na.push_back(nn);
        active = na;
    }
    { int a = active[0], b = active[1];
      adj[a].push_back(b); adj[b].push_back(a); }
    UTree t; t.n = n; t.nb.assign(2 * n - 2, {-1, -1, -1});
    for (int v = 0; v < 2 * n - 2; v++) {
        for (size_t i = 0; i < adj[v].size() && i < 3; i++) t.nb[v][i] = adj[v][i];
    }
    for (int v = 0; v < 2 * n - 2; v++) {
        int cnt = 0;
        for (int i = 0; i < 3; i++) if (t.nb[v][i] >= 0) cnt++;
        if ((v < n && cnt != 1) || (v >= n && cnt != 3)) { fprintf(stderr, "nj structure error %d %d\n", v, cnt); exit(1); }
    }
    return t;
}


// greedy (frequency/consensus) starting tree from compatible splits
struct GB { vector<BS> *cl; vector<vector<int>> *ch; UTree *t; int nextId; int n; };
static int gbNode(GB &g, int ci, int parentNode) {
    if ((*g.cl)[ci].pop() == 1) {
        int leaf = -1;
        for (int b = 0; b < g.n; b++) if ((*g.cl)[ci].get(b)) leaf = b;
        (*g.t).nb[leaf][0] = parentNode;
        return leaf;
    }
    int me = g.nextId++;
    (*g.t).nb[me][0] = parentNode;
    vector<int> &chs = (*g.ch)[ci];
    int k = (int)chs.size();
    int cur = me;
    for (int q = 0; q < k; q++) {
        if (q == 0) {
            int cn = gbNode(g, chs[q], me);
            (*g.t).nb[me][1] = cn;
        } else if (q == k - 1) {
            int cn = gbNode(g, chs[q], cur);
            (*g.t).nb[cur][2] = cn;
        } else {
            int nn = g.nextId++;
            (*g.t).nb[cur][2] = nn;
            (*g.t).nb[nn][0] = cur;
            int cn = gbNode(g, chs[q], nn);
            (*g.t).nb[nn][1] = cn;
            cur = nn;
        }
    }
    return me;
}
static UTree greedyTree(const vector<BS> &cand, const vector<double> &sc, int n, const BS &root) {
    vector<int> order(cand.size());
    for (size_t i = 0; i < cand.size(); i++) order[i] = (int)i;
    sort(order.begin(), order.end(), [&](int a, int b) {
        if (sc[a] != sc[b]) return sc[a] > sc[b];
        return cand[a].pop() < cand[b].pop();
    });
    vector<BS> sel;
    for (int i : order) {
        bool ok = true;
        for (size_t k = 0; k < sel.size() && ok; k++) {
            BS &o = sel[k];
            int p = bsand(cand[i], o).pop();
            if (p != 0 && p != cand[i].pop() && p != o.pop()) ok = false;
        }
        if (ok) sel.push_back(cand[i]);
    }
    fprintf(stderr, "greedy selected %zu splits\n", sel.size());
    vector<BS> cl;
    for (int i = 0; i < n; i++) { BS b; b.clr(); b.set(i); cl.push_back(b); }
    for (auto &b : sel) cl.push_back(b);
    cl.push_back(root);
    sort(cl.begin(), cl.end(), [](const BS &a, const BS &b) { return a.pop() < b.pop(); });
    cl.erase(unique(cl.begin(), cl.end()), cl.end());
    int K = (int)cl.size();
    vector<vector<int>> ch(K);
    for (int i = 0; i < K; i++)
        for (int j = 0; j < i; j++) {
            if (!cl[j].subset(cl[i])) continue;
            bool maximal = true;
            for (int k = j + 1; k < i && maximal; k++) if (cl[j].subset(cl[k]) && cl[k].subset(cl[i])) maximal = false;
            if (maximal) ch[i].push_back(j);
        }
    UTree t; t.n = n; t.nb.assign(2 * n - 2, {-1, -1, -1});
    GB g; g.cl = &cl; g.ch = &ch; g.t = &t; g.nextId = n; g.n = n;
    int og = -1; for (int b = 0; b < n; b++) if (!root.get(b)) og = b;
    int ri = -1;
    for (int i = 0; i < K; i++) if (cl[i] == root) ri = i;
    int r = gbNode(g, ri, og);
    t.nb[og][0] = r;
    for (int v = 0; v < 2 * n - 2; v++) {
        int c = 0; for (int i = 0; i < 3; i++) if (t.nb[v][i] >= 0) c++;
        if ((v < n && c != 1) || (v >= n && c != 3)) { fprintf(stderr, "greedy struct err %d %d\n", v, c); exit(1); }
    }
    return t;
}

// ---------------------------------------------------------------- main
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: spp genes.tre [out] [--calib truth.tre] [--stats]\n"); return 1; }
    string in = argv[1], outPath;
    string calibPath; bool stats = false;
    for (int i = 2; i < argc; i++) {
        string a = argv[i];
        if (a == "--calib") calibPath = argv[++i];
        else if (a == "--stats") stats = true;
        else outPath = a;
    }
    // read gene trees
    ifstream fin(in);
    vector<string> lines; string line;
    while (getline(fin, line)) { if (line.find_first_not_of(" \t\r\n") == string::npos) continue; lines.push_back(line); }
    vector<GT> gts;
    for (size_t i = 0; i < lines.size(); i++) {
        GT t = parseNewick(lines[i]);
        fillClades(t, t.root);
        gts.push_back(t);
    }
    N = (int)labels.size();
    auto it0 = lab2idx.find("0");
    OG = (it0 == lab2idx.end()) ? 0 : it0->second;
    fullSet.clr(); for (int i = 0; i < N; i++) fullSet.set(i);
    fprintf(stderr, "N=%d trees=%zu outgroup=%d(%s)\n", N, gts.size(), OG, labels[OG].c_str());

    // ---- collect gene splits
    for (size_t ti = 0; ti < gts.size(); ti++) {
        GT &t = gts[ti];
        for (size_t v = 0; v < t.nd.size(); v++) {
            if (t.nd[v].leaf >= 0) continue;
            if ((int)v == t.root) continue;
            BS x = t.nd[v].cl;
            if (x.get(OG)) x = bsdiff(fullSet, x);
            int s = x.pop();
            if (s < 2 || s > N - 2) continue;
            GS g; g.x = x; g.sz = s; g.tree = (int)ti;
            g.sup = t.nd[v].sup; g.hasSup = t.nd[v].hasSup;
            g.len = t.nd[v].len; g.hasLen = t.nd[v].hasLen;
            gs.push_back(g);
        }
    }
    M = (int)gs.size();
    for (int i = 0; i < 300; i++) C2[i] = i * (i - 1) / 2.0;
    fprintf(stderr, "gene splits M=%d\n", M);

    // ---- calibration mode: Monte-Carlo estimate of p(support,length)
    if (!calibPath.empty()) {
        ifstream ft(calibPath); string ts; { stringstream ss; ss << ft.rdbuf(); ts = ss.str(); }
        GT tt = parseNewick(ts); fillClades(tt, tt.root);
        vector<BS> tsp;
        for (size_t v = 0; v < tt.nd.size(); v++) {
            if (tt.nd[v].leaf >= 0) continue;
            if ((int)v == tt.root) continue;
            BS x = tt.nd[v].cl;
            if (x.get(OG)) x = bsdiff(fullSet, x);
            int sz = x.pop();
            if (sz < 2 || sz > N - 2) continue;
            tsp.push_back(x);
        }
        for (int i = 0; i < N; i++) { BS b; b.clr(); b.set(i); tsp.push_back(b); }
        { BS b = fullSet; b.w[OG >> 6] &= ~((u64)1 << (OG & 63)); tsp.push_back(b); tsp.push_back(fullSet); }
        sort(tsp.begin(), tsp.end(), [](const BS &a, const BS &b) { return a.pop() < b.pop(); });
        auto lcaIdx = [&](int x, int y) {
            BS b; b.clr(); b.set(x); b.set(y);
            for (size_t i = 0; i < tsp.size(); i++) if (b.subset(tsp[i])) return (int)i;
            return (int)tsp.size() - 1;
        };
        fprintf(stderr, "truth splits %zu\n", tsp.size());
        mt19937 rng(12345);
        double sumP[8][8] = {0}, cntP[8][8] = {0}, sumL[8] = {0}, cntL[8] = {0}, sumS[8] = {0}, cntS[8] = {0};
        double gs_sum = 0, gs_cnt = 0, tsum=0, tcnt=0, nsum=0, ncnt=0;
        vector<int> Xl, Yl;
        for (int j = 0; j < M; j++) {
            Xl.clear(); Yl.clear();
            for (int i = 0; i < N; i++) (gs[j].x.get(i) ? Xl : Yl).push_back(i);
            int K = 40; int ok = 0, tot = 0;
            if ((int)Xl.size() >= 2 && (int)Yl.size() >= 2) {
                for (int t = 0; t < K; t++) {
                    int a = Xl[rng() % Xl.size()], b = Xl[rng() % Xl.size()];
                    int c = Yl[rng() % Yl.size()], d = Yl[rng() % Yl.size()];
                    if (a == b || c == d) continue;
                    int u = lcaIdx(a, b), v = lcaIdx(c, d);
                    bool inter = false;
                    for (int q1 = 0; q1 < 2 && !inter; q1++) for (int q2 = 0; q2 < 2 && !inter; q2++) {
                        int w = lcaIdx(q1 ? b : a, q2 ? d : c);
                        if (tsp[w].subset(tsp[u]) && tsp[w].subset(tsp[v])) inter = true;
                    }
                    if (!inter) ok++;
                    tot++;
                }
            }
            double p = tot ? (double)ok / tot : 0.0;
            { bool isT=false; for(size_t e=0;e<tsp.size();e++) if(tsp[e]==gs[j].x) isT=true;
              if(isT){ tsum+=p; tcnt+=1; } else { nsum+=p; ncnt+=1; } }
            gs_sum += p; gs_cnt += 1;
            int lb = gs[j].hasLen ? (int)lenBin(gs[j].len) : -1;
            int sb = gs[j].hasSup ? (int)supBin(gs[j].sup) : -1;
            if (lb >= 0) { sumL[lb] += p; cntL[lb] += 1; }
            if (sb >= 0) { sumS[sb] += p; cntS[sb] += 1; }
            if (lb >= 0 && sb >= 0) { sumP[sb][lb] += p; cntP[sb][lb] += 1; }
        }
        printf("OVERALL p=%.4f  true-splits p=%.4f (n=%.0f)  false-splits p=%.4f (n=%.0f)\n", gs_sum / gs_cnt, tsum/max(1.0,tcnt), tcnt, nsum/max(1.0,ncnt), ncnt);
        printf("SUPPORT-ONLY:\n");
        for (int s = 0; s < NSB; s++) printf("  sbin %d n=%6.0f p=%.4f\n", s, cntS[s], sumS[s] / max(1.0, cntS[s]));
        printf("LENGTH-ONLY:\n");
        for (int l = 0; l < NLB; l++) printf("  lbin %d n=%6.0f p=%.4f\n", l, cntL[l], sumL[l] / max(1.0, cntL[l]));
        printf("JOINT:\n");
        for (int s = 0; s < NSB; s++) {
            printf("  s%d:", s);
            for (int l = 0; l < NLB; l++) printf(" %6.0f:%.3f", cntP[s][l], sumP[s][l] / max(1.0, cntP[s][l]));
            printf("\n");
        }
        return 0;
    }

    // ---- weights
    for (int s = 0; s < NSB; s++) for (int l = 0; l < NLB; l++) PW[s][l] = 0.5;
    for (int s = 0; s < NSB; s++) PWS[s] = 0.4;
    for (int l = 0; l < NLB; l++) PWL[l] = 0.4;
    // default (uncalibrated) model: monotone in support and length
    {
        double dS[6] = {0.22, 0.30, 0.34, 0.42, 0.52, 0.70};
        double dL[7] = {0.20, 0.25, 0.32, 0.42, 0.55, 0.68, 0.78};
        for (int s = 0; s < NSB; s++) PWS[s] = dS[s];
        for (int l = 0; l < NLB; l++) PWL[l] = dL[l];
        for (int s = 0; s < NSB; s++) for (int l = 0; l < NLB; l++)
            PW[s][l] = 0.5 * (dS[s] + dL[l]) + 0.5 * (dS[s] * dL[l] / 0.45);
    }
    if (FILE *f = fopen("calib.txt", "r")) {
        for (int s = 0; s < NSB; s++) for (int l = 0; l < NLB; l++) if (fscanf(f, "%lf", &PW[s][l]) != 1) break;
        for (int l = 0; l < NLB; l++) if (fscanf(f, "%lf", &PWL[l]) != 1) break;
        for (int s = 0; s < NSB; s++) if (fscanf(f, "%lf", &PWS[s]) != 1) break;
        fclose(f);
        fprintf(stderr, "loaded calibration\n");
    }
    gxw.assign((size_t)M * NW, 0);
    gw.resize(M); gsz.resize(M);
    for (int j = 0; j < M; j++) {
        for (int i = 0; i < NW; i++) gxw[(size_t)j * NW + i] = gs[j].x.w[i];
        gsz[j] = gs[j].sz;
        int lb = gs[j].hasLen ? (int)lenBin(gs[j].len) : -1;
        int sb = gs[j].hasSup ? (int)supBin(gs[j].sup) : -1;
        double p;
        if (lb >= 0 && sb >= 0) p = PW[sb][lb];
        else if (lb >= 0) p = PWL[lb];
        else if (sb >= 0) p = PWS[sb];
        else p = 0.4;
        gw[j] = getenv("UNW") ? 1.0 : wof(p);
        gs[j].w = gw[j];
    }

    // ---- distance matrix (ASTRID-style topological distance, weighted)
    {
        vector<double> W((size_t)N * N, 0.0);
        double wsum = 0;
        for (int j = 0; j < M; j++) {
            double wj = gw[j]; if (wj < 0.05) wj = 0.05;
            wsum += wj;
            const u64 *X = &gxw[(size_t)j * NW];
            for (int wd = 0; wd < NW; wd++) {
                u64 bits = X[wd];
                while (bits) {
                    int i = wd * 64 + __builtin_ctzll(bits); bits &= bits - 1;
                    if (i >= N) break;
                    double *row = &W[(size_t)i * N];
                    for (int wd2 = 0; wd2 < NW; wd2++) {
                        u64 cb = ~X[wd2];
                        while (cb) {
                            int k = wd2 * 64 + __builtin_ctzll(cb); cb &= cb - 1;
                            if (k >= N) break;
                            row[k] += wj;
                        }
                    }
                }
            }
        }
        vector<double> D((size_t)N * N);
        for (size_t i = 0; i < (size_t)N * N; i++) D[i] = W[i] / wsum;
        T = njTree(D, N);
        if (!getenv("NONJ")) {
            unordered_map<BS, double, BSH> agg;
            for (int j = 0; j < M; j++) agg[gs[j].x] += gw[j];
            vector<BS> cand; vector<double> sc;
            for (auto &kv : agg) { cand.push_back(kv.first); sc.push_back(kv.second); }
            BS root = fullSet; root.w[OG >> 6] &= ~((u64)1 << (OG & 63));
            T = greedyTree(cand, sc, N, root);
        }
    }
    if (getenv("START")) {
        ifstream fs(getenv("START")); string ts; { stringstream ss; ss << fs.rdbuf(); ts = ss.str(); }
        GT st = parseNewick(ts); fillClades(st, st.root);
        T = fromParsed(st, N);
        fprintf(stderr, "start tree loaded\n");
    }
    fprintf(stderr, "NJ done score=%.1f\n", totalScore());

    // ---- NNI hill climbing on the normalised weighted quartet score
    // objective = S/Z, S = sum of weighted agreeing quartets over the internal
    // edges, Z = number of (edge, quartet) pairs; normalising by Z removes the
    // bias of the raw sum towards unbalanced trees.
    double S = totalScore(), Z = 0;
    auto zOf = [&](const BS &b) { int s = b.pop(); return C2[s] * C2[N - s]; };
    for (int v = T.n; v < 2 * T.n - 2; v++) for (int i = 0; i < 3; i++) {
        int y = T.nb[v][i];
        if (y < T.n || y < v) continue;
        BS b = sideOf(v, y); Z += zOf(b);
    }
    fprintf(stderr, "start S=%.4g Z=%.4g rate=%.6f\n", S, Z, S / Z);
    auto nniPass = [&]() -> int {
        int improved = 0;
        for (int u = T.n; u < 2 * T.n - 2; u++) for (int i = 0; i < 3; i++) {
            int v = T.nb[u][i];
            if (v < T.n || v < u) continue;
            int a = -1, b = -1, c = -1, d = -1;
            for (int k = 0; k < 3; k++) { int y = T.nb[u][k]; if (y == v) continue; if (a < 0) a = y; else b = y; }
            for (int k = 0; k < 3; k++) { int y = T.nb[v][k]; if (y == u) continue; if (c < 0) c = y; else d = y; }
            BS A = sideOf(u, a), B = sideOf(u, b), C = sideOf(v, c), D = sideOf(v, d);
            BS cur = bsor(A, B);
            double sc = edgeScore(cur, cur.pop()), zc = zOf(cur);
            double curRate = S / Z;
            BS s1 = bsor(A, D); double v1 = edgeScore(s1, s1.pop()), z1 = zOf(s1);
            BS s2 = bsor(A, C); double v2 = edgeScore(s2, s2.pop()), z2 = zOf(s2);
            double r1 = (S - sc + v1) / (Z - zc + z1);
            double r2 = (S - sc + v2) / (Z - zc + z2);
            double bestr = max(r1, r2); int which = (r1 >= r2) ? 1 : 2;
            if (bestr > curRate + 1e-12) {
                int x1 = b, x2 = (which == 1) ? d : c;
                setNb(u, x1, x2); setNb(v, x2, x1); setNb(x1, u, v); setNb(x2, v, u);
                if (which == 1) { S += v1 - sc; Z += z1 - zc; } else { S += v2 - sc; Z += z2 - zc; }
                improved++;
            }
        }
        return improved;
    };
    for (int it = 0; it < 0; it++) {
        int im = nniPass();
        if (it % 5 == 0 || !im) {
            S = totalScore(); Z = 0;
            for (int v = T.n; v < 2 * T.n - 2; v++) for (int i = 0; i < 3; i++) {
                int y = T.nb[v][i];
                if (y < T.n || y < v) continue;
                BS bb = sideOf(v, y); Z += zOf(bb);
            }
            fprintf(stderr, "nni pass %d improved %d rate=%.6f\n", it, im, S / Z);
        }
        if (!im) break;
    }

    // ---- output
    string nwk = toNewick();
    if (!outPath.empty()) { ofstream fo(outPath); fo << nwk << "\n"; }
    else printf("%s\n", nwk.c_str());
    return 0;
}
