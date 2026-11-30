// Species tree inference from gene trees: robust distance-based NJ.
#include <bits/stdc++.h>
#include "refine.hpp"
using namespace std;

struct Node {
    int parent = -1;
    vector<int> children;
    string label;
    double support = -1.0;   // -1 = absent
    double length = -1.0;    // -1 = absent
    bool isLeaf = false;
};

static vector<Node> nodes;

// ---------- Newick parsing ----------
struct Parser {
    const string& s;
    size_t p = 0;
    Parser(const string& str) : s(str) {}
    void skipWs() { while (p < s.size() && isspace((unsigned char)s[p])) p++; }
    bool eof() { skipWs(); return p >= s.size(); }
    char peek() { skipWs(); return p < s.size() ? s[p] : '\0'; }
    int parseNode() {
        // returns node index
        int id = (int)nodes.size();
        nodes.push_back(Node());
        if (peek() == '(') {
            p++; // '('
            while (true) {
                int c = parseNode();
                nodes[id].children.push_back(c);
                nodes[c].parent = id;
                if (peek() == ',') { p++; continue; }
                if (peek() == ')') { p++; break; }
                // unexpected
                break;
            }
            // optional label (support)
            skipWs();
            if (p < s.size() && s[p] != ':' && s[p] != ',' && s[p] != ')' && s[p] != ';') {
                size_t st = p;
                while (p < s.size() && s[p] != ':' && s[p] != ',' && s[p] != ')' && s[p] != ';') p++;
                string lab = s.substr(st, p - st);
                try { nodes[id].support = stod(lab); } catch (...) { nodes[id].support = -1.0; }
            }
            if (peek() == ':') {
                p++;
                size_t st = p;
                while (p < s.size() && s[p] != ',' && s[p] != ')' && s[p] != ';') p++;
                try { nodes[id].length = stod(s.substr(st, p - st)); } catch (...) { nodes[id].length = -1.0; }
            }
        } else {
            // leaf
            size_t st = p;
            while (p < s.size() && s[p] != ':' && s[p] != ',' && s[p] != ')' && s[p] != ';') p++;
            nodes[id].label = s.substr(st, p - st);
            nodes[id].isLeaf = true;
            if (peek() == ':') {
                p++;
                size_t st2 = p;
                while (p < s.size() && s[p] != ',' && s[p] != ')' && s[p] != ';') p++;
                try { nodes[id].length = stod(s.substr(st2, p - st2)); } catch (...) { nodes[id].length = -1.0; }
            }
        }
        return id;
    }
};

struct Tree {
    int n = 0;
    vector<string> labels;              // leaf labels in order of leaf index
    unordered_map<string,int> leafIndex;
    vector<int> leafNode;               // leaf index -> node id
    vector<vector<pair<int,pair<double,double>>>> adj; // adjacency with edge (support,length)
    vector<int> internalVertices;
    vector<array<vector<int>,3>> vsubs; // leaf index lists of the 3 incident subtrees per internal vertex
    vector<array<pair<double,double>,3>> vattrs;
};

static Tree buildTree(const string& newick, const vector<string>* sharedLabels = nullptr) {
    nodes.clear();
    nodes.reserve(2000);
    Parser ps(newick);
    int root = ps.parseNode();
    Tree T;
    // collect leaves
    if (sharedLabels) {
        T.labels = *sharedLabels;
        for (int i = 0; i < (int)T.labels.size(); i++) T.leafIndex[T.labels[i]] = i;
    }
    for (int i = 0; i < (int)nodes.size(); i++) {
        if (nodes[i].isLeaf) {
            if (!sharedLabels) {
                T.leafIndex[nodes[i].label] = (int)T.labels.size();
                T.labels.push_back(nodes[i].label);
            }
            T.leafNode.push_back(i);
        }
    }
    T.n = (int)T.labels.size();
    // adjacency
    vector<vector<pair<int,pair<double,double>>>> adj(nodes.size());
    for (int i = 0; i < (int)nodes.size(); i++) {
        if (!nodes[i].isLeaf) {
            for (int c : nodes[i].children) {
                double sup = nodes[c].support;
                double len = nodes[c].length;
                adj[i].push_back({c, {sup, len}});
                adj[c].push_back({i, {sup, len}});
            }
        }
    }
    // suppress degree-2 internal vertices
    bool changed = true;
    while (changed) {
        changed = false;
        for (int v = 0; v < (int)adj.size(); v++) {
            if (adj[v].size() == 2 && !nodes[v].isLeaf) {
                auto a = adj[v][0], b = adj[v][1];
                int x = a.first, y = b.first;
                auto wa = a.second, wb = b.second;
                auto& ax = adj[x];
                ax.erase(remove_if(ax.begin(), ax.end(), [&](const pair<int,pair<double,double>>& e){ return e.first == v; }), ax.end());
                auto& ay = adj[y];
                ay.erase(remove_if(ay.begin(), ay.end(), [&](const pair<int,pair<double,double>>& e){ return e.first == v; }), ay.end());
                ax.push_back({y, wa});
                ay.push_back({x, wb});
                adj[v].clear();
                changed = true;
            }
        }
    }
    T.adj = move(adj);
    // internal vertices (degree 3) and their 3 subtrees
    for (int v = 0; v < (int)T.adj.size(); v++) {
        if (T.adj[v].size() == 3 && !nodes[v].isLeaf) T.internalVertices.push_back(v);
    }
    T.vsubs.resize(T.internalVertices.size());
    T.vattrs.resize(T.internalVertices.size());
    for (size_t k = 0; k < T.internalVertices.size(); k++) {
        int v = T.internalVertices[k];
        for (int t = 0; t < 3; t++) {
            int u = T.adj[v][t].first;
            // collect leaves on u side without passing v
            vector<int> stack = {u};
            vector<char> seen(nodes.size(), 0);
            seen[v] = 1;
            vector<int> leaves;
            while (!stack.empty()) {
                int x = stack.back(); stack.pop_back();
                if (seen[x]) continue;
                seen[x] = 1;
                if (nodes[x].isLeaf) leaves.push_back(T.leafIndex[nodes[x].label]);
                for (auto& e : T.adj[x]) if (!seen[e.first]) stack.push_back(e.first);
            }
            T.vsubs[k][t] = move(leaves);
            T.vattrs[k][t] = T.adj[v][t].second;
        }
    }
    return T;
}

// ---------- distance computation ----------
static double edgeWeight(double sup, double len, double scaleLen, int mode) {
    // mode 0: unit; mode 1: min(1, len/scaleLen); mode 2: len; mode 3: threshold
    if (mode == 0) return 1.0;
    if (len < 0) return 0.0;
    if (mode == 1) return min(1.0, len / scaleLen);
    if (mode == 2) return len;
    if (mode == 3) return len >= scaleLen ? 1.0 : 0.0;
    return 1.0;
}

static void accumulateDistance(const Tree& T, vector<double>& D, double scaleLen, int mode) {
    int n = T.n;
    for (size_t k = 0; k < T.internalVertices.size(); k++) {
        const auto& subs = T.vsubs[k];
        const auto& attrs = T.vattrs[k];
        double w[3];
        for (int t = 0; t < 3; t++) w[t] = edgeWeight(attrs[t].first, attrs[t].second, scaleLen, mode);
        for (int x = 0; x < 3; x++) {
            for (int y = x + 1; y < 3; y++) {
                int z = 3 - x - y;
                double val = w[z];
                if (val == 0) continue;
                for (int i : subs[x]) {
                    double* row = &D[(size_t)i * n];
                    for (int j : subs[y]) row[j] += val;
                }
                for (int j : subs[y]) {
                    double* row = &D[(size_t)j * n];
                    for (int i : subs[x]) row[i] += val;
                }
            }
        }
    }
}

// ---------- Neighbor Joining ----------
struct NJ {
    int n;
    vector<double> D;      // growing matrix
    vector<vector<int>> clusters;
    vector<pair<int,int>> treeNodes; // for merged clusters
    vector<char> isLeafCluster;
    int nextId;
    NJ(int n_) : n(n_), D((size_t)n_*n_), clusters(n_), treeNodes(), isLeafCluster(n_,1), nextId(n_) {
        for (int i = 0; i < n; i++) clusters[i] = {i};
    }
    void setD(int i, int j, double v) { D[(size_t)i*n+j] = v; }
    double getD(int i, int j) const { return D[(size_t)i*n+j]; }
};

static int nj(const vector<double>& Din, int n, vector<pair<int,int>>& merged) {
    // returns (left child, right child) arrays indexed by cluster id (leaf ids 0..n-1, merged n..2n-3)
    int total = 2*n; // max cluster id
    vector<double> D((size_t)total*total, 0.0);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            D[(size_t)i*total+j] = Din[(size_t)i*n+j];
    vector<char> active(total, 0);
    for (int i = 0; i < n; i++) active[i] = 1;
    vector<int> clusterSize(total, 1);
    int nActive = n;
    merged.assign(total, {-1,-1});
    int nextId = n;
    while (nActive > 2) {
        // find min Q
        double best = numeric_limits<double>::infinity();
        int bi=-1, bj=-1;
        vector<double> R(total, 0.0);
        for (int i = 0; i < total; i++) if (active[i]) {
            double s = 0;
            for (int j = 0; j < total; j++) if (active[j]) s += D[(size_t)i*total+j];
            R[i] = s;
        }
        for (int i = 0; i < total; i++) if (active[i]) {
            for (int j = i+1; j < total; j++) if (active[j]) {
                double q = (nActive-2)*D[(size_t)i*total+j] - R[i] - R[j];
                if (q < best) { best = q; bi=i; bj=j; }
            }
        }
        if (bi < 0) break;
        // new cluster
        int nid = nextId++;
        double dab = D[(size_t)bi*total+bj];
        for (int k = 0; k < total; k++) if (active[k] && k!=bi && k!=bj) {
            double dn = 0.5*(D[(size_t)bi*total+k] + D[(size_t)bj*total+k] - dab);
            D[(size_t)nid*total+k] = dn;
            D[(size_t)k*total+nid] = dn;
        }
        D[(size_t)nid*total+nid] = 0;
        active[bi] = active[bj] = 0;
        active[nid] = 1;
        clusterSize[nid] = clusterSize[bi] + clusterSize[bj];
        merged[nid] = {bi, bj};
        nActive--;
    }
    // join remaining two (or one)
    vector<int> rem;
    for (int i = 0; i < total; i++) if (active[i]) rem.push_back(i);
    if (rem.size() == 2) {
        int nid = nextId++;
        merged[nid] = {rem[0], rem[1]};
        return nid;
    } else if (rem.size() == 1) {
        return rem[0];
    }
    return rem[0];
}

static string newickFromMerged(const vector<pair<int,int>>& merged, int root, const vector<string>& labels) {
    // iterative post-order to avoid deep recursion
    string out;
    // build children list
    // recursive lambda with explicit stack
    struct Frame { int id; int stage; };
    vector<Frame> st;
    st.push_back({root, 0});
    while (!st.empty()) {
        Frame& f = st.back();
        if (f.stage == 0) {
            if (f.id < (int)labels.size()) {
                out += labels[f.id];
                st.pop_back();
            } else {
                auto pr = merged[f.id];
                if (pr.first < 0) { out += labels[f.id]; st.pop_back(); }
                else {
                    out += '(';
                    f.stage = 1;
                    st.push_back({pr.first, 0});
                }
            }
        } else if (f.stage == 1) {
            out += ',';
            f.stage = 2;
            st.push_back({merged[f.id].second, 0});
        } else {
            out += ')';
            st.pop_back();
        }
    }
    return out + ";";
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: infer input output\n"); return 1; }
    ifstream in(argv[1]);
    if (!in) { fprintf(stderr, "cannot open input\n"); return 1; }
    stringstream ss; ss << in.rdbuf();
    string all = ss.str();
    // split into trees by ';' (ignoring ';' inside quoted labels - not expected)
    vector<string> trees;
    size_t start = 0;
    bool inQuote = false;
    for (size_t i = 0; i < all.size(); i++) {
        char c = all[i];
        if (c == '\'') inQuote = !inQuote;
        else if (c == ';' && !inQuote) {
            string t = all.substr(start, i - start + 1);
            // trim
            size_t a = t.find_first_not_of(" \t\r\n");
            size_t b = t.find_last_not_of(" \t\r\n");
            if (a != string::npos) trees.push_back(t.substr(a, b - a + 1));
            start = i + 1;
        }
    }
    if (trees.empty()) { fprintf(stderr, "no trees\n"); return 1; }
    // parse first tree to get labels
    vector<Tree> gs;
    gs.reserve(trees.size());
    for (size_t ti = 0; ti < trees.size(); ti++) {
        if (ti == 0) gs.push_back(buildTree(trees[ti]));
        else gs.push_back(buildTree(trees[ti], &gs[0].labels));
    }
    int n = gs[0].n;
    // verify labels match
    for (auto& g : gs) {
        if (g.n != n) { fprintf(stderr, "leaf count mismatch\n"); }
    }
    // distance
    vector<double> D((size_t)n*n, 0.0);
    double scaleLen = 0.005;
    int mode = 1;
    const char* env = getenv("DIST_MODE");
    if (env) mode = atoi(env);
    const char* env2 = getenv("DIST_SCALE");
    if (env2) scaleLen = atof(env2);
    for (auto& g : gs) accumulateDistance(g, D, scaleLen, mode);
    for (size_t i = 0; i < (size_t)n*n; i++) D[i] /= (double)gs.size();
    // Fallback: if branch lengths were absent/degenerate the weighted matrix may be
    // (nearly) zero; in that case use plain topological distances instead.
    {
        double tot = 0.0;
        for (size_t i = 0; i < (size_t)n*n; i++) tot += D[i];
        if (!(tot > 1e-9)) {
            fill(D.begin(), D.end(), 0.0);
            for (auto& g : gs) accumulateDistance(g, D, scaleLen, 0);
            for (size_t i = 0; i < (size_t)n*n; i++) D[i] /= (double)gs.size();
        }
    }
    if (getenv("DBG")) {
        fprintf(stderr, "trees=%zu n=%d internal0=%zu\n", gs.size(), n, gs[0].internalVertices.size());
        for (int i=0;i<6;i++) fprintf(stderr, "label[%d]=%s ", i, gs[0].labels[i].c_str());
        fprintf(stderr, "\n");
        double tot=0; for (int i=0;i<n;i++) for (int j=0;j<n;j++) tot+=D[(size_t)i*n+j];
        fprintf(stderr, "total D=%.3f\n", tot);

        for (int i = 0; i < 5; i++) {
            for (int j = 0; j < 5; j++) fprintf(stderr, "%.6f ", D[(size_t)i*n+j]);
            fprintf(stderr, "\n");
        }
    }
    // NJ
    vector<pair<int,int>> merged;
    int root = nj(D, n, merged);
    // ---- local quartet-based NNI refinement ----
    int doRefine = 1;
    if (getenv("REFINE")) doRefine = atoi(getenv("REFINE"));
    if (doRefine && n >= 5) {
        Refiner R(n);
        vector<vector<uint64_t>> gbits;
        vector<double> gw;
        for (auto& g : gs) {
            for (size_t k = 0; k < g.internalVertices.size(); k++) {
                int v = g.internalVertices[k];
                for (int e = 0; e < 3; e++) {
                    int u = g.adj[v][e].first;
                    bool isLeafU = (g.adj[u].size() == 1);
                    if (!(isLeafU || u > v)) continue;
                    vector<uint64_t> bs(R.W, 0);
                    for (int li : g.vsubs[k][e]) bs[li >> 6] |= (1ULL << (li & 63));
                    gbits.push_back(bs);
                    double wnni = 1.0;
                    if (getenv("NNI_WLEN")) wnni = edgeWeight(g.adj[v][e].second.first, g.adj[v][e].second.second, scaleLen, mode);
                    gw.push_back(wnni);
                }
            }
        }
        R.setGeneEdges(gbits, gw);
        R.rootInternal = R.buildFromMerged(merged, root, n);
        R.recomputeBits(R.rootInternal);
        // last-word mask
        // split-support tables (len and count)
        vector<uint64_t> mask(R.W, ~0ULL);
        if (n % 64) mask[R.W-1] = (1ULL << (n % 64)) - 1;
        SplitTable st(R.W);
        SplitTable stc(R.W);
        for (auto& g : gs) {
            for (size_t k = 0; k < g.internalVertices.size(); k++) {
                int v = g.internalVertices[k];
                for (int e = 0; e < 3; e++) {
                    int u = g.adj[v][e].first;
                    bool isLeafU = (g.adj[u].size() == 1);
                    if (!(isLeafU || u > v)) continue;
                    vector<uint64_t> bs(R.W, 0);
                    for (int li : g.vsubs[k][e]) bs[li >> 6] |= (1ULL << (li & 63));
                    if (bs[0] & 1ULL) for (int k2 = 0; k2 < R.W; k2++) bs[k2] = ~bs[k2] & mask[k2];
                    int ksz = 0; for (int k2 = 0; k2 < R.W; k2++) ksz += __builtin_popcountll(bs[k2]);
                    int kmin = min(ksz, n - ksz);
                    double wv;
                    {
                        double sf = -1.0;
                        if (getenv("NNI_SUPFIL")) sf = atof(getenv("NNI_SUPFIL"));
                        if (sf >= 0 && g.adj[v][e].second.first < sf) continue;
                        int wm = 0;
                        if (getenv("NNI_WMODE")) wm = atoi(getenv("NNI_WMODE"));
                        double nsc = scaleLen;
                        if (getenv("NNI_SCALE")) nsc = atof(getenv("NNI_SCALE"));
                        double lw = edgeWeight(g.adj[v][e].second.first, g.adj[v][e].second.second, nsc, mode);
                        if (getenv("NNI_WPOW")) { double pp = atof(getenv("NNI_WPOW")); lw = pow(lw, pp); }
                        double sup = g.adj[v][e].second.first;
                        if (getenv("NNI_GAMMA")) { double g = atof(getenv("NNI_GAMMA")); wv *= pow((double)max(2,kmin), g); }
                        if (wm == 0) wv = lw;
                        else if (wm == 1) wv = 1.0;
                        else if (wm == 2) wv = (sup < 0 ? 0.0 : sup*sup);
                        else if (wm == 3) wv = (sup < 0 ? 0.0 : sup);
                        else if (wm == 4) wv = lw * (sup < 0 ? 0.0 : sup*sup);
                        else if (wm == 5) wv = 0.5*lw + 0.5*(sup < 0 ? 0.0 : sup);
                        else wv = lw;
                    }
                    st.add(bs, wv);
                    stc.add(bs, 1.0);
                }
            }
        }
        auto sup = [&](const vector<uint64_t>& b) {
            vector<uint64_t> c(R.W);
            if (b[0] & 1ULL) for (int k = 0; k < R.W; k++) c[k] = ~b[k] & mask[k]; else c = b;
            return st.get(c);
        };
        auto supc = [&](const vector<uint64_t>& b) {
            vector<uint64_t> c(R.W);
            if (b[0] & 1ULL) for (int k = 0; k < R.W; k++) c[k] = ~b[k] & mask[k]; else c = b;
            return stc.get(c);
        };
        double dcount = -1.0;
        if (getenv("NNI_DCOUNT")) dcount = atof(getenv("NNI_DCOUNT"));
        int npass = 1;
        if (getenv("NNI_PASS2")) npass = atoi(getenv("NNI_PASS2"));
        for (int pass = 0; pass < npass; pass++) {
        bool useCountPass = (npass == 2 && pass == 1);
        for (int sweep = 0; sweep < 40; sweep++) {
            int improved = 0;
            for (int u = 0; u < (int)R.t.size(); u++) {
                if (R.t[u].isLeaf || R.t[u].left < 0 || R.t[u].right < 0) continue;
                for (int side = 0; side < 2; side++) {
                    int v = side == 0 ? R.t[u].left : R.t[u].right;
                    if (v < 0 || R.t[v].isLeaf) continue;
                    if (R.t[u].left != v && R.t[u].right != v) continue;
                    if (R.t[u].left < 0 || R.t[u].right < 0) continue;
                    int c1 = R.t[v].left, c2 = R.t[v].right;
                    int c3 = (side == 0) ? R.t[u].right : R.t[u].left;
                    if (c1 < 0 || c2 < 0) continue;
                    vector<uint64_t> b0(R.W), b1(R.W), b2(R.W);
                    for (int k = 0; k < R.W; k++) { b0[k] = R.t[c1].bits[k] | R.t[c2].bits[k]; b1[k] = R.t[c1].bits[k] | R.t[c3].bits[k]; b2[k] = R.t[c2].bits[k] | R.t[c3].bits[k]; }
                    double s0, s1, s2;
                    if (useCountPass) { s0 = supc(b0); s1 = supc(b1); s2 = supc(b2); }
                    else { s0 = sup(b0); s1 = sup(b1); s2 = sup(b2); }
                    bool ok1 = true, ok2 = true;
                    if (dcount >= 0 && !useCountPass) {
                        double c0 = supc(b0), c1 = supc(b1), c2 = supc(b2);
                        ok1 = (c1 > c0 + dcount);
                        ok2 = (c2 > c0 + dcount);
                    }
                    double delta = 1.0;
                    double rdel = 0.0;
                    if (getenv("NNI_RDEL")) rdel = atof(getenv("NNI_RDEL"));
                    if (getenv("NNI_DELTA")) {
                        string ds(getenv("NNI_DELTA"));
                        size_t comma = ds.find(',');
                        int idx = sweep;
                        while (idx > 0 && comma != string::npos) { ds = ds.substr(comma+1); comma = ds.find(','); idx--; }
                        delta = atof(ds.c_str());
                    }
                    if (rdel > 0) delta = max(delta, rdel * s0);
                    double minsup = -1.0;
                    if (getenv("NNI_MINSUP")) minsup = atof(getenv("NNI_MINSUP"));
                    double maxcur = 1e18;
                    if (getenv("NNI_MAXCUR")) maxcur = atof(getenv("NNI_MAXCUR"));
                    if (s0 <= maxcur && s1 > s0 + delta && s1 >= s2 + delta && ok1 && s1 >= minsup) {
                        R.t[v].right = c3; R.t[c3].parent = v;
                        if (side == 0) { R.t[u].left = v; R.t[u].right = c2; }
                        else { R.t[u].right = v; R.t[u].left = c2; }
                        R.t[c2].parent = u;
                        R.recomputeBits(u);
                        improved++;
                    } else if (s0 <= maxcur && s2 > s0 + delta && s2 > s1 + delta && ok2 && s2 >= minsup) {
                        R.t[v].left = c3; R.t[c3].parent = v;
                        if (side == 0) { R.t[u].left = v; R.t[u].right = c1; }
                        else { R.t[u].right = v; R.t[u].left = c1; }
                        R.t[c1].parent = u;
                        R.recomputeBits(u);
                        improved++;
                    }
                }
            }
            if (!improved) break;
        }
        }
        int doSpr = 0;
        if (getenv("SPR")) doSpr = atoi(getenv("SPR"));
        if (doSpr) {
            SprSearch SP(n, R.W, R.t, R.rootInternal, st);
            double sd = 1.0;
            if (getenv("SPR_DELTA")) sd = atof(getenv("SPR_DELTA"));
            SP.run(doSpr, sd);
        }
        R.toMerged(merged, root);
    }
    // ---- split-support leaf reinsertion ----
    int doReinsert = 0;
    if (getenv("REINSERT")) doReinsert = atoi(getenv("REINSERT"));
    if (doReinsert && n >= 5) {
        Refiner R(n);
        SplitTable st(R.W);
        SplitTable stc(R.W);
        for (auto& g : gs) {
            for (size_t k = 0; k < g.internalVertices.size(); k++) {
                int v = g.internalVertices[k];
                for (int e = 0; e < 3; e++) {
                    int u = g.adj[v][e].first;
                    bool isLeafU = (g.adj[u].size() == 1);
                    if (!(isLeafU || u > v)) continue;
                    vector<uint64_t> bs(R.W, 0);
                    for (int li : g.vsubs[k][e]) bs[li >> 6] |= (1ULL << (li & 63));
                    if (bs[0] & 1ULL) for (int k2 = 0; k2 < R.W; k2++) bs[k2] = ~bs[k2];
                    st.add(bs, edgeWeight(g.adj[v][e].second.first, g.adj[v][e].second.second, scaleLen, mode));
                }
            }
        }
        int rl = -1;
        // find a leaf node to use as root: recompute tree with root at leaf 0
        // build a new merged representation rooted at leaf 0 is complex; instead root at internal
        rl = R.buildFromMergedLeafRoot(merged, root, n);
        R.rootLeaf = rl;
        // Note: buildFromMerged creates a binary root with 2 children; attaching a new leaf parent
        // makes it a proper unrooted tree rooted at a leaf.
        LeafReinsert LR(n, R.W, R.t, rl, st);
        LR.run(3);
        // convert back: the tree is rooted at a leaf; the leaf's child is the root internal
        int rootInt = R.t[rl].left;
        R.rootInternal = rootInt;
        R.toMerged(merged, root);
        // root id refers to a node in merged; newickFromMerged uses merged
        // We need the merged tree to include leaf 0 as a leaf: toMerged starts at rootInt and
        // does not include rl. Rebuild merged with rl as a child.
        // Simplest: re-run toMerged with a synthetic root whose children are rl and rootInt.
        // Add a synthetic internal node in merged:
        int syn = (int)merged.size();
        merged.push_back({0, root});
        root = syn;
        (void)rootInt;
    }
    string out = newickFromMerged(merged, root, gs[0].labels);
    ofstream of(argv[2]);
    of << out << "\n";
    of.close();
    return 0;
}
