// Local quartet-based NNI refinement of a tree, using gene-tree edge bitsets.
#pragma once
#include <bits/stdc++.h>
using namespace std;

struct RNode {
    int parent = -1, left = -1, right = -1;
    bool isLeaf = false;
    int leafIndex = -1;
    vector<uint64_t> bits; // leaf set of subtree
};

struct Refiner {
    int n, W;                       // W = number of 64-bit words
    vector<RNode> t;                // tree nodes
    int rootLeaf = -1, rootInternal = -1;
    vector<vector<uint64_t>> gbits; // gene edge bitsets (side X)
    vector<double> gw;              // gene edge weights
    vector<uint64_t> allmask;

    Refiner(int n_) : n(n_) { W = (n + 63) / 64; allmask.assign(W, ~0ULL); }

    void setGeneEdges(const vector<vector<uint64_t>>& b, const vector<double>& w) { gbits = b; gw = w; }

    int makeNode() { t.push_back(RNode()); t.back().bits.assign(W, 0); return (int)t.size()-1; }

    // build from nested tuple representation produced by NJ: merged[id] = (left,right)
    int buildFromMerged(const vector<pair<int,int>>& merged, int rootId, int nleaves) {
        t.clear();
        // recursive build
        // returns node index
        // use explicit stack to avoid deep recursion
        struct Frame { int id; int node; int stage; };
        int rootNode = makeNode();
        vector<Frame> st;
        st.push_back({rootId, rootNode, 0});
        while (!st.empty()) {
            Frame f = st.back(); st.pop_back();
            if (f.id < nleaves) {
                t[f.node].isLeaf = true; t[f.node].leafIndex = f.id;
                t[f.node].bits[f.id >> 6] |= (1ULL << (f.id & 63));
            } else {
                auto pr = merged[f.id];
                int l = makeNode(), r = makeNode();
                t[f.node].left = l; t[f.node].right = r;
                t[l].parent = f.node; t[r].parent = f.node;
                st.push_back({pr.second, r, 0});
                st.push_back({pr.first, l, 0});
            }
        }
        return rootNode;
    }

    // Build the tree and root it at leaf 0 (so the root is a leaf).
    int buildFromMergedLeafRoot(const vector<pair<int,int>>& merged, int rootId, int nleaves) {
        t.clear();
        // first create nodes for leaves and internal merged ids
        // count nodes
        int maxid = 0;
        for (auto& pr : merged) { maxid = max(maxid, pr.first); maxid = max(maxid, pr.second); }
        int nn = max(nleaves, maxid + 1);
        vector<int> nodeOf(nn, -1);
        for (int i = 0; i < nleaves; i++) {
            int x = makeNode(); t[x].isLeaf = true; t[x].leafIndex = i;
            t[x].bits[i >> 6] |= (1ULL << (i & 63));
            nodeOf[i] = x;
        }
        for (int id = nleaves; id < nn; id++) {
            int x = makeNode(); nodeOf[id] = x;
        }
        // build undirected adjacency
        vector<vector<int>> adj(t.size());
        for (int id = nleaves; id < nn; id++) {
            if (merged[id].first < 0) continue;
            int a = nodeOf[id], b = nodeOf[merged[id].first], c = nodeOf[merged[id].second];
            adj[a].push_back(b); adj[a].push_back(c);
            adj[b].push_back(a); adj[c].push_back(a);
        }
        // DFS from leaf 0
        int root = nodeOf[0];
        vector<char> vis(t.size(), 0);
        // iterative: set parent and children
        vector<int> st = {root};
        vis[root] = 1; t[root].parent = -1;
        while (!st.empty()) {
            int x = st.back(); st.pop_back();
            vector<int> ch;
            for (int y : adj[x]) if (!vis[y]) { vis[y] = 1; t[y].parent = x; ch.push_back(y); st.push_back(y); }
            if (ch.size() == 0) { t[x].left = t[x].right = -1; }
            else if (ch.size() == 1) { t[x].left = ch[0]; t[x].right = -1; }
            else { t[x].left = ch[0]; t[x].right = ch[1]; }
        }
        return root;
    }
    void recomputeBits(int node) {
        // iterative post-order
        vector<pair<int,int>> st; // (node, stage)
        st.push_back({node, 0});
        while (!st.empty()) {
            auto [x, stage] = st.back(); st.pop_back();
            if (t[x].isLeaf) continue;
            if (stage == 0) {
                st.push_back({x, 1});
                st.push_back({t[x].left, 0});
                st.push_back({t[x].right, 0});
            } else {
                for (int k = 0; k < W; k++) t[x].bits[k] = t[t[x].left].bits[k] | t[t[x].right].bits[k];
            }
        }
    }

    inline int pc(const uint64_t* a, const uint64_t* b) const {
        int s = 0;
        for (int k = 0; k < W; k++) s += __builtin_popcountll(a[k] & b[k]);
        return s;
    }

    // count quartets a in A, b in B, c in C, d in D with split ab|cd
    double qcount(const uint64_t* A, const uint64_t* B, const uint64_t* C, const uint64_t* D) const {
        int sa = 0, sb = 0, sc = 0, sd = 0;
        for (int k = 0; k < W; k++) { sa += __builtin_popcountll(A[k]); sb += __builtin_popcountll(B[k]); sc += __builtin_popcountll(C[k]); sd += __builtin_popcountll(D[k]); }
        double total = 0.0;
        size_t m = gbits.size();
        for (size_t e = 0; e < m; e++) {
            const uint64_t* X = gbits[e].data();
            int ax = 0, bx = 0, cx = 0, dx = 0;
            for (int k = 0; k < W; k++) {
                uint64_t x = X[k];
                ax += __builtin_popcountll(A[k] & x);
                bx += __builtin_popcountll(B[k] & x);
                cx += __builtin_popcountll(C[k] & x);
                dx += __builtin_popcountll(D[k] & x);
            }
            int ay = sa - ax, by = sb - bx, cy = sc - cx, dy = sd - dx;
            total += gw[e] * (double)((double)ax * bx * cy * dy + (double)ay * by * cx * dx);
        }
        return total;
    }

    // convert tree to merged representation for output
    void toMerged(vector<pair<int,int>>& merged, int& rootId) {
        // assign ids: leaves keep their leaf index; internals get n, n+1, ...
        merged.assign(2*n, {-1,-1});
        // iterative
        int nextId = n;
        // post-order
        vector<int> order;
        vector<pair<int,int>> st;
        st.push_back({rootInternal, 0});
        while (!st.empty()) {
            auto [x, stage] = st.back(); st.pop_back();
            if (t[x].isLeaf) continue;
            if (stage == 0) {
                st.push_back({x, 1});
                st.push_back({t[x].left, 0});
                st.push_back({t[x].right, 0});
            } else {
                order.push_back(x);
            }
        }
        // We need a mapping node->id; do a proper traversal assigning ids
        // simpler: recursive-free approach with map
        vector<int> idOf(t.size(), -1);
        // leaves
        // find leaves by traversal
        // We'll do an iterative post-order and assign ids as we finish internal nodes.
        vector<int> stack1 = {rootInternal};
        // Instead: recursive lambda with explicit stack assigning id when both children done.
        struct F { int x; int stage; };
        vector<F> st2;
        st2.push_back({rootInternal, 0});
        while (!st2.empty()) {
            F f = st2.back(); st2.pop_back();
            int x = f.x;
            if (t[x].isLeaf) { idOf[x] = t[x].leafIndex; continue; }
            if (f.stage == 0) {
                st2.push_back({x, 1});
                st2.push_back({t[x].left, 0});
                st2.push_back({t[x].right, 0});
            } else {
                int id = nextId++;
                idOf[x] = id;
                merged[id] = {idOf[t[x].left], idOf[t[x].right]};
            }
        }
        rootId = idOf[rootInternal];
    }
};

// ---------------- Split table and leaf reinsertion ----------------
struct SplitTable {
    // map canonical bitset (vector<uint64_t>) -> weight
    unordered_map<string,double> mp;
    int W;
    SplitTable(int W_) : W(W_) {}
    static string keyOf(const vector<uint64_t>& b) { return string((const char*)b.data(), b.size()*8); }
    void add(const vector<uint64_t>& b, double w) { mp[keyOf(b)] += w; }
    double get(const vector<uint64_t>& b) const {
        auto it = mp.find(keyOf(b));
        return it == mp.end() ? 0.0 : it->second;
    }
};

struct LeafReinsert {
    int n, W;
    vector<RNode>& t;
    int rootLeaf;
    SplitTable& st;
    int scratch = -1;
    LeafReinsert(int n_, int W_, vector<RNode>& t_, int rl, SplitTable& st_) : n(n_), W(W_), t(t_), rootLeaf(rl), st(st_) {
        scratch = (int)t.size();
        t.push_back(RNode()); t.back().bits.assign(W, 0);
        t[scratch].left = t[scratch].right = -1;
    }
    void recBits() {
        vector<pair<int,int>> stq;
        stq.push_back({rootLeaf, 0});
        while (!stq.empty()) {
            auto [x, stage] = stq.back(); stq.pop_back();
            if (t[x].isLeaf) continue;
            if (stage == 0) {
                stq.push_back({x, 1});
                stq.push_back({t[x].left, 0});
                stq.push_back({t[x].right, 0});
            } else {
                for (int k = 0; k < W; k++) t[x].bits[k] = t[t[x].left].bits[k] | t[t[x].right].bits[k];
            }
        }
    }
    double objective() {
        recBits();
        double total = 0;
        for (int x = 0; x < (int)t.size(); x++) {
            if (t[x].isLeaf || t[x].left < 0) continue;
            if (x == rootLeaf) continue;
            vector<uint64_t> b(W);
            if (t[x].bits[0] & 1ULL) { for (int k = 0; k < W; k++) b[k] = ~t[x].bits[k]; }
            else b = t[x].bits;
            total += st.get(b);
        }
        return total;
    }
    struct PruneInfo { int L, P, C, GP, idxInGP; };
    PruneInfo pruneLeaf(int L) {
        PruneInfo info; info.L = L;
        int P = t[L].parent; info.P = P;
        int C = (t[P].left == L) ? t[P].right : t[P].left; info.C = C;
        int GP = t[P].parent; info.GP = GP;
        if (GP >= 0) {
            if (t[GP].left == P) { t[GP].left = C; info.idxInGP = 0; }
            else { t[GP].right = C; info.idxInGP = 1; }
            t[C].parent = GP;
        }
        t[L].parent = -1;
        t[P].left = t[P].right = -1; t[P].parent = -1;
        return info;
    }
    void restoreLeaf(const PruneInfo& info) {
        int L = info.L, P = info.P, C = info.C, GP = info.GP;
        if (GP >= 0) {
            if (info.idxInGP == 0) t[GP].left = P; else t[GP].right = P;
            t[P].parent = GP;
        }
        t[P].left = L; t[P].right = C;
        t[L].parent = P; t[C].parent = P;
    }
    void insertOnEdge(int L, int u, int v) {
        int M = scratch;
        t[M].parent = u; t[M].left = L; t[M].right = v;
        if (t[u].left == v) t[u].left = M; else t[u].right = M;
        t[L].parent = M; t[v].parent = M;
    }
    void removeInsertion(int L) {
        int M = scratch;
        int u = t[M].parent;
        int v = (t[M].left == L) ? t[M].right : t[M].left;
        if (t[u].left == M) t[u].left = v; else t[u].right = v;
        t[v].parent = u;
        t[L].parent = -1;
        t[M].left = t[M].right = -1; t[M].parent = -1;
    }
    double run(int maxSweeps) {
        double best = objective();
        const double delta = 0.0;
        int rootLeafIdx = t[rootLeaf].leafIndex;
        for (int sweep = 0; sweep < maxSweeps; sweep++) {
            int improved = 0;
            for (int L = 0; L < n; L++) {
                if (L == rootLeafIdx) continue;
                int ln = -1;
                for (int x = 0; x < (int)t.size(); x++) if (t[x].isLeaf && t[x].leafIndex == L) { ln = x; break; }
                if (ln < 0) continue;
                PruneInfo info = pruneLeaf(ln);
                double bestLocal = -1; int bu = -1, bv = -1;
                for (int u = 0; u < (int)t.size(); u++) {
                    if (t[u].isLeaf || t[u].left < 0 || u == scratch) continue;
                    for (int side = 0; side < 2; side++) {
                        int v = side == 0 ? t[u].left : t[u].right;
                        if (v < 0) continue;
                        insertOnEdge(ln, u, v);
                        double val = objective();
                        if (val > bestLocal) { bestLocal = val; bu = u; bv = v; }
                        removeInsertion(ln);
                    }
                }
                if (bu >= 0 && bestLocal > best + delta + 1e-9) {
                    insertOnEdge(ln, bu, bv);
                    best = bestLocal;
                    improved++;
                } else {
                    restoreLeaf(info);
                }
            }
            if (!improved) break;
        }
        return best;
    }
};

// ---------------- SPR local search on split support ----------------
struct SprSearch {
    int n, W;
    vector<RNode>& t;
    int rootLeaf;   // node index of the root (may be internal or leaf)
    SplitTable& st;
    vector<uint64_t> mask;
    SprSearch(int n_, int W_, vector<RNode>& t_, int rl, SplitTable& st_) : n(n_), W(W_), t(t_), rootLeaf(rl), st(st_) {
        mask.assign(W, ~0ULL);
        if (n % 64) mask[W-1] = (1ULL << (n % 64)) - 1;
    }
    void recBits() {
        vector<pair<int,int>> stq;
        stq.push_back({rootLeaf, 0});
        while (!stq.empty()) {
            auto [x, stage] = stq.back(); stq.pop_back();
            if (t[x].isLeaf) continue;
            if (t[x].left < 0) continue;
            if (stage == 0) {
                stq.push_back({x, 1});
                stq.push_back({t[x].left, 0});
                stq.push_back({t[x].right, 0});
            } else {
                for (int k = 0; k < W; k++) t[x].bits[k] = t[t[x].left].bits[k] | t[t[x].right].bits[k];
            }
        }
    }
    double objective() {
        recBits();
        double total = 0;
        for (int x = 0; x < (int)t.size(); x++) {
            if (t[x].isLeaf || t[x].left < 0 || x == rootLeaf) continue;
            vector<uint64_t> b(W);
            if (t[x].bits[0] & 1ULL) { for (int k = 0; k < W; k++) b[k] = ~t[x].bits[k] & mask[k]; }
            else b = t[x].bits;
            total += st.get(b);
        }
        return total;
    }
    // prune subtree rooted at x; returns info to restore
    struct Pr { int x, p, sib, gp, slot, oldRoot; };
    Pr prune(int x) {
        Pr info; info.x = x; info.oldRoot = rootLeaf;
        int p = t[x].parent; info.p = p;
        int sib = (t[p].left == x) ? t[p].right : t[p].left; info.sib = sib;
        int gp = t[p].parent; info.gp = gp;
        if (gp < 0) {
            // p is root: sib becomes root
            t[sib].parent = -1;
            rootLeaf = sib;
            info.slot = -1;
        } else {
            if (t[gp].left == p) { t[gp].left = sib; info.slot = 0; }
            else { t[gp].right = sib; info.slot = 1; }
            t[sib].parent = gp;
        }
        t[x].parent = -1;
        t[p].left = t[p].right = -1; t[p].parent = -1;
        return info;
    }
    void restore(const Pr& info) {
        int x = info.x, p = info.p, sib = info.sib, gp = info.gp;
        rootLeaf = info.oldRoot;
        if (gp < 0) {
            t[sib].parent = p;
        } else {
            if (info.slot == 0) t[gp].left = p; else t[gp].right = p;
            t[p].parent = gp;
        }
        t[p].left = x; t[p].right = sib;
        t[x].parent = p; t[sib].parent = p;
    }
    // insert x on edge (u,v)
    int insertOnEdge(int x, int u, int v) {
        int m = (int)t.size();
        t.push_back(RNode()); t.back().bits.assign(W, 0);
        t[m].parent = u; t[m].left = x; t[m].right = v;
        if (t[u].left == v) t[u].left = m; else t[u].right = m;
        t[x].parent = m; t[v].parent = m;
        return m;
    }
    void removeInsertion(int x, int m) {
        int u = t[m].parent;
        int v = (t[m].left == x) ? t[m].right : t[m].left;
        if (t[u].left == m) t[u].left = v; else t[u].right = v;
        t[v].parent = u;
        t[x].parent = -1;
        t[m].left = t[m].right = -1; t[m].parent = -1;
        t.pop_back();
    }
    double run(int maxSweeps, double delta = 0.0) {
        double best = objective();
        for (int sweep = 0; sweep < maxSweeps; sweep++) {
            int improved = 0;
            for (int x = 0; x < (int)t.size(); x++) {
                if (t[x].parent < 0) continue;
                if (t[x].isLeaf && t[x].bits[0]==0) continue;
                // prune
                Pr info = prune(x);
                double bestLocal = -1; int bu=-1, bv=-1;
                // try all edges (u,v) in the tree
                int nn = (int)t.size();
                for (int u = 0; u < nn; u++) {
                    if (t[u].isLeaf || t[u].left < 0) continue;
                    for (int side = 0; side < 2; side++) {
                        int v = side == 0 ? t[u].left : t[u].right;
                        if (v < 0) continue;
                        int m = insertOnEdge(x, u, v);
                        double val = objective();
                        if (val > bestLocal) { bestLocal = val; bu = u; bv = v; }
                        removeInsertion(x, m);
                    }
                }
                if (bu >= 0 && bestLocal > best + delta + 1e-9) {
                    insertOnEdge(x, bu, bv);
                    best = bestLocal;
                    improved++;
                } else {
                    restore(info);
                }
            }
            if (!improved) break;
        }
        return best;
    }
};
