// Species tree inference from estimated gene trees.
// Weighted consensus (support/branch-length weighted split counts) + NNI local search.
#include <bits/stdc++.h>
using namespace std;

static int W = 0;            // bitset words
static int N = 0;            // number of taxa
static int ANCHOR = 0;       // taxon used to orient splits (outgroup 0)

struct Bits {
    vector<uint64_t> w;
    Bits(): w(W,0) {}
    void set(int i){ w[i>>6] |= 1ULL<<(i&63); }
    bool get(int i) const { return (w[i>>6]>>(i&63))&1ULL; }
    int pop() const { int s=0; for(uint64_t x:w) s+=__builtin_popcountll(x); return s; }
    bool empty() const { for(uint64_t x:w) if(x) return false; return true; }
};

static inline Bits operator&(const Bits&a,const Bits&b){ Bits r; for(int i=0;i<W;i++) r.w[i]=a.w[i]&b.w[i]; return r; }
static inline Bits operator|(const Bits&a,const Bits&b){ Bits r; for(int i=0;i<W;i++) r.w[i]=a.w[i]|b.w[i]; return r; }
static inline bool subset(const Bits&a,const Bits&b){ for(int i=0;i<W;i++) if(a.w[i]&~b.w[i]) return false; return true; }
static inline bool disjoint(const Bits&a,const Bits&b){ for(int i=0;i<W;i++) if(a.w[i]&b.w[i]) return false; return true; }

struct BitsHash {
    size_t operator()(const Bits& b) const {
        uint64_t h=1469598103934665603ULL;
        for(uint64_t x:b.w){ h^=x; h*=1099511628211ULL; h^=h>>29; }
        return (size_t)h;
    }
};
struct BitsEq {
    bool operator()(const Bits&a,const Bits&b) const { return a.w==b.w; }
};

// ---------------- Newick parsing ----------------
struct PNode { int parent=-1; vector<int> ch; string name; double sup=-1, blen=0; };
struct PTree { vector<PNode> nd; int root=-1; };

struct Parser {
    const string& s; size_t p=0;
    Parser(const string& str):s(str){}
    void ws(){
        while(p<s.size()){
            if(isspace((unsigned char)s[p])){ p++; continue; }
            if(s[p]=='['){ int d=0; while(p<s.size()){ if(s[p]=='[')d++; else if(s[p]==']'){d--; if(d==0){p++;break;}} p++; } continue; }
            break;
        }
    }
    bool eof(){ ws(); return p>=s.size(); }
    PTree parse(){
        PTree t; t.root=parseSub(t); return t;
    }
    int newNode(PTree& t){ t.nd.push_back(PNode()); return (int)t.nd.size()-1; }
    int parseSub(PTree& t){
        ws();
        int n=newNode(t);
        if(p<s.size() && s[p]=='('){
            p++;
            while(true){
                int c=parseSub(t);
                t.nd[n].ch.push_back(c); t.nd[c].parent=n;
                ws();
                if(p<s.size() && s[p]==','){ p++; continue; }
                break;
            }
            if(p>=s.size() || s[p]!=')'){ fprintf(stderr,"parse error: expected )\n"); exit(2); }
            p++;
            ws();
            // internal label / support
            if(p<s.size() && s[p]!=':' && s[p]!=',' && s[p]!=')' && s[p]!=';'){
                size_t st=p; while(p<s.size() && s[p]!=':' && s[p]!=',' && s[p]!=')' && s[p]!=';') p++;
                string lab=s.substr(st,p-st);
                // strip quotes
                if(!lab.empty() && lab[0]=='\''){ lab=lab.substr(1,lab.size()-2); }
                else { try{ t.nd[n].sup=stod(lab);}catch(...){} }
            }
            if(p<s.size() && s[p]==':'){ p++; size_t st=p; while(p<s.size() && s[p]!=',' && s[p]!=')' && s[p]!=';') p++; try{ t.nd[n].blen=stod(s.substr(st,p-st));}catch(...){} }
            return n;
        } else {
            size_t st=p;
            if(p<s.size() && s[p]=='\''){ p++; st=p; while(p+1<s.size() && !(s[p]=='\''&&s[p+1]=='\'') && s[p]!='\'') p++; if(p<s.size()&&s[p]=='\'') p++; }
            else { while(p<s.size() && s[p]!=':' && s[p]!=',' && s[p]!=')' && s[p]!=';' && !isspace((unsigned char)s[p])) p++; }
            string nm=s.substr(st,p-st);
            if(!nm.empty() && nm[0]=='\'') nm=nm.substr(1,nm.size()-2);
            t.nd[n].name=nm;
            if(p<s.size() && s[p]==':'){ p++; size_t b=p; while(p<s.size() && s[p]!=',' && s[p]!=')' && s[p]!=';') p++; try{ t.nd[n].blen=stod(s.substr(b,p-b));}catch(...){} }
            return n;
        }
    }
};

// ---------------- taxon mapping ----------------
static vector<string> labels;
static unordered_map<string,int> labelIndex;

static int taxonIndex(const string& name){
    auto it=labelIndex.find(name);
    if(it==labelIndex.end()){ int k=labels.size(); labels.push_back(name); labelIndex[name]=k; return k; }
    return it->second;
}

// ---------------- gene tree edges ----------------
struct GEdge { Bits A,B,C,D; int sa,sb,sc,sd; double w; };
static vector<GEdge> gedges;

// compute leaf bitsets for all nodes; return vector
static vector<Bits> leafBits(const PTree& t, vector<int>& order){
    int n=t.nd.size();
    vector<Bits> lb(n);
    order.clear();
    // iterative postorder
    vector<pair<int,int>> st;
    st.push_back({t.root,0});
    vector<int> post;
    while(!st.empty()){
        auto [v,state]=st.back(); st.pop_back();
        if(state==0){
            st.push_back({v,1});
            for(int c:t.nd[v].ch) st.push_back({c,0});
        } else post.push_back(v);
    }
    for(int v:post){
        if(t.nd[v].ch.empty()){
            lb[v].set(taxonIndex(t.nd[v].name));
        } else {
            for(int c:t.nd[v].ch) lb[v]=lb[v]|lb[c];
        }
        order.push_back(v);
    }
    return lb;
}

static Bits complement(const Bits& b){
    Bits r; for(int i=0;i<W;i++) r.w[i]=~b.w[i];
    // clear bits >= N
    int full=N>>6, rem=N&63;
    for(int i=full+1;i<W;i++) r.w[i]=0;
    if(rem) r.w[full] &= (rem==64)?~0ULL:((1ULL<<rem)-1);
    return r;
}

// canonical split: side not containing ANCHOR
static Bits canonSide(const Bits& side){
    return side.get(ANCHOR) ? complement(side) : side;
}

// ---------------- split map ----------------
struct SplitInfo { double wsum=0; long long cnt=0; };
static unordered_map<Bits,SplitInfo,BitsHash,BitsEq> splitMap;

static double WP=1.5, WC=1.0, WB=0.0;
static double edgeWeight(double sup, double blen){
    if(sup<0) sup=0.5;
    double b = blen<0?0:blen;
    double bf = WC + WB*min(b,0.05);
    return pow(sup,WP)*bf;
}

// ---------------- read input ----------------
struct Input { vector<PTree> genes; };

static void readGenes(const string& path, Input& in){
    ifstream f(path);
    if(!f){ fprintf(stderr,"cannot open %s\n",path.c_str()); exit(2); }
    stringstream ss; ss<<f.rdbuf(); string all=ss.str();
    // split into trees by ';'
    size_t start=0;
    while(true){
        size_t p=all.find(';',start);
        if(p==string::npos) break;
        string chunk=all.substr(start,p-start);
        start=p+1;
        // check chunk has content
        bool any=false; for(char c:chunk) if(!isspace((unsigned char)c)){any=true;break;}
        if(!any) continue;
        Parser ps(chunk); PTree t=ps.parse();
        in.genes.push_back(move(t));
    }
}

// ---------------- tree structure for local search ----------------
struct UTree {
    vector<vector<int>> adj;
    vector<int> leaf; // taxon index or -1
    int newLeaf(int t){ adj.push_back({}); leaf.push_back(t); return (int)adj.size()-1; }
    int newInternal(){ adj.push_back({}); leaf.push_back(-1); return (int)adj.size()-1; }
    void connect(int u,int v){ adj[u].push_back(v); adj[v].push_back(u); }
    void disconnect(int u,int v){ auto &a=adj[u]; a.erase(find(a.begin(),a.end(),v)); auto &b=adj[v]; b.erase(find(b.begin(),b.end(),u)); }
};

// build from a laminar family of clusters (bitsets, none containing ANCHOR)
static UTree buildFromClusters(const vector<Bits>& clusters){
    // sort by popcount ascending
    vector<Bits> cl=clusters;
    sort(cl.begin(),cl.end(),[](const Bits&a,const Bits&b){ return a.pop()<b.pop(); });
    int m=cl.size();
    // for each cluster, children = maximal proper subsets among earlier clusters; plus uncovered singletons
    // parent index in cl
    vector<int> parent(m,-1);
    vector<vector<int>> children(m);
    {
        // O(m^2) with m<=250
        for(int i=0;i<m;i++){
            int best=-1, bestSz=INT_MAX;
            for(int j=i+1;j<m;j++){
                if(subset(cl[i],cl[j]) && cl[j].pop()<bestSz){ best=j; bestSz=cl[j].pop(); }
            }
            parent[i]=best;
            if(best>=0) children[best].push_back(i);
        }
    }
    UTree T;
    vector<int> nodeOf(m,-1);
    vector<int> leafNode(N,-1);
    for(int i=0;i<N;i++) leafNode[i]=T.newLeaf(i);
    // build cluster nodes bottom-up (cl sorted ascending, so children already built)
    vector<vector<int>>childNodes(m);
    for(int i=0;i<m;i++){
        int node=T.newInternal(); nodeOf[i]=node;
        // children clusters
        vector<int> parts;
        for(int c:children[i]) parts.push_back(nodeOf[c]);
        // uncovered taxa
        Bits cov; for(int c:children[i]) cov=cov|cl[c];
        Bits unc=cl[i];
        for(int t=0;t<N;t++) if(cov.get(t)) unc.w[t>>6]&=~(1ULL<<(t&63));
        for(int t=0;t<N;t++) if(unc.get(t)) parts.push_back(leafNode[t]);
        // connect parts; binarize if >2
        if(parts.empty()){ /* shouldn't happen */ }
        else if(parts.size()==1){ T.connect(node,parts[0]); }
        else if(parts.size()==2){ T.connect(node,parts[0]); T.connect(node,parts[1]); }
        else {
            // chain: node - p0, and a chain of new internal nodes for the rest
            int prev=node;
            for(size_t k=0;k+1<parts.size();k++){
                int nn = (k==0)? node : T.newInternal();
                if(k>0) T.connect(prev,nn);
                T.connect(nn,parts[k]);
                prev=nn;
            }
            T.connect(prev,parts.back());
        }
    }
    // top-level: anchor leaf + roots
    int anchorNode=leafNode[ANCHOR];
    vector<int> tops;
    for(int i=0;i<m;i++) if(parent[i]<0) tops.push_back(nodeOf[i]);
    // uncovered taxa not in any cluster (besides anchor)
    Bits cov; for(int i=0;i<m;i++) if(parent[i]<0) cov=cov|cl[i];
    for(int t=0;t<N;t++) if(t!=ANCHOR && !cov.get(t)) tops.push_back(leafNode[t]);
    if(tops.size()==1){ T.connect(anchorNode,tops[0]); }
    else if(!tops.empty()){
        int prev=T.newInternal();
        T.connect(anchorNode,prev);
        for(size_t k=0;k+1<tops.size();k++){
            int nn=(k==0)?prev:T.newInternal();
            if(k>0) T.connect(prev,nn);
            T.connect(nn,tops[k]);
            prev=nn;
        }
        T.connect(prev,tops.back());
    }
    // suppress degree-2 internal nodes
    bool changed=true;
    while(changed){
        changed=false;
        for(int v=0;v<(int)T.adj.size();v++){
            if(T.leaf[v]<0 && T.adj[v].size()==2){
                int a=T.adj[v][0], b=T.adj[v][1];
                T.disconnect(v,a); T.disconnect(v,b); T.connect(a,b);
                changed=true;
            }
        }
    }
    return T;
}

// get leaf bitset of subtree rooted at v, coming from parent p
static Bits subtreeBits(const UTree& T, int v, int p){
    Bits res;
    // iterative DFS
    vector<pair<int,int>> st; st.push_back({v,p});
    while(!st.empty()){
        auto [x,par]=st.back(); st.pop_back();
        if(T.leaf[x]>=0) res.set(T.leaf[x]);
        for(int y:T.adj[x]) if(y!=par) st.push_back({y,x});
    }
    return res;
}

// ---------------- objectives ----------------
// split weight objective: sum over splits in T of splitMap[s].wsum
static double splitObj(const UTree& T){
    double s=0;
    for(size_t u=0;u<T.adj.size();u++){
        if(T.leaf[u]>=0) continue;
        for(int v:T.adj[u]) if(v>(int)u && T.leaf[v]<0){
            Bits side=subtreeBits(T,u,v);
            Bits c=canonSide(side);
            auto it=splitMap.find(c);
            if(it!=splitMap.end()) s+=it->second.wsum;
        }
    }
    return s;
}

// quartet value of a split S (canonical not needed): sum over gene edges
static double quartetVal(const Bits& S){
    Bits Sc=complement(S);
    double tot=0;
    for(const GEdge& e:gedges){
        int aS=(e.A&S).pop(), bS=(e.B&S).pop(), cS=(e.C&S).pop(), dS=(e.D&S).pop();
        int aY=e.sa-aS, bY=e.sb-bS, cY=e.sc-cS, dY=e.sd-dS;
        double v = (double)aS*bS*(double)cY*dY + (double)aY*bY*(double)cS*dS;
        tot += e.w*v;
    }
    return tot;
}

// ---------------- NNI ----------------
struct Move { int u,v; int type; double gain; };

// evaluate all NNI moves and apply improving ones; returns number applied
static int nniSweep(UTree& T, bool useQuartet, double eps=1e-9){
    int applied=0;
    // collect internal edges
    vector<pair<int,int>> edges;
    for(size_t u=0;u<T.adj.size();u++){
        if(T.leaf[u]>=0) continue;
        for(int v:T.adj[u]) if(v>(int)u && T.leaf[v]<0) edges.push_back({(int)u,v});
    }
    for(auto [u,v]:edges){
        // verify still adjacent
        if(find(T.adj[u].begin(),T.adj[u].end(),v)==T.adj[u].end()) continue;
        if(T.leaf[u]>=0||T.leaf[v]>=0) continue;
        if(T.adj[u].size()!=3||T.adj[v].size()!=3) continue;
        int a=-1,b=-1,c=-1,d=-1;
        for(int x:T.adj[u]) if(x!=v){ if(a<0)a=x; else b=x; }
        for(int x:T.adj[v]) if(x!=u){ if(c<0)c=x; else d=x; }
        if(a<0||b<0||c<0||d<0) continue;
        Bits LA=subtreeBits(T,a,u), LB=subtreeBits(T,b,u), LC=subtreeBits(T,c,v), LD=subtreeBits(T,d,v);
        Bits S0=LA|LB, S1=LA|LC, S2=LA|LD;
        double v0,v1,v2;
        if(useQuartet){
            v0=quartetVal(S0); v1=quartetVal(S1); v2=quartetVal(S2);
        } else {
            auto getw=[&](const Bits&S){ Bits cc=canonSide(S); auto it=splitMap.find(cc); return it==splitMap.end()?0.0:it->second.wsum; };
            v0=getw(S0); v1=getw(S1); v2=getw(S2);
        }
        int best=0; double bv=v0;
        if(v1>bv+eps){best=1;bv=v1;}
        if(v2>bv+eps){best=2;bv=v2;}
        if(best==0) continue;
        // apply: swap b with c (type1) or b with d (type2)
        int swapv = (best==1)? c : d;
        // disconnect u-b, v-swapv, connect u-swapv, v-b
        T.disconnect(u,b); T.disconnect(v,swapv);
        T.connect(u,swapv); T.connect(v,b);
        applied++;
    }
    return applied;
}

static void nniClimb(UTree& T, bool useQuartet, int maxSweeps=1000){
    for(int i=0;i<maxSweeps;i++){
        int a=nniSweep(T,useQuartet);
        if(a==0) break;
    }
}

// ---------------- output ----------------
static string newick(const UTree& T, int root, int parent){
    // root at a leaf's neighbor to make an unrooted-style output with trifurcation at root
    // We'll write a trifurcating root: pick an internal node as root with its 3 neighbors.
    // Simpler: pick leaf 0's neighbor; if it has 3 neighbors, write as (a,b,c);
    int r=root;
    if(T.leaf[r]>=0){
        // should not happen; use its neighbor
        r=T.adj[r][0];
    }
    // iterative newick from r with parent -1: children = neighbors except parent
    // build string recursively with stack
    string out;
    // recursive lambda
    function<void(int,int)> rec=[&](int v,int p){
        vector<int> ch;
        for(int x:T.adj[v]) if(x!=p) ch.push_back(x);
        if(ch.empty()){
            out += labels[T.leaf[v]];
            return;
        }
        out += '(';
        for(size_t i=0;i<ch.size();i++){
            if(i) out += ',';
            rec(ch[i],v);
        }
        out += ')';
    };
    rec(r,-1);
    out += ';';
    return out;
}

int main(int argc, char** argv){
    string inPath, outPath;
    bool useQuartet=false;
    int maxSeconds=100;
    for(int i=1;i<argc;i++){
        string a=argv[i];
        if(a=="--obj"){ if(i+1<argc){ useQuartet=(string(argv[++i])=="quartet"); } }
        else if(a=="--time"){ if(i+1<argc) maxSeconds=atoi(argv[++i]); }
        else if(a=="--p"){ if(i+1<argc) WP=atof(argv[++i]); }
        else if(a=="--c"){ if(i+1<argc) WC=atof(argv[++i]); }
        else if(a=="--b"){ if(i+1<argc) WB=atof(argv[++i]); }
        else if(inPath.empty()) inPath=a;
        else outPath=a;
    }
    if(inPath.empty()||outPath.empty()){ fprintf(stderr,"usage: species [--obj quartet|split] input output\n"); return 2; }
    auto t0=chrono::steady_clock::now();
    Input in; readGenes(inPath,in);
    if(in.genes.empty()){ fprintf(stderr,"no trees\n"); return 2; }
    // taxa from first tree
    {
        // collect all labels in first tree
        PTree& t=in.genes[0];
        // iterative traversal
        vector<int> st; st.push_back(t.root);
        while(!st.empty()){ int v=st.back(); st.pop_back(); if(t.nd[v].ch.empty()) taxonIndex(t.nd[v].name); for(int c:t.nd[v].ch) st.push_back(c); }
        // ensure all taxa
        for(auto& t2:in.genes){ vector<int> st2; st2.push_back(t2.root); while(!st2.empty()){ int v=st2.back(); st2.pop_back(); if(t2.nd[v].ch.empty()) taxonIndex(t2.nd[v].name); for(int c:t2.nd[v].ch) st2.push_back(c);} }
        sort(labels.begin(),labels.end(),[](const string&a,const string&b){
            auto nat=[](const string&s){ return s.size()<18? stoll(s): 0; };
            return nat(a)<nat(b);
        });
        labelIndex.clear(); for(int i=0;i<(int)labels.size();i++) labelIndex[labels[i]]=i;
    }
    N=labels.size();
    if(N<4){ fprintf(stderr,"too few taxa\n"); return 2; }
    W=(N+63)/64;
    // find anchor 0
    ANCHOR=0;
    {
        auto it=labelIndex.find("0");
        if(it!=labelIndex.end()) ANCHOR=it->second;
        else { // smallest numeric label
            int best=0; long long bv=LLONG_MAX;
            for(int i=0;i<N;i++){ try{ long long x=stoll(labels[i]); if(x<bv){bv=x;best=i;} }catch(...){} }
            ANCHOR=best;
        }
    }
    // process gene trees: extract edges and split counts
    for(auto& g:in.genes){
        vector<int> order; vector<Bits> lb=leafBits(g,order);
        for(int v:order){
            if(v==g.root || g.nd[v].ch.empty()) continue;
            int sz=lb[v].pop();
            if(sz<2 || sz>N-2) continue;
            Bits c=canonSide(lb[v]);
            double w=edgeWeight(g.nd[v].sup,g.nd[v].blen);
            auto it=splitMap.find(c);
            if(it==splitMap.end()){ SplitInfo si; si.wsum=w; si.cnt=1; splitMap[c]=si; }
            else { it->second.wsum+=w; it->second.cnt++; }
            // gene edge sides: A,B = children of v; C = sibling; D = rest
            // find parent
            int p=g.nd[v].parent;
            Bits A,B,C,D;
            if(g.nd[v].ch.size()>=2){ A=lb[g.nd[v].ch[0]]; B=lb[g.nd[v].ch[1]]; }
            if(p>=0){
                if(g.nd[p].ch.size()==3){
                    // root trifurcation: C,D are the other two children
                    vector<int> oth; for(int x:g.nd[p].ch) if(x!=v) oth.push_back(x);
                    if(oth.size()==2){ C=lb[oth[0]]; D=lb[oth[1]]; }
                    else { C=lb[oth[0]]; D=complement(lb[p]); }
                } else {
                    int sib=-1; for(int x:g.nd[p].ch) if(x!=v) sib=x;
                    if(sib>=0){ C=lb[sib]; D=complement(lb[p]); }
                }
            } else {
                // v is root? skip
                C=Bits(); D=Bits();
            }
            GEdge e; e.A=A;e.B=B;e.C=C;e.D=D;
            e.sa=A.pop();e.sb=B.pop();e.sc=C.pop();e.sd=D.pop();
            if(e.sa==0||e.sb==0||e.sc==0||e.sd==0){
                // degenerate: one side empty -> no quartets; keep but weight 0
                e.w=0;
            } else e.w=w;
            gedges.push_back(e);
        }
    }
    // greedy compatible clusters by weight
    vector<pair<double,Bits>> items;
    items.reserve(splitMap.size());
    for(auto& kv:splitMap) items.push_back({kv.second.wsum,kv.first});
    sort(items.begin(),items.end(),[](const pair<double,Bits>&a,const pair<double,Bits>&b){
        if(a.first!=b.first) return a.first>b.first;
        return a.second.pop()<b.second.pop();
    });
    vector<Bits> clusters;
    {
        // compatibility check
        for(auto& [w,c]:items){
            bool ok=true;
            for(auto& d:clusters){
                if(!disjoint(c,d) && !subset(c,d) && !subset(d,c)){ ok=false; break; }
            }
            if(ok){ clusters.push_back(c); if((int)clusters.size()>=N-3) break; }
        }
    }
    fprintf(stderr,"taxa=%d genes=%zu splits=%zu clusters=%zu\n",N,in.genes.size(),splitMap.size(),clusters.size());
    UTree T=buildFromClusters(clusters);
    // local search
    nniClimb(T,useQuartet,200);
    // output
    string nw=newick(T,0,-1);
    // ensure leaf 0 present at root's subtree; root selection: use leaf ANCHOR's neighbor
    {
        // find anchor leaf node
        int an=-1; for(int i=0;i<(int)T.leaf.size();i++) if(T.leaf[i]==ANCHOR){an=i;break;}
        if(an>=0 && !T.adj[an].empty()) nw=newick(T,T.adj[an][0],-1);
    }
    ofstream f(outPath);
    if(!f){ fprintf(stderr,"cannot write %s\n",outPath.c_str()); return 2; }
    f<<nw<<"\n";
    f.close();
    auto t1=chrono::steady_clock::now();
    fprintf(stderr,"done %.2fs obj=%.3f\n",chrono::duration<double>(t1-t0).count(), splitObj(T));
    return 0;
}
