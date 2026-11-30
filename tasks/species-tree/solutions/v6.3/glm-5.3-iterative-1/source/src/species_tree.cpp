// Species tree inference from gene trees.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <array>
#include <algorithm>
#include <map>
#include <cassert>
#include <functional>
using namespace std;

typedef unsigned long long u64;
static inline int pc64(u64 x){ return __builtin_popcountll(x); }

struct BS {
    u64 w[4];
    BS(){ w[0]=w[1]=w[2]=w[3]=0ULL; }
    inline void set(int i){ w[i>>6] |= 1ULL<<(i&63); }
    inline bool test(int i) const { return (w[i>>6]>>(i&63))&1ULL; }
    inline int popcount() const { return pc64(w[0])+pc64(w[1])+pc64(w[2])+pc64(w[3]); }
    inline void orWith(const BS&o){ w[0]|=o.w[0];w[1]|=o.w[1];w[2]|=o.w[2];w[3]|=o.w[3]; }
    inline void andWith(const BS&o){ w[0]&=o.w[0];w[1]&=o.w[1];w[2]&=o.w[2];w[3]&=o.w[3]; }
    inline void andNot(const BS&o){ w[0]&=~o.w[0];w[1]&=~o.w[1];w[2]&=~o.w[2];w[3]&=~o.w[3]; }
};
static inline BS operator|(const BS&a,const BS&b){ BS r; for(int i=0;i<4;i++) r.w[i]=a.w[i]|b.w[i]; return r; }
static inline BS operator&(const BS&a,const BS&b){ BS r; for(int i=0;i<4;i++) r.w[i]=a.w[i]&b.w[i]; return r; }
static inline BS operator~(const BS&a){ BS r; for(int i=0;i<4;i++) r.w[i]=~a.w[i]; return r; }
static inline BS operator-(const BS&a,const BS&b){ BS r; for(int i=0;i<4;i++) r.w[i]=a.w[i]&~b.w[i]; return r; }
static inline bool operator==(const BS&a,const BS&b){ return a.w[0]==b.w[0]&&a.w[1]==b.w[1]&&a.w[2]==b.w[2]&&a.w[3]==b.w[3]; }
static inline double C2(double t){ return t*(t-1)*0.5; }

// ---------------- Newick parsing ----------------
struct PTree {
    int n=0;                      // nodes
    vector<int> par;              // parent
    vector<array<int,3>> ch;      // children (padded -1)
    vector<int> nch;
    vector<double> blen;          // to parent
    vector<double> sup;           // support or -1
    vector<string> lbl;           // leaf label or ""
    int root=-1;
};

static PTree parse_newick(const string& text){
    PTree T;
    vector<char> tok; vector<string> toks;
    size_t i=0, N=text.size();
    while(i<N){
        char c=text[i];
        if(isspace((unsigned char)c)){ i++; continue; }
        if(c=='['){ // comment
            while(i<N && text[i]!=']') i++;
            if(i<N) i++;
            continue;
        }
        if(c=='('||c==')'||c==','||c==':'||c==';'){ toks.push_back(string(1,c)); i++; continue; }
        if(c=='\''){
            size_t j=i+1; string s;
            while(j<N){ if(text[j]=='\''){ if(j+1<N && text[j+1]=='\''){ s+='\''; j+=2; } else break; } else { s+=text[j]; j++; } }
            toks.push_back(s); i=(j<N? j+1: N);
            continue;
        }
        // label / number
        size_t j=i;
        while(j<N && !isspace((unsigned char)text[j]) && text[j]!='(' && text[j]!=')' && text[j]!=',' && text[j]!=':' && text[j]!=';' && text[j]!='[' && text[j]!=']' && text[j]!='\'') j++;
        toks.push_back(text.substr(i, j-i)); i=j;
    }
    int pos=0, ntok=toks.size();
    auto newnode=[&](){
        T.par.push_back(-1); T.ch.push_back({-1,-1,-1}); T.nch.push_back(0);
        T.blen.push_back(0.0); T.sup.push_back(-1.0); T.lbl.push_back("");
        return (int)T.par.size()-1;
    };
    function<int()> subtree=[&]() -> int {
        int id=newnode();
        if(pos<ntok && toks[pos]=="("){
            pos++;
            while(true){
                int c=subtree();
                T.ch[id][T.nch[id]++]=c; T.par[c]=id;
                if(pos<ntok && toks[pos]==","){ pos++; continue; }
                break;
            }
            if(pos<ntok && toks[pos]==")") pos++; else { fprintf(stderr,"parse err )\n"); exit(3); }
            if(pos<ntok && toks[pos]!="(" && toks[pos]!=")" && toks[pos]!="," && toks[pos]!=":" && toks[pos]!=";" ){
                T.sup[id]=atof(toks[pos].c_str()); pos++;
            }
        } else {
            if(pos>=ntok){ fprintf(stderr,"parse err leaf\n"); exit(3); }
            T.lbl[id]=toks[pos]; pos++;
        }
        if(pos<ntok && toks[pos]==":"){
            pos++;
            if(pos<ntok){ T.blen[id]=atof(toks[pos].c_str()); pos++; }
        }
        return id;
    };
    T.root=subtree();
    T.n=(int)T.par.size();
    return T;
}

// ---------------- gene tree info ----------------
struct GInfo {
    // rooted at the node adjacent to the outgroup leaf
    int m;                       // number of taxa
    vector<int> ch[4096];         // children lists (node ids)
    int par[4096];
    double pe[4096];              // branch length to parent
    double depth[4096];
    int nd[4096];
    BS cl[4096];
    vector<int> leaves;          // canonical leaf ids
    int root;
    int n;
    vector<int> order;           // postorder
};

struct Problem {
    int m;
    vector<string> order;        // canonical label list (sorted)
    map<string,int> idx;
    vector<PTree> genes;
};

// ---------------- main components ----------------
static vector<double> g_bdep, g_ndepth;  // m*m accumulators
static vector<double> g_sq;              // m*m accumulators of squared combined per-gene values
static int g_m;

struct GEdge { BS cl; int pc; double blen; double sup; };
static vector<GEdge> g_edges;
static vector<vector<uint16_t>> g_M;      // per gene MRCA matrix (m*m)
static vector<vector<BS>> g_cl;           // per gene clade bitsets by node
static vector<int> g_nnodes;

static void build_gene_info(const PTree& T, Problem& P, int gindex){
    int n=T.n;
    // adjacency
    vector<vector<pair<int,double>>> adj(n);
    for(int v=0; v<n; v++) for(int k=0;k<T.nch[v];k++){
        int c=T.ch[v][k];
        adj[v].push_back({c, T.blen[c]});
        adj[c].push_back({v, T.blen[v]});
    }
    int outg = -1;
    for(int v=0;v<n;v++) if(T.nch[v]==0 && T.lbl[v]==P.order[0]) outg=v;
    if(outg<0){ fprintf(stderr,"outgroup missing\n"); exit(4); }
    int r = T.par[outg];
    if(r<0) r = T.root;   // safety: outgroup should never be the root of a valid tree
    // reroot at r
    GInfo G; G.n=n; G.root=r; G.m=P.m;
    for(int v=0;v<n;v++){ G.par[v]=-1; G.ch[v].clear(); G.pe[v]=0.0; }
    vector<int> st; st.push_back(r);
    vector<char> seen(n,0); seen[r]=1;
    while(!st.empty()){
        int v=st.back(); st.pop_back();
        for(auto& pr: adj[v]){
            int nb=pr.first;
            if(seen[nb]) continue;
            seen[nb]=1;
            G.ch[v].push_back(nb); G.par[nb]=v; G.pe[nb]=pr.second;
            st.push_back(nb);
        }
    }
    // postorder
    G.order.clear();
    { vector<pair<int,bool>> s; s.push_back({r,false});
      while(!s.empty()){ auto [v,d]=s.back(); s.pop_back();
        if(d) G.order.push_back(v); else { s.push_back({v,true}); for(int c: G.ch[v]) s.push_back({c,false}); } } }
    // leaf canonical ids
    vector<int> cleaf(n,-1);
    for(int v=0;v<n;v++) if(T.nch[v]==0){
        auto it=P.idx.find(T.lbl[v]);
        if(it==P.idx.end()){ fprintf(stderr,"unknown taxon %s\n", T.lbl[v].c_str()); exit(5);}
        cleaf[v]=it->second;
    }
    // leaf lists
    vector<vector<int>> ll(n);
    for(int v: G.order){
        if(G.ch[v].empty()){ ll[v].push_back(cleaf[v]); G.cl[v].set(cleaf[v]); }
        else { for(int c: G.ch[v]){ ll[v].insert(ll[v].end(), ll[c].begin(), ll[c].end()); G.cl[v].orWith(G.cl[c]); } }
        G.depth[v]=0; G.nd[v]=0;
    }
    // depths
    { vector<int> s; s.push_back(r);
      while(!s.empty()){ int v=s.back(); s.pop_back();
        for(int c: G.ch[v]){ G.depth[c]=G.depth[v]+G.pe[c]; G.nd[c]=G.nd[v]+1; s.push_back(c); } } }
    // accumulate z-scored per-gene bdep/ndepth and record internal edges
    {
        vector<double> tb((size_t)P.m*P.m,0.0), tn((size_t)P.m*P.m,0.0);
        for(int v: G.order){
            int k=G.ch[v].size();
            if(k<2) continue;
            for(int i=0;i<k;i++) for(int j=i+1;j<k;j++){
                for(int a: ll[G.ch[v][i]]) for(int b: ll[G.ch[v][j]]){
                    tb[a*P.m+b]=G.depth[v]; tb[b*P.m+a]=G.depth[v];
                    tn[a*P.m+b]=(double)G.nd[v];  tn[b*P.m+a]=(double)G.nd[v];
                }
            }
        }
        bool exog = (getenv("ZEXOG")!=nullptr);
        int zmode = 0; { const char* zm=getenv("ZMODE"); if(zm) zmode=atoi(zm); }
        auto zscore=[&](vector<double>& X){
            double mu=0,su=0; long long cnt=0;
            for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){
                if(exog && (i==0||j==0)) continue;
                mu+=X[i*P.m+j]; cnt++; }
            mu/=cnt;
            if(zmode==1){
                vector<double> vals; vals.reserve(cnt);
                for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){ if(exog&&(i==0||j==0)) continue; vals.push_back(X[i*P.m+j]); }
                size_t n=vals.size();
                nth_element(vals.begin(), vals.begin()+n/2, vals.end());
                double med=vals[n/2];
                vector<double> dev; dev.reserve(n);
                for(double v: vals) dev.push_back(fabs(v-med));
                nth_element(dev.begin(), dev.begin()+n/2, dev.end());
                double mad=dev[n/2];
                mu=med; su=(mad>1e-12? 1.4826*mad : 1e-12);
            } else if(zmode==2){
                vector<double> vals; vals.reserve(cnt);
                for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){ if(exog&&(i==0||j==0)) continue; vals.push_back(X[i*P.m+j]); }
                size_t n=vals.size();
                sort(vals.begin(), vals.end());
                mu=vals[n/4]; su=vals[3*n/4]-vals[n/4]+1e-12;
            } else {
                for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){ double d=X[i*P.m+j]-mu; su+=d*d; }
                su=sqrt(su/cnt)+1e-12;
            }
            for(size_t k=0;k<X.size();k++) X[k]=(X[k]-mu)/su;
        };
        zscore(tb); zscore(tn);
        double WB=2.5, WN=1.0;
        { const char* ww=getenv("WEIGHT"); if(ww) WB=atof(ww); }
        { const char* wn2=getenv("WNEIGHT"); if(wn2) WN=atof(wn2); }
        { const char* wn=getenv("WNEIGHT"); if(wn) WN=atof(wn); }
        for(size_t k=0;k<tb.size();k++){
            g_bdep[k]+=tb[k]; g_ndepth[k]+=tn[k];
            double comb=WB*tb[k]+WN*tn[k];
            g_sq[k]+=comb*comb;
        }
    }
    {   // store MRCA matrix and clades for the triplet objective
        vector<uint16_t> Mg((size_t)P.m*P.m, 0);
        for(int v: G.order){
            int k=G.ch[v].size();
            if(k<2) continue;
            for(int i=0;i<k;i++) for(int j=i+1;j<k;j++){
                for(int a: ll[G.ch[v][i]]) for(int b: ll[G.ch[v][j]]){
                    Mg[(size_t)a*P.m+b]=(uint16_t)v; Mg[(size_t)b*P.m+a]=(uint16_t)v;
                }
            }
        }
        g_M.push_back(move(Mg));
        vector<BS> clv(n);
        for(int v=0;v<n;v++) clv[v]=G.cl[v];
        g_cl.push_back(move(clv));
        g_nnodes.push_back(n);
    }
    for(int v: G.order){
        int k=G.ch[v].size();
        if(k<2) continue;
        // internal edge above v
        if(v!=G.root){
            int pc=G.cl[v].popcount();
            if(pc>=2 && pc<=P.m-2){
                GEdge e; e.cl=G.cl[v]; e.pc=pc; e.blen=G.pe[v]; e.sup=T.sup[v];
                g_edges.push_back(e);
            }
        }
    }
}

// ---------------- Neighbor joining ----------------
struct RTree {
    int m;
    vector<int> ch[4096];   // children
    int par[4096];
    int root;
};

static RTree nj(const vector<double>& D, int m, const vector<double>* Vv=nullptr){
    int N=2*m-1;
    vector<double> Dm((size_t)N*N, 0.0);
    for(int i=0;i<m;i++) for(int j=0;j<m;j++) Dm[(size_t)i*N+j]=D[i*m+j];
    vector<double> Vm((size_t)N*N, 1.0);
    if(Vv && Vv->size()==(size_t)m*m){
        for(int i=0;i<m;i++) for(int j=0;j<m;j++) Vm[(size_t)i*N+j]=(*Vv)[(size_t)i*m+j];
    }
    vector<int> active; for(int i=0;i<m;i++) active.push_back(i);
    RTree R; R.m=m;
    vector<int> nxt(m); for(int i=0;i<m;i++) nxt[i]=i;
    int nextid=m;
    for(int v=0;v<N;v++){ R.par[v]=-1; R.ch[v].clear(); }
    while(active.size()>2){
        int k=active.size();
        vector<double> rs(k,0.0);
        for(int a=0;a<k;a++) for(int b=0;b<k;b++) rs[a]+=Dm[(size_t)active[a]*N+active[b]];
        int bi=-1,bj=-1; double best=1e300;
        for(int a=0;a<k;a++) for(int b=a+1;b<k;b++){
            double q=(k-2)*Dm[(size_t)active[a]*N+active[b]]-rs[a]-rs[b];
            if(q<best){ best=q; bi=a; bj=b; }
        }
        int i=active[bi], j=active[bj];
        double dij=Dm[(size_t)i*N+j];
        double di=0.5*dij+(rs[bi]-rs[bj])/(2.0*(k-2));
        double dj=dij-di;
        int nid=nextid++;
        R.ch[nid].push_back(i); R.ch[nid].push_back(j); R.par[i]=nid; R.par[j]=nid;
        // variance-weighted (BIONJ-style) agglomeration when variances are available
        double lambda=0.5;
        if(Vv){
            double si=0.0, sj=0.0;
            for(int t=0;t<k;t++){ int x=active[t]; if(x==i||x==j) continue;
                si += Vm[(size_t)x*N+i]; sj += Vm[(size_t)x*N+j]; }
            if(si+sj>1e-18) lambda = sj/(si+sj);
            if(lambda<0.05) lambda=0.05; if(lambda>0.95) lambda=0.95;
        }
        for(int t=0;t<k;t++){
            int x=active[t]; if(x==i||x==j) continue;
            double v=lambda*(Dm[(size_t)x*N+i]-0.5*dij)+(1.0-lambda)*(Dm[(size_t)x*N+j]-0.5*dij);
            Dm[(size_t)x*N+nid]=v; Dm[(size_t)nid*N+x]=v;
            double vv=lambda*lambda*Vm[(size_t)x*N+i]+(1.0-lambda)*(1.0-lambda)*Vm[(size_t)x*N+j];
            Vm[(size_t)x*N+nid]=vv; Vm[(size_t)nid*N+x]=vv;
        }
        Dm[(size_t)nid*N+i]=di; Dm[(size_t)i*N+nid]=di;
        Dm[(size_t)nid*N+j]=dj; Dm[(size_t)j*N+nid]=dj;
        vector<int> na; for(int x:active) if(x!=i&&x!=j) na.push_back(x);
        na.push_back(nid); active=na;
    }
    int a=active[0], b=active[1];
    R.root=nextid; R.ch[nextid].push_back(a); R.ch[nextid].push_back(b);
    R.par[a]=nextid; R.par[b]=nextid;
    return R;
}

// ---------------- unrooted tree with clades for local search ----------------
static const int MAXN=4096;
struct UTree {
    UTree(){}
    int m;
    int n;                     // nodes: 0..m-1 leaves, m.. internal, root = n-1
    vector<int> adj[4096];
    int deg[4096];
    BS cl[4096];
    int par[4096];
    int root;
    UTree clone() const {
        UTree c; c.m=m; c.n=n; c.root=root;
        for(int i=0;i<MAXN;i++){ c.adj[i]=adj[i]; c.deg[i]=deg[i]; c.cl[i]=cl[i]; c.par[i]=par[i]; }
        return c;
    }
    void compute_clades(){
        // BFS from root
        for(int v=0;v<n;v++) par[v]=-1;
        { vector<int> st; st.push_back(root); vector<char> seen(n,0); seen[root]=1;
          while(!st.empty()){ int v=st.back(); st.pop_back();
            for(int nb: adj[v]) if(!seen[nb]){ seen[nb]=1; par[nb]=v; st.push_back(nb); } } }
        // postorder
        vector<int> order;
        { vector<pair<int,bool>> s; s.push_back({root,false});
          while(!s.empty()){ auto [v,d]=s.back(); s.pop_back();
            if(d) order.push_back(v); else { s.push_back({v,true});
              for(int nb: adj[v]) if(nb!=par[v]) s.push_back({nb,false}); } } }
        for(int v=0;v<n;v++) cl[v]=BS();
        for(int i=0;i<m;i++) cl[i].set(i);
        for(int v: order){
            if(v==root || v<m) continue;
            BS b; for(int nb: adj[v]) if(nb!=par[v]) b.orWith(cl[nb]);
            cl[v]=b;
        }
        // root's clade = all
        BS full; for(int i=0;i<m;i++) full.set(i);
        cl[root]=full;
    }
};

static double w_quad(const BS& a, int Apc, const vector<GEdge>& edges){
    // w = sum over gene edges of C2(x)C2(y)+C2(u)C2(v)
    double total=0.0;
    int n=g_m;
    for(const GEdge& e: edges){
        BS t=a & e.cl;
        int x=pc64(t.w[0])+pc64(t.w[1])+pc64(t.w[2])+pc64(t.w[3]);
        if(x<2){ /* still possible u>=2 or v>=2 */ }
        int C=e.pc;
        double y=n-Apc-C+x, u=Apc-x, v=C-x;
        total += C2(x)*C2(y)+C2(u)*C2(v);
    }
    return total;
}

// ---------------- build unrooted tree from NJ rooted tree ----------------
static void build_utree(UTree& U, const RTree& R, int m){
    U.m=m;
    // NJ root has 2 children; make a trifurcating root: promote child a
    int njroot=R.root;
    int a=R.ch[njroot][0], b=R.ch[njroot][1];
    int N=2*m-1;
    U.n=N;
    for(int v=0;v<N;v++){ U.adj[v].clear(); U.deg[v]=0; }
    for(int v=0;v<N;v++){
        if(v==njroot) continue;
        for(int c: R.ch[v]) if(c!=njroot){ U.adj[v].push_back(c); U.adj[c].push_back(v); }
    }
    // a becomes the new root: its children = its own children + b ; drop njroot
    for(int c: R.ch[a]) if(c!=njroot){ /* already linked */ }
    // link a-b
    U.adj[a].push_back(b); U.adj[b].push_back(a);
    U.root=a;
    U.compute_clades();
}

// ---------------- reroot UTree at a leaf's pendant edge ----------------
static void reroot_at_leaf(UTree& U, int leaf){
    // find the internal node adjacent to leaf
    int r=-1;
    for(int nb: U.adj[leaf]) { r=nb; break; }
    if(r<0) return;
    U.root=r;
    U.compute_clades();
}

// ---------------- triplet-objective NNI local search ----------------
struct TripletData {
    int m;
    vector<vector<uint16_t>>* Mg;
    vector<vector<BS>>* clg;
};

static inline int popcntBS(const BS& a){ return pc64(a.w[0])+pc64(a.w[1])+pc64(a.w[2])+pc64(a.w[3]); }
static inline int popcntAND(const BS& a, const BS& b){
    return pc64(a.w[0]&b.w[0])+pc64(a.w[1]&b.w[1])+pc64(a.w[2]&b.w[2])+pc64(a.w[3]&b.w[3]);
}

// ---------------- NNI local search (quartet objective, legacy) ----------------
struct Scorer {
    const vector<GEdge>* edges;
    int n;
    double w(const BS& a, int Apc) const {
        double total=0.0;
        for(const GEdge& e: *edges){
            BS t=a & e.cl;
            int x=pc64(t.w[0])+pc64(t.w[1])+pc64(t.w[2])+pc64(t.w[3]);
            int C=e.pc;
            double y=(double)n-Apc-C+x, u=Apc-x, v=C-x;
            total += C2(x)*C2(y)+C2(u)*C2(v);
        }
        return total;
    }
};

static double total_score(const UTree& U, const Scorer& sc){
    double s=0;
    BS full; for(int i=0;i<U.m;i++) full.set(i);
    for(int v=0;v<U.n;v++){
        if(v==U.root) continue;
        int pc=U.cl[v].popcount();
        if(pc<2||pc>U.m-2) continue;
        s+=sc.w(U.cl[v],pc);
    }
    return s;
}

static int nni_sweep(UTree& U, const Scorer& sc, bool verbose){
    int m=U.m;
    BS full; for(int i=0;i<m;i++) full.set(i);
    int applied=0;
    // collect candidate (v, p) pairs: v internal non-root
    vector<int> cands;
    for(int v=0;v<U.n;v++){
        if(v==U.root) continue;
        if(v<m) continue;              // leaf
        if(U.adj[v].size()<2) continue;
        if(U.par[v]==-1 || U.par[v]==U.root && false) continue;
        if(U.par[v]==-1) continue;
        cands.push_back(v);
    }
    for(int v: cands){
        int p=U.par[v];
        if(p==-1) continue;
        // v's children (neighbors except p)
        vector<int> vc; for(int nb: U.adj[v]) if(nb!=p) vc.push_back(nb);
        if(vc.size()!=2) continue;
        // siblings of v under p
        vector<int> sib; for(int nb: U.adj[p]) if(nb!=v) sib.push_back(nb);
        if(sib.empty()) continue;
        int pcOld=U.cl[v].popcount();
        if(pcOld<2||pcOld>m-2) continue;
        double wOld=sc.w(U.cl[v],pcOld);
        int bestS=-1, bestC=-1; double bestW=wOld;
        for(int ci=0;ci<2;ci++){
            int c=vc[ci];
            BS keep = U.cl[v] - U.cl[c];
            for(int s: sib){
                BS nw = keep | U.cl[s];
                int pc=nw.popcount();
                if(pc<2||pc>m-2) continue;
                double wv=sc.w(nw,pc);
                if(wv>bestW+1e-6){ bestW=wv; bestS=s; bestC=c; }
            }
        }
        if(bestS>=0){
            // swap bestC (child of v) with bestS (child of p)
            int c=bestC, s=bestS;
            // remove (v,c) and (p,s); add (v,s),(p,c)
            auto rm=[&](int x,int y){ auto&ax=U.adj[x]; for(size_t i=0;i<ax.size();i++) if(ax[i]==y){ ax.erase(ax.begin()+i); break; } };
            rm(v,c); rm(c,v); rm(p,s); rm(s,p);
            U.adj[v].push_back(s); U.adj[s].push_back(v);
            U.adj[p].push_back(c); U.adj[c].push_back(p);
            U.par[c]=p; U.par[s]=v;
            // recompute cl[v]
            BS b; for(int nb: U.adj[v]) if(nb!=p) b.orWith(U.cl[nb]);
            U.cl[v]=b;
            applied++;
        }
    }
    return applied;
}

static double full_triplet_score(UTree& U, const TripletData& TD, int ngenes){
    int m=U.m;
    // leaf lists and MRCA matrix of U
    vector<vector<int>> ll(U.n);
    vector<int> order;
    { vector<pair<int,bool>> st; st.push_back({U.root,false});
      while(!st.empty()){ auto pr=st.back(); st.pop_back();
        if(pr.second) order.push_back(pr.first);
        else { st.push_back({pr.first,true}); for(int nb: U.adj[pr.first]) if(nb!=U.par[pr.first]) st.push_back({nb,false}); } } }
    for(int v: order){
        if(v<m){ ll[v].push_back(v); continue; }
        for(int nb: U.adj[v]) if(nb!=U.par[v]) ll[v].insert(ll[v].end(), ll[nb].begin(), ll[nb].end());
    }
    vector<uint16_t> MT((size_t)m*m, 0);
    for(int v: order){
        // pairs across children of v (root included: its clade is the full set)
        vector<vector<int>> cs;
        for(int nb: U.adj[v]) if(nb!=U.par[v]) cs.push_back(ll[nb]);
        for(size_t i=0;i<cs.size();i++) for(size_t j=i+1;j<cs.size();j++)
            for(int a: cs[i]) for(int b: cs[j]){ MT[(size_t)a*m+b]=(uint16_t)v; MT[(size_t)b*m+a]=(uint16_t)v; }
    }
    double tot=0;
    for(int g=0; g<ngenes; g++){
        const vector<uint16_t>& Mg=(*TD.Mg)[g];
        const vector<BS>& clg=(*TD.clg)[g];
        for(int a=0;a<m;a++) for(int b=a+1;b<m;b++){
            int ut=MT[(size_t)a*m+b];
            int ug=Mg[(size_t)a*m+b];
            tot += m - popcntBS(U.cl[ut] | clg[ug]);
        }
    }
    return tot;
}

static bool validate_utree(UTree& U, const char* tag){
    int m=U.m;
    // BFS from root
    vector<int> st; st.push_back(U.root);
    vector<char> seen(U.n,0); seen[U.root]=1;
    int cnt=1;
    while(!st.empty()){
        int v=st.back(); st.pop_back();
        for(int nb: U.adj[v]) if(!seen[nb]){ seen[nb]=1; cnt++; st.push_back(nb); }
        if(U.adj[v].size()>3){ fprintf(stderr,"[%s] node %d deg %zu\n",tag,v,U.adj[v].size()); return false; }
    }
    int orph=0; for(int q=0;q<U.n;q++) if(U.adj[q].empty()) orph++;
    if(cnt!=U.n-orph){ fprintf(stderr,"[%s] visited %d of %d (orph %d)\n",tag,cnt,U.n,orph); return false; }
    long long tot=0; for(int q=0;q<U.n;q++) tot+=(long long)U.adj[q].size();
    if(tot!=2*(cnt-1)){ fprintf(stderr,"[%s] totadj %lld vs %d\n",tag,tot,2*(cnt-1)); return false; }
    for(int v=0;v<U.n;v++){
        if(v==U.root){ if(U.par[v]!=-1){fprintf(stderr,"[%s] root par\n",tag);return false;} continue; }
        if(U.adj[v].empty()) continue;   // orphan slot (unused node id)
        if(U.par[v]==-1){ fprintf(stderr,"[%s] node %d no par\n",tag,v); return false; }
        bool ok=false; for(int nb: U.adj[v]) if(nb==U.par[v]) ok=true;
        if(!ok){ fprintf(stderr,"[%s] node %d par %d not in adj\n",tag,v,U.par[v]); return false; }
    }
    // clades
    for(int v=0;v<U.n;v++){
        if(v<m) continue;
        BS b; for(int nb: U.adj[v]) if(nb!=U.par[v]) b.orWith(U.cl[nb]);
        if(!(b==U.cl[v])){ fprintf(stderr,"[%s] node %d clade mismatch (%d vs %d)\n",tag,v,b.popcount(),U.cl[v].popcount()); return false; }
    }
    return true;
}

static int g_minclade = 0;
static int triplet_nni_sweep(UTree& U, const TripletData& TD, int ngenes){
    int m=U.m;
    int applied=0;
    vector<int> cands;
    for(int v=0;v<U.n;v++){
        if(v==U.root || v<m) continue;
        if(U.adj[v].size()!=3) continue;
        if(U.par[v]==-1) continue;
        if(U.cl[v].popcount() < g_minclade) continue;
        cands.push_back(v);
    }
    for(int v: cands){
        int p=U.par[v];
        if(p==-1) continue;
        vector<int> vc; for(int nb: U.adj[v]) if(nb!=p) vc.push_back(nb);
        if(vc.size()!=2) continue;
        // siblings = children of p other than v (never p's own parent)
        vector<int> sib;
        for(int nb: U.adj[p]) if(nb!=v && nb!=U.par[p]) sib.push_back(nb);
        if(sib.empty()) continue;
        int x=vc[0], y=vc[1];
        const BS &X=U.cl[x], &Y=U.cl[y];
        int nx=X.popcount(), ny=Y.popcount();
        vector<int> LX, LY;
        for(int i=0;i<m;i++){ if(X.test(i)) LX.push_back(i); if(Y.test(i)) LY.push_back(i); }
        const BS P=U.cl[p];
        for(int s: sib){
            const BS& S=U.cl[s];
            vector<int> LS;
            for(int i=0;i<m;i++) if(S.test(i)) LS.push_back(i);
            // Q1 = P \ (X u Y)   (loss region for pairs XxY)
            BS Q1=P; Q1.andNot(X); Q1.andNot(Y);
            int q1=Q1.popcount();
            // QA = P \ (X u S)   (gain region for pairs XxS, option A: keep x)
            BS QA=P; QA.andNot(X); QA.andNot(S);
            int qa=QA.popcount();
            // QB = P \ (Y u S)
            BS QB=P; QB.andNot(Y); QB.andNot(S);
            int qb=QB.popcount();
            double loss=0.0, gainA=0.0, gainB=0.0;
            for(int g=0; g<ngenes; g++){
                const vector<uint16_t>& Mg=(*TD.Mg)[g];
                const vector<BS>& clg=(*TD.clg)[g];
                for(int a: LX) for(int b: LY){
                    const BS& cg=clg[Mg[(size_t)a*m+b]];
                    loss += q1 - popcntAND(Q1, cg);
                }
                for(int a: LX) for(int b: LS){
                    const BS& cg=clg[Mg[(size_t)a*m+b]];
                    gainA += qa - popcntAND(QA, cg);
                }
                for(int a: LY) for(int b: LS){
                    const BS& cg=clg[Mg[(size_t)a*m+b]];
                    gainB += qb - popcntAND(QB, cg);
                }
            }
            double dA=gainA-loss, dB=gainB-loss;
            if(dA>1e-9 || dB>1e-9){
                int keep = (dA>=dB)? x : y;
                int other = (keep==x)? y : x;
                auto rm=[&](int a,int b){ auto&ax=U.adj[a]; for(size_t i=0;i<ax.size();i++) if(ax[i]==b){ ax.erase(ax.begin()+i); return; } };
                rm(v,other); rm(other,v); rm(p,s); rm(s,p);
                U.adj[v].push_back(s); U.adj[s].push_back(v);
                U.adj[p].push_back(other); U.adj[other].push_back(p);
                U.par[other]=p; U.par[s]=v;
                BS b; for(int nb: U.adj[v]) if(nb!=p) b.orWith(U.cl[nb]);
                U.cl[v]=b;
                applied++;
                break;
            }
        }
    }
    return applied;
}



// ---------------- cophenetic least-squares objective + NNI ----------------
// SS(T) = sum_{i<j} (D_ij - h_T(MRCA(i,j)))^2, where h is the per-node mean of D
// over the pairs whose MRCA is that node, forced monotone (ultrametric) bottom-up.
struct CophScratch {
    vector<int> lo, hi, invpos, leafpos, order;
};

static void build_scratch(UTree& U, int m, CophScratch& S){
    S.lo.assign(U.n,-1); S.hi.assign(U.n,-1);
    S.invpos.clear(); S.invpos.reserve(m);
    S.leafpos.assign(m,-1);
    vector<int> st; st.push_back(U.root);
    while(!st.empty()){
        int v=st.back(); st.pop_back();
        if(v<m){ S.leafpos[v]=(int)S.invpos.size(); S.invpos.push_back(v); continue; }
        for(int nb: U.adj[v]) if(nb!=U.par[v]) st.push_back(nb);
    }
    // postorder for ranges
    S.order.clear();
    { vector<pair<int,bool>> s2; s2.push_back({U.root,false});
      while(!s2.empty()){ auto pr=s2.back(); s2.pop_back();
        if(pr.second) S.order.push_back(pr.first);
        else { s2.push_back({pr.first,true}); for(int nb: U.adj[pr.first]) if(nb!=U.par[pr.first]) s2.push_back({nb,false}); } } }
    for(int v: S.order){
        if(v<m){ S.lo[v]=S.leafpos[v]; S.hi[v]=S.leafpos[v]+1; continue; }
        int l=1<<30, r=-1;
        for(int nb: U.adj[v]) if(nb!=U.par[v]){ l=min(l,S.lo[nb]); r=max(r,S.hi[nb]); }
        S.lo[v]=l; S.hi[v]=r;
    }
}

static double ss_coph(UTree& U, const vector<double>& D, int m, double S2total, CophScratch& S){
    build_scratch(U,m,S);
    int n=U.n;
    vector<double> sumv(n,0.0), h(n,0.0), cntv(n,0.0);
    for(int v: S.order){
        if(v<m) continue;
        vector<int> kids; for(int nb: U.adj[v]) if(nb!=U.par[v]) kids.push_back(nb);
        if(kids.size()<2) continue;
        // children ranges are contiguous and ordered arbitrarily; sort by lo
        sort(kids.begin(), kids.end(), [&](int a,int b){ return S.lo[a]<S.lo[b]; });
        double sv=0, cv=0;
        for(size_t i=0;i<kids.size();i++){
            for(size_t j=i+1;j<kids.size();j++){
                int a0=S.lo[kids[i]], a1=S.hi[kids[i]], b0=S.lo[kids[j]], b1=S.hi[kids[j]];
                for(int p=a0;p<a1;p++){
                    int ta=S.invpos[p];
                    for(int q=b0;q<b1;q++){
                        sv += D[(size_t)ta*m+S.invpos[q]]; cv += 1.0;
                    }
                }
            }
        }
        sumv[v]=sv; cntv[v]=cv;
        h[v] = cv>0 ? sv/cv : 0.0;
    }
    // monotone bottom-up (children precede parents in postorder)
    for(int v: S.order){
        if(v<m){ h[v]=0.0; continue; }
        for(int nb: U.adj[v]) if(nb!=U.par[v] && nb>=m){ if(h[nb]>h[v]) h[v]=h[nb]; }
    }
    double val=0.0; double totcnt=0.0, totsum=0.0;
    for(int v: S.order){
        if(v<m) continue;
        if(cntv[v]<=0) continue;
        val += cntv[v]*h[v]*h[v] - 2.0*h[v]*sumv[v];
        totcnt+=cntv[v]; totsum+=sumv[v];
    }
    if(getenv("DBGSS")) fprintf(stderr,"   [ss] totcnt=%.0f (exp %d) totsum=%.1f val=%.2f\n", totcnt, m*(m-1)/2, totsum, val);
    return S2total + val;
}

static int coph_nni_sweep(UTree& U, const vector<double>& D, int m, double S2total){
    int applied=0;
    CophScratch S;
    double ssCur = ss_coph(U,D,m,S2total,S);
    vector<int> cands;
    for(int v=0;v<U.n;v++){
        if(v==U.root || v<m) continue;
        if(U.adj[v].size()!=3) continue;
        if(U.par[v]==-1) continue;
        cands.push_back(v);
    }
    for(int v: cands){
        int p=U.par[v];
        if(p==-1) continue;
        vector<int> vc; for(int nb: U.adj[v]) if(nb!=p) vc.push_back(nb);
        if(vc.size()!=2) continue;
        vector<int> sib;
        for(int nb: U.adj[p]) if(nb!=v && nb!=U.par[p]) sib.push_back(nb);
        if(sib.empty()) continue;
        bool moved=false;
        for(int s: sib){
          if(moved) break;
          for(int keepi=0; keepi<2; keepi++){
                if(moved) break;
                int keep = vc[keepi];
                int other = vc[1-keepi];
                auto rm=[&](int a,int b){ auto&ax=U.adj[a]; for(size_t i=0;i<ax.size();i++) if(ax[i]==b){ ax.erase(ax.begin()+i); return; } };
                rm(v,other); rm(other,v); rm(p,s); rm(s,p);
                U.adj[v].push_back(s); U.adj[s].push_back(v);
                U.adj[p].push_back(other); U.adj[other].push_back(p);
                U.par[other]=p; U.par[s]=v;
                BS b; for(int nb: U.adj[v]) if(nb!=p) b.orWith(U.cl[nb]);
                BS oldcl=U.cl[v]; U.cl[v]=b;
                double ssNew = ss_coph(U,D,m,S2total,S);
                if(ssNew < ssCur - 1e-9){
                    ssCur = ssNew; applied++; moved=true;
                } else {
                    auto rm2=[&](int a,int b){ auto&ax=U.adj[a]; for(size_t i=0;i<ax.size();i++) if(ax[i]==b){ ax.erase(ax.begin()+i); return; } };
                    rm2(v,s); rm2(s,v); rm2(p,other); rm2(other,p);
                    U.adj[v].push_back(other); U.adj[other].push_back(v);
                    U.adj[p].push_back(s); U.adj[s].push_back(p);
                    U.par[other]=v; U.par[s]=p;
                    U.cl[v]=oldcl;
                }
            }
        }
    }
    return applied;
}

// ---------------- collapse + rebuild on the aggregated matrix ----------------
// Groups are the maximal base-tree clades of size <= K.  The distance between
// two groups is the mean of D over all cross pairs, which averages away much of
// the estimation noise, so the deep relationships are re-inferred from a much
// cleaner matrix.  Within-group relationships are kept from the base tree.
static bool tree_ok(UTree& U, int m){
    vector<int> st; st.push_back(U.root);
    vector<char> seen(U.n,0); seen[U.root]=1;
    int leaves=0;
    while(!st.empty()){
        int v=st.back(); st.pop_back();
        if(v<m){ leaves++; continue; }
        if(U.adj[v].size()<3 || U.adj[v].size()>3) return false;
        for(int nb: U.adj[v]){ if(nb<0||nb>=U.n) return false; if(!seen[nb]){ seen[nb]=1; st.push_back(nb);} else if(nb!=U.par[v]) {} }
    }
    if(leaves!=m) return false;
    // every internal node reached?
    int cnt=0; for(int v=0;v<U.n;v++) if(seen[v]) cnt++;
    int orph=0; for(int v=0;v<U.n;v++) if(U.adj[v].empty()) orph++;
    if(cnt!=U.n-orph) return false;
    return true;
}

static void collapse_rebuild(UTree& U, const vector<double>& D, int m, int K){
    U.compute_clades();
    int N=U.n;
    vector<vector<int>> saveadj(N); int saveroot=U.root; int saven=U.n;
    for(int v=0;v<N;v++) saveadj[v]=U.adj[v];
    vector<vector<int>> oldadj(N); vector<int> oldpar(N);
    for(int v=0;v<N;v++){ oldadj[v]=U.adj[v]; oldpar[v]=U.par[v]; }
    // group representatives: maximal clades of size <= K
    vector<int> greps;
    { vector<int> st; st.push_back(U.root);
      while(!st.empty()){
        int v=st.back(); st.pop_back();
        int sz=U.cl[v].popcount();
        vector<int> kids; for(int nb: oldadj[v]) if(nb!=oldpar[v]) kids.push_back(nb);
        if(sz<=K || kids.empty()){ greps.push_back(v); continue; }
        for(int c: kids) st.push_back(c);
      }
    }
    int k=(int)greps.size();
    if(k<4 || k>=m) return;
    // taxa per group
    vector<vector<int>> gtaxa(k);
    { for(int i=0;i<k;i++){
        vector<int> st; st.push_back(greps[i]);
        while(!st.empty()){ int v=st.back(); st.pop_back();
            if(v<m){ gtaxa[i].push_back(v); continue; }
            for(int nb: oldadj[v]) if(nb!=oldpar[v]) st.push_back(nb);
        }
      } }
    // reduced matrix
    vector<double> Dg((size_t)k*k, 0.0);
    for(int i=0;i<k;i++) for(int j=0;j<k;j++){
        if(i==j) continue;
        double s=0; for(int a: gtaxa[i]) for(int b: gtaxa[j]) s+=D[(size_t)a*m+b];
        Dg[(size_t)i*k+j]=s/((double)gtaxa[i].size()*gtaxa[j].size());
    }
    for(int i=0;i<k;i++) Dg[(size_t)i*k+i]=0.0;
    RTree R=nj(Dg, k);
    // merge
    int base=2*m;                       // new internal node ids for the reduced tree
    int newn=base+k;                    // enough for the reduced internal nodes
    for(int v=0;v<MAXN;v++) U.adj[v].clear();
    // within-group edges
    for(int i=0;i<k;i++){
        vector<int> st; st.push_back(greps[i]);
        while(!st.empty()){
            int v=st.back(); st.pop_back();
            if(v>=m) for(int nb: oldadj[v]) if(nb!=oldpar[v]) st.push_back(nb);
            if(v!=greps[i]){
                int p=oldpar[v];
                U.adj[v].push_back(p); U.adj[p].push_back(v);
            }
        }
    }
    auto mapnode=[&](int c)->int{ return (c<k)? greps[c] : base+(c-k); };
    // reduced tree edges (skip the NJ root: it is dissolved into a trifurcation)
    int njroot=R.root;
    for(int v=k; v<2*k-1; v++){
        if(v==njroot) continue;
        for(int c: R.ch[v]){ if(c<0) continue;
            int a=mapnode(v), b=mapnode(c);
            if(a==b) continue;
            U.adj[a].push_back(b); U.adj[b].push_back(a);
        }
    }
    // root: trifurcation from the NJ root
    int a=R.ch[njroot][0], b=R.ch[njroot][1];
    int na=mapnode(a), nb=mapnode(b);
    // remove the edge between na and nb if it was added (it was only added if a or b is internal
    // and the other is its child) -- the NJ root's children edge is not in R.ch[njroot] loop above
    // because njroot is handled here.
    U.adj[na].push_back(nb); U.adj[nb].push_back(na);
    U.root=na;
    U.n = max(U.n, base+k);
    U.compute_clades();
    if(!tree_ok(U,m)){
        // revert
        for(int v=0;v<MAXN;v++) U.adj[v].clear();
        for(int v=0;v<saven;v++) U.adj[v]=saveadj[v];
        U.root=saveroot; U.n=saven;
        U.compute_clades();
    }
}


// ---------------- soft block-averaging (denoising) ----------------
// Cross-group distances are shrunk toward the group mean, which averages away
// estimation noise; within-group distances are left alone.
static void soft_denoise(UTree& U, vector<double>& D, int m, int K, double alpha){
    U.compute_clades();
    int N=U.n;
    vector<int> greps;
    { vector<int> st; st.push_back(U.root);
      while(!st.empty()){
        int v=st.back(); st.pop_back();
        int sz=U.cl[v].popcount();
        vector<int> kids; for(int nb: U.adj[v]) if(nb!=U.par[v]) kids.push_back(nb);
        if(sz<=K || kids.empty()){ greps.push_back(v); continue; }
        for(int c: kids) st.push_back(c);
      } }
    int k=(int)greps.size();
    if(k<4 || k>=m) return;
    vector<int> gidx(m,-1);
    vector<double> gsum(k,0.0);
    { for(int i=0;i<k;i++){
        vector<int> st; st.push_back(greps[i]);
        while(!st.empty()){ int v=st.back(); st.pop_back();
            if(v<m){ gidx[v]=i; continue; }
            for(int nb: U.adj[v]) if(nb!=U.par[v]) st.push_back(nb);
        } } }
    // group means of D over cross pairs
    vector<vector<double>> blk(k, vector<double>(k,0.0));
    vector<vector<long long>> cnt(k, vector<long long>(k,0));
    for(int i=0;i<m;i++) for(int j=0;j<m;j++){
        if(i==j) continue;
        int gi=gidx[i], gj=gidx[j];
        if(gi==gj) continue;
        blk[gi][gj]+=D[(size_t)i*m+j]; cnt[gi][gj]++;
    }
    for(int i=0;i<k;i++) for(int j=0;j<k;j++) if(cnt[i][j]>0) blk[i][j]/=(double)cnt[i][j];
    for(int i=0;i<m;i++) for(int j=i+1;j<m;j++){
        int gi=gidx[i], gj=gidx[j];
        if(gi==gj) continue;
        double v = alpha*D[(size_t)i*m+j] + (1.0-alpha)*blk[gi][gj];
        D[(size_t)i*m+j]=v; D[(size_t)j*m+i]=v;
    }
}

static string newick_utree(const UTree& U, const vector<string>& labels){
    int m=U.m;
    function<string(int,int)> rec=[&](int v,int from)->string{
        vector<string> parts;
        for(int nb: U.adj[v]) if(nb!=from) parts.push_back(rec(nb,v));
        if(parts.empty()) return labels[v];
        return "("+ (parts.size()==1? parts[0] : parts[0]+","+parts[1]) +")";
    };
    // root: trifurcation
    vector<string> parts;
    for(int nb: U.adj[U.root]) parts.push_back(rec(nb,U.root));
    string s="(";
    for(size_t i=0;i<parts.size();i++){ if(i) s+=","; s+=parts[i]; }
    s+=");";
    return s;
}

// ---------------- main ----------------
int main(int argc, char** argv){
    if(argc<3){ fprintf(stderr,"usage: %s genes.tre pred.tre\n", argv[0]); return 2; }
    // read input
    FILE* f=fopen(argv[1],"r");
    if(!f){ fprintf(stderr,"cannot open %s\n", argv[1]); return 2; }
    string text; char buf[1<<16]; size_t r;
    while((r=fread(buf,1,sizeof(buf),f))>0) text.append(buf,r);
    fclose(f);
    // split into trees by lines ending with ';'
    // split at every top-level ';' (quotes and comments respected)
    vector<string> treeTexts;
    {
        size_t start=0;
        bool inq=false;
        for(size_t i=0;i<text.size();i++){
            char c=text[i];
            if(c=='\''){ inq=!inq; continue; }
            if(inq) continue;
            if(c=='['){ while(i<text.size() && text[i]!=']') i++; continue; }
            if(c==';'){
                size_t j=i+1;
                treeTexts.push_back(text.substr(start, j-start));
                start=j;
            }
        }
        if(start<text.size()){
            string tail=text.substr(start);
            if(tail.find_first_not_of(" \t\r\n")!=string::npos) treeTexts.push_back(tail);
        }
    }
    if(treeTexts.empty()){ fprintf(stderr,"no trees\n"); return 2; }
    Problem P;
    vector<PTree> genes;
    for(size_t i=0;i<treeTexts.size();i++){
        PTree T=parse_newick(treeTexts[i]);
        if(T.n<4) continue;
        genes.push_back(T);
        for(int v=0;v<T.n;v++) if(T.nch[v]==0) P.idx[T.lbl[v]]=0;
    }
    // canonical order: sorted labels; the outgroup is the label "0" if present,
    // otherwise the first label in sorted order (it is placed at index 0).
    {
        vector<string> labs;
        for(auto& kv: P.idx) labs.push_back(kv.first);
        sort(labs.begin(), labs.end());
        // put the outgroup first: label "0" when present, else the smallest label
        string og = labs[0];
        for(size_t i=0;i<labs.size();i++) if(labs[i]=="0"){ og="0"; break; }
        labs.erase(remove(labs.begin(), labs.end(), og), labs.end());
        labs.insert(labs.begin(), og);
        P.order=labs;
        for(int i=0;i<(int)labs.size();i++) P.idx[labs[i]]=i;
    }
    P.m=P.order.size();
    g_m=P.m;
    if(P.m<4){ fprintf(stderr,"too few taxa\n"); return 2; }
    // build gene info
    g_bdep.assign((size_t)P.m*P.m, 0.0);
    g_ndepth.assign((size_t)P.m*P.m, 0.0);
    g_sq.assign((size_t)P.m*P.m, 0.0);
    g_edges.clear();
    for(auto& T: genes) build_gene_info(T, P, 0);
    int G=genes.size();
    // distance matrix
    vector<double> D((size_t)P.m*P.m, 0.0);
    {
        int Gsz=genes.size();
        vector<double>& Ab=g_bdep; vector<double>& An=g_ndepth;
        auto z2=[&](const vector<double>& X){
            double mu=0,su=0; long long cnt=0;
            for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){ mu+=X[i*P.m+j]; cnt++; }
            mu/=cnt;
            for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++){ double d=X[i*P.m+j]-mu; su+=d*d; }
            return make_pair(mu, sqrt(su/cnt)+1e-12);
        };
        auto [mub,sb]=z2(Ab); auto [mun,sn]=z2(An);
        double WB=2.5, WN=1.0;
        { const char* ww=getenv("WEIGHT"); if(ww) WB=atof(ww); }
        { const char* wn2=getenv("WNEIGHT"); if(wn2) WN=atof(wn2); }
        { const char* wn=getenv("WNEIGHT"); if(wn) WN=atof(wn); }
        for(int i=0;i<P.m;i++) for(int j=0;j<P.m;j++){
            double a=(Ab[i*P.m+j]-mub)/sb, b=(An[i*P.m+j]-mun)/sn;
            D[i*P.m+j]=-(WB*a+WN*b);
        }
        for(int i=0;i<P.m;i++) D[i*P.m+i]=0;
    }
    vector<double> Vmean;
    if(g_sq.size()==(size_t)P.m*P.m && genes.size()>1){
        Vmean.assign((size_t)P.m*P.m, 0.0);
        double n=(double)genes.size();
        for(int i=0;i<P.m;i++) for(int j=0;j<P.m;j++){
            double mu=D[(size_t)i*P.m+j];
            double var=g_sq[(size_t)i*P.m+j]/n - mu*mu;
            if(var<1e-12) var=1e-12;
            Vmean[(size_t)i*P.m+j]=var/n;
        }
    }
    const char* bj=getenv("BIONJ");
    RTree R=nj(D, P.m, (bj && atoi(bj)!=0)? &Vmean : nullptr);
    UTree U; build_utree(U,R,P.m);
    const char* dols = getenv("DO_LS");
    bool doLS = (dols && atoi(dols)!=0);    // local search off by default
    reroot_at_leaf(U, 0);
    {
        const char* ck=getenv("COLLAPSE");
        int K = ck? atoi(ck) : 0;   // collapse disabled by default
        const char* sa=getenv("SOFT");
        if(sa){
            double alpha=atof(sa);
            soft_denoise(U, D, P.m, K, alpha);
            RTree R2=nj(D, P.m);
            UTree U2; build_utree(U2,R2,P.m); reroot_at_leaf(U2,0);
            if(tree_ok(U2,P.m)) U=U2;
        } else if(K>=2){
            if(getenv("COLL_SS")){
                UTree Uc=U.clone();
                collapse_rebuild(Uc, D, P.m, K);
                double S2=0.0; CophScratch Sc;
                for(int i=0;i<P.m;i++) for(int j=i+1;j<P.m;j++) S2+=D[(size_t)i*P.m+j]*D[(size_t)i*P.m+j];
                double ssU=ss_coph(U,D,P.m,S2,Sc);
                double ssC=ss_coph(Uc,D,P.m,S2,Sc);
                if(getenv("DEBUG")) fprintf(stderr,"ssU=%.3f ssC=%.3f\n", ssU, ssC);
                if(ssC<ssU && tree_ok(Uc,P.m)) U=Uc;
            } else {
                collapse_rebuild(U, D, P.m, K);
            }
        }
    }
    if(doLS){
        const char* mc=getenv("MINCLADE"); g_minclade = mc? atoi(mc) : (int)(0.72*P.m);
        const char* md=getenv("LSMODE");
        bool useCoph = md && strcmp(md,"coph")==0;
        if(useCoph){
            double S2=0.0; CophScratch S1;
            for(int i2=0;i2<P.m;i2++) for(int j2=i2+1;j2<P.m;j2++) S2 += D[(size_t)i2*P.m+j2]*D[(size_t)i2*P.m+j2];
            for(int it=0; it<40; it++){
                int ap=coph_nni_sweep(U,D,P.m,S2);
                if(getenv("DEBUG")){ fprintf(stderr,"  csweep %d applied %d\n", it, ap); fflush(stderr); }
                if(ap==0) break;
            }
        } else {
            TripletData TD; TD.m=P.m; TD.Mg=&g_M; TD.clg=&g_cl;
            for(int it=0; it<40; it++){
                int ap=triplet_nni_sweep(U, TD, (int)genes.size());
                if(getenv("DEBUG")){ fprintf(stderr,"  tsweep %d applied %d\n", it, ap); fflush(stderr); }
                if(ap==0) break;
            }
        }
    }
    if(!tree_ok(U,P.m)){
        fprintf(stderr,"warning: rebuilt tree invalid, using NJ tree\n");
        UTree U2; build_utree(U2,R,P.m); reroot_at_leaf(U2,0);
        if(tree_ok(U2,P.m)) U=U2;
    }
    string nw=newick_utree(U, P.order);
    FILE* o=fopen(argv[2],"w");
    if(!o){ fprintf(stderr,"cannot write %s\n", argv[2]); return 2; }
    fprintf(o,"%s\n", nw.c_str());
    fclose(o);
    return 0;
}
