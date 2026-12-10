// Species tree inference from noisy gene trees (250 taxa).
// Build: g++ -O2 -o st st.cpp
#include <bits/stdc++.h>
using namespace std;
typedef vector<double> vd;
static inline double clampd(double x,double lo,double hi){ return x<lo?lo:(x>hi?hi:x); }

struct GNode { vector<int> ch; int parent=-1; double len=0.0; double supp=-1.0; string label; };

struct Parser {
    const string &s; size_t i=0;
    Parser(const string &s):s(s){}
    void skip(){ while(i<s.size() && isspace((unsigned char)s[i])) i++; }
    bool eat(char c){ skip(); if(i<s.size()&&s[i]==c){i++;return true;} return false; }
    bool peek(char c){ skip(); return i<s.size()&&s[i]==c; }
    string token(){ skip(); size_t st=i;
        if(i<s.size()&&s[i]=='\''){ i++; while(i<s.size()){ if(s[i]=='\''){ if(i+1<s.size()&&s[i+1]=='\'') i+=2; else {i++;break;} } else i++; } return s.substr(st,i-st);}
        while(i<s.size() && !strchr("(),:;[]",s[i]) && !isspace((unsigned char)s[i])) i++;
        return s.substr(st,i-st); }
    double num(){ string t=token(); return atof(t.c_str()); }
};

struct GeneTree {
    vector<GNode> nodes;      // leaves: 0..n-1 (taxon id), internals: n..
    int n=0;
    vector<array<int,3>> adj;
};

static GeneTree parse_tree(const string &line, unordered_map<string,int> &idx, int nknown, bool *ok=nullptr){
    if(ok) *ok=true;
    Parser p(line);
    GeneTree g;
    try {
    vector<GNode> leafTmp, intTmp;   // leaf k -> id k ; internal k -> id -1-k
    function<int()> rec = [&]()->int{
        int id; bool isleaf;
        if(p.peek('(')){
            p.eat('(');
            id=-1-(int)intTmp.size(); intTmp.emplace_back(); isleaf=false;
            while(true){
                int c=rec();
                intTmp[-1-id].ch.push_back(c);
                if(c>=0) leafTmp[c].parent=id; else intTmp[-1-c].parent=id;
                if(p.eat(',')) continue; break;
            }
            if(!p.eat(')')){ throw runtime_error("expected )"); }
            if(!p.peek(':') && !p.peek(',') && !p.peek(')') && !p.peek(';')) intTmp[-1-id].supp=p.num();
        } else {
            string t=p.token();
            id=(int)leafTmp.size(); leafTmp.emplace_back(); isleaf=true; leafTmp[id].label=t;
        }
        if(p.eat(':')){ if(isleaf) leafTmp[id].len=p.num(); else intTmp[-1-id].len=p.num(); }
        return id;
    };
    int rootId=rec();
    int nleaf=(int)leafTmp.size(), nint=(int)intTmp.size();
    vector<int> toTax(nleaf);
    for(int k=0;k<nleaf;k++){
        auto it=idx.find(leafTmp[k].label);
        if(it==idx.end()){
            if(nknown>=0){ fprintf(stderr,"label %s not in first tree\n",leafTmp[k].label.c_str()); exit(1); }
            int id=(int)idx.size(); idx[leafTmp[k].label]=id; toTax[k]=id;
        } else toTax[k]=it->second;
    }
    if(nknown>=0 && nleaf!=nknown){ fprintf(stderr,"leaf count mismatch %d vs %d\n",nleaf,nknown); exit(1); }
    auto mapId=[&](int id)->int{ return id>=0? toTax[id] : nleaf+(-1-id); };
    g.n=nleaf;
    g.nodes.assign(nleaf+nint, GNode());
    for(int k=0;k<nleaf;k++){ g.nodes[toTax[k]].label=leafTmp[k].label; g.nodes[toTax[k]].len=leafTmp[k].len; }
    for(int k=0;k<nint;k++){
        int x=nleaf+k;
        g.nodes[x].len=intTmp[k].len; g.nodes[x].supp=intTmp[k].supp;
        for(int c:intTmp[k].ch){ int tc=mapId(c); g.nodes[x].ch.push_back(tc); g.nodes[tc].parent=x; }
    }
    int root=mapId(rootId);
    g.nodes[root].len=0.0;
    g.adj.assign(nleaf+nint, array<int,3>{-1,-1,-1});
    for(int x=0;x<nleaf+nint;x++){ int c=0; for(int y:g.nodes[x].ch){ if(c>=3) break; if(g.nodes[y].parent!=x) continue; g.adj[x][c++]=y; g.adj[y][2]=x; } }
    } catch(exception &e){ if(ok){ *ok=false; return GeneTree(); } fprintf(stderr,"parse error: %s\n",e.what()); exit(1); }
    return g;
}

// ---------------- Tree (unrooted binary) ----------------
struct Tree {
    int n=0;                     // leaves
    vector<array<int,3>> adj;    // 0..n-1 leaves, n..2n-3 internals
    int root=-1;
};

static void tree_orient(Tree &t, vector<int> &parent){
    int N=2*t.n-2; parent.assign(N,-1);
    vector<char> vis(N,0); vector<int> st={t.root}; vis[t.root]=1;
    while(!st.empty()){ int x=st.back(); st.pop_back();
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||vis[y]) continue; vis[y]=1; parent[y]=x; st.push_back(y);} }
}

static string to_newick(const Tree &t, const vector<string> &labels){
    function<string(int,int)> rec=[&](int x,int par)->string{
        vector<string> kids;
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||y==par) continue; kids.push_back(rec(y,x)); }
        if(kids.empty()) return labels[x];
        string s="(";
        for(size_t i=0;i<kids.size();i++){ if(i) s+=","; s+=kids[i]; }
        s+=")";
        return s;
    };
    return rec(t.root,-1)+";";
}

// ---------------- NJ ----------------
static Tree neighbor_joining(const vector<vd> &D){
    int n=(int)D.size();
    vector<vd> d=D;
    vector<int> active(n); iota(active.begin(),active.end(),0);
    Tree t; t.n=n; t.adj.assign(2*n-2, array<int,3>{-1,-1,-1});
    vector<int> nodeOf(n); iota(nodeOf.begin(),nodeOf.end(),0);
    int nextNode=n;
    while((int)active.size()>3){
        int m=(int)active.size();
        vd r(m,0.0);
        for(int i=0;i<m;i++){ double s=0; for(int j=0;j<m;j++) if(i!=j) s+=d[active[i]][active[j]]; r[i]=s; }
        double best=1e300; int bi=-1,bj=-1;
        for(int i=0;i<m;i++) for(int j=i+1;j<m;j++){
            double q=(m-2)*d[active[i]][active[j]]-r[i]-r[j];
            if(q<best){best=q;bi=i;bj=j;}
        }
        if(bi<0||bj<0){ bi=0; bj=1; }
        int a=active[bi], b=active[bj];
        double dab=d[a][b];
        int nn=nextNode++;
        int fa=0; while(t.adj[nodeOf[a]][fa]!=-1) fa++;
        int fb=0; while(t.adj[nodeOf[b]][fb]!=-1) fb++;
        t.adj[nodeOf[a]][fa]=nn; t.adj[nn][0]=nodeOf[a];
        t.adj[nodeOf[b]][fb]=nn; t.adj[nn][1]=nodeOf[b];
        for(int k=0;k<m;k++){ if(k==bi||k==bj) continue; int c=active[k];
            double nd=0.5*(d[a][c]+d[b][c]-dab);
            d[a][c]=d[c][a]=nd;
        }
        nodeOf[a]=nn;
        active.erase(active.begin()+bj);
    }
    if(active.size()==3){
        int nn=nextNode++;
        for(int k=0;k<3;k++){ int u=active[k]; int f=0; while(t.adj[nodeOf[u]][f]!=-1) f++; t.adj[nodeOf[u]][f]=nn; t.adj[nn][k]=nodeOf[u]; }
        t.root=nn;
    } else {
        int u=active[0], v=active[1];
        int f=0; while(t.adj[nodeOf[u]][f]!=-1) f++;
        t.adj[nodeOf[u]][f]=nodeOf[v]; t.adj[nodeOf[v]][0]=nodeOf[u];
        t.root=nodeOf[u];
    }
    return t;
}

// ---------------- distances from gene trees ----------------
// generic edge-weight distance
struct WPar { int kind=0; double p1=0, p2=0; };
static double edge_w(const GNode &nd, const WPar &w){
    double L=nd.len, S=nd.supp;
    switch(w.kind){
        case 0: return 1.0;                                    // internode
        case 1: return L;                                      // patristic
        case 2: return (S<0?1.0:S);                            // support
        case 3: return (S<0?1.0:(S>=w.p1?1.0:0.0));            // support threshold
        case 4: return min(1.0, L/w.p1);                       // saturating length
        case 5: return log(1.0+L/w.p1);                        // log length
        case 6: return (S<0?1.0:max(0.0,(S-w.p1)/(1.0-w.p1))); // shifted support
        case 7: return L/(L+w.p1);                             // saturating length 2
        case 8: return 1.0 + w.p1*L;                           // internode + k*len
        case 9: { double a=min(1.0,L/w.p1); double b=(S<0?1.0:(S>=w.p2?1.0:0.0)); return a*b; }
        case 10: return (S<0?1.0:min(1.0,S/w.p1));
        case 11: return (S<0?1.0:(S>=w.p1?1.0:w.p2));
        case 12: return (L>w.p1?1.0:0.0);
        case 13: return min(1.0,L/w.p1)*(S<0?1.0:min(1.0,S/w.p2));
        case 14: return (L>w.p1?1.0:0.0)*(S<0?1.0:(S>=w.p2?1.0:0.0));
        case 15: return pow(min(1.0,L/w.p1),w.p2);
    }
    return 1.0;
}
static void gene_dist(const GeneTree &g, vector<vd> &D, const WPar &w){
    int n=g.n; int N=(int)g.nodes.size();
    vector<double> acc(N); vector<int> st;
    for(int s=0;s<n;s++){
        fill(acc.begin(),acc.end(),-1.0);
        st.clear(); st.push_back(s); acc[s]=0.0;
        while(!st.empty()){
            int x=st.back(); st.pop_back();
            for(int k=0;k<3;k++){ int y=g.adj[x][k]; if(y<0||acc[y]>=0.0) continue;
                int child = (g.nodes[y].parent==x)? y : x;
                acc[y]=acc[x]+edge_w(g.nodes[child],w); st.push_back(y); }
        }
        for(int j=0;j<n;j++) if(j!=s) D[s][j]+=acc[j];
    }
}

// ---------- RF scoring against a truth tree ----------
static void collect_splits(const GeneTree &g, vector<vector<uint64_t>> &out){
    int N=(int)g.nodes.size(); int n=g.n;
    vector<vector<uint64_t>> ls(N);
    for(int x=0;x<N;x++) ls[x].assign((n+63)/64,0);
    int root=-1; for(int x=0;x<N;x++) if(g.nodes[x].parent<0) root=x;
    vector<int> order; { vector<int> st={root}; while(!st.empty()){ int x=st.back(); st.pop_back(); order.push_back(x); for(int y:g.nodes[x].ch) st.push_back(y);} reverse(order.begin(),order.end()); }
    for(int x:order){
        if(g.nodes[x].ch.empty()){ ls[x][x>>6] |= (1ULL<<(x&63)); }
        else { for(int y:g.nodes[x].ch) for(size_t k=0;k<ls[x].size();k++) ls[x][k]|=ls[y][k]; }
    }
    for(int x:order){ if(x==root||g.nodes[x].ch.empty()) continue;
        vector<uint64_t> v=ls[x]; int cnt=0; for(auto w:v) cnt+=__builtin_popcountll(w);
        if(cnt<2||cnt>n-2) continue;
        if(v[0]&1){ vector<uint64_t> all((n+63)/64,~0ULL); if(n%64) all.back()=(1ULL<<(n%64))-1; for(size_t k=0;k<v.size();k++) v[k]=all[k]&~v[k]; }
        out.push_back(v);
    }
}
static int rf_missed(const vector<vector<uint64_t>> &truth, const vector<vector<uint64_t>> &pred){
    set<vector<uint64_t>> P(pred.begin(),pred.end());
    int miss=0; for(auto &t:truth) if(!P.count(t)) miss++;
    return miss;
}


// ---------------- BME-NNI hill climbing ----------------
// score(T) = sum_{i<j} 2^{-e_ij} D_ij  (balanced minimum evolution)
static double bme_score(Tree &t, const vector<vd> &D){
    int n=t.n, N=2*n-2;
    double tot=0;
    vector<int> par(N); tree_orient(t,par);
    // for each leaf, compute e_ij via dfs: e = number of internal nodes on path
    vector<int> st; vector<double> e(N);
    for(int s=0;s<n;s++){
        fill(e.begin(),e.end(),-1.0);
        st.clear(); st.push_back(s); e[s]=0;
        while(!st.empty()){ int x=st.back(); st.pop_back();
            for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||e[y]>=0) continue;
                e[y]=e[x]+(y>=n?1:0); st.push_back(y);} }
        for(int j=s+1;j<n;j++) tot+=pow(2.0,-e[j])*D[s][j];
    }
    return tot;
}

struct Side { vector<int> leaves; vector<double> alpha; };

static void collect_side(const Tree &t, int start, int blocked, Side &out){
    int n=t.n;
    vector<pair<int,int>> st; vector<int> depth;
    st.push_back({start,blocked}); depth.push_back(start>=n?1:0);
    while(!st.empty()){
        int x=st.back().first, par=st.back().second; int d=depth.back(); st.pop_back(); depth.pop_back();
        if(x<n){ out.leaves.push_back(x); out.alpha.push_back(pow(2.0,-d)); continue; }
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||y==par) continue;
            st.push_back({y,x}); depth.push_back(y>=n? d+1 : d); }
    }
}

static bool nni_round(Tree &t, const vector<vd> &D, vector<double> &tmp, int &nimp){
    int n=t.n; int N=2*n-2; nimp=0;
    bool any=false;
    for(int u=n;u<N;u++){
        for(int k=0;k<3;k++){
            int v=t.adj[u][k];
            if(v<n||v<u) continue;   // each internal edge once
            // neighbours
            int A=-1,B=-1,C=-1,Dd=-1;
            for(int q=0;q<3;q++){ int y=t.adj[u][q]; if(y==v) continue; if(A<0) A=y; else B=y; }
            for(int q=0;q<3;q++){ int y=t.adj[v][q]; if(y==u) continue; if(C<0) C=y; else Dd=y; }
            Side sA,sB,sC,sD;
            collect_side(t,A,u,sA); collect_side(t,B,u,sB); collect_side(t,C,v,sC); collect_side(t,Dd,v,sD);
            Side *S[4]={&sA,&sB,&sC,&sD};
            // v_X[j] = sum_{i in X} alpha_i D[i][j]
            vector<vd> vec(4, vd(n,0.0));
            for(int x=0;x<4;x++) for(size_t q=0;q<S[x]->leaves.size();q++){ int i=S[x]->leaves[q]; double a=S[x]->alpha[q]; const double *row=&D[i][0]; double *vr=&vec[x][0]; for(int j=0;j<n;j++) vr[j]+=a*row[j]; }
            double Sxy[4][4]={{0}};
            for(int x=0;x<4;x++) for(int y=0;y<4;y++){ if(x==y) continue; double s=0; for(size_t q=0;q<S[y]->leaves.size();q++) s+=S[y]->alpha[q]*vec[x][S[y]->leaves[q]]; Sxy[x][y]=s; }
            double dACBD = Sxy[0][2]+Sxy[1][3]-0.5*(Sxy[0][1]+Sxy[2][3]);
            double dADBC = Sxy[0][3]+Sxy[1][2]-0.5*(Sxy[0][1]+Sxy[2][3]);
            int best=0; double bestd=min(dACBD,dADBC);
            if(bestd<-1e-12){
                // apply swap
                if(dACBD<=dADBC){ // swap B and C
                    for(int q=0;q<3;q++) if(t.adj[u][q]==B) t.adj[u][q]=C;
                    for(int q=0;q<3;q++) if(t.adj[v][q]==C) t.adj[v][q]=B;
                    for(int q=0;q<3;q++) if(t.adj[B][q]==u) t.adj[B][q]=v;
                    for(int q=0;q<3;q++) if(t.adj[C][q]==v) t.adj[C][q]=u;
                } else { // swap B and D
                    for(int q=0;q<3;q++) if(t.adj[u][q]==B) t.adj[u][q]=Dd;
                    for(int q=0;q<3;q++) if(t.adj[v][q]==Dd) t.adj[v][q]=B;
                    for(int q=0;q<3;q++) if(t.adj[B][q]==u) t.adj[B][q]=v;
                    for(int q=0;q<3;q++) if(t.adj[Dd][q]==v) t.adj[Dd][q]=u;
                }
                any=true; nimp++;
            }
        }
    }
    return any;
}

static void bme_nni(Tree &t, const vector<vd> &D, int verbose=0){
    vector<double> tmp;
    if(verbose) fprintf(stderr,"BME start %.6f\n",bme_score(t,D));
    int tot=0;
    for(int round=0; round<50; round++){
        int nimp=0;
        if(!nni_round(t,D,tmp,nimp)) break;
        tot+=nimp;
    }
    if(verbose) fprintf(stderr,"BME end %.6f swaps %d\n",bme_score(t,D),tot);
}

// ---------------- quartet score ----------------
typedef array<uint64_t,4> BS;   // 256 bits
static inline int popc(const BS &a){ return __builtin_popcountll(a[0])+__builtin_popcountll(a[1])+__builtin_popcountll(a[2])+__builtin_popcountll(a[3]); }
static inline int popc_and(const BS &a,const BS &b){ return __builtin_popcountll(a[0]&b[0])+__builtin_popcountll(a[1]&b[1])+__builtin_popcountll(a[2]&b[2])+__builtin_popcountll(a[3]&b[3]); }

struct GEdge { BS x; double w; };
struct GeneQ { vector<GEdge> edges; };

// build weighted edge lists from gene trees
static void build_gene_edges(const vector<GeneTree> &gs, vector<GeneQ> &out, const WPar &wp){
    int n=gs[0].n; int W=(n+63)/64;
    out.assign(gs.size(), GeneQ());
    for(size_t g=0;g<gs.size();g++){
        const GeneTree &gt=gs[g]; int N=(int)gt.nodes.size();
        int root=-1; for(int x=0;x<N;x++) if(gt.nodes[x].parent<0) root=x;
        vector<int> order; { vector<int> st={root}; while(!st.empty()){ int x=st.back(); st.pop_back(); order.push_back(x); for(int y:gt.nodes[x].ch) st.push_back(y);} reverse(order.begin(),order.end()); }
        vector<BS> ls(N); for(int x=0;x<N;x++) ls[x].fill(0);
        for(int x:order){
            if(gt.nodes[x].ch.empty()){ ls[x][x>>6] |= (1ULL<<(x&63)); }
            else { for(int y:gt.nodes[x].ch) for(int k=0;k<4;k++) ls[x][k]|=ls[y][k]; }
        }
        for(int x:order){ if(x==root||gt.nodes[x].ch.empty()) continue;
            int c=popc(ls[x]); if(c<2||c>n-2) continue;
            double w=edge_w(gt.nodes[x],wp);
            if(w<=0) continue;
            GEdge e; e.x=ls[x]; e.w=w; out[g].edges.push_back(e);
        }
    }
}

// contribution of one species-tree edge with sides X1..X4 (resolution X1X2|X3X4)
static double qcontrib(const vector<GeneQ> &GQ, const BS &X1,const BS &X2,const BS &X3,const BS &X4){
    int s1=popc(X1),s2=popc(X2),s3=popc(X3),s4=popc(X4);
    double tot=0;
    for(const GeneQ &g:GQ){
        for(const GEdge &e:g.edges){
            int x1=popc_and(X1,e.x), x2=popc_and(X2,e.x), x3=popc_and(X3,e.x), x4=popc_and(X4,e.x);
            int y1=s1-x1,y2=s2-x2,y3=s3-x3,y4=s4-x4;
            tot += e.w*(double)(x1*x2*y3*y4 + y1*y2*x3*x4);
        }
    }
    return tot;
}

// collect leaf set of the component reachable from 'start' without crossing 'blocked'
static void collect_set(const Tree &t, int start, int blocked, BS &out){
    out.fill(0);
    vector<pair<int,int>> st; st.push_back({start,blocked});
    while(!st.empty()){
        int x=st.back().first, par=st.back().second; st.pop_back();
        if(x<t.n){ out[x>>6] |= (1ULL<<(x&63)); continue; }
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||y==par) continue; st.push_back({y,x}); }
    }
}

static double quartet_score(const Tree &t, const vector<GeneQ> &GQ){
    int n=t.n,N=2*n-2; double tot=0;
    for(int u=n;u<N;u++) for(int k=0;k<3;k++){
        int v=t.adj[u][k]; if(v<n||v<u) continue;
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t.adj[u][q]!=v) nb[c++]=t.adj[u][q];
        for(int q=0;q<3;q++) if(t.adj[v][q]!=u) nb[c++]=t.adj[v][q];
        BS X[4];
        collect_set(t,nb[0],u,X[0]); collect_set(t,nb[1],u,X[1]);
        collect_set(t,nb[2],v,X[2]); collect_set(t,nb[3],v,X[3]);
        tot+=qcontrib(GQ,X[0],X[1],X[2],X[3]);
    }
    return tot;
}

// convert a parsed tree (possibly with a degree-2 root) into an unrooted Tree
static Tree tree_from_genetree(const GeneTree &g){
    Tree t; int n=g.n; int N=(int)g.nodes.size();
    int root=-1; for(int x=0;x<N;x++) if(g.nodes[x].parent<0) root=x;
    t.n=n; t.adj.assign(2*n-2, array<int,3>{-1,-1,-1});
    // map internal ids to n..2n-3 ; if root is degree2 we must suppress it
    bool deg2 = (g.nodes[root].ch.size()==2);
    vector<int> map(N,-1); int nxt=n;
    for(int x=0;x<N;x++){ if(x<n) map[x]=x; else if(x==root&&deg2) map[x]=-1; else map[x]=nxt++; }
    if(nxt!=2*n-2){ fprintf(stderr,"internal count mismatch %d\n",nxt); exit(1); }
    auto add=[&](int a,int b){ int i=0; while(t.adj[map[a]][i]!=-1) i++; t.adj[map[a]][i]=map[b]; int j=0; while(t.adj[map[b]][j]!=-1) j++; t.adj[map[b]][j]=map[a]; };
    for(int x=0;x<N;x++){
        if(map[x]<0) continue;
        for(int y:g.nodes[x].ch){ if(map[y]>=0) add(x,y); }
    }
    if(deg2){ int c0=g.nodes[root].ch[0], c1=g.nodes[root].ch[1]; add(c0,c1); }
    t.root=n; // any internal node
    return t;
}

// ---------------- UPGMA (clock-like agglomerative clustering) ----------------
static Tree upgma(const vector<vd> &D){
    int n=(int)D.size();
    Tree t; t.n=n; t.adj.assign(2*n-2, array<int,3>{-1,-1,-1});
    vector<int> nodeOf(n); iota(nodeOf.begin(),nodeOf.end(),0);
    vector<vector<int>> members(n); for(int i=0;i<n;i++) members[i]={i};
    vector<char> active(n,1); vector<int> act(n); iota(act.begin(),act.end(),0);
    vector<vd> d=D;
    int nxt=n;
    while(act.size()>2){
        int m=act.size(); double best=1e300; int bi=-1,bj=-1;
        for(int i=0;i<m;i++) for(int j=i+1;j<m;j++){ double v=d[act[i]][act[j]]; if(v<best){best=v;bi=i;bj=j;} }
        int a=act[bi], b=act[bj];
        int nn=nxt++;
        int fa=0; while(t.adj[nodeOf[a]][fa]!=-1) fa++;
        int fb=0; while(t.adj[nodeOf[b]][fb]!=-1) fb++;
        t.adj[nodeOf[a]][fa]=nn; t.adj[nn][0]=nodeOf[a];
        t.adj[nodeOf[b]][fb]=nn; t.adj[nn][1]=nodeOf[b];
        int na=(int)members[a].size(), nb=(int)members[b].size();
        for(int k=0;k<m;k++){ if(k==bi||k==bj) continue; int c=act[k];
            double nd=(na*d[a][c]+nb*d[b][c])/(na+nb);
            d[a][c]=d[c][a]=nd; }
        members[a].insert(members[a].end(),members[b].begin(),members[b].end());
        nodeOf[a]=nn; active[b]=0;
        act.erase(act.begin()+bj);
    }
    if(act.size()==2){
        int u=act[0], v=act[1];
        int f=0; while(t.adj[nodeOf[u]][f]!=-1) f++;
        t.adj[nodeOf[u]][f]=nodeOf[v]; t.adj[nodeOf[v]][0]=nodeOf[u];
        // need a third slot: this creates a degree-2 node; instead connect via new internal node
        t.root=nodeOf[u];
    }
    return t;
}

// ---------------- OLS residual ----------------
static void side_mask(const Tree &t, int start, int blocked, vector<char> &mask){
    mask.assign(t.n,0);
    vector<pair<int,int>> st; st.push_back({start,blocked});
    while(!st.empty()){ int x=st.back().first, par=st.back().second; st.pop_back();
        if(x<t.n){ mask[x]=1; continue; }
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||y==par) continue; st.push_back({y,x}); } }
}
static double avg_dist(const vector<vd> &D, const vector<char> &A, const vector<char> &B){
    double s=0; long c=0;
    for(int i=0;i<(int)A.size();i++) if(A[i]){ const double *row=&D[i][0]; for(int j=0;j<(int)B.size();j++) if(B[j]){ s+=row[j]; c++; } }
    return c? s/c : 0.0;
}
// branch lengths by the average-distance (OLS) formulas, then sum of squared residuals
static double ols_residual(Tree &t, const vector<vd> &D){
    int n=t.n, N=2*n-2;
    vector<double> blen(N,0.0);
    for(int x=0;x<N;x++) for(int k=0;k<3;k++){
        int y=t.adj[x][k]; if(y<0||y<x) continue;
        if(x<n||y<n){
            int leaf = (x<n)? x : y; int inode = (x<n)? y : x;
            // three groups around inode: the two other neighbours and the rest
            int nb[2]; int c=0; for(int q=0;q<3;q++){ int z=t.adj[inode][q]; if(z>=0&&z!=leaf) nb[c++]=z; }
            vector<char> m[3]; side_mask(t,nb[0],inode,m[0]); side_mask(t,nb[1],inode,m[1]);
            m[2].assign(n,1); m[2][leaf]=0; for(int j=0;j<n;j++) if(m[0][j]||m[1][j]) m[2][j]=0;
            double dx=0; int c2=0; for(int j=0;j<n;j++) if(j!=leaf){ dx+=D[leaf][j]; c2++; }
            double d01=avg_dist(D,m[0],m[1]), d02=avg_dist(D,m[0],m[2]), d12=avg_dist(D,m[1],m[2]);
            blen[leaf]=dx/c2-0.5*(d01+d02+d12);
        } else {
            int nb1[2],nb2[2]; int c1=0,c2=0;
            for(int q=0;q<3;q++){ int z=t.adj[x][q]; if(z>=0&&z!=y) nb1[c1++]=z; }
            for(int q=0;q<3;q++){ int z=t.adj[y][q]; if(z>=0&&z!=x) nb2[c2++]=z; }
            vector<char> m[4];
            side_mask(t,nb1[0],x,m[0]); side_mask(t,nb1[1],x,m[1]);
            side_mask(t,nb2[0],y,m[2]); side_mask(t,nb2[1],y,m[3]);
            double d02=avg_dist(D,m[0],m[2]), d03=avg_dist(D,m[0],m[3]), d12=avg_dist(D,m[1],m[2]), d13=avg_dist(D,m[1],m[3]);
            double d01=avg_dist(D,m[0],m[1]), d23=avg_dist(D,m[2],m[3]);
            double b=0.25*(d02+d03+d12+d13)-0.5*(d01+d23);
            blen[y]=b;
        }
    }
    double rss=0;
    for(int s=0;s<n;s++){
        vector<double> dist(N,0.0); vector<char> vis(N,0); vector<int> st; st.push_back(s); dist[s]=0; vis[s]=1;
        while(!st.empty()){ int x=st.back(); st.pop_back();
            for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||vis[y]) continue; vis[y]=1; dist[y]=dist[x]+blen[y]; st.push_back(y);} }
        for(int j=s+1;j<n;j++){ double r=D[s][j]-dist[j]; rss+=r*r; }
    }
    return rss;
}

// ---------------- quartet-score NNI refinement ----------------
static bool sub_sides(const Tree &t, int x, int blocked, BS &s1, BS &s2){
    if(x<t.n) return false;
    int k1=-1,k2=-1;
    for(int q=0;q<3;q++){ int z=t.adj[x][q]; if(z==blocked||z<0) continue; if(k1<0) k1=z; else k2=z; }
    collect_set(t,k1,x,s1); collect_set(t,k2,x,s2);
    return true;
}
static inline BS bsu(const BS &a,const BS &b){ BS r; for(int k=0;k<4;k++) r[k]=a[k]|b[k]; return r; }

struct QRef {
    Tree *t; const vector<GeneQ> *GQ;
    map<pair<int,int>,double> cache;
    const set<vector<uint64_t>> *cand=nullptr;
    int minfreq=1;
    bool in_cand(const BS &x){
        if(!cand) return true;
        vector<uint64_t> v(x.begin(),x.end());
        // canonical: side not containing leaf 0
        if(v[0]&1){ vector<uint64_t> all(4,~0ULL); all[3]=(1ULL<<(250-192))-1; for(int k=0;k<4;k++) v[k]=all[k]&~v[k]; }
        return cand->count(v)>0;
    }
    static pair<int,int> key(int a,int b){ return a<b? make_pair(a,b): make_pair(b,a); }
    double edge_contrib(int u,int v){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        BS X[4];
        for(int q=0;q<4;q++) collect_set(*t,nb[q], q<2?u:v, X[q]);
        return qcontrib(*GQ,X[0],X[1],X[2],X[3]);
    }
    void init(){ int n=t->n,N=2*n-2; cache.clear();
        for(int u=n;u<N;u++) for(int k=0;k<3;k++){ int v=t->adj[u][k]; if(v<n||v<u) continue; cache[key(u,v)]=edge_contrib(u,v); } }
    double get(int a,int b){ if(a<t->n||b<t->n) return 0.0; auto it=cache.find(key(a,b)); if(it!=cache.end()) return it->second; double v=edge_contrib(a,b); cache[key(a,b)]=v; return v; }
    // delta for swapping side B (at u) with side Y (at v); Z is the other side at v
    double delta(int u,int v,int which){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        int A=nb[0],B=nb[1],Y=nb[2+(which==0?0:1)],Z=nb[2+(which==0?1:0)];
        BS SA,SB,SY,SZ; collect_set(*t,A,u,SA); collect_set(*t,B,u,SB); collect_set(*t,Y,v,SY); collect_set(*t,Z,v,SZ);
        double oldv=get(u,v)+get(u,A)+get(u,B)+get(v,Y)+get(v,Z);
        if(cand && !in_cand(bsu(SA,SY))) return -1e30;
        double newv=qcontrib(*GQ,SA,SY,SB,SZ);
        BS s1,s2;
        if(sub_sides(*t,A,u,s1,s2)) newv+=qcontrib(*GQ,s1,s2,SY,bsu(SB,SZ));
        if(sub_sides(*t,B,u,s1,s2)) newv+=qcontrib(*GQ,s1,s2,SZ,bsu(SA,SY));
        if(sub_sides(*t,Y,v,s1,s2)) newv+=qcontrib(*GQ,s1,s2,SA,bsu(SB,SZ));
        if(sub_sides(*t,Z,v,s1,s2)) newv+=qcontrib(*GQ,s1,s2,SB,bsu(SA,SY));
        return newv-oldv;
    }
    void apply(int u,int v,int which){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        int B=nb[1],Y=nb[2+(which==0?0:1)];
        for(int q=0;q<3;q++) if(t->adj[u][q]==B) t->adj[u][q]=Y;
        for(int q=0;q<3;q++) if(t->adj[v][q]==Y) t->adj[v][q]=B;
        for(int q=0;q<3;q++) if(t->adj[B][q]==u) t->adj[B][q]=v;
        for(int q=0;q<3;q++) if(t->adj[Y][q]==v) t->adj[Y][q]=u;
        // invalidate the affected edges
        int aff[5]={v,nb[0],B,Y,nb[2+(which==0?1:0)]};
        for(int x:aff){ cache.erase(key(u,x)); cache.erase(key(v,x)); }
        // note: for leaf neighbours the key (u,leaf) is not in the cache (no contribution); recompute lazily
    }
    int run(int verbose, double maxnq=0){
        init(); int n=t->n,N=2*n-2; int rounds=0,swaps=0;
        while(rounds<60){
            int imp=0; rounds++;
            for(int u=n;u<N;u++) for(int k=0;k<3;k++){
                int v=t->adj[u][k]; if(v<n||v<u) continue;
                if(maxnq>0){
                    int nb[4]; int c=0;
                    for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
                    for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
                    double nq=1; for(int q=0;q<4;q++){ BS X; collect_set(*t,nb[q],q<2?u:v,X); nq*=popc(X); }
                    if(nq>maxnq) continue;
                }
                double d0=delta(u,v,0), d1=delta(u,v,1);
                if(max(d0,d1)>1e-9){ apply(u,v,d0>=d1?0:1); imp++; swaps++; }
            }
            if(!imp) break;
        }
        if(verbose) fprintf(stderr,"quartet refinement: %d swaps, cache score %.0f\n",swaps,total());
        return swaps;
    }
    double total() const { double s=0; for(auto &kv:cache) s+=kv.second; return s; }
};


// ---------------- distance-quartet score ----------------
// For each internal edge with sides A,B,C,D: count quartets (a,b,c,d) with D_ab+D_cd < min(D_ac+D_bd, D_ad+D_bc)
static double dq_score(const Tree &t, const vector<vd> &D, int K, unsigned seed){
    int n=t.n,N=2*n-2; mt19937 rng(seed);
    double tot=0, totq=0;
    for(int u=n;u<N;u++) for(int k=0;k<3;k++){
        int v=t.adj[u][k]; if(v<n||v<u) continue;
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t.adj[u][q]!=v) nb[c++]=t.adj[u][q];
        for(int q=0;q<3;q++) if(t.adj[v][q]!=u) nb[c++]=t.adj[v][q];
        vector<int> L[4];
        if(c!=4||nb[0]<0||nb[1]<0||nb[2]<0||nb[3]<0){ fprintf(stderr,"BAD c=%d u=%d v=%d adj u %d %d %d adj v %d %d %d\n",c,u,v,t.adj[u][0],t.adj[u][1],t.adj[u][2],t.adj[v][0],t.adj[v][1],t.adj[v][2]); exit(1); }
        for(int q=0;q<4;q++){ BS X; collect_set(t,nb[q],q<2?u:v,X); for(int i=0;i<n;i++) if(X[i>>6]>>(i&63)&1) L[q].push_back(i); }
        double nq=(double)L[0].size()*L[1].size()*L[2].size()*L[3].size();
        if(nq<=0) continue;
        int ns=min((double)K,nq); double good=0;
        for(int r=0;r<ns;r++){
            int a=L[0][rng()%L[0].size()],b=L[1][rng()%L[1].size()],cc=L[2][rng()%L[2].size()],d=L[3][rng()%L[3].size()];
            double s1=D[a][b]+D[cc][d], s2=D[a][cc]+D[b][d], s3=D[a][d]+D[b][cc];
            if(s1<s2&&s1<s3) good++;
        }
        tot+=good/ns*nq; totq+=nq;
    }
    return tot/totq;
}

// ---------------- distance-quartet NNI refinement ----------------
static void collect_leaves(const Tree &t, int start, int blocked, vector<int> &out){
    out.clear();
    vector<pair<int,int>> st; st.push_back({start,blocked});
    while(!st.empty()){ int x=st.back().first, par=st.back().second; st.pop_back();
        if(x<t.n){ out.push_back(x); continue; }
        for(int k=0;k<3;k++){ int y=t.adj[x][k]; if(y<0||y==par) continue; st.push_back({y,x}); } }
}
static double g_nq=0;
static double dq_contrib(const vector<vd> &D, const vector<int> &A,const vector<int> &B,const vector<int> &C,const vector<int> &E, int K, mt19937 &rng){
    g_nq=0;
    if(A.empty()||B.empty()||C.empty()||E.empty()) return 0.0;
    double nq=(double)A.size()*B.size()*C.size()*E.size();
    g_nq=nq;
    int ns=(int)min((double)K,nq);
    if(ns<=0) return 0.0;
    int good=0;
    for(int r=0;r<ns;r++){
        int a=A[rng()%A.size()],b=B[rng()%B.size()],c=C[rng()%C.size()],d=E[rng()%E.size()];
        double s1=D[a][b]+D[c][d], s2=D[a][c]+D[b][d], s3=D[a][d]+D[b][c];
        if(s1<s2&&s1<s3) good++;
    }
    return (double)good/ns*nq;
}
struct DQRef {
    Tree *t; const vector<vd> *D; int K; mt19937 rng;
    map<pair<int,int>,double> cache;
    static pair<int,int> key(int a,int b){ return a<b? make_pair(a,b): make_pair(b,a); }
    double edge_contrib(int u,int v){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        vector<int> X[4];
        for(int q=0;q<4;q++) collect_leaves(*t,nb[q], q<2?u:v, X[q]);
        return dq_contrib(*D,X[0],X[1],X[2],X[3],K,rng);
    }
    double get(int a,int b){ if(a<t->n||b<t->n) return 0.0; auto it=cache.find(key(a,b)); if(it!=cache.end()) return it->second; double v=edge_contrib(a,b); cache[key(a,b)]=v; return v; }
    void init(){ int n=t->n,N=2*n-2; cache.clear();
        for(int u=n;u<N;u++) for(int k=0;k<3;k++){ int v=t->adj[u][k]; if(v<n||v<u) continue; cache[key(u,v)]=edge_contrib(u,v); } }
    double delta(int u,int v,int which,double *se_out){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        int A=nb[0],B=nb[1],Y=nb[2+(which==0?0:1)],Z=nb[2+(which==0?1:0)];
        double oldv=get(u,v)+get(u,A)+get(u,B)+get(v,Y)+get(v,Z);
        double sq=0; // sum of nq^2 for the old contributions (approximate: use the cached values' nq unknown -> recompute)
        vector<int> SA,SB,SY,SZ; collect_leaves(*t,A,u,SA); collect_leaves(*t,B,u,SB); collect_leaves(*t,Y,v,SY); collect_leaves(*t,Z,v,SZ);
        vector<int> BY(SB),BZ(SB),AY(SA),AZ(SA);
        BY.insert(BY.end(),SZ.begin(),SZ.end()); // B+Z
        BZ.insert(BZ.end(),SY.begin(),SY.end()); // B+Y  (unused)
        AY.insert(AY.end(),SY.begin(),SY.end()); // A+Y
        AZ.insert(AZ.end(),SZ.begin(),SZ.end()); // A+Z
        double newv=dq_contrib(*D,SA,SY,SB,SZ,K,rng); sq+=g_nq*g_nq;
        vector<int> s1,s2;
        auto sub=[&](int x,int blocked, vector<int> &p1, vector<int> &p2)->bool{
            if(x<t->n) return false;
            int k1=-1,k2=-1;
            for(int q=0;q<3;q++){ int z=t->adj[x][q]; if(z==blocked||z<0) continue; if(k1<0) k1=z; else k2=z; }
            collect_leaves(*t,k1,x,p1); collect_leaves(*t,k2,x,p2); return true; };
        if(sub(A,u,s1,s2)){ newv+=dq_contrib(*D,s1,s2,SY,BY,K,rng); sq+=g_nq*g_nq; }
        if(sub(B,u,s1,s2)){ newv+=dq_contrib(*D,s1,s2,SZ,AY,K,rng); sq+=g_nq*g_nq; }
        if(sub(Y,v,s1,s2)){ newv+=dq_contrib(*D,s1,s2,SA,BY,K,rng); sq+=g_nq*g_nq; }
        if(sub(Z,v,s1,s2)){ newv+=dq_contrib(*D,s1,s2,SB,AY,K,rng); sq+=g_nq*g_nq; }
        // old contributions' nq: approximate with the same sizes (they are the same quartets redistributed)
        if(se_out) *se_out = 0.5/sqrt((double)K)*sqrt(2.0*sq);
        return newv-oldv;
    }
    void apply(int u,int v,int which){
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t->adj[u][q]!=v) nb[c++]=t->adj[u][q];
        for(int q=0;q<3;q++) if(t->adj[v][q]!=u) nb[c++]=t->adj[v][q];
        int B=nb[1],Y=nb[2+(which==0?0:1)];
        for(int q=0;q<3;q++) if(t->adj[u][q]==B) t->adj[u][q]=Y;
        for(int q=0;q<3;q++) if(t->adj[v][q]==Y) t->adj[v][q]=B;
        for(int q=0;q<3;q++) if(t->adj[B][q]==u) t->adj[B][q]=v;
        for(int q=0;q<3;q++) if(t->adj[Y][q]==v) t->adj[Y][q]=u;
        int aff[5]={v,nb[0],B,Y,nb[2+(which==0?1:0)]};
        for(int x:aff){ cache.erase(key(u,x)); cache.erase(key(v,x)); }
    }
    int run(int verbose, double thr, double zthr){
        init(); int n=t->n,N=2*n-2; int rounds=0,swaps=0;
        while(rounds<40){
            int imp=0; rounds++;
            for(int u=n;u<N;u++) for(int k=0;k<3;k++){
                int v=t->adj[u][k]; if(v<n||v<u) continue;
                double s0=0,s1=0; double d0=delta(u,v,0,&s0), d1=delta(u,v,1,&s1);
                double best=max(d0-s0*zthr,d1-s1*zthr);
                if(best>thr){ apply(u,v,(d0-s0*zthr)>=(d1-s1*zthr)?0:1); imp++; swaps++; }
            }
            if(!imp) break;
        }
        if(verbose){ double s=0; for(auto &kv:cache) s+=kv.second; fprintf(stderr,"dq refinement: %d swaps score %.0f\n",swaps,s); }
        return swaps;
    }
};

// ---------------- BIONJ ----------------
// vpower: variance model v_ij = d_ij^vpower
static Tree bionj(const vector<vd> &D, double vpower){
    int n=(int)D.size();
    vector<vd> d=D, v(n, vd(n,0.0));
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) v[i][j]=pow(max(d[i][j],1e-9),vpower);
    vector<int> active(n); iota(active.begin(),active.end(),0);
    Tree t; t.n=n; t.adj.assign(2*n-2, array<int,3>{-1,-1,-1});
    vector<int> nodeOf(n); iota(nodeOf.begin(),nodeOf.end(),0);
    int nextNode=n;
    while((int)active.size()>3){
        int m=(int)active.size();
        vd r(m,0.0);
        for(int i=0;i<m;i++){ double s=0; for(int j=0;j<m;j++) if(i!=j) s+=d[active[i]][active[j]]; r[i]=s; }
        double best=1e300; int bi=-1,bj=-1;
        for(int i=0;i<m;i++) for(int j=i+1;j<m;j++){
            double q=(m-2)*d[active[i]][active[j]]-r[i]-r[j];
            if(q<best){best=q;bi=i;bj=j;}
        }
        if(bi<0||bj<0){ bi=0; bj=1; }
        int a=active[bi], b=active[bj];
        double dab=d[a][b];
        int nn=nextNode++;
        int fa=0; while(t.adj[nodeOf[a]][fa]!=-1) fa++;
        int fb=0; while(t.adj[nodeOf[b]][fb]!=-1) fb++;
        t.adj[nodeOf[a]][fa]=nn; t.adj[nn][0]=nodeOf[a];
        t.adj[nodeOf[b]][fb]=nn; t.adj[nn][1]=nodeOf[b];
        // lambda from variances
        double num=0, den=0;
        for(int k=0;k<m;k++){ if(k==bi||k==bj) continue; int c=active[k];
            num+=v[a][c]-v[b][c]; den+=v[a][c]+v[b][c]; }
        double lam = (den>0)? 0.5+num/(2.0*den) : 0.5;
        lam = min(1.0,max(0.0,lam));
        for(int k=0;k<m;k++){ if(k==bi||k==bj) continue; int c=active[k];
            double nd=lam*(d[a][c]-0.5*dab)+(1.0-lam)*(d[b][c]-0.5*dab);
            double nv=lam*v[a][c]+(1.0-lam)*v[b][c]-lam*(1.0-lam)*v[a][b];
            d[a][c]=d[c][a]=nd; v[a][c]=v[c][a]=max(nv,1e-9);
        }
        nodeOf[a]=nn;
        active.erase(active.begin()+bj);
    }
    if(active.size()==3){
        int nn=nextNode++;
        for(int k=0;k<3;k++){ int u=active[k]; int f=0; while(t.adj[nodeOf[u]][f]!=-1) f++; t.adj[nodeOf[u]][f]=nn; t.adj[nn][k]=nodeOf[u]; }
        t.root=nn;
    }
    return t;
}

// ---------------- split-based tree construction ----------------
static inline BS bs_and(const BS &a,const BS &b){ BS r; for(int k=0;k<4;k++) r[k]=a[k]&b[k]; return r; }
static inline bool bs_empty(const BS &a){ return (a[0]|a[1]|a[2]|a[3])==0; }
static inline bool bs_disjoint(const BS &a,const BS &b){ return bs_empty(bs_and(a,b)); }
static inline bool bs_subset(const BS &a,const BS &b){ BS d=bs_and(a,b); for(int k=0;k<4;k++) if(d[k]!=a[k]) return false; return true; }

struct Clade { BS set; int parent=-1; vector<int> kids; };

// build a tree from a list of compatible splits (each: the side not containing leaf 0), sorted by descending size
static Tree tree_from_splits(const vector<BS> &splits, int n){
    // clades: index 0 = root (all leaves)
    vector<Clade> cl(n+1);
    BS all; all.fill(0);
    for(int i=0;i<n;i++){ all[i>>6]|=(1ULL<<(i&63)); }
    cl[0].set=all;
    vector<int> order; // split indices sorted by size desc
    for(size_t i=0;i<splits.size();i++){ int c=popc(splits[i]); if(c<2||c>n-2) continue; cl[1+order.size()].set=splits[i]; order.push_back(1+order.size()); }
    // parent assignment: for each clade (in order of descending size), the parent is the smallest clade containing it
    // process from the smallest to the largest: parent = the clade with the minimal size among those containing it
    for(size_t i=0;i<order.size();i++){
        int c=order[i];
        int best=0; int bestsz=n+1;
        for(size_t j=0;j<i;j++){ int p=order[j]; if(bs_subset(cl[c].set,cl[p].set)){ int sz=popc(cl[p].set); if(sz<bestsz){ bestsz=sz; best=p; } } }
        cl[c].parent=best; cl[best].kids.push_back(c);
    }
    // build node ids: leaves 0..n-1, clades n..
    Tree t; t.n=n; t.adj.assign(2*n-2, array<int,3>{-1,-1,-1});
    int nn=n; // next node id
    vector<int> nodeOf(cl.size(),-1);
    nodeOf[0]=nn++;
    for(size_t i=0;i<order.size();i++) nodeOf[order[i]]=nn++;
    if(nn!=2*n-2) { t.root=-1; return t; }
    auto link=[&](int a,int b){ int i=0; while(t.adj[a][i]!=-1) i++; t.adj[a][i]=b; int j=0; while(t.adj[b][j]!=-1) j++; t.adj[b][j]=a; };
    // for each clade, connect to the leaves in its set not covered by its kids
    for(size_t ci=0;ci<cl.size();ci++){
        if(nodeOf[ci]<0) continue;
        BS covered; covered.fill(0);
        for(int k:cl[ci].kids) for(int w=0;w<4;w++) covered[w]|=cl[k].set[w];
        for(int i=0;i<n;i++){ if(((cl[ci].set[i>>6]>>(i&63))&1) && !((covered[i>>6]>>(i&63))&1)) link(nodeOf[ci],i); }
        for(int k:cl[ci].kids) link(nodeOf[ci],nodeOf[k]);
    }
    t.root=nodeOf[0];
    return t;
}

static void tree_splits(const Tree &t, vector<BS> &out){
    int n=t.n,N=2*n-2;
    for(int u=n;u<N;u++) for(int k=0;k<3;k++){
        int v=t.adj[u][k]; if(v<n||v<u) continue;
        int nb[4]; int c=0;
        for(int q=0;q<3;q++) if(t.adj[u][q]!=v) nb[c++]=t.adj[u][q];
        for(int q=0;q<3;q++) if(t.adj[v][q]!=u) nb[c++]=t.adj[v][q];
        BS X; collect_set(t,nb[0],u,X);
        // canonical: side not containing leaf 0
        if(X[0]&1){ BS all; all.fill(~0ULL); all[3]=(n%64)?((1ULL<<(n%64))-1):~0ULL; if(n%64==0) all[3]=~0ULL; for(int w=0;w<4;w++) X[w]=all[w]&~X[w]; }
        out.push_back(X);
    }
}
int main(int argc,char**argv){
    if(argc<3){ fprintf(stderr,"usage: st IN OUT [opts]\n"); return 1; }
    string truth; int agg=0; double wint=0.0; double minsupp=-1, minlen=0; int verbose=0;
    int donme=0; int combfirst=0; double gpow=1.0; int bagB=0; double bagnoise=0.05; unsigned bagseed=1; double sdgamma=0, sdtau=1.0; double qmaxnq=0; double gqdrop=0; string multi; double mean0=1.0; int qcand=0; int bionjmode=0; double bionjv=1.0; int dqref=0, dqk=2000; double dqthr=0, dqz=3.0; int qref=0; double aggl=4, aggh=8; string dumpD; int upmode=0; double aggf=1.0; int qmode=0, qkind=0; double qp1=0,qp2=0; int wk1=1, wk2=0; double wp1=0,wp2=0,wp3=0,wp4=0;
    for(int i=3;i<argc;i++){
        string a=argv[i];
        if(a=="-s") minsupp=atof(argv[++i]);
        else if(a=="-l") minlen=atof(argv[++i]);
        else if(a=="-t") truth=argv[++i];
        else if(a=="-a") agg=atoi(argv[++i]);
        else if(a=="-w") wint=atof(argv[++i]);
        else if(a=="-v") verbose=1;
        else if(a=="-nme") donme=1;
        else if(a=="-f") aggf=atof(argv[++i]);
        else if(a=="-lo") aggl=atof(argv[++i]); else if(a=="-hi") aggh=atof(argv[++i]);
        else if(a=="-up") upmode=1;
        else if(a=="-m") multi=argv[++i];
        else if(a=="-gq") gqdrop=atof(argv[++i]);
        else if(a=="-qmaxnq") qmaxnq=atof(argv[++i]);
        else if(a=="-gp") gpow=atof(argv[++i]);
        else if(a=="-cf") combfirst=1;
        else if(a=="-bag") bagB=atoi(argv[++i]); else if(a=="-bagn") bagnoise=atof(argv[++i]); else if(a=="-bags") bagseed=atoi(argv[++i]);
        else if(a=="-sdg") sdgamma=atof(argv[++i]); else if(a=="-sdt") sdtau=atof(argv[++i]);
        else if(a=="-bionj") bionjmode=1; else if(a=="-bionjv") bionjv=atof(argv[++i]);
        else if(a=="-dump") dumpD=argv[++i];
        else if(a=="-dq") dqref=1; else if(a=="-dqk") dqk=atoi(argv[++i]); else if(a=="-dqthr") dqthr=atof(argv[++i]);
        else if(a=="-qcand") qcand=1;
        else if(a=="-q") qmode=1; else if(a=="-qref") qref=1; else if(a=="-qk") qkind=atoi(argv[++i]); else if(a=="-qp1") qp1=atof(argv[++i]); else if(a=="-qp2") qp2=atof(argv[++i]);
        else if(a=="-k1") wk1=atoi(argv[++i]); else if(a=="-p1") wp1=atof(argv[++i]); else if(a=="-p2") wp2=atof(argv[++i]);
        else if(a=="-k2") wk2=atoi(argv[++i]); else if(a=="-p3") wp3=atof(argv[++i]); else if(a=="-p4") wp4=atof(argv[++i]);
    }
    ifstream in(argv[1]); string line; vector<string> lines;
    while(getline(in,line)){ if(line.find_first_not_of(" \t\r\n")==string::npos) continue; lines.push_back(line); }
    unordered_map<string,int> idx;
    GeneTree g0; { bool got=false; for(size_t li=0; li<lines.size() && !got; li++){ idx.clear(); bool ok=true; try { g0=parse_tree(lines[li], idx, -1, &ok); } catch(exception &e){ ok=false; } if(ok && !idx.empty()) got=true; } if(!got){ fprintf(stderr,"no parsable gene tree\n"); return 1; } }
    int n=(int)idx.size();
    vector<string> labs; for(auto &kv:idx) labs.push_back(kv.first);
    bool allnum=true; for(auto &s:labs){ char*e; strtol(s.c_str(),&e,10); if(*e){allnum=false;break;} }
    if(allnum) sort(labs.begin(),labs.end(),[](const string&a,const string&b){return atol(a.c_str())<atol(b.c_str());});
    else sort(labs.begin(),labs.end());
    idx.clear(); for(int i=0;i<n;i++) idx[labs[i]]=i;
    vector<GeneTree> gs; gs.reserve(lines.size());
    for(auto &l:lines){ bool ok=true; GeneTree g=parse_tree(l, idx, n, &ok); if(ok) gs.push_back(g); else fprintf(stderr,"warning: skipping malformed gene tree\n"); }
    if(gs.empty()){ fprintf(stderr,"no usable gene trees\n"); return 1; }
    int G=(int)gs.size();
    // per-gene distance matrices
    // --- distance matrix computation ---
    // specs: "kind,p1,p2,agg,weight;..." ; if empty use the legacy single-matrix options
    struct Spec { WPar w; int agg; double wt; double pw=1.0; };
    vector<Spec> specs;
    if(!multi.empty()){
        size_t pos=0;
        while(pos<multi.size()){
            size_t e=multi.find(';',pos); if(e==string::npos) e=multi.size();
            string tk=multi.substr(pos,e-pos); pos=e+1;
            vector<string> f; size_t q=0; while(q<=tk.size()){ size_t e2=tk.find(',',q); if(e2==string::npos) e2=tk.size(); f.push_back(tk.substr(q,e2-q)); q=e2+1; if(e2==tk.size()) break; }
            Spec sp; sp.w.kind=atoi(f[0].c_str()); sp.w.p1=f.size()>1?atof(f[1].c_str()):0; sp.w.p2=f.size()>2?atof(f[2].c_str()):0;
            sp.agg=f.size()>3?atoi(f[3].c_str()):0; sp.wt=f.size()>4?atof(f[4].c_str()):1.0; sp.pw=f.size()>5?atof(f[5].c_str()):1.0;
            specs.push_back(sp);
        }
    } else {
        Spec a; a.w.kind=wk1; a.w.p1=wp1; a.w.p2=wp2; a.agg=agg; a.wt=1.0-wint; specs.push_back(a);
        if(wint>0){ Spec b; b.w.kind=wk2; b.w.p1=wp3; b.w.p2=wp4; b.agg=agg; b.wt=wint; specs.push_back(b); }
    }
    // optional gene filtering by quality (mean support of internal edges)
    vector<int> gsel(G); iota(gsel.begin(),gsel.end(),0);
    if(gqdrop>0){
        vector<pair<double,int>> q(G);
        for(int g=0;g<G;g++){ double s=0; int c=0; for(auto &nd:gs[g].nodes){ if(nd.supp>=0){ s+=nd.supp; c++; } } q[g]={c? s/c : 1.0, g}; }
        sort(q.begin(),q.end());
        int keep=max(5,(int)round((1.0-gqdrop)*G));
        gsel.clear(); for(int i=G-keep;i<G;i++) gsel.push_back(q[i].second);
    }
    int Geff=(int)gsel.size();
    vector<vd> D(n, vd(n,0.0));
    if(combfirst){
        // combine the per-gene distances first, then aggregate across genes
        int npair=n*(n-1)/2;
        vector<vector<float>> PGm(specs.size());
        vector<double> meanm(specs.size(),0.0);
        for(size_t si=0;si<specs.size();si++){
            const Spec &sp=specs[si];
            PGm[si].assign((size_t)npair*Geff,0.0f);
            vector<vector<vd>> PM(Geff, vector<vd>(n, vd(n,0.0)));
            for(int gi=0;gi<Geff;gi++){ gene_dist(gs[gsel[gi]],PM[gi],sp.w); }
            long idx=0; double sum=0;
            for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
                double v=0;
                for(int gi=0;gi<Geff;gi++){ float x=(float)PM[gi][i][j]; PGm[si][idx*Geff+gi]=x; v+=x; }
                sum+=v/Geff; idx++;
            }
            meanm[si]=sum/npair;
        }
        double mean0c=meanm[0];
        long idx=0;
        for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
            vector<double> a(Geff,0.0);
            for(size_t si=0;si<specs.size();si++){
                double sc=mean0c/meanm[si], wt=specs[si].wt;
                for(int gi=0;gi<Geff;gi++) a[gi]+=wt*sc*PGm[si][idx*Geff+gi];
            }
            sort(a.begin(),a.end());
            int hi=max(1,(int)round(0.5*Geff)); double va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi;
            D[i][j]=D[j][i]=va; idx++;
        }
        double wsumc=0; for(auto &sp:specs) wsumc+=sp.wt;
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) D[i][j]/=wsumc;
        specs.clear();
    }
    double wsum=0;
    for(size_t si=0;si<specs.size();si++){
        const Spec &sp=specs[si];
        vector<vector<vd>> PM(Geff);
        if(sp.w.kind==100){
            // sister-frequency matrix: fraction of genes in which i and j are adjacent leaves
            for(int gi=0;gi<Geff;gi++){
                PM[gi].assign(n,vd(n,0.0));
                const GeneTree &gt=gs[gsel[gi]]; int N=(int)gt.nodes.size();
                for(int x=0;x<N;x++){
                    if(gt.nodes[x].ch.size()!=2) continue;
                    int a=gt.nodes[x].ch[0], b=gt.nodes[x].ch[1];
                    if(a<n&&b<n){ PM[gi][a][b]+=1.0; PM[gi][b][a]+=1.0; }
                }
            }
        } else
        for(int gi=0;gi<Geff;gi++){ PM[gi].assign(n,vd(n,0.0)); gene_dist(gs[gsel[gi]],PM[gi],sp.w); }
        vector<vd> M(n, vd(n,0.0));
        int G=Geff;
        for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
            vector<double> a(G); for(int g=0;g<G;g++) a[g]=PM[g][i][j];
            sort(a.begin(),a.end());
            double va;
            if(sp.agg==0){ va=0; for(double x:a) va+=x; va/=G; }
            else if(sp.agg==1){ va=a[G/2]; }
            else if(sp.agg==14){ double tau=aggf; if(tau<=0) tau=1.0; double mn=a[0]; double acc=0; for(int g=0;g<G;g++) acc+=exp(-(a[g]-mn)/tau); va=mn-tau*log(acc/G); }
            else if(sp.agg==12){ double tau=aggf; if(tau<=0) tau=1.0; double mn=a[0]; va=0; double sw=0; for(int g=0;g<G;g++){ double w=exp(-(a[g]-mn)/tau); va+=w*a[g]; sw+=w; } va/=sw; }
            else if(sp.agg==13){ int k1=max(1,(int)round(0.25*G)); double l25=0,mm=0; for(int g=0;g<k1;g++) l25+=a[g]; l25/=k1; for(int g=0;g<G;g++) mm+=a[g]; mm/=G;
                double alpha=clampd((aggh-l25)/(aggh-aggl),0.0,1.0); va=alpha*l25+(1-alpha)*mm; }
            else if(sp.agg==20){ double fq=aggf; if(fq<=0) fq=0.5; int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            else if(sp.agg>=7){ double f=0.5; if(sp.agg==8) f=0.4; else if(sp.agg==9) f=0.6; else if(sp.agg==10) f=0.3; else if(sp.agg==11) f=0.7;
                int k=max(1,(int)ceil(f*G)); int blo=0; double bw=1e300;
                for(int lo=0;lo+k<=G;lo++){ double w=a[lo+k-1]-a[lo]; if(w<bw){bw=w;blo=lo;} }
                va=0; for(int g=blo;g<blo+k;g++) va+=a[g]; va/=k; }
            else if(sp.agg==20){ double fq=aggf; if(fq<=0) fq=0.5; int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            else { double fq=0.25*(sp.agg-2); int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            M[i][j]=M[j][i]=va;
        }
        if(sp.pw!=1.0){ for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) M[i][j]=pow(M[i][j],sp.pw); }
        double mean=0; int cnt=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ mean+=M[i][j]; cnt++; }
        mean/=cnt;
        double sc = (si==0)? 1.0 : mean0/mean;   // scale to the first matrix
        if(si==0) mean0=mean;
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) D[i][j]+=sp.wt*sc*M[i][j];
        wsum+=sp.wt;
    }
    if(wsum>0) for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) D[i][j]/=wsum;
    if(sdgamma!=0.0 && specs.size()>=2){
        // recompute: base = weighted average of all but the last spec ; last spec scaled by (1+gamma*exp(-base/tau))
        // (approximation: D currently contains all; rebuild from scratch)
        vector<vd> B(n, vd(n,0.0)); double bw=0;
        for(size_t si=0;si+1<specs.size();si++){
            const Spec &sp=specs[si];
            vector<vector<vd>> PM(Geff);
            for(int gi=0;gi<Geff;gi++){ PM[gi].assign(n,vd(n,0.0)); gene_dist(gs[gsel[gi]],PM[gi],sp.w); }
            vector<vd> M(n, vd(n,0.0)); int G=Geff;
            for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
                vector<double> a(G); for(int g=0;g<G;g++) a[g]=PM[g][i][j];
                sort(a.begin(),a.end());
                double va;
                if(sp.agg==0){ va=0; for(double x:a) va+=x; va/=G; }
                else if(sp.agg==1){ va=a[G/2]; }
                else if(sp.agg==20){ double fq=aggf; if(fq<=0) fq=0.5; int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            else { double fq=0.25*(sp.agg-2); int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
                M[i][j]=M[j][i]=va;
            }
            if(sp.pw!=1.0){ for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) M[i][j]=pow(M[i][j],sp.pw); }
            double mean=0; int cnt=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ mean+=M[i][j]; cnt++; } mean/=cnt;
            double sc=mean0/mean;
            for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) B[i][j]+=sp.wt*sc*M[i][j];
            bw+=sp.wt;
        }
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) B[i][j]/=bw;
        // last spec matrix
        const Spec &sp=specs.back();
        vector<vector<vd>> PM(Geff);
        for(int gi=0;gi<Geff;gi++){ PM[gi].assign(n,vd(n,0.0)); gene_dist(gs[gsel[gi]],PM[gi],sp.w); }
        vector<vd> M(n, vd(n,0.0)); int G=Geff;
        for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){
            vector<double> a(G); for(int g=0;g<G;g++) a[g]=PM[g][i][j];
            sort(a.begin(),a.end());
            double va;
            if(sp.agg==0){ va=0; for(double x:a) va+=x; va/=G; }
            else if(sp.agg==1){ va=a[G/2]; }
            else if(sp.agg==20){ double fq=aggf; if(fq<=0) fq=0.5; int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            else { double fq=0.25*(sp.agg-2); int hi=max(1,(int)round(fq*G)); va=0; for(int g=0;g<hi;g++) va+=a[g]; va/=hi; }
            M[i][j]=M[j][i]=va;
        }
        if(sp.pw!=1.0){ for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) M[i][j]=pow(M[i][j],sp.pw); }
        double mean=0; int cnt=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ mean+=M[i][j]; cnt++; } mean/=cnt;
        double sc=mean0/mean;
        double wsum2=bw+sp.wt;
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j){
            double f=1.0+sdgamma*exp(-B[i][j]/sdtau);
            D[i][j]=(B[i][j]*bw+sp.wt*sc*M[i][j]*f)/wsum2;
        }
    }
    if(gpow!=1.0){ for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(i!=j) D[i][j]=pow(D[i][j],gpow); }
    if(!dumpD.empty()){ ofstream dd(dumpD); for(int i=0;i<n;i++){ for(int j=0;j<n;j++) dd<<D[i][j]<<" "; dd<<endl; } dd.close(); }
    Tree t;
    if(upmode) t=upgma(D); else if(bionjmode) t=bionj(D,bionjv); else t=neighbor_joining(D);
    { int N=2*n-2; for(int x=n;x<N;x++){ int c=0; for(int k=0;k<3;k++) if(t.adj[x][k]>=0) c++; if(c!=3) fprintf(stderr,"warning: internal node %d has degree %d\n",x,c); } }
    if(donme) bme_nni(t,D,verbose);
    if(qref){
        vector<GeneQ> GQ; WPar wp; wp.kind=qkind; wp.p1=qp1; wp.p2=qp2;
        build_gene_edges(gs,GQ,wp);
        if(verbose) fprintf(stderr,"score before %.0f\n",quartet_score(t,GQ));
        QRef q; q.t=&t; q.GQ=&GQ;
        set<vector<uint64_t>> cs;
        if(qcand){
            for(size_t g=0;g<gs.size();g++){
                int N=(int)gs[g].nodes.size(); int n=gs[g].n;
                int root=-1; for(int x=0;x<N;x++) if(gs[g].nodes[x].parent<0) root=x;
                vector<int> order; { vector<int> st={root}; while(!st.empty()){ int x=st.back(); st.pop_back(); order.push_back(x); for(int y:gs[g].nodes[x].ch) st.push_back(y);} reverse(order.begin(),order.end()); }
                vector<BS> ls(N); for(int x=0;x<N;x++) ls[x].fill(0);
                for(int x:order){ if(gs[g].nodes[x].ch.empty()){ ls[x][x>>6]|=(1ULL<<(x&63)); } else { for(int y:gs[g].nodes[x].ch) for(int k=0;k<4;k++) ls[x][k]|=ls[y][k]; } }
                for(int x:order){ if(x==root||gs[g].nodes[x].ch.empty()) continue; int c=popc(ls[x]); if(c<2||c>n-2) continue;
                    vector<uint64_t> v(ls[x].begin(),ls[x].end());
                    if(v[0]&1){ vector<uint64_t> all(4,~0ULL); all[3]=(1ULL<<(250-192))-1; for(int k=0;k<4;k++) v[k]=all[k]&~v[k]; }
                    cs.insert(v); }
            }
            q.cand=&cs;
            fprintf(stderr,"candidate splits: %zu\n",cs.size());
        }
        q.run(verbose,qmaxnq);
        if(verbose) fprintf(stderr,"score after %.0f\n",quartet_score(t,GQ));
        // verify delta on a copy
        if(verbose){
            Tree t2=t; QRef q2; q2.t=&t2; q2.GQ=&GQ; q2.init();
            double s0=quartet_score(t2,GQ);
            int n=t2.n,N=2*n-2; int cnt=0;
            for(int u=n;u<N&&cnt<5;u++) for(int k=0;k<3&&cnt<5;k++){ int v=t2.adj[u][k]; if(v<n||v<u) continue;
                double d0=q2.delta(u,v,0); double before=quartet_score(t2,GQ); q2.apply(u,v,0); double after=quartet_score(t2,GQ);
                fprintf(stderr,"check edge %d-%d delta %.0f actual %.0f\n",u,v,d0,after-before); cnt++; q2.apply(u,v,1); }
        }
    }
    if(dqref){
        DQRef q; q.t=&t; q.D=&D; q.K=dqk; q.rng.seed(12345);
        q.run(verbose,dqthr,dqz);
    }
    if(bagB>0){
        // perturbation bagging: perturbed distance matrices -> NJ trees -> greedy consensus of the splits
        mt19937 rng(bagseed); normal_distribution<double> nd(0.0,1.0);
        double sd=0; { double m=0,c=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ m+=D[i][j]; c++; } m/=c; double v=0; for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ double x=D[i][j]-m; v+=x*x; } sd=sqrt(v/c); }
        map<vector<uint64_t>,int> freq;
        for(int b=0;b<bagB;b++){
            vector<vd> Dp=D;
            for(int i=0;i<n;i++) for(int j=i+1;j<n;j++){ double e=nd(rng)*sd*bagnoise; Dp[i][j]+=e; Dp[j][i]+=e; }
            Tree tb=neighbor_joining(Dp);
            vector<BS> sp; tree_splits(tb,sp);
            for(auto &x:sp){ vector<uint64_t> v(x.begin(),x.end()); freq[v]++; }
        }
        vector<pair<int,vector<uint64_t>>> cand;
        for(auto &kv:freq) cand.push_back({kv.second,kv.first});
        sort(cand.begin(),cand.end(),[](const pair<int,vector<uint64_t>> &a,const pair<int,vector<uint64_t>> &b){ return a.first>b.first; });
        vector<BS> accepted;
        for(auto &c:cand){
            BS x; for(int k=0;k<4;k++) x[k]=c.second[k];
            bool ok=true;
            for(auto &a:accepted){
                BS na,nb2; for(int k=0;k<4;k++){ na[k]=~a[k]; nb2[k]=~x[k]; }
                // compatible iff one of the 4 intersections is empty (using the complements within the full set)
                BS full; full.fill(~0ULL); full[3]=(n%64)?((1ULL<<(n%64))-1):~0ULL;
                BS ca,cb; for(int k=0;k<4;k++){ ca[k]=full[k]&~a[k]; cb[k]=full[k]&~x[k]; }
                if(!(bs_disjoint(a,x)||bs_disjoint(a,cb)||bs_disjoint(ca,x)||bs_disjoint(ca,cb))){ ok=false; break; }
            }
            if(ok){ accepted.push_back(x); if((int)accepted.size()>=n-3) break; }
        }
        if(verbose) fprintf(stderr,"bagging: accepted %d of %d candidates\n",(int)accepted.size(),(int)cand.size());
        if((int)accepted.size()>=n-3){
            Tree tb=tree_from_splits(accepted,n);
            if(tb.root>=0){ t=tb; if(verbose) fprintf(stderr,"bagging: tree built\n"); }
        }
    }
    ofstream out(argv[2]); out<<to_newick(t,labs)<<"\n"; out.close();
    if(!truth.empty() && qmode){
        ifstream tin(truth); string tl; string all; while(getline(tin,tl)) all+=tl;
        GeneTree tg=parse_tree(all, idx, n);
        Tree tt=tree_from_genetree(tg);
        vector<GeneQ> GQ; WPar wp; wp.kind=qkind; wp.p1=qp1; wp.p2=qp2;
        build_gene_edges(gs,GQ,wp);
        double st=quartet_score(t,GQ), tr=quartet_score(tt,GQ);
        fprintf(stderr,"quartet score: pred %.0f truth %.0f  (pred/truth %.4f)\n",st,tr,st/tr);
        fprintf(stderr,"dist-quartet: pred %.5f truth %.5f\n",dq_score(t,D,3000,1),dq_score(tt,D,3000,1));
        fprintf(stderr,"ols residual: pred %.4f truth %.4f (pred/truth %.4f)\n",ols_residual(t,D),ols_residual(tt,D),ols_residual(t,D)/ols_residual(tt,D));
        fprintf(stderr,"bme score: pred %.4f truth %.4f (pred/truth %.4f)\n",bme_score(t,D),bme_score(tt,D),bme_score(t,D)/bme_score(tt,D));
    }
    if(!truth.empty()){
        ifstream tin(truth); string tl; string all; while(getline(tin,tl)) all+=tl;
        GeneTree tg=parse_tree(all, idx, n);
        vector<vector<uint64_t>> ts, ps; collect_splits(tg,ts);
        // predicted tree -> as GeneTree-like structure: reuse via parse of newick (labels are ints)
        string nn=to_newick(t,labs);
        GeneTree pg=parse_tree(nn, idx, n);
        collect_splits(pg,ps);
        int miss=rf_missed(ts,ps);
        printf("missed %d  rf %.4f\n",miss,miss/(double)(n-3));
    }
    return 0;
}
