#include <bits/stdc++.h>
using namespace std;

extern "C" {
void scipy_openblas_set_num_threads(int);
void scipy_dgetrf_(int*, int*, double*, int*, int*, int*);
void scipy_dgetrs_(char*, int*, int*, double*, int*, int*, double*, int*, int*);
void scipy_dgemv_(char*, int*, int*, double*, double*, int*, double*, int*, double*, double*, int*);
void scipy_dsyev_(char*, char*, int*, double*, int*, double*, double*, int*, int*);
}

static const double SQRT2 = sqrt(2.0);
struct Block { int type, d, off, w; }; // 0 zero, 1 nonneg, 2 psd
struct CSC { int n, m; vector<int> ptr, idx; vector<double> val; };

static vector<double> readD(int n){ vector<double> v(n); if(n) fread(v.data(),8,n,stdin); return v; }
static vector<int> readI(int n){ vector<int> v(n); if(n) fread(v.data(),4,n,stdin); return v; }

static void smat(const double* v, int d, vector<double>& M){
    M.assign(d*d,0.0); int p=0;
    for(int j=0;j<d;j++) for(int i=0;i<=j;i++){
        double x=v[p++]; if(i<j) x/=SQRT2;
        M[i+j*d]=x; M[j+i*d]=x;
    }
}
static void svec(const vector<double>& M, int d, double* out){
    int p=0; for(int j=0;j<d;j++) for(int i=0;i<=j;i++) out[p++]=M[i+j*d]*(i<j?SQRT2:1.0);
}
static void matmul(const vector<double>& A, const vector<double>& B, int d, vector<double>& C){
    C.assign(d*d,0.0);
    for(int j=0;j<d;j++) for(int k=0;k<d;k++){
        double b=B[k+j*d]; if(b==0) continue;
        for(int i=0;i<d;i++) C[i+j*d]+=A[i+k*d]*b;
    }
}
static void eig_sym(vector<double> M, int d, vector<double>& w, vector<double>& U, bool vec){
    w.resize(d); U=M; int info; double wk; int lw=-1;
    char jz=vec?'V':'N', up='U';
    scipy_dsyev_(&jz,&up,&d,U.data(),&d,w.data(),&wk,&lw,&info);
    lw=(int)wk; vector<double> work(lw);
    scipy_dsyev_(&jz,&up,&d,U.data(),&d,w.data(),work.data(),&lw,&info);
    if(info!=0 && getenv("CONIC_DEBUG")) fprintf(stderr,"dsyev info %d d %d\n",info,d);
}
static void sym_mul(const vector<double>& X, const vector<double>& Y, int d, vector<double>& Z){
    vector<double> T; matmul(X,Y,d,T); matmul(Y,X,d,Z);
    for(int i=0;i<d*d;i++) Z[i]=(Z[i]+T[i])*0.5;
}
static double min_eig(const vector<double>& M, int d){
    vector<double> w,U; eig_sym(M,d,w,U,false); return w.empty()?0.0:w[0];
}
static void mat_from_eig(const vector<double>& U, const vector<double>& vals, int d, vector<double>& M){
    M.assign(d*d,0.0);
    for(int j=0;j<d;j++) for(int k=0;k<d;k++){
        double v=vals[k]*U[k+j*d]; if(v==0) continue;
        for(int i=0;i<d;i++) M[i+j*d]+=U[i+k*d]*v;
    }
}

struct Problem {
    int n,m; vector<double> q,b; CSC P,A; vector<Block> blocks; int nu=1;
    double Ascale=1, Pscale=1;
};

static void csc_matvec(const CSC& A, const vector<double>& x, vector<double>& y){
    y.assign(A.m,0.0);
    for(int j=0;j<A.n;j++) for(int k=A.ptr[j];k<A.ptr[j+1];k++) y[A.idx[k]]+=A.val[k]*x[j];
}
static void csc_tmatvec(const CSC& A, const vector<double>& z, vector<double>& y){
    y.assign(A.n,0.0);
    for(int j=0;j<A.n;j++) for(int k=A.ptr[j];k<A.ptr[j+1];k++) y[j]+=A.val[k]*z[A.idx[k]];
}
static double infnorm(const vector<double>& v){ double r=0; for(double x:v) r=max(r,fabs(x)); return r; }

static double cone_defect(const Problem& p, const vector<double>& v, bool dual){
    double worst=0;
    for(auto& bl:p.blocks){
        vector<double> block(v.begin()+bl.off, v.begin()+bl.off+bl.w);
        double sc=max(1.0, infnorm(block)); for(double& x:block) x/=sc;
        double def=0;
        if(bl.type==0){ if(!dual) def=infnorm(block); }
        else if(bl.type==1){ double mn=1e300; for(double x:block) mn=min(mn,x); def=max(0.0,-mn); }
        else { vector<double> M; smat(block.data(),bl.d,M); def=max(0.0,-min_eig(M,bl.d)); }
        worst=max(worst,def);
    }
    return worst;
}

static bool check_solved(const Problem& p, const vector<double>& x, const vector<double>& s, const vector<double>& z){
    vector<double> Ax,Px,Atz; csc_matvec(p.A,x,Ax); csc_matvec(p.P,x,Px); csc_tmatvec(p.A,z,Atz);
    double rp=0, rd=0;
    for(int i=0;i<p.m;i++) rp=max(rp,fabs(Ax[i]+s[i]-p.b[i]));
    rp/=1.0+max({infnorm(Ax),infnorm(s),infnorm(p.b)});
    for(int i=0;i<p.n;i++) rd=max(rd,fabs(Px[i]+p.q[i]+Atz[i]));
    rd/=1.0+max({infnorm(Px),infnorm(p.q),infnorm(Atz)});
    double xPx=0,qx=0,bz=0; for(int i=0;i<p.n;i++){xPx+=x[i]*Px[i]; qx+=x[i]*p.q[i];} for(int i=0;i<p.m;i++) bz+=p.b[i]*z[i];
    double p0=0.5*xPx+qx, d0=-0.5*xPx-bz, gap=fabs(p0-d0), sc=max(fabs(p0),fabs(d0));
    if(rp>1e-8||rd>1e-8) return false;
    if(cone_defect(p,s,false)>1e-8||cone_defect(p,z,true)>1e-8) return false;
    if(!(gap<=1e-8 || (sc>0 && gap/sc<=1e-8))) return false;
    return true;
}
static bool check_pinf(const Problem& p, const vector<double>& z){
    double zn=infnorm(z), bn=infnorm(p.b); if(zn<=0||bn<=0) return false;
    vector<double> zh(z); for(double& v:zh) v/=zn;
    double beta=0; for(int i=0;i<p.m;i++) beta-=p.b[i]/bn*zh[i]; if(beta<=1e-8) return false;
    vector<double> Atz; csc_tmatvec(p.A,zh,Atz); double lin=infnorm(Atz)/p.Ascale/beta;
    double cd=cone_defect(p,zh,true)/beta;
    return lin<=1e-8 && cd<=1e-8;
}
static bool check_dinf(const Problem& p, const vector<double>& x, const vector<double>& s){
    double xn=infnorm(x), qn=infnorm(p.q); if(xn<=0||qn<=0) return false;
    vector<double> xh(x), sh(s); for(double& v:xh) v/=xn; for(double& v:sh) v/=xn;
    double alpha=0; for(int i=0;i<p.n;i++) alpha-=p.q[i]/qn*xh[i]; if(alpha<=1e-8) return false;
    vector<double> Px,Ax; csc_matvec(p.P,xh,Px); csc_matvec(p.A,xh,Ax);
    double quad=infnorm(Px)/p.Pscale/alpha;
    double lin=0; for(int i=0;i<p.m;i++) lin=max(lin,fabs(Ax[i]/p.Ascale+sh[i]/p.Ascale)); lin/=alpha;
    vector<double> ss(sh); for(double& v:ss) v/=p.Ascale;
    double cd=cone_defect(p,ss,false)/alpha;
    return quad<=1e-8 && lin<=1e-8 && cd<=1e-8;
}

struct ConeData {
    vector<vector<double>> W; vector<double> rc0, rc1;
};
static ConeData cone_system(const Problem& p, const vector<double>& s, const vector<double>& z){
    ConeData cd; cd.W.resize(p.blocks.size()); cd.rc0.assign(p.m,0); cd.rc1.assign(p.m,0);
    for(size_t bi=0;bi<p.blocks.size();bi++){
        auto& bl=p.blocks[bi]; int o=bl.off,w=bl.w,d=bl.d;
        if(bl.type==0){ cd.W[bi].assign(1,0.0); }
        else if(bl.type==1){
            cd.W[bi].resize(w);
            for(int i=0;i<w;i++){ double sv=s[o+i],zv=z[o+i]; cd.W[bi][i]=sv/zv; cd.rc0[o+i]=-sv; cd.rc1[o+i]=1.0/zv; }
        } else {
            vector<double> S,Z; smat(&s[o],d,S); smat(&z[o],d,Z);
            if(getenv("CONIC_DEBUG")){ vector<double> wZ,UZ; eig_sym(Z,d,wZ,UZ,false); fprintf(stderr,"Z eig %.3g %.3g\n",wZ[0],wZ[d-1]); }
            vector<double> wS,U; eig_sym(S,d,wS,U,true);
            vector<double> sqrtS, invS, invSqrtS;
            vector<double> sv(d), iv(d), isv(d);
            for(int i=0;i<d;i++){ sv[i]=sqrt(max(wS[i],1e-14)); iv[i]=1.0/max(wS[i],1e-14); isv[i]=1.0/sv[i]; }
            mat_from_eig(U,sv,d,sqrtS); mat_from_eig(U,iv,d,invS); mat_from_eig(U,isv,d,invSqrtS);
            vector<double> M,T,Mh,wM,UM; matmul(sqrtS,Z,d,T); matmul(T,sqrtS,d,M);
            eig_sym(M,d,wM,UM,true); vector<double> imv(d); for(int i=0;i<d;i++) imv[i]=1.0/sqrt(max(wM[i],1e-14));
            if(getenv("CONIC_DEBUG")) fprintf(stderr,"PSD eig S %.3g %.3g M %.3g %.3g\n",wS[0],wS[d-1],wM[0],wM[d-1]);
            mat_from_eig(UM,imv,d,Mh); vector<double> Wm; matmul(sqrtS,Mh,d,T); matmul(T,sqrtS,d,Wm);
            vector<double> V(w*w,0.0); int col=0;
            for(int j=0;j<d;j++) for(int i=0;i<=j;i++){
                vector<double> O(d*d,0.0);
                for(int l=0;l<d;l++) for(int k=0;k<d;k++){
                    double val=Wm[k+i*d]*Wm[l+j*d];
                    if(i<j) val=(val+Wm[k+j*d]*Wm[l+i*d])/SQRT2;
                    O[k+l*d]=val;
                }
                int pos=0; for(int jj=0;jj<d;jj++) for(int ii=0;ii<=jj;ii++){
                    double val=O[ii+jj*d]*(ii<jj?SQRT2:1.0); V[pos*w+col]=val; pos++;
                }
                col++;
            }
            cd.W[bi]=move(V);
            vector<double> R0(d*d),R1(d*d),tmp;
            matmul(Wm,Z,d,tmp); matmul(tmp,Wm,d,R0);
            matmul(Wm,invS,d,tmp); matmul(tmp,Wm,d,R1);
            vector<double> r0(w),r1(w); svec(R0,d,r0.data()); svec(R1,d,r1.data());
            for(int i=0;i<w;i++){ cd.rc0[o+i]=-r0[i]; cd.rc1[o+i]=r1[i]; }
        }
    }
    return cd;
}
static void apply_W(const Problem& p, const ConeData& cd, const vector<double>& y, vector<double>& out){
    out.assign(p.m,0.0);
    for(size_t bi=0;bi<p.blocks.size();bi++){
        auto& bl=p.blocks[bi]; int o=bl.off,w=bl.w;
        if(bl.type==0) continue;
        if(bl.type==1){ for(int i=0;i<w;i++) out[o+i]=cd.W[bi][i]*y[o+i]; }
        else { for(int j=0;j<w;j++){ double sum=0; for(int i=0;i<w;i++) sum+=cd.W[bi][i*w+j]*y[o+i]; out[o+j]=sum; } }
    }
}
static double max_step(const Problem& p, const vector<double>& v, const vector<double>& dv, bool dual){
    double alpha=1.0;
    for(auto& bl:p.blocks){
        if(bl.type==0) continue;
        int o=bl.off,w=bl.w,d=bl.d;
        if(bl.type==1){ for(int i=0;i<w;i++) if(dv[o+i]<0) alpha=min(alpha,-v[o+i]/dv[o+i]); }
        else {
            vector<double> S,dS; smat(&v[o],d,S); smat(&dv[o],d,dS);
            auto ok=[&](double a){ vector<double> T(d*d); for(int i=0;i<d*d;i++) T[i]=S[i]+a*dS[i]; return min_eig(T,d)>1e-14; };
            if(ok(1.0)) continue;
            double lo=0.0, hi=1.0;
            for(int t=0;t<40;t++){ double mid=(lo+hi)/2; if(ok(mid)) lo=mid; else hi=mid; }
            alpha=min(alpha,lo);
        }
    }
    return alpha;
}

int main(){
    scipy_openblas_set_num_threads(1);
    int n,m,nP,nA,nb;
    if(fread(&n,4,1,stdin)!=1) return 0;
    fread(&m,4,1,stdin); fread(&nP,4,1,stdin); fread(&nA,4,1,stdin); fread(&nb,4,1,stdin);
    Problem p; p.n=n; p.m=m;
    for(int i=0;i<nb;i++){ Block bl; fread(&bl.type,4,1,stdin); fread(&bl.d,4,1,stdin); bl.w=bl.type==2?bl.d*(bl.d+1)/2:bl.d; bl.off=0; p.blocks.push_back(bl); }
    int off=0; for(auto& bl:p.blocks){ bl.off=off; off+=bl.w; if(bl.type==1) p.nu+=bl.d; else if(bl.type==2) p.nu+=bl.d; }
    p.q=readD(n); p.b=readD(m);
    p.P.n=n; p.P.m=n; p.P.ptr=readI(n+1); p.P.idx=readI(nP); p.P.val=readD(nP);
    p.A.n=n; p.A.m=m; p.A.ptr=readI(n+1); p.A.idx=readI(nA); p.A.val=readD(nA);
    for(double v:p.A.val) p.Ascale=max(p.Ascale,fabs(v)); for(double v:p.P.val) p.Pscale=max(p.Pscale,fabs(v));
    int N=n+m+1; double delta=1e-10;
    vector<double> s(m,0),z(m,0),x(n,0); double tau=1,kappa=1;
    for(auto& bl:p.blocks){ if(bl.type==1) for(int i=0;i<bl.w;i++){s[bl.off+i]=1;z[bl.off+i]=1;} else if(bl.type==2){ for(int j=0;j<bl.d;j++) s[bl.off+j*(j+1)/2+j]=1; z=s; } }
    auto start=chrono::steady_clock::now();
    int status=0; vector<double> ox,os,oz;
    for(int it=0;it<100;it++){
        double el=chrono::duration<double>(chrono::steady_clock::now()-start).count(); if(el>25.0) break;
        double sz=0; for(int i=0;i<m;i++) sz+=s[i]*z[i]; double mu=(sz+tau*kappa)/p.nu;
        if(mu<=0||!isfinite(mu)) break;
        vector<double> Px,Ax,Atz; csc_matvec(p.P,x,Px); csc_matvec(p.A,x,Ax); csc_tmatvec(p.A,z,Atz);
        vector<double> r1(n),r2(m); double r3=0;
        for(int i=0;i<n;i++) r1[i]=Px[i]+p.q[i]*tau+Atz[i];
        for(int i=0;i<m;i++) r2[i]=Ax[i]+s[i]-p.b[i]*tau;
        for(int i=0;i<n;i++) r3-=p.q[i]*x[i]; for(int i=0;i<m;i++) r3-=p.b[i]*z[i]; r3-=kappa;
        ConeData cd=cone_system(p,s,z);
        double wmax=1.0;
        for(size_t bi=0;bi<p.blocks.size();bi++){
            auto& bl=p.blocks[bi];
            if(bl.type==1){ for(double v:cd.W[bi]) wmax=max(wmax,v); }
            else if(bl.type==2){ for(int i=0;i<bl.w;i++) wmax=max(wmax,cd.W[bi][i*bl.w+i]); }
        }
        delta=1e-6*max(1.0,wmax);
        vector<double> K((size_t)N*N,0.0);
        auto SET=[&](int i,int j,double v){ K[(size_t)i+(size_t)j*N]=v; };
        for(int j=0;j<n;j++) for(int k=p.P.ptr[j];k<p.P.ptr[j+1];k++) SET(p.P.idx[k],j,p.P.val[k]);
        for(int j=0;j<n;j++) for(int k=p.A.ptr[j];k<p.A.ptr[j+1];k++){ int i=p.A.idx[k]; SET(j,n+i,p.A.val[k]); SET(n+i,j,p.A.val[k]); }
        for(int j=0;j<n;j++){ SET(j,N-1,p.q[j]); SET(N-1,j,-p.q[j]); }
        for(int i=0;i<m;i++){ SET(n+i,N-1,-p.b[i]); SET(N-1,n+i,-p.b[i]); }
        for(size_t bi=0;bi<p.blocks.size();bi++){
            auto& bl=p.blocks[bi]; int o=bl.off,w=bl.w;
            if(bl.type==1){ for(int i=0;i<w;i++) SET(n+o+i,n+o+i,-cd.W[bi][i]); }
            else if(bl.type==2){ for(int j=0;j<w;j++) for(int i=0;i<w;i++) SET(n+o+i,n+o+j,-cd.W[bi][i*w+j]); }
        }
        for(int i=0;i<n;i++) SET(i,i,K[(size_t)i+(size_t)i*N]+delta);
        for(int i=0;i<m;i++) SET(n+i,n+i,K[(size_t)(n+i)+(size_t)(n+i)*N]-delta);
        SET(N-1,N-1,kappa/tau+delta);
        vector<double> K0=K;
        vector<double> R(N,1.0), C(N,1.0);
        for(int eq=0;eq<0;eq++){
            vector<double> rm(N,0.0), cm(N,0.0);
            for(int j=0;j<N;j++) for(int i=0;i<N;i++){
                double v=fabs(K0[(size_t)i+(size_t)j*N]*R[i]*C[j]);
                rm[i]=max(rm[i],v); cm[j]=max(cm[j],v);
            }
            for(int i=0;i<N;i++){ R[i]*=1.0/sqrt(max(rm[i],1e-12)); R[i]=min(max(R[i],1e-10),1e10); }
            for(int j=0;j<N;j++){ C[j]*=1.0/sqrt(max(cm[j],1e-12)); C[j]=min(max(C[j],1e-10),1e10); }
        }
        for(int j=0;j<N;j++) for(int i=0;i<N;i++) K[(size_t)i+(size_t)j*N]=K0[(size_t)i+(size_t)j*N]*R[i]*C[j];
        vector<int> ipiv(N); int info; scipy_dgetrf_(&N,&N,K.data(),&N,ipiv.data(),&info); if(info!=0) break;
        auto solve=[&](const vector<double>& rhs){
            vector<double> sol(N); for(int i=0;i<N;i++) sol[i]=rhs[i]*R[i]; int one=1; char trans='N';
            scipy_dgetrs_(&trans,&N,&one,K.data(),&N,ipiv.data(),sol.data(),&N,&info);
            for(int i=0;i<N;i++) sol[i]*=C[i];
            for(int r=0;r<2;r++){
                vector<long double> acc(N,0.0L);
                for(int j=0;j<N;j++){
                    double sj=sol[j]; if(sj==0) continue;
                    for(int i=0;i<N;i++) acc[i]+=(long double)K0[(size_t)i+(size_t)j*N]*sj;
                }
                vector<double> res(N);
                for(int i=0;i<N;i++) res[i]=rhs[i]-(double)acc[i];
                vector<double> corr(N); for(int i=0;i<N;i++) corr[i]=res[i]*R[i];
                scipy_dgetrs_(&trans,&N,&one,K.data(),&N,ipiv.data(),corr.data(),&N,&info);
                for(int i=0;i<N;i++) corr[i]*=C[i];
                for(int i=0;i<N;i++) sol[i]+=corr[i];
            }
            return sol;
        };
        vector<double> rhs0(N), rc0=cd.rc0;
        for(int i=0;i<n;i++) rhs0[i]=-r1[i];
        for(int i=0;i<m;i++) rhs0[n+i]=-r2[i]-rc0[i];
        rhs0[N-1]=-r3-kappa;
        vector<double> sa=solve(rhs0);
        if(getenv("CONIC_DEBUG") && it<3){
            vector<double> rr(N); double aa=1,bb=0; char tr='N'; int one=1;
            scipy_dgemv_(&tr,&N,&N,&aa,K0.data(),&N,sa.data(),&one,&bb,rr.data(),&one);
            double rn=0; for(int i=0;i<N;i++) rn=max(rn,fabs(rr[i]-rhs0[i]));
            fprintf(stderr,"affine residual %.3g solnorm %.3g\n",rn,infnorm(sa));
        }
        vector<double> dxa(sa.begin(),sa.begin()+n), dza(sa.begin()+n,sa.begin()+n+m); double dta=sa[N-1];
        vector<double> dsa, Wdz; apply_W(p,cd,dza,Wdz); dsa.resize(m); for(int i=0;i<m;i++) dsa[i]=rc0[i]-Wdz[i];
        double dka=-kappa-(kappa/tau)*dta;
        double aa=0.99*min({1.0,max_step(p,s,dsa,false),max_step(p,z,dza,true),dta>=0?1.0:-tau/dta,dka>=0?1.0:-kappa/dka});
        double mu_aff=0; for(int i=0;i<m;i++) mu_aff+=(s[i]+aa*dsa[i])*(z[i]+aa*dza[i]); mu_aff+=(tau+aa*dta)*(kappa+aa*dka); mu_aff/=p.nu;
        double sigma=max(1e-3,min(0.5,(mu_aff/mu)*(mu_aff/mu)));
        vector<double> rc(m), rhs(N);
        for(int i=0;i<m;i++) rc[i]=cd.rc0[i]+sigma*mu*cd.rc1[i];
        double rctau=sigma*mu/tau-kappa;
        for(int i=0;i<n;i++) rhs[i]=-r1[i];
        for(int i=0;i<m;i++) rhs[n+i]=-r2[i]-rc[i];
        rhs[N-1]=-r3+rctau;
        vector<double> sc=solve(rhs);
        vector<double> dx(sc.begin(),sc.begin()+n), dz(sc.begin()+n,sc.begin()+n+m); double dt=sc[N-1];
        vector<double> ds, Wdz2; apply_W(p,cd,dz,Wdz2); ds.resize(m); for(int i=0;i<m;i++) ds[i]=rc[i]-Wdz2[i];
        double dk=rctau-(kappa/tau)*dt;
        double ap=max_step(p,s,ds,false), ad=max_step(p,z,dz,true);
        double alpha=0.99*min({1.0,ap,ad,dt>=0?1.0:-tau/dt,dk>=0?1.0:-kappa/dk});
        // Keep the centered direction; the affine fallback can overshoot badly on ill-conditioned SDPs.
        for(int i=0;i<n;i++) x[i]+=alpha*dx[i];
        for(int i=0;i<m;i++){ s[i]+=alpha*ds[i]; z[i]+=alpha*dz[i]; }
        tau+=alpha*dt; kappa+=alpha*dk;
        if(getenv("CONIC_DEBUG") && (it<10 || it%10==0)){
            double r1m=0,r2m=0; for(double v:r1) r1m=max(r1m,fabs(v)); for(double v:r2) r2m=max(r2m,fabs(v));
            double mins=1e300,minz=1e300;
            for(auto& bl:p.blocks) if(bl.type==2){ vector<double> S,Z; smat(&s[bl.off],bl.d,S); smat(&z[bl.off],bl.d,Z); mins=min(mins,min_eig(S,bl.d)); minz=min(minz,min_eig(Z,bl.d)); }
            double sn=0,zn=0; for(double v:s) sn=max(sn,fabs(v)); for(double v:z) zn=max(zn,fabs(v));
            fprintf(stderr,"%d mu %.3g sig %.3g alpha %.3g tau %.3g kappa %.3g r %.3g %.3g %.3g ds %.3g dz %.3g ap %.3g ad %.3g mins %.3g minz %.3g rc1 %.3g wmax %.3g sn %.3g zn %.3g\n",
                    it,mu,sigma,alpha,tau,kappa,r1m,r2m,fabs(r3),infnorm(ds),infnorm(dz),ap,ad,mins,minz,infnorm(cd.rc1),wmax,sn,zn);
        }
        if(tau>1e-12){
            ox.resize(n); os.resize(m); oz.resize(m);
            for(int i=0;i<n;i++) ox[i]=x[i]/tau; for(int i=0;i<m;i++){os[i]=s[i]/tau; oz[i]=z[i]/tau;}
            if(check_solved(p,ox,os,oz)){ status=1; break; }
        }
        if(kappa>1e-12){
            double bz=0,qx=0; for(int i=0;i<m;i++) bz+=p.b[i]*z[i]; for(int i=0;i<n;i++) qx+=p.q[i]*x[i];
            if(bz<0 && check_pinf(p,z)){ status=2; oz=z; break; }
            if(qx<0 && check_dinf(p,x,s)){ status=3; ox=x; os=s; break; }
        }
    }
    fwrite(&status,4,1,stdout);
    if(status==1){ fwrite(ox.data(),8,n,stdout); fwrite(os.data(),8,m,stdout); fwrite(oz.data(),8,m,stdout); }
    else if(status==2){ fwrite(oz.data(),8,m,stdout); }
    else if(status==3){ fwrite(ox.data(),8,n,stdout); fwrite(os.data(),8,m,stdout); }
    return 0;
}
