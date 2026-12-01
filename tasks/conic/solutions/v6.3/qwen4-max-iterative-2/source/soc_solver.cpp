#include <bits/stdc++.h>
using namespace std;
extern "C" {
void scipy_openblas_set_num_threads(int);
void scipy_dgetrf_(int*, int*, double*, int*, int*, int*);
void scipy_dgetrs_(char*, int*, int*, double*, int*, int*, double*, int*, int*);
void scipy_dgemv_(char*, int*, int*, double*, double*, int*, double*, int*, double*, double*, int*);
}
struct Block { int type, d, off, w; }; // 0 zero, 1 nonneg, 3 soc
struct CSC { int n, m; vector<int> ptr, idx; vector<double> val; };
static vector<double> readD(int n){ vector<double> v(n); if(n) fread(v.data(),8,n,stdin); return v; }
static vector<int> readI(int n){ vector<int> v(n); if(n) fread(v.data(),4,n,stdin); return v; }
static double infnorm(const vector<double>& v){ double r=0; for(double x:v) r=max(r,fabs(x)); return r; }
static void csc_matvec(const CSC& A, const vector<double>& x, vector<double>& y){
    y.assign(A.m,0.0); for(int j=0;j<A.n;j++) for(int k=A.ptr[j];k<A.ptr[j+1];k++) y[A.idx[k]]+=A.val[k]*x[j];
}
static void csc_tmatvec(const CSC& A, const vector<double>& z, vector<double>& y){
    y.assign(A.n,0.0); for(int j=0;j<A.n;j++) for(int k=A.ptr[j];k<A.ptr[j+1];k++) y[j]+=A.val[k]*z[A.idx[k]];
}
struct Problem { int n,m; vector<double> q,b; CSC P,A; vector<Block> blocks; int nu=1; double Ascale=1,Pscale=1; };
static double cone_defect(const Problem& p, const vector<double>& v, bool dual){
    double worst=0;
    for(auto& bl:p.blocks){
        vector<double> u(v.begin()+bl.off, v.begin()+bl.off+bl.w);
        double sc=max(1.0,infnorm(u)); for(double& x:u) x/=sc;
        double df=0;
        if(bl.type==0){ if(!dual) df=infnorm(u); }
        else if(bl.type==1){ double mn=1e300; for(double x:u) mn=min(mn,x); df=max(0.0,-mn); }
        else { double nv=0; for(int i=1;i<bl.w;i++) nv+=u[i]*u[i]; df=max(0.0,sqrt(nv)-u[0]); }
        worst=max(worst,df);
    }
    return worst;
}
static bool check_solved(const Problem& p, const vector<double>& x, const vector<double>& s, const vector<double>& z){
    vector<double> Ax,Px,Atz; csc_matvec(p.A,x,Ax); csc_matvec(p.P,x,Px); csc_tmatvec(p.A,z,Atz);
    double rp=0,rd=0;
    for(int i=0;i<p.m;i++) rp=max(rp,fabs(Ax[i]+s[i]-p.b[i])); rp/=1.0+max({infnorm(Ax),infnorm(s),infnorm(p.b)});
    for(int i=0;i<p.n;i++) rd=max(rd,fabs(Px[i]+p.q[i]+Atz[i])); rd/=1.0+max({infnorm(Px),infnorm(p.q),infnorm(Atz)});
    double xPx=0,qx=0,bz=0; for(int i=0;i<p.n;i++){xPx+=x[i]*Px[i]; qx+=x[i]*p.q[i];} for(int i=0;i<p.m;i++) bz+=p.b[i]*z[i];
    double p0=0.5*xPx+qx,d0=-0.5*xPx-bz,gap=fabs(p0-d0),sc=max(fabs(p0),fabs(d0));
    return rp<=1e-8 && rd<=1e-8 && cone_defect(p,s,false)<=1e-8 && cone_defect(p,z,true)<=1e-8 && (gap<=1e-8 || (sc>0&&gap/sc<=1e-8));
}
static bool check_pinf(const Problem& p, const vector<double>& z){
    double zn=infnorm(z),bn=infnorm(p.b); if(zn<=0||bn<=0) return false;
    vector<double> zh(z); for(double& v:zh) v/=zn; double beta=0; for(int i=0;i<p.m;i++) beta-=p.b[i]/bn*zh[i]; if(beta<=1e-8) return false;
    vector<double> Atz; csc_tmatvec(p.A,zh,Atz);
    return infnorm(Atz)/p.Ascale/beta<=1e-8 && cone_defect(p,zh,true)/beta<=1e-8;
}
static bool check_dinf(const Problem& p, const vector<double>& x, const vector<double>& s){
    double xn=infnorm(x),qn=infnorm(p.q); if(xn<=0||qn<=0) return false;
    vector<double> xh(x),sh(s); for(double& v:xh) v/=xn; for(double& v:sh) v/=xn;
    double alpha=0; for(int i=0;i<p.n;i++) alpha-=p.q[i]/qn*xh[i]; if(alpha<=1e-8) return false;
    vector<double> Px,Ax; csc_matvec(p.P,xh,Px); csc_matvec(p.A,xh,Ax);
    double lin=0; for(int i=0;i<p.m;i++) lin=max(lin,fabs(Ax[i]/p.Ascale+sh[i]/p.Ascale)); lin/=alpha;
    vector<double> ss(sh); for(double& v:ss) v/=p.Ascale;
    return infnorm(Px)/p.Pscale/alpha<=1e-8 && lin<=1e-8 && cone_defect(p,ss,false)/alpha<=1e-8;
}
static void Pmat(const vector<double>& w, vector<double>& M){
    int d=w.size(); double a=w[0]*w[0], bb=0; for(int i=1;i<d;i++) bb+=w[i]*w[i];
    double aa=a+bb, cc=a-bb; M.assign(d*d,0.0);
    M[0]=aa; for(int i=1;i<d;i++){ M[i]=2*w[0]*w[i]; M[i*d]=M[i]; }
    for(int j=1;j<d;j++) for(int i=1;i<d;i++) M[i+j*d]=(i==j?cc:0.0)+2*w[i]*w[j];
}
static void jsqrt(const vector<double>& x, vector<double>& r){
    int d=x.size(); double t=x[0], bb=0; for(int i=1;i<d;i++) bb+=x[i]*x[i];
    double det=t*t-bb, rr=sqrt(max(det,1e-30)); double a=sqrt(max((t+rr)/2,1e-30)); double den=sqrt(max(2*(t+rr),1e-30));
    r.resize(d); r[0]=a; for(int i=1;i<d;i++) r[i]=x[i]/den;
}
static void jinv(const vector<double>& x, vector<double>& r){
    int d=x.size(); double det=x[0]*x[0]; for(int i=1;i<d;i++) det-=x[i]*x[i]; det=max(det,1e-30);
    r.resize(d); r[0]=x[0]/det; for(int i=1;i<d;i++) r[i]=-x[i]/det;
}
struct ConeData { vector<vector<double>> W; vector<double> rc0, rc1; };
static ConeData cone_system(const Problem& p, const vector<double>& s, const vector<double>& z){
    ConeData cd; cd.W.resize(p.blocks.size()); cd.rc0.assign(p.m,0); cd.rc1.assign(p.m,0);
    for(size_t bi=0;bi<p.blocks.size();bi++){
        auto& bl=p.blocks[bi]; int o=bl.off,w=bl.w;
        if(bl.type==0){ cd.W[bi].assign(1,0.0); }
        else if(bl.type==1){ cd.W[bi].resize(w); for(int i=0;i<w;i++){ cd.W[bi][i]=s[o+i]/z[o+i]; cd.rc0[o+i]=-s[o+i]; cd.rc1[o+i]=1.0/z[o+i]; } }
        else {
            vector<double> sv(s.begin()+o,s.begin()+o+w), zv(z.begin()+o,z.begin()+o+w);
            vector<double> ss,u,ww,inv; jsqrt(sv,ss); Pmat(ss,u);
            vector<double> uz(w); for(int i=0;i<w;i++){ double sum=0; for(int j=0;j<w;j++) sum+=u[i*w+j]*zv[j]; uz[i]=sum; }
            vector<double> ui, su; jinv(uz,ui); jsqrt(ui,su);
            vector<double> wpt(w); for(int i=0;i<w;i++){ double sum=0; for(int j=0;j<w;j++) sum+=u[i*w+j]*su[j]; wpt[i]=sum; }
            vector<double> W; Pmat(wpt,W); cd.W[bi]=W;
            jinv(sv,inv);
            for(int i=0;i<w;i++){
                double wz=0, wi=0; for(int j=0;j<w;j++){ wz+=W[i*w+j]*zv[j]; wi+=W[i*w+j]*inv[j]; }
                cd.rc0[o+i]=-wz; cd.rc1[o+i]=wi;
            }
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
        else { for(int i=0;i<w;i++){ double sum=0; for(int j=0;j<w;j++) sum+=cd.W[bi][i*w+j]*y[o+j]; out[o+i]=sum; } }
    }
}
static double max_step(const Problem& p, const vector<double>& v, const vector<double>& dv){
    double alpha=1.0;
    for(auto& bl:p.blocks){
        if(bl.type==0) continue; int o=bl.off,w=bl.w;
        if(bl.type==1){ for(int i=0;i<w;i++) if(dv[o+i]<0) alpha=min(alpha,-v[o+i]/dv[o+i]); }
        else {
            auto ok=[&](double a){ double t=v[o]+a*dv[o]; if(t<=1e-14) return false; double bb=0; for(int i=1;i<w;i++){ double x=v[o+i]+a*dv[o+i]; bb+=x*x; } return t*t-bb>1e-14; };
            if(ok(1.0)) continue;
            double lo=0,hi=1; for(int t=0;t<40;t++){ double mid=(lo+hi)/2; if(ok(mid)) lo=mid; else hi=mid; }
            alpha=min(alpha,lo);
        }
    }
    return alpha;
}
int main(){
    scipy_openblas_set_num_threads(1);
    int n,m,nP,nA,nb; if(fread(&n,4,1,stdin)!=1) return 0;
    fread(&m,4,1,stdin); fread(&nP,4,1,stdin); fread(&nA,4,1,stdin); fread(&nb,4,1,stdin);
    Problem p; p.n=n; p.m=m;
    for(int i=0;i<nb;i++){ Block bl; fread(&bl.type,4,1,stdin); fread(&bl.d,4,1,stdin); bl.w=bl.d; bl.off=0; p.blocks.push_back(bl); }
    int off=0; for(auto& bl:p.blocks){ bl.off=off; off+=bl.w; if(bl.type==1) p.nu+=bl.d; else if(bl.type==3) p.nu+=2; }
    p.q=readD(n); p.b=readD(m);
    p.P.n=n;p.P.m=n;p.P.ptr=readI(n+1);p.P.idx=readI(nP);p.P.val=readD(nP);
    p.A.n=n;p.A.m=m;p.A.ptr=readI(n+1);p.A.idx=readI(nA);p.A.val=readD(nA);
    for(double v:p.A.val) p.Ascale=max(p.Ascale,fabs(v)); for(double v:p.P.val) p.Pscale=max(p.Pscale,fabs(v));
    int N=n+m+1; double delta=1e-12;
    vector<double> s(m,0),z(m,0),x(n,0); double tau=1,kappa=1;
    for(auto& bl:p.blocks){ if(bl.type==1) for(int i=0;i<bl.w;i++){s[bl.off+i]=1;z[bl.off+i]=1;} else if(bl.type==3){s[bl.off]=1;z[bl.off]=1;} }
    auto start=chrono::steady_clock::now(); int status=0; vector<double> ox,os,oz;
    for(int it=0;it<100;it++){
        if(chrono::duration<double>(chrono::steady_clock::now()-start).count()>2.0) break;
        double sz=0; for(int i=0;i<m;i++) sz+=s[i]*z[i]; double mu=(sz+tau*kappa)/p.nu; if(mu<=0||!isfinite(mu)) break;
        vector<double> Px,Ax,Atz; csc_matvec(p.P,x,Px); csc_matvec(p.A,x,Ax); csc_tmatvec(p.A,z,Atz);
        vector<double> r1(n),r2(m); double r3=0;
        for(int i=0;i<n;i++) r1[i]=Px[i]+p.q[i]*tau+Atz[i];
        for(int i=0;i<m;i++) r2[i]=Ax[i]+s[i]-p.b[i]*tau;
        for(int i=0;i<n;i++) r3-=p.q[i]*x[i]; for(int i=0;i<m;i++) r3-=p.b[i]*z[i]; r3-=kappa;
        ConeData cd=cone_system(p,s,z);
        vector<double> K((size_t)N*N,0.0);
        auto SET=[&](int i,int j,double v){ K[(size_t)i+(size_t)j*N]=v; };
        for(int j=0;j<n;j++) for(int k=p.P.ptr[j];k<p.P.ptr[j+1];k++) SET(p.P.idx[k],j,p.P.val[k]);
        for(int j=0;j<n;j++) for(int k=p.A.ptr[j];k<p.A.ptr[j+1];k++){ int i=p.A.idx[k]; SET(j,n+i,p.A.val[k]); SET(n+i,j,p.A.val[k]); }
        for(int j=0;j<n;j++){ SET(j,N-1,p.q[j]); SET(N-1,j,-p.q[j]); }
        for(int i=0;i<m;i++){ SET(n+i,N-1,-p.b[i]); SET(N-1,n+i,-p.b[i]); }
        for(size_t bi=0;bi<p.blocks.size();bi++){
            auto& bl=p.blocks[bi]; int o=bl.off,w=bl.w;
            if(bl.type==1){ for(int i=0;i<w;i++) SET(n+o+i,n+o+i,-cd.W[bi][i]); }
            else if(bl.type==3){ for(int j=0;j<w;j++) for(int i=0;i<w;i++) SET(n+o+i,n+o+j,-cd.W[bi][i*w+j]); }
        }
        for(int i=0;i<n;i++) SET(i,i,K[(size_t)i+(size_t)i*N]+delta);
        for(int i=0;i<m;i++) SET(n+i,n+i,K[(size_t)(n+i)+(size_t)(n+i)*N]-delta);
        SET(N-1,N-1,kappa/tau+delta);
        vector<double> K0=K; vector<int> ipiv(N); int info;
        scipy_dgetrf_(&N,&N,K.data(),&N,ipiv.data(),&info); if(info!=0) break;
        auto solve=[&](const vector<double>& rhs){
            vector<double> sol=rhs; int one=1; char trans='N';
            scipy_dgetrs_(&trans,&N,&one,K.data(),&N,ipiv.data(),sol.data(),&N,&info);
            for(int r=0;r<3;r++){
                vector<double> res(N); double alpha=1,beta=0;
                scipy_dgemv_(&trans,&N,&N,&alpha,K0.data(),&N,sol.data(),&one,&beta,res.data(),&one);
                for(int i=0;i<N;i++) res[i]=rhs[i]-res[i];
                vector<double> corr=res; scipy_dgetrs_(&trans,&N,&one,K.data(),&N,ipiv.data(),corr.data(),&N,&info);
                for(int i=0;i<N;i++) sol[i]+=corr[i];
            }
            return sol;
        };
        vector<double> rhs0(N); for(int i=0;i<n;i++) rhs0[i]=-r1[i]; for(int i=0;i<m;i++) rhs0[n+i]=-r2[i]-cd.rc0[i]; rhs0[N-1]=-r3-kappa;
        vector<double> sa=solve(rhs0);
        vector<double> dxa(sa.begin(),sa.begin()+n), dza(sa.begin()+n,sa.begin()+n+m); double dta=sa[N-1];
        vector<double> Wdz,dsa; apply_W(p,cd,dza,Wdz); dsa.resize(m); for(int i=0;i<m;i++) dsa[i]=cd.rc0[i]-Wdz[i];
        double dka=-kappa-(kappa/tau)*dta;
        double aa=0.99*min({1.0,max_step(p,s,dsa),max_step(p,z,dza),dta>=0?1.0:-tau/dta,dka>=0?1.0:-kappa/dka});
        double mu_aff=0; for(int i=0;i<m;i++) mu_aff+=(s[i]+aa*dsa[i])*(z[i]+aa*dza[i]); mu_aff+=(tau+aa*dta)*(kappa+aa*dka); mu_aff/=p.nu;
        double sigma=max(1e-3,min(0.5,(mu_aff/mu)*(mu_aff/mu)));
        vector<double> rc(m),rhs(N); for(int i=0;i<m;i++) rc[i]=cd.rc0[i]+sigma*mu*cd.rc1[i]; double rctau=sigma*mu/tau-kappa;
        for(int i=0;i<n;i++) rhs[i]=-r1[i]; for(int i=0;i<m;i++) rhs[n+i]=-r2[i]-rc[i]; rhs[N-1]=-r3+rctau;
        vector<double> sc=solve(rhs);
        vector<double> dx(sc.begin(),sc.begin()+n), dz(sc.begin()+n,sc.begin()+n+m); double dt=sc[N-1];
        vector<double> Wdz2,ds; apply_W(p,cd,dz,Wdz2); ds.resize(m); for(int i=0;i<m;i++) ds[i]=rc[i]-Wdz2[i];
        double dk=rctau-(kappa/tau)*dt;
        double alpha=0.99*min({1.0,max_step(p,s,ds),max_step(p,z,dz),dt>=0?1.0:-tau/dt,dk>=0?1.0:-kappa/dk});
        if(alpha<0.02){
            double a2=0.99*min({1.0,max_step(p,s,dsa),max_step(p,z,dza),dta>=0?1.0:-tau/dta,dka>=0?1.0:-kappa/dka});
            if(a2>alpha){ dx=dxa;dz=dza;dt=dta;ds=dsa;dk=dka;alpha=a2; }
        }
        for(int i=0;i<n;i++) x[i]+=alpha*dx[i]; for(int i=0;i<m;i++){s[i]+=alpha*ds[i]; z[i]+=alpha*dz[i];} tau+=alpha*dt; kappa+=alpha*dk;
        if(getenv("CONIC_DEBUG") && it%10==0){
            double r1m=0,r2m=0; for(double v:r1) r1m=max(r1m,fabs(v)); for(double v:r2) r2m=max(r2m,fabs(v));
            fprintf(stderr,"%d mu %.3g alpha %.3g tau %.3g kappa %.3g r %.3g %.3g %.3g\n",it,mu,alpha,tau,kappa,r1m,r2m,fabs(r3));
        }
        if(tau>1e-12){
            ox.resize(n);os.resize(m);oz.resize(m);
            for(int i=0;i<n;i++) ox[i]=x[i]/tau; for(int i=0;i<m;i++){os[i]=s[i]/tau; oz[i]=z[i]/tau;}
            if(check_solved(p,ox,os,oz)){status=1;break;}
        }
        if(kappa>1e-12){
            double bz=0,qx=0; for(int i=0;i<m;i++) bz+=p.b[i]*z[i]; for(int i=0;i<n;i++) qx+=p.q[i]*x[i];
            if(bz<0 && check_pinf(p,z)){status=2;oz=z;break;}
            if(qx<0 && check_dinf(p,x,s)){status=3;ox=x;os=s;break;}
        }
    }
    fwrite(&status,4,1,stdout);
    if(status==1){ fwrite(ox.data(),8,n,stdout); fwrite(os.data(),8,m,stdout); fwrite(oz.data(),8,m,stdout); }
    else if(status==2){ fwrite(oz.data(),8,m,stdout); }
    else if(status==3){ fwrite(ox.data(),8,n,stdout); fwrite(os.data(),8,m,stdout); }
    return 0;
}
