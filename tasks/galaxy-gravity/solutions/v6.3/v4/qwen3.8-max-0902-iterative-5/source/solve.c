/* Gravitational acceleration via adaptive-octree Cartesian FMM (softened kernel).
 *
 *   a_i = sum_{j!=i} m_j (x_j-x_i) / (|x_j-x_i|^2 + eps^2)^{3/2},  eps=0.01
 *
 * Single process, single thread.  Usage: ./solve INPUT OUTPUT
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <immintrin.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static double tt0,tt1,tt2,tt3,tt4,tt5,tt6,tt7;

typedef uint64_t u64;
typedef uint32_t u32;
typedef int32_t  i32;

static double EPS2 = 1e-4;

/* ---------------- tunables ---------------- */
static int    P;                 /* expansion order                     */
static double THETA   = 0.50;    /* MAC opening parameter               */
static int    NLEAF   = 256;      /* max particles per leaf              */
static int    VERBOSE = 0;

/* ---------------- derived tables ---------------- */
static int CP, CPm1, CQ, ST, PADCP;
static int *offP, *offQ, *offPm1, *plen, *poff, *koff;
static double *sgnK, *factP;
#define AROW(a,b,Pv) ((a)*((Pv)+1)+(b))

static void build_tables(void)
{
    int Q = 2*P;
    CP   = (P+1)*(P+2)*(P+3)/6;
    CPm1 = (P>=1)? (P)*(P+1)*(P+2)/6 : 1;
    CQ   = (Q+1)*(Q+2)*(Q+3)/6;
    ST   = Q+4;
    offP   = (int*)malloc(sizeof(int)*(P+1)*(P+1));
    offPm1 = (int*)malloc(sizeof(int)*((P>=1)?P*P:1));
    offQ   = (int*)malloc(sizeof(int)*(Q+1)*(Q+1));
    plen   = (int*)malloc(sizeof(int)*(P+1)*(P+1));
    poff   = (int*)malloc(sizeof(int)*(P+1)*(P+1));
    sgnK   = (double*)malloc(sizeof(double)*CP);
    factP  = (double*)malloc(sizeof(double)*CP);
    koff   = (int*)malloc(sizeof(int)*CP);
    int o=0;
    for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){ offP[AROW(a,b,P)]=o; o+=P+1-a-b; }
    for(int a=0;a<=P;a++) for(int b=P-a+1;b<=P;b++) offP[AROW(a,b,P)]=o;
    o=0;
    for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){ poff[AROW(a,b,P)]=o; plen[AROW(a,b,P)]=(P+1-a-b+3)&~3; o+=plen[AROW(a,b,P)]; }
    for(int a=0;a<=P;a++) for(int b=P-a+1;b<=P;b++){ poff[AROW(a,b,P)]=o; plen[AROW(a,b,P)]=0; }
    PADCP=o;
    if(P>=1){ int o2=0; for(int a=0;a<=P-1;a++) for(int b=0;b<=P-1-a;b++){ offPm1[a*P+b]=o2; o2+=P-a-b; } }
    o=0;
    for(int a=0;a<=Q;a++) for(int b=0;b<=Q-a;b++){ offQ[AROW(a,b,Q)]=o; o+=Q+1-a-b; }
    for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++) for(int c=0;c<=P-a-b;c++){
        int k = offP[AROW(a,b,P)]+c;
        double fa=1,fb=1,fc=1;
        for(int t=2;t<=a;t++)fa*=t; for(int t=2;t<=b;t++)fb*=t; for(int t=2;t<=c;t++)fc*=t;
        sgnK[k]  = ((a+b+c)&1)? -1.0: 1.0;
        factP[k] = 1.0/(fa*fb*fc);
        koff[k]  = (a*ST+b)*ST+c;
    }
}

/* ---------------- particle data ---------------- */
static int N;
static double *px,*py,*pz,*pm;
static u32    *orig;
static double *acx,*acy,*acz;
static u64 *mkey;

/* ---------------- octree ---------------- */
#define NBITS 21
typedef struct {
    double cx,cy,cz,rad;
    i32 ch[8];
    i32 start,count,isleaf,depth;
} Node;
static Node *nd;
static int nnodes, maxnodes;
static double *mom;
static int nleaves;
static i32 *leafnode;

static int newnode(int start,int count,double cx,double cy,double cz)
{
    int id = nnodes++;
    Node *n=&nd[id];
    n->start=start; n->count=count; n->cx=cx; n->cy=cy; n->cz=cz; n->rad=0; n->isleaf=1;
    for(int k=0;k<8;k++) n->ch[k]=-1;
    return id;
}

static int build(int start,int count,int level,double cx,double cy,double cz,double half)
{
    while(level<NBITS){
        if(count<=NLEAF) break;
        if(nnodes>=maxnodes-16) break;
        int sh = 3*(NBITS-1-level);
        int bnd[9];
        int idx=start;
        for(int oc=0;oc<8;oc++){
            while(idx<start+count && (int)((mkey[idx]>>sh)&7)<oc) idx++;
            bnd[oc]=idx;
        }
        bnd[8]=start+count;
        int ne=0,last=-1;
        for(int oc=0;oc<8;oc++) if(bnd[oc+1]>bnd[oc]){ ne++; last=oc; }
        if(ne==0) break;
        if(ne==1){
            int ocx=last&1, ocy=(last>>1)&1, ocz=(last>>2)&1;
            double nh=half*0.5;
            cx += (ocx?nh:-nh); cy += (ocy?nh:-nh); cz += (ocz?nh:-nh);
            half = nh; level++; start=bnd[last]; count=bnd[last+1]-bnd[last];
            continue;
        }
        int id=newnode(start,count,cx,cy,cz);
        nd[id].isleaf=0; nd[id].depth=level;
        double nh=half*0.5;
        for(int oc=0;oc<8;oc++){
            if(bnd[oc+1]<=bnd[oc]) continue;
            int ocx=oc&1, ocy=(oc>>1)&1, ocz=(oc>>2)&1;
            double gx=cx+(ocx?nh:-nh), gy=cy+(ocy?nh:-nh), gz=cz+(ocz?nh:-nh);
            nd[id].ch[oc]=build(bnd[oc],bnd[oc+1]-bnd[oc],level+1,gx,gy,gz,nh);
        }
        return id;
    }
    int id=newnode(start,count,cx,cy,cz);
    nd[id].depth=level;
    return id;
}

static void finish_tree(void)
{
    for(int id=nnodes-1;id>=0;id--){
        Node *n=&nd[id];
        if(n->isleaf){
            double r=0;
            for(int i=n->start;i<n->start+n->count;i++){
                double dx=px[i]-n->cx,dy=py[i]-n->cy,dz=pz[i]-n->cz;
                double q=dx*dx+dy*dy+dz*dz; if(q>r) r=q;
            }
            n->rad=sqrt(r);
        } else {
            double r=0;
            for(int oc=0;oc<8;oc++){int ch=n->ch[oc]; if(ch<0)continue;
                double dx=nd[ch].cx-n->cx,dy=nd[ch].cy-n->cy,dz=nd[ch].cz-n->cz;
                double q=sqrt(dx*dx+dy*dy+dz*dz)+nd[ch].rad; if(q>r)r=q;}
            n->rad=r;
        }
    }
    nleaves=0;
    for(int id=0;id<nnodes;id++) if(nd[id].isleaf) leafnode[nleaves++]=id;
}

/* ---------------- moments ---------------- */
static void compute_moments(void)
{
    mom=(double*)aligned_alloc(64,((sizeof(double)*(size_t)nnodes*CP+63)/64)*64);
    memset(mom,0,sizeof(double)*(size_t)nnodes*CP);
    double *xpow=(double*)malloc(sizeof(double)*(P+1));
    double *ypow=(double*)malloc(sizeof(double)*(P+1));
    double *zpow=(double*)malloc(sizeof(double)*(P+1));
    double *E=(double*)malloc(sizeof(double)*CP);
    for(int id=nnodes-1;id>=0;id--){
        Node *n=&nd[id];
        double *M=mom+(size_t)id*CP;
        if(n->isleaf){
            double Cx=n->cx,Cy=n->cy,Cz=n->cz;
            for(int i=n->start;i<n->start+n->count;i++){
                double sx=px[i]-Cx, sy=py[i]-Cy, sz=pz[i]-Cz, m=pm[i];
                xpow[0]=1.0; for(int a=1;a<=P;a++) xpow[a]=xpow[a-1]*sx/a;
                ypow[0]=1.0; for(int b=1;b<=P;b++) ypow[b]=ypow[b-1]*sy/b;
                zpow[0]=1.0; for(int c=1;c<=P;c++) zpow[c]=zpow[c-1]*sz/c;
                for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){
                    double xy=xpow[a]*ypow[b]*m;
                    double *Mp=M+offP[AROW(a,b,P)];
                    int len=P+1-a-b;
                    for(int c=0;c<len;c++) Mp[c]+=xy*zpow[c];
                }
            }
        } else {
            double Cx=n->cx,Cy=n->cy,Cz=n->cz;
            for(int oc=0;oc<8;oc++){
                int ch=n->ch[oc]; if(ch<0)continue;
                double dx=nd[ch].cx-Cx, dy=nd[ch].cy-Cy, dz=nd[ch].cz-Cz;
                xpow[0]=1.0; for(int a=1;a<=P;a++) xpow[a]=xpow[a-1]*dx/a;
                ypow[0]=1.0; for(int b=1;b<=P;b++) ypow[b]=ypow[b-1]*dy/b;
                zpow[0]=1.0; for(int c=1;c<=P;c++) zpow[c]=zpow[c-1]*dz/c;
                for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){
                    double xy=xpow[a]*ypow[b];
                    double *Ep=E+offP[AROW(a,b,P)];
                    int len=P+1-a-b;
                    for(int c=0;c<len;c++) Ep[c]=xy*zpow[c];
                }
                const double *Mc=mom+(size_t)ch*CP;
                for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){
                    int len=P+1-a-b;
                    double *Mo=M+offP[AROW(a,b,P)];
                    for(int d=0;d<=a;d++) for(int e=0;e<=b;e++){
                        const double *Mr=Mc+offP[AROW(d,e,P)];
                        const double *Er=E+offP[AROW(a-d,b-e,P)];
                        int gmax=P-d-e;
                        for(int c=0;c<len;c++){
                            int g2=c; if(g2>gmax)g2=gmax;
                            double s=0;
                            for(int g=0;g<=g2;g++) s+=Mr[g]*Er[c-g];
                            Mo[c]+=s;
                        }
                    }
                }
            }
        }
    }
    free(xpow);free(ypow);free(zpow);free(E);
}

/* ---------------- T tensors ---------------- */
static double *T3, *bufA, *bufB;

#define IDX3(a,b,c) (((a)*ST+(b))*ST+(c))
static void computeT(double Rx,double Ry,double Rz)
{
    int Q=2*P;
    double u=Rx*Rx+Ry*Ry+Rz*Rz+EPS2;
    double inv=1.0/sqrt(u);
    double inv2=inv*inv;
    double fpow[64]; double v=inv;
    for(int s=0;s<=Q;s++){ fpow[s]=v; v*=inv2; }
    double *A=bufA,*B=bufB;
    for(int s=Q;s>=0;s--){
        double *dst = (s==0)? T3 : B;
        int nmax=Q-s;
        double cf=-(2.0*s+1.0);
        dst[0]=fpow[s];
        for(int c=1;c<=nmax;c++){
            double t=Rz*A[IDX3(0,0,c-1)];
            if(c>=2) t+=(double)(c-1)*A[IDX3(0,0,c-2)];
            dst[IDX3(0,0,c)]=cf*t;
        }
        for(int b=1;b<=nmax;b++){
            const double *A1=A+IDX3(0,b-1,0);
            const double *A2=(b>=2)?(A+IDX3(0,b-2,0)):0;
            double *D=dst+IDX3(0,b,0);
            int len=nmax-b+1; double cb=(double)(b-1);
            if(A2){ for(int c=0;c<len;c++) D[c]=cf*(Ry*A1[c]+cb*A2[c]); }
            else  { for(int c=0;c<len;c++) D[c]=cf*(Ry*A1[c]); }
        }
        for(int a=1;a<=nmax;a++){
            double ca=(double)(a-1);
            for(int b=0;b<=nmax-a;b++){
                const double *A1=A+IDX3(a-1,b,0);
                const double *A2=(a>=2)?(A+IDX3(a-2,b,0)):0;
                double *D=dst+IDX3(a,b,0);
                int len=nmax-a-b+1;
                if(A2){ for(int c=0;c<len;c++) D[c]=cf*(Rx*A1[c]+ca*A2[c]); }
                else  { for(int c=0;c<len;c++) D[c]=cf*(Rx*A1[c]); }
            }
        }
        double *t=A;A=B;B=t;
    }
}

/* C[I] += sum_K Ms[K]*T[I+K]  (padded row layout for C) */
static void conv_row(double *restrict Lr, const double *restrict Ms, const double *restrict Tb, int pl)
{
    int cp=CP; const int *ko=koff;
    if(pl==4){
        __m256d a0=_mm256_loadu_pd(Lr);
        for(int k=0;k<cp;k++) a0=_mm256_fmadd_pd(_mm256_broadcast_sd(Ms+k),_mm256_loadu_pd(Tb+ko[k]),a0);
        _mm256_storeu_pd(Lr,a0);
    } else if(pl==8){
        __m256d a0=_mm256_loadu_pd(Lr),a1=_mm256_loadu_pd(Lr+4);
        for(int k=0;k<cp;k++){ __m256d m=_mm256_broadcast_sd(Ms+k); const double *t=Tb+ko[k];
            a0=_mm256_fmadd_pd(m,_mm256_loadu_pd(t),a0); a1=_mm256_fmadd_pd(m,_mm256_loadu_pd(t+4),a1); }
        _mm256_storeu_pd(Lr,a0); _mm256_storeu_pd(Lr+4,a1);
    } else if(pl==12){
        __m256d a0=_mm256_loadu_pd(Lr),a1=_mm256_loadu_pd(Lr+4),a2=_mm256_loadu_pd(Lr+8);
        for(int k=0;k<cp;k++){ __m256d m=_mm256_broadcast_sd(Ms+k); const double *t=Tb+ko[k];
            a0=_mm256_fmadd_pd(m,_mm256_loadu_pd(t),a0); a1=_mm256_fmadd_pd(m,_mm256_loadu_pd(t+4),a1);
            a2=_mm256_fmadd_pd(m,_mm256_loadu_pd(t+8),a2); }
        _mm256_storeu_pd(Lr,a0); _mm256_storeu_pd(Lr+4,a1); _mm256_storeu_pd(Lr+8,a2);
    } else {
        for(int k=0;k<cp;k++){ double mk=Ms[k]; const double *t=Tb+ko[k];
            for(int c=0;c<pl;c++) Lr[c]+=mk*t[c]; }
    }
}

/* ---------------- interaction lists ---------------- */
static i32 *mlist, *moff, *nlist, *noff;
static long tot_m2l, tot_near_entries, tot_near_parts;

static void trav_count(int node,int L,long *cm,long *cne,long *cnp)
{
    Node *n=&nd[node], *l=&nd[L];
    double dx=l->cx-n->cx, dy=l->cy-n->cy, dz=l->cz-n->cz;
    double d=sqrt(dx*dx+dy*dy+dz*dz);
    double RS=n->rad, RT=l->rad;
    double need = (RS>RT)? (RS/THETA+RT) : (RT/THETA+RS);
    if(d>=need){ (*cm)++; return; }
    if(n->isleaf){ (*cne)++; (*cnp)+=n->count; return; }
    for(int oc=0;oc<8;oc++){int ch=n->ch[oc]; if(ch>=0) trav_count(ch,L,cm,cne,cnp);}
}
static void trav_fill(int node,int L,i32 **pm,i32 **pn)
{
    Node *n=&nd[node], *l=&nd[L];
    double dx=l->cx-n->cx, dy=l->cy-n->cy, dz=l->cz-n->cz;
    double d=sqrt(dx*dx+dy*dy+dz*dz);
    double RS=n->rad, RT=l->rad;
    double need = (RS>RT)? (RS/THETA+RT) : (RT/THETA+RS);
    if(d>=need){ *(*pm)++ = node; return; }
    if(n->isleaf){ *(*pn)++ = node; return; }
    for(int oc=0;oc<8;oc++){int ch=n->ch[oc]; if(ch>=0) trav_fill(ch,L,pm,pn);}
}

/* ---------------- near field ---------------- */
static inline __m256d invsqrt_pd(__m256d x){
    __m256d r=_mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(x)));
    __m256d h=_mm256_set1_pd(0.5), o=_mm256_set1_pd(1.5);
    r=_mm256_mul_pd(r,_mm256_sub_pd(o,_mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(x,r),r),h)));
    r=_mm256_mul_pd(r,_mm256_sub_pd(o,_mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(x,r),r),h)));
    return r;
}
#define EPSV _mm256_set1_pd(EPS2)

static const long long TMASK[4][4]={{0,0,0,0},{-1,0,0,0},{-1,-1,0,0},{-1,-1,-1,0}};
/* accumulate force on particle ii from cnt sources at s0; rev!=0 also applies reaction */
static inline void near_one(int ii,int s0,int cnt,int rev)
{
    __m256d xi=_mm256_set1_pd(px[ii]),yi=_mm256_set1_pd(py[ii]),zi=_mm256_set1_pd(pz[ii]);
    __m256d mi=_mm256_set1_pd(pm[ii]);
    __m256d sx=_mm256_setzero_pd(),sy=_mm256_setzero_pd(),sz=_mm256_setzero_pd();
    int j=0;
    for(;j+4<=cnt;j+=4){
        __m256d dx=_mm256_sub_pd(_mm256_loadu_pd(px+s0+j),xi);
        __m256d dy=_mm256_sub_pd(_mm256_loadu_pd(py+s0+j),yi);
        __m256d dz=_mm256_sub_pd(_mm256_loadu_pd(pz+s0+j),zi);
        __m256d r2=_mm256_fmadd_pd(dz,dz,_mm256_fmadd_pd(dy,dy,_mm256_fmadd_pd(dx,dx,EPSV)));
        __m256d iv3=invsqrt_pd(r2); iv3=_mm256_mul_pd(_mm256_mul_pd(iv3,iv3),iv3);
        __m256d f=_mm256_mul_pd(_mm256_loadu_pd(pm+s0+j),iv3);
        sx=_mm256_fmadd_pd(dx,f,sx); sy=_mm256_fmadd_pd(dy,f,sy); sz=_mm256_fmadd_pd(dz,f,sz);
        if(rev){
            __m256d g=_mm256_mul_pd(mi,iv3);
            _mm256_storeu_pd(acx+s0+j,_mm256_fnmadd_pd(dx,g,_mm256_loadu_pd(acx+s0+j)));
            _mm256_storeu_pd(acy+s0+j,_mm256_fnmadd_pd(dy,g,_mm256_loadu_pd(acy+s0+j)));
            _mm256_storeu_pd(acz+s0+j,_mm256_fnmadd_pd(dz,g,_mm256_loadu_pd(acz+s0+j)));
        }
    }
    if(j<cnt){
        __m256i mk=_mm256_loadu_si256((const __m256i*)TMASK[cnt-j]);
        __m256d dx=_mm256_sub_pd(_mm256_maskload_pd(px+s0+j,mk),xi);
        __m256d dy=_mm256_sub_pd(_mm256_maskload_pd(py+s0+j,mk),yi);
        __m256d dz=_mm256_sub_pd(_mm256_maskload_pd(pz+s0+j,mk),zi);
        __m256d r2=_mm256_fmadd_pd(dz,dz,_mm256_fmadd_pd(dy,dy,_mm256_fmadd_pd(dx,dx,EPSV)));
        __m256d iv3=invsqrt_pd(r2); iv3=_mm256_mul_pd(_mm256_mul_pd(iv3,iv3),iv3);
        __m256d f=_mm256_mul_pd(_mm256_maskload_pd(pm+s0+j,mk),iv3);
        sx=_mm256_fmadd_pd(dx,f,sx); sy=_mm256_fmadd_pd(dy,f,sy); sz=_mm256_fmadd_pd(dz,f,sz);
        if(rev){
            __m256d g=_mm256_mul_pd(mi,iv3);
            _mm256_maskstore_pd(acx+s0+j,mk,_mm256_fnmadd_pd(dx,g,_mm256_maskload_pd(acx+s0+j,mk)));
            _mm256_maskstore_pd(acy+s0+j,mk,_mm256_fnmadd_pd(dy,g,_mm256_maskload_pd(acy+s0+j,mk)));
            _mm256_maskstore_pd(acz+s0+j,mk,_mm256_fnmadd_pd(dz,g,_mm256_maskload_pd(acz+s0+j,mk)));
        }
    }
    double tt[4];
    _mm256_storeu_pd(tt,sx); acx[ii]+=tt[0]+tt[1]+tt[2]+tt[3];
    _mm256_storeu_pd(tt,sy); acy[ii]+=tt[0]+tt[1]+tt[2]+tt[3];
    _mm256_storeu_pd(tt,sz); acz[ii]+=tt[0]+tt[1]+tt[2]+tt[3];
}

static void near_pair(int A,int B)
{
    Node *na=&nd[A],*nb=&nd[B];
    int sa=na->start,cnta=na->count,sb=nb->start,cntb=nb->count;
    if(A==B){ for(int i=0;i<cnta;i++) near_one(sa+i,sa,cnta,0); return; }
    for(int i=0;i<cnta;i++) near_one(sa+i,sb,cntb,1);
}

/* ---------------- far field ---------------- */
static double *Lpad,*Gx,*Gy,*Gz,*Ms;

static void leaf_far(int li)
{
    int L=leafnode[li];
    Node *nl=&nd[L];
    memset(Lpad,0,sizeof(double)*PADCP);
    for(long t=moff[li]; t<moff[li+1]; t++){
        int S=mlist[t];
        computeT(nl->cx-nd[S].cx, nl->cy-nd[S].cy, nl->cz-nd[S].cz);
        const double *Ms0=mom+(size_t)S*CP;
        for(int k=0;k<CP;k++) Ms[k]=sgnK[k]*Ms0[k];
        for(int a=0;a<=P;a++) for(int b=0;b<=P-a;b++){
            conv_row(Lpad+poff[AROW(a,b,P)], Ms, T3+IDX3(a,b,0), plen[AROW(a,b,P)]);
        }
    }
    for(int a=0;a<=P-1;a++) for(int b=0;b<=P-1-a;b++){
        int len=P-a-b;
        const double *lx=Lpad+poff[AROW(a+1,b,P)];
        const double *ly=Lpad+poff[AROW(a,b+1,P)];
        const double *lz=Lpad+poff[AROW(a,b,P)]+1;
        double *gx=Gx+offPm1[a*P+b], *gy=Gy+offPm1[a*P+b], *gz=Gz+offPm1[a*P+b];
        const double *fp=factP+offP[AROW(a,b,P)];
        for(int c=0;c<len;c++){ double f=fp[c]; gx[c]=lx[c]*f; gy[c]=ly[c]*f; gz[c]=lz[c]*f; }
    }
    int s0=nl->start,cnt=nl->count;
    double Cx=nl->cx,Cy=nl->cy,Cz=nl->cz;
    double xp[24],yp[24],zp[24];
    for(int i=s0;i<s0+cnt;i++){
        double X=px[i]-Cx,Y=py[i]-Cy,Z=pz[i]-Cz;
        xp[0]=1; for(int a=1;a<P;a++) xp[a]=xp[a-1]*X;
        yp[0]=1; for(int b=1;b<P;b++) yp[b]=yp[b-1]*Y;
        zp[0]=1; for(int c=1;c<P;c++) zp[c]=zp[c-1]*Z;
        double sx=0,sy=0,sz=0;
        for(int a=0;a<=P-1;a++) for(int b=0;b<=P-1-a;b++){
            double xy=xp[a]*yp[b];
            const double *gx=Gx+offPm1[a*P+b], *gy=Gy+offPm1[a*P+b], *gz=Gz+offPm1[a*P+b];
            int len=P-a-b;
            for(int c=0;c<len;c++){ double w=xy*zp[c]; sx+=gx[c]*w; sy+=gy[c]*w; sz+=gz[c]*w; }
        }
        acx[i]+=sx; acy[i]+=sy; acz[i]+=sz;
    }
}

int main(int argc,char**argv)
{
    if(argc<3){fprintf(stderr,"usage: solve IN OUT\n");return 1;}
    const char *fin=argv[1],*fout=argv[2];
    const char *e;
    if((e=getenv("GALAXY_THETA"))) THETA=atof(e);
    if((e=getenv("GALAXY_NLEAF"))) NLEAF=atoi(e);
    if((e=getenv("GALAXY_VERBOSE"))) VERBOSE=atoi(e);
    int Pforce=-1; if((e=getenv("GALAXY_ORDER"))) Pforce=atoi(e);
    double limit=0; if((e=getenv("GALAXY_CPU_LIMIT_S"))) limit=atof(e);
    double safety=0.72; if((e=getenv("GALAXY_SAFETY"))) safety=atof(e);
    double ghz=2.5; if((e=getenv("GALAXY_GHZ"))) ghz=atof(e);

    tt0=now();
    FILE *f=fopen(fin,"rb"); if(!f){perror("in");return 1;}
    fseek(f,0,SEEK_END); long sz=ftell(f); fseek(f,0,SEEK_SET);
    N=(int)(sz/32);
    double *raw=(double*)malloc(sizeof(double)*4*(size_t)N);
    if(N>0 && fread(raw,sizeof(double)*4*(size_t)N,1,f)!=1){fprintf(stderr,"read fail\n");return 1;}
    fclose(f);

    double xmin=1e300,xmax=-1e300,ymin=1e300,ymax=-1e300,zmin=1e300,zmax=-1e300;
    for(int i=0;i<N;i++){
        double x=raw[4*i+1],y=raw[4*i+2],z=raw[4*i+3];
        if(x<xmin)xmin=x; if(x>xmax)xmax=x;
        if(y<ymin)ymin=y; if(y>ymax)ymax=y;
        if(z<zmin)zmin=z; if(z>zmax)zmax=z;
    }
    double ext=xmax-xmin; if(ymax-ymin>ext)ext=ymax-ymin; if(zmax-zmin>ext)ext=zmax-zmin;
    if(!(ext>0)) ext=1.0;
    double sc=((double)((1ULL<<NBITS)-2))/ext;
    double cx0=0.5*(xmin+xmax)-0.5*ext, cy0=0.5*(ymin+ymax)-0.5*ext, cz0=0.5*(zmin+zmax)-0.5*ext;
    double Cx=cx0+0.5*ext, Cy=cy0+0.5*ext, Cz=cz0+0.5*ext;

    mkey=(u64*)malloc(sizeof(u64)*(size_t)N);
    u32 *vidx=(u32*)malloc(sizeof(u32)*(size_t)N);
    for(int i=0;i<N;i++){
        u64 ix=(u64)((raw[4*i+1]-cx0)*sc), iy=(u64)((raw[4*i+2]-cy0)*sc), iz=(u64)((raw[4*i+3]-cz0)*sc);
        u64 lim=(1ULL<<NBITS)-1;
        if(ix>lim)ix=lim; if(iy>lim)iy=lim; if(iz>lim)iz=lim;
        u64 x=ix,y=iy,z=iz;
        x=(x|(x<<32))&0x1f00000000ffffULL; x=(x|(x<<16))&0x1f0000ff0000ffULL;
        x=(x|(x<< 8))&0x100f00f00f00f00fULL; x=(x|(x<< 4))&0x10c30c30c30c30c3ULL; x=(x|(x<<2))&0x1249249249249249ULL;
        y=(y|(y<<32))&0x1f00000000ffffULL; y=(y|(y<<16))&0x1f0000ff0000ffULL;
        y=(y|(y<< 8))&0x100f00f00f00f00fULL; y=(y|(y<< 4))&0x10c30c30c30c30c3ULL; y=(y|(y<<2))&0x1249249249249249ULL;
        z=(z|(z<<32))&0x1f00000000ffffULL; z=(z|(z<<16))&0x1f0000ff0000ffULL;
        z=(z|(z<< 8))&0x100f00f00f00f00fULL; z=(z|(z<< 4))&0x10c30c30c30c30c3ULL; z=(z|(z<<2))&0x1249249249249249ULL;
        mkey[i]=x|(y<<1)|(z<<2);
        vidx[i]=i;
    }
    {
        u64 *tk=(u64*)malloc(sizeof(u64)*(size_t)N); u32 *tv=(u32*)malloc(sizeof(u32)*(size_t)N);
        static int cnt[256];
        u64 *ck=mkey,*ok=tk; u32 *cv=vidx,*ov=tv;
        for(int pass=0;pass<8;pass++){
            int sh=pass*8; memset(cnt,0,sizeof(cnt));
            for(int i=0;i<N;i++) cnt[(int)((ck[i]>>sh)&0xff)]++;
            int sum=0; for(int j=0;j<256;j++){int c=cnt[j];cnt[j]=sum;sum+=c;}
            for(int i=0;i<N;i++){int b=(int)((ck[i]>>sh)&0xff);int p=cnt[b]++;ok[p]=ck[i];ov[p]=cv[i];}
            u64*t1=ck;ck=ok;ok=t1; u32*t2=cv;cv=ov;ov=t2;
        }
        if(ck!=mkey){memcpy(mkey,ck,sizeof(u64)*(size_t)N);memcpy(vidx,cv,sizeof(u32)*(size_t)N);}
        free(tk);free(tv);
    }
    px=(double*)malloc(sizeof(double)*(size_t)N); py=(double*)malloc(sizeof(double)*(size_t)N);
    pz=(double*)malloc(sizeof(double)*(size_t)N); pm=(double*)malloc(sizeof(double)*(size_t)N);
    orig=(u32*)malloc(sizeof(u32)*(size_t)N);
    for(int i=0;i<N;i++){ int j=vidx[i]; px[i]=raw[4*j+1];py[i]=raw[4*j+2];pz[i]=raw[4*j+3];pm[i]=raw[4*j];orig[i]=j; }
    free(raw); free(vidx);

    tt1=now();
    maxnodes = 8*(N/NLEAF+2)+4096;
    nd=(Node*)malloc(sizeof(Node)*(size_t)maxnodes);
    leafnode=(i32*)malloc(sizeof(i32)*(size_t)maxnodes);
    nnodes=0;
    build(0,N,0,Cx,Cy,Cz,ext*0.5);
    finish_tree();

    tt2=now();
    moff=(i32*)malloc(sizeof(i32)*(size_t)(nleaves+1));
    noff=(i32*)malloc(sizeof(i32)*(size_t)(nleaves+1));
    {
        long tm=0,tne=0,tnp=0;
        for(int l=0;l<nleaves;l++){
            long cm=0,cne=0,cnp=0; int L=leafnode[l];
            trav_count(0,L,&cm,&cne,&cnp);
            moff[l]=(i32)tm; noff[l]=(i32)tne; tm+=cm; tne+=cne; tnp+=cnp;
        }
        moff[nleaves]=(i32)tm; noff[nleaves]=(i32)tne;
        tot_m2l=tm; tot_near_entries=tne; tot_near_parts=tnp;
    }
    {
        double budget = (limit>0? limit : 60.0);
        double cyc = budget*ghz*1e9*safety;
        /* cost model (cycles):  m2l: 8.25*CP^1.65 per interaction
         *                       near: 4.5*(N/nleaves)*nearparts
         *                       p2m+l2p+misc: N*(4*CP+8) + 0.05s fixed */
        double nlavg=(double)N/(double)nleaves;
        double fixc  = 0.04*ghz*1e9 + 320.0*(double)N + 70.0*(double)tot_m2l;
        /* base counts were measured at THETA0; scale analytically for other theta */
        double TH0=THETA;
        double base_m2l=(double)tot_m2l, base_np=(double)tot_near_parts;
        int bestP=3; double bestTH=0.95; double besterr=1e300; double bestt=1e300;
        double ths[7]={0.45,0.50,0.56,0.62,0.70,0.80,0.95};
        for(int ti=0;ti<7;ti++){
            double th=ths[ti];
            double sc=pow(TH0/th,3.0);
            double tm=base_m2l*sc;
            double tnp=base_np*pow((1.0/th+1.0)/(1.0/TH0+1.0),3.0);
            double nearc=4.5*nlavg*tnp;
            int got=0;
            for(int pp=12;pp>=3;pp--){
                double cp=(double)(pp+1)*(pp+2)*(pp+3)/6.0;
                double est=tm*8.25*pow(cp,1.65)+nearc+fixc+4.0*cp*(double)N;
                if(est<=cyc){
                    double lg=(double)pp*log(0.82*th);
                    if(lg<besterr){besterr=lg;bestP=pp;bestTH=th;}
                    got=1; break;
                }
                if(pp==3 && est<bestt){ bestt=est; }
            }
            (void)got;
        }
        if(besterr>1e299){ bestP=3; bestTH=0.95; }   /* nothing fits: cheapest possible */
        if(Pforce>0) bestP=Pforce;
        P=bestP;
        if(fabs(THETA-bestTH)>1e-12){
            THETA=bestTH;
            long tm=0,tne=0,tnp=0;
            for(int l=0;l<nleaves;l++){long cm=0,cne=0,cnp=0; trav_count(0,leafnode[l],&cm,&cne,&cnp);
                moff[l]=(i32)tm; noff[l]=(i32)tne; tm+=cm; tne+=cne; tnp+=cnp;}
            moff[nleaves]=(i32)tm; noff[nleaves]=(i32)tne;
            tot_m2l=tm; tot_near_entries=tne; tot_near_parts=tnp;
        }
        if(VERBOSE) fprintf(stderr,"pick P=%d theta=%.2f m2l=%ld nearp=%ld\n",P,THETA,tot_m2l,tot_near_parts);
    }
    build_tables();
    if(VERBOSE) fprintf(stderr,"N=%d leaves=%d nodes=%d m2l=%ld nearent=%ld nearparts=%ld P=%d theta=%.2f nleaf=%d\n",
                        N,nleaves,nnodes,tot_m2l,tot_near_entries,tot_near_parts,P,THETA,NLEAF);
    T3=(double*)aligned_alloc(64,((sizeof(double)*(size_t)ST*ST*ST+63)/64)*64);
    memset(T3,0,sizeof(double)*(size_t)ST*ST*ST);
    bufA=(double*)aligned_alloc(64,((sizeof(double)*(size_t)ST*ST*ST+63)/64)*64);
    bufB=(double*)aligned_alloc(64,((sizeof(double)*(size_t)ST*ST*ST+63)/64)*64);
    memset(bufA,0,sizeof(double)*(size_t)ST*ST*ST); memset(bufB,0,sizeof(double)*(size_t)ST*ST*ST);
    Lpad=(double*)aligned_alloc(64,((sizeof(double)*PADCP+63)/64)*64);
    memset(Lpad,0,sizeof(double)*PADCP);
    Gx=(double*)malloc(sizeof(double)*CPm1);Gy=(double*)malloc(sizeof(double)*CPm1);Gz=(double*)malloc(sizeof(double)*CPm1);
    Ms=(double*)malloc(sizeof(double)*CP);
    tt3=now();
    compute_moments();
    tt4=now();

    mlist=(i32*)malloc(sizeof(i32)*(size_t)(tot_m2l+1));
    nlist=(i32*)malloc(sizeof(i32)*(size_t)(tot_near_entries+1));
    for(int l=0;l<nleaves;l++){
        int L=leafnode[l];
        i32 *pm=mlist+moff[l]; i32 *pn=nlist+noff[l];
        trav_fill(0,L,&pm,&pn);
    }
    tt5=now();
    acx=(double*)calloc((size_t)N,sizeof(double));acy=(double*)calloc((size_t)N,sizeof(double));acz=(double*)calloc((size_t)N,sizeof(double));
    for(int l=0;l<nleaves;l++) leaf_far(l);
    tt6=now();
    for(int l=0;l<nleaves;l++){
        int L=leafnode[l];
        for(long t=noff[l];t<noff[l+1];t++){
            int S=nlist[t];
            if(S<L) continue;
            near_pair(L,S);
        }
    }
    tt7=now();
    if(VERBOSE) fprintf(stderr,"io+sort=%.2f build=%.2f count=%.2f pickP=%.2f mom=%.2f fill=%.2f far=%.2f near=%.2f\n",
        tt1-tt0,tt2-tt1,(double)(tt3-tt2),0.0,tt4-tt3,tt5-tt4,tt6-tt5,tt7-tt6);
    {
        FILE *o=fopen(fout,"wb"); if(!o){perror("out");return 1;}
        double *full=(double*)malloc(sizeof(double)*3*(size_t)N);
        for(int i=0;i<N;i++){ int j=orig[i]; full[3*j]=acx[i]; full[3*j+1]=acy[i]; full[3*j+2]=acz[i]; }
        if(N>0 && fwrite(full,sizeof(double)*3,(size_t)N,o)!=(size_t)N){fprintf(stderr,"write fail\n");return 1;}
        fclose(o); free(full);
    }
    return 0;
}
