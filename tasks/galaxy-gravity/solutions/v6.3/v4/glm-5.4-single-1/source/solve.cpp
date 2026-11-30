#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace std;

// Octupole (order-3) Cartesian multipole tree code with exact Plummer-softened
// derivative tensors.  Moments are symmetric tensors about each node centre.

struct Node {
    double cx, cy, cz;      // bounding-box centre
    double hx, hy, hz;      // half extents
    double m0;
    double m1[3];
    double m2[6];           // xx yy zz xy xz yz
    double m3[10];          // xxx yyy zzz xxy xxz yyx yyz zzx zzy xyz
    int l, r;               // children (-1 for leaf)
    int b, e;               // particle range for leaf
};

static vector<Node> nd;
static vector<uint64_t> mkeys;
static vector<double> px, py, pz, pm, ox, oy, oz;
static int N;
static double EPS2 = 1e-4;
static int BUCKET = 16;
static double THETA = 0.8;
static double MIND2 = -1.0;

static inline void addShifted(Node &p, const Node &c, double wx, double wy, double wz) {
    double m = c.m0;
    p.m0 += m;
    p.m1[0] += c.m1[0] + m*wx;
    p.m1[1] += c.m1[1] + m*wy;
    p.m1[2] += c.m1[2] + m*wz;
    const double *a = c.m1; const double *Q = c.m2; const double *T = c.m3;
    p.m2[0] += Q[0] + 2*wx*a[0] + m*wx*wx;
    p.m2[1] += Q[1] + 2*wy*a[1] + m*wy*wy;
    p.m2[2] += Q[2] + 2*wz*a[2] + m*wz*wz;
    p.m2[3] += Q[3] + wx*a[1] + wy*a[0] + m*wx*wy;
    p.m2[4] += Q[4] + wx*a[2] + wz*a[0] + m*wx*wz;
    p.m2[5] += Q[5] + wy*a[2] + wz*a[1] + m*wy*wz;
    p.m3[0] += T[0] + 3*wx*Q[0] + 3*wx*wx*a[0] + m*wx*wx*wx;
    p.m3[1] += T[1] + 3*wy*Q[1] + 3*wy*wy*a[1] + m*wy*wy*wy;
    p.m3[2] += T[2] + 3*wz*Q[2] + 3*wz*wz*a[2] + m*wz*wz*wz;
    p.m3[3] += T[3] + 2*wx*Q[3] + wy*Q[0] + wx*wx*a[1] + 2*wx*wy*a[0] + m*wx*wx*wy;
    p.m3[4] += T[4] + 2*wx*Q[4] + wz*Q[0] + wx*wx*a[2] + 2*wx*wz*a[0] + m*wx*wx*wz;
    p.m3[5] += T[5] + 2*wy*Q[3] + wx*Q[1] + wy*wy*a[0] + 2*wy*wx*a[1] + m*wy*wy*wx;
    p.m3[6] += T[6] + 2*wy*Q[5] + wz*Q[1] + wy*wy*a[2] + 2*wy*wz*a[1] + m*wy*wy*wz;
    p.m3[7] += T[7] + 2*wz*Q[4] + wx*Q[2] + wz*wz*a[0] + 2*wz*wx*a[2] + m*wz*wz*wx;
    p.m3[8] += T[8] + 2*wz*Q[5] + wy*Q[2] + wz*wz*a[1] + 2*wz*wy*a[2] + m*wz*wz*wy;
    p.m3[9] += T[9] + wx*Q[5] + wy*Q[4] + wz*Q[3] + wx*wy*a[2] + wx*wz*a[1] + wy*wz*a[0] + m*wx*wy*wz;
}

static int build(int b, int e) {
    int id = (int)nd.size();
    nd.push_back(Node());
    double mnx=1e300,mny=1e300,mnz=1e300,mxx=-1e300,mxy=-1e300,mxz=-1e300;
    for (int i=b;i<e;i++) {
        double x=px[i],y=py[i],z=pz[i];
        if(x<mnx)mnx=x; if(x>mxx)mxx=x;
        if(y<mny)mny=y; if(y>mxy)mxy=y;
        if(z<mnz)mnz=z; if(z>mxz)mxz=z;
    }
    nd[id].cx=0.5*(mnx+mxx); nd[id].cy=0.5*(mny+mxy); nd[id].cz=0.5*(mnz+mxz);
    nd[id].hx=0.5*(mxx-mnx); nd[id].hy=0.5*(mxy-mny); nd[id].hz=0.5*(mxz-mnz);
    nd[id].b=b; nd[id].e=e; nd[id].l=nd[id].r=-1;
    if (e-b <= BUCKET) {
        double m0=0, m1[3]={0,0,0}, m2[6]={0,0,0,0,0,0}, m3[10]={0,0,0,0,0,0,0,0,0,0};
        double cx=nd[id].cx, cy=nd[id].cy, cz=nd[id].cz;
        for (int i=b;i<e;i++) {
            double m=pm[i], x=px[i]-cx, y=py[i]-cy, z=pz[i]-cz;
            m0 += m;
            m1[0]+=m*x; m1[1]+=m*y; m1[2]+=m*z;
            m2[0]+=m*x*x; m2[1]+=m*y*y; m2[2]+=m*z*z;
            m2[3]+=m*x*y; m2[4]+=m*x*z; m2[5]+=m*y*z;
            m3[0]+=m*x*x*x; m3[1]+=m*y*y*y; m3[2]+=m*z*z*z;
            m3[3]+=m*x*x*y; m3[4]+=m*x*x*z; m3[5]+=m*y*y*x;
            m3[6]+=m*y*y*z; m3[7]+=m*z*z*x; m3[8]+=m*z*z*y; m3[9]+=m*x*y*z;
        }
        nd[id].m0=m0;
        memcpy(nd[id].m1,m1,sizeof(m1));
        memcpy(nd[id].m2,m2,sizeof(m2));
        memcpy(nd[id].m3,m3,sizeof(m3));
        return id;
    }
    uint64_t xr = mkeys[b] ^ mkeys[e-1];
    int mid;
    if (xr) {
        int bit = 63 - __builtin_clzll(xr);
        mid = b;
        while (mid < e && !((mkeys[mid] >> bit) & 1ULL)) mid++;
        if (mid == b || mid == e) mid = (b+e) >> 1;
    } else {
        mid = (b+e) >> 1;
    }
    int L=build(b,mid), R=build(mid,e);
    Node &p=nd[id];
    memset(&p.m0,0,sizeof(double)*(1+3+6+10));
    addShifted(p, nd[L], nd[L].cx-p.cx, nd[L].cy-p.cy, nd[L].cz-p.cz);
    addShifted(p, nd[R], nd[R].cx-p.cx, nd[R].cy-p.cy, nd[R].cz-p.cz);
    p.l=L; p.r=R;
    return id;
}

// evaluate softened octupole acceleration at (x,y,z) relative to node centre
static inline void evalNode(const Node &n, double x, double y, double z,
                            double &ax, double &ay, double &az) {
    double r2=x*x+y*y+z*z+EPS2;
    double rho=sqrt(r2);
    double ir3=1.0/(r2*rho);
    double ir5=ir3/r2;
    double mdotr=n.m1[0]*x+n.m1[1]*y+n.m1[2]*z;
    double mrx=n.m2[0]*x+n.m2[3]*y+n.m2[4]*z;
    double mry=n.m2[3]*x+n.m2[1]*y+n.m2[5]*z;
    double mrz=n.m2[4]*x+n.m2[5]*y+n.m2[2]*z;
    double tr2=n.m2[0]+n.m2[1]+n.m2[2];
    double rmr=x*mrx+y*mry+z*mrz;
    ax += (-n.m0*x + n.m1[0])*ir3 + (-3*mdotr*x + 3*mrx + 1.5*tr2*x - 7.5*rmr*x/r2)*ir5;
    ay += (-n.m0*y + n.m1[1])*ir3 + (-3*mdotr*y + 3*mry + 1.5*tr2*y - 7.5*rmr*y/r2)*ir5;
    az += (-n.m0*z + n.m1[2])*ir3 + (-3*mdotr*z + 3*mrz + 1.5*tr2*z - 7.5*rmr*z/r2)*ir5;
}

static inline void direct(int i, int j) {
    double dx=px[j]-px[i], dy=py[j]-py[i], dz=pz[j]-pz[i];
    double r2=dx*dx+dy*dy+dz*dz+EPS2;
    double w=pm[j]/(r2*sqrt(r2));
    ox[i]+=w*dx; oy[i]+=w*dy; oz[i]+=w*dz;
}

int main(int argc,char**argv){
    if(getenv("GBUCKET")) BUCKET=atoi(getenv("GBUCKET"));
    if(getenv("GTHETA")) THETA=atof(getenv("GTHETA"));
    if(getenv("GMIND2")) MIND2=atof(getenv("GMIND2"));
    if(argc<3){fprintf(stderr,"usage: solve input output\n");return 2;}
    FILE*fi=fopen(argv[1],"rb");
    if(!fi){perror("input");return 1;}
    fseek(fi,0,SEEK_END); long fs=ftell(fi); fseek(fi,0,SEEK_SET);
    N=(int)(fs/32);
    vector<double> buf(4*(size_t)N);
    if(fread(buf.data(),32,N,fi)!=(size_t)N){fprintf(stderr,"read error\n");return 1;}
    fclose(fi);
    px.resize(N); py.resize(N); pz.resize(N); pm.resize(N);
    ox.assign(N,0); oy.assign(N,0); oz.assign(N,0);
    for(int i=0;i<N;i++){pm[i]=buf[4*i];px[i]=buf[4*i+1];py[i]=buf[4*i+2];pz[i]=buf[4*i+3];}
    vector<double>().swap(buf);

    // Morton order
    double mnx=1e300,mny=1e300,mnz=1e300,mxx=-1e300,mxy=-1e300,mxz=-1e300;
    for(int i=0;i<N;i++){
        if(px[i]<mnx)mnx=px[i]; if(px[i]>mxx)mxx=px[i];
        if(py[i]<mny)mny=py[i]; if(py[i]>mxy)mxy=py[i];
        if(pz[i]<mnz)mnz=pz[i]; if(pz[i]>mxz)mxz=pz[i];
    }
    double sx=(1<<21)-1, sy=(1<<21)-1, sz=(1<<21)-1;
    if(mxx>mnx)sx/=(mxx-mnx); else sx=0;
    if(mxy>mny)sy/=(mxy-mny); else sy=0;
    if(mxz>mnz)sz/=(mxz-mnz); else sz=0;
    vector<pair<uint64_t,int>> keys(N);
    for(int i=0;i<N;i++){
        uint64_t ix=(uint64_t)((px[i]-mnx)*sx), iy=(uint64_t)((py[i]-mny)*sy), iz=(uint64_t)((pz[i]-mnz)*sz);
        uint64_t k=0;
        for(int b=0;b<21;b++){
            k |= ((ix>>b)&1ULL)<<(3*b);
            k |= ((iy>>b)&1ULL)<<(3*b+1);
            k |= ((iz>>b)&1ULL)<<(3*b+2);
        }
        keys[i]={k,i};
    }
    sort(keys.begin(),keys.end());
    vector<double> nx(N),ny(N),nz(N),nm(N);
    vector<int> orig(N);
    for(int i=0;i<N;i++){int j=keys[i].second;orig[i]=j;nm[i]=pm[j];nx[i]=px[j];ny[i]=py[j];nz[i]=pz[j];}
    px.swap(nx); py.swap(ny); pz.swap(nz); pm.swap(nm);
    // keys retained for octree construction
    mkeys.assign(N,0);
    for(int i=0;i<N;i++) mkeys[i]=keys[i].first;
    vector<pair<uint64_t,int>>().swap(keys);
    vector<double>().swap(nx); vector<double>().swap(ny); vector<double>().swap(nz); vector<double>().swap(nm);

    if(N > 131072) THETA = 0.7;
    nd.reserve(2*N/BUCKET+16);
    int root=build(0,N);

    // traverse per leaf bucket
    vector<int> stack(256);
    double invTheta=1.0/THETA;
    if(MIND2>0) invTheta=0.0;
    for(int L=0; L<(int)nd.size(); L++){
        if(nd[L].l>=0) continue;
        double bcx=nd[L].cx, bcy=nd[L].cy, bcz=nd[L].cz;
        int sp=0; stack[sp++]=root;
        int lb=nd[L].b, le=nd[L].e;
        while(sp){
            int id=stack[--sp];
            const Node &n=nd[id];
            double dx=bcx-n.cx, dy=bcy-n.cy, dz=bcz-n.cz;
            double d2=dx*dx+dy*dy+dz*dz;
            double size=2.0*max(n.hx,max(n.hy,n.hz));
            if(d2 > (size*invTheta)*(size*invTheta)){
                for(int i=lb;i<le;i++){
                    double x=px[i]-n.cx, y=py[i]-n.cy, z=pz[i]-n.cz;
                    double ax=0,ay=0,az=0;
                    evalNode(n,x,y,z,ax,ay,az);
                    ox[i]+=ax; oy[i]+=ay; oz[i]+=az;
                }
            } else if(n.l<0){
                for(int i=lb;i<le;i++){
                    for(int j=n.b;j<n.e;j++){
                        if(i==j) continue;
                        double dx=px[j]-px[i], dy=py[j]-py[i], dz=pz[j]-pz[i];
                        double r2=dx*dx+dy*dy+dz*dz+EPS2;
                        double w=pm[j]/(r2*sqrt(r2));
                        ox[i]+=w*dx; oy[i]+=w*dy; oz[i]+=w*dz;
                    }
                }
            } else {
                stack[sp++]=n.l; stack[sp++]=n.r;
            }
        }
    }

    FILE*fo=fopen(argv[2],"wb");
    if(!fo){perror("output");return 1;}
    vector<double> out(3*(size_t)N);
    for(int i=0;i<N;i++){int j=orig[i];out[3*j]=ox[i];out[3*j+1]=oy[i];out[3*j+2]=oz[i];}
    fwrite(out.data(),24,N,fo);
    fclose(fo);
    return 0;
}
