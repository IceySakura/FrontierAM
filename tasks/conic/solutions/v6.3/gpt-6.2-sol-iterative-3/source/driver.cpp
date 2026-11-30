#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

// Public C interfaces of the installed libarchive and the numerical kernels.
extern "C" {
struct archive;
struct archive_entry;
archive *archive_read_new();
int archive_read_support_format_zip_seekable(archive *);
int archive_read_open_filename(archive *, const char *, size_t);
int archive_read_next_header(archive *, archive_entry **);
const char *archive_entry_pathname(archive_entry *);
int64_t archive_entry_size(archive_entry *);
ssize_t archive_read_data(archive *, void *, size_t);
int archive_read_data_skip(archive *);
int archive_read_free(archive *);
archive *archive_write_new();
int archive_write_set_format_zip(archive *);
int archive_write_set_format_option(archive *, const char *, const char *, const char *);
int archive_write_open_filename(archive *, const char *);
int archive_write_header(archive *, archive_entry *);
ssize_t archive_write_data(archive *, const void *, size_t);
int archive_write_finish_entry(archive *);
int archive_write_free(archive *);
archive_entry *archive_entry_new();
void archive_entry_set_pathname(archive_entry *, const char *);
void archive_entry_set_size(archive_entry *, int64_t);
void archive_entry_set_filetype(archive_entry *, unsigned);
void archive_entry_set_perm(archive_entry *, unsigned);
void archive_entry_free(archive_entry *);
void canonical_csc(int, int *, int *, double *);
int fast_ipm(int,int,int,const int *,const int *,const int *,const double *,
             const int *,const int *,const double *,const double *,const double *,
             double,int,double,double,int,int,int,int,double,double *,double *,double *);
int fast_simple(int,int,int,const int *,const int *,const int *,const double *,
                const int *,const int *,const double *,const double *,const double *,
                double *,double *,double *);
int fast_reduce(int,int,int,const int *,const int *,const int *,const double *,
                const int *,const int *,const double *,const double *,const double *,
                double,int,double *,double *,double *);
int fast_low_rank(int,int,int,const int *,const int *,const int *,const double *,
                  const int *,const int *,const double *,const double *,const double *,
                  double,int,double *,double *,double *);
int fast_diagonal(int,int,int,const int *,const int *,const int *,const double *,
                  const int *,const int *,const double *,const double *,const double *,
                  double,int,double *,double *,double *);
int fast_box_qp(int,int,int,const int *,const int *,const int *,const double *,
                const int *,const int *,const double *,const double *,const double *,
                double,int,double *,double *,double *);
int fast_equality_qp(int,int,int,const int *,const int *,const int *,const double *,
                     const int *,const int *,const double *,const double *,const double *,
                     double,int,double *,double *,double *);
int fast_admm(int,int,int,const int *,const int *,const int *,const double *,
              const int *,const int *,const double *,const double *,const double *,
              double,int,int,int,int,double *,double *,double *);
int fast_check(int,int,int,const int *,const int *,const int *,const double *,
               const int *,const int *,const double *,const double *,const double *,
               int,double *,double *,double *);
}

namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<char>;
enum { ZERO, NONNEG, SOC, EXP, PSD };

void require(bool yes) {
    if (!yes) throw std::runtime_error("invalid or unsupported NPZ encoding");
}

struct Zip {
    archive *a = nullptr;
    const bool writing;
    archive_entry *entry = nullptr;
    explicit Zip(const char *name, bool write = false) : writing(write) {
        a=write ? archive_write_new() : archive_read_new();
        if (!a) throw std::bad_alloc();
        try {
            if (write) {
                require(archive_write_set_format_zip(a)==0);
                require(archive_write_set_format_option(a,"zip","compression","store")>=0);
                require(archive_write_open_filename(a,name)==0);
            } else {
                require(archive_read_support_format_zip_seekable(a)==0);
                require(archive_read_open_filename(a,name,65536)==0);
            }
        } catch (...) {
            if (write) archive_write_free(a); else archive_read_free(a);
            throw;
        }
    }
    ~Zip() {
        if (writing) archive_write_free(a); else archive_read_free(a);
    }
    bool next() { return archive_read_next_header(a,&entry)==0; }
    std::string_view name() const { return archive_entry_pathname(entry); }
    int64_t size() const { return archive_entry_size(entry); }
    Bytes read() {
        const int64_t n=size();
        require(n>0 && n<=1073741824);
        Bytes b(n);
        size_t done=0;
        while (done<b.size()) {
            ssize_t q=archive_read_data(a,b.data()+done,b.size()-done);
            require(q>0);
            done+=q;
        }
        return b;
    }
    void skip() { archive_read_data_skip(a); }
    void write(const char *name,const Bytes &header,const void *data,size_t size) {
        archive_entry *e=archive_entry_new();
        if (!e) throw std::bad_alloc();
        archive_entry_set_pathname(e,name);
        archive_entry_set_size(e,static_cast<int64_t>(header.size()+size));
        archive_entry_set_filetype(e,0100000);
        archive_entry_set_perm(e,0644);
        const int h=archive_write_header(a,e);
        archive_entry_free(e);
        require(h==0);
        require(archive_write_data(a,header.data(),header.size())==static_cast<ssize_t>(header.size()));
        if (size) require(archive_write_data(a,data,size)==static_cast<ssize_t>(size));
        require(archive_write_finish_entry(a)==0);
    }
};

void unicode(std::string &s,uint32_t u) {
    if (u<128) s.push_back(static_cast<char>(u));
    else if (u<2048) { s.push_back(0xC0|(u>>6)); s.push_back(0x80|(u&63)); }
    else if (u<65536) {
        s.push_back(0xE0|(u>>12)); s.push_back(0x80|((u>>6)&63)); s.push_back(0x80|(u&63));
    } else {
        s.push_back(0xF0|(u>>18)); s.push_back(0x80|((u>>12)&63));
        s.push_back(0x80|((u>>6)&63)); s.push_back(0x80|(u&63));
    }
}

struct Npy {
    Bytes data;
    std::string dtype;
    size_t offset;
    explicit Npy(Bytes d):data(std::move(d)) {
        require(data.size()>=10 && std::memcmp(data.data(),"\x93NUMPY",6)==0);
        const uint8_t major=data[6];
        size_t pre=8, size=0;
        const unsigned char *p=reinterpret_cast<const unsigned char *>(data.data());
        if (major==1) { size=p[8]+256u*p[9]; pre+=2; }
        else {
            require((major==2 || major==3) && data.size()>=12);
            size=p[8]+(p[9]<<8)+(p[10]<<16)+(static_cast<uint32_t>(p[11])<<24);
            pre+=4;
        }
        offset=pre+size;
        require(offset<=data.size());
        std::string_view h(data.data()+pre,size);
        size_t i=h.find("'descr'");
        if (i==h.npos) i=h.find("\"descr\"");
        require(i!=h.npos);
        i=h.find(':',i+7); require(i!=h.npos);
        i=h.find_first_of("'\"",i+1); require(i!=h.npos);
        const size_t j=h.find(h[i],i+1); require(j!=h.npos);
        dtype=h.substr(i+1,j-i-1);
        require(dtype.size()>=3);
    }
    size_t bytes() const { return data.size()-offset; }
    bool swapped() const { return dtype[0]=='>'; }
    std::vector<double> doubles() const {
        require(dtype.substr(1)=="f8" && bytes()%8==0);
        std::vector<double> v(bytes()/8);
        if (v.empty()) return v;
        if (!swapped()) std::memcpy(v.data(),data.data()+offset,bytes());
        else for (size_t i=0;i<v.size();++i) {
            uint64_t u;
            std::memcpy(&u,data.data()+offset+8*i,8);
            u=__builtin_bswap64(u);
            std::memcpy(v.data()+i,&u,8);
        }
        return v;
    }
    std::vector<int> integers() const {
        require(dtype[1]=='i' || dtype[1]=='u');
        int width=dtype[2]-'0';
        require((width==4 || width==8 || width==2 || width==1) && bytes()%width==0);
        std::vector<int> v(bytes()/width);
        if (v.empty()) return v;
        if (width==4 && !swapped()) std::memcpy(v.data(),data.data()+offset,bytes());
        else for (size_t i=0;i<v.size();++i) {
            const auto *p=reinterpret_cast<const uint8_t *>(data.data()+offset+width*i);
            uint64_t u=0;
            for (int w=0;w<width;++w) u|=static_cast<uint64_t>(p[swapped() ? width-1-w : w])<<(8*w);
            require(u<=INT32_MAX);
            v[i]=static_cast<int>(u);
        }
        return v;
    }
    std::string text() const {
        require(dtype[1]=='U' && bytes()%4==0);
        std::string result;
        result.reserve(bytes()/4);
        for (size_t i=offset;i<data.size();i+=4) {
            uint32_t u;
            std::memcpy(&u,data.data()+i,4);
            if (swapped()) u=__builtin_bswap32(u);
            if (u) unicode(result,u);
        }
        return result;
    }
};

// The metadata grammar is JSON. Only the cone list is interpreted.
class Json {
public:
    explicit Json(std::string s):data(std::move(s)) {}
    std::vector<int> cones() {
        std::vector<int> v;
        require(take('{'));
        bool found=false;
        if (!take('}')) do {
            auto k=string();
            require(take(':'));
            if (k=="cones") {
                require(!found);
                found=true;
                require(take('['));
                int off=0;
                if (!take(']')) {
                    do {
                        require(take('{'));
                        int type=-1, dim=-1;
                        do {
                            const auto field=string();
                            require(take(':'));
                            if (field=="dim") {
                                auto p=primitive();
                                auto parsed=std::from_chars(p.data(),p.data()+p.size(),dim);
                                require(parsed.ec==std::errc() && parsed.ptr==p.data()+p.size());
                            } else if (field=="type") {
                                const auto t=string();
                                if (t=="zero") type=ZERO;
                                else if (t=="nonnegative") type=NONNEG;
                                else if (t=="soc") type=SOC;
                                else if (t=="exponential") type=EXP;
                                else if (t=="psd") type=PSD;
                            } else skip(0);
                        } while (take(','));
                        require(take('}'));
                        require(type>=0 && dim>0 && (type!=SOC || dim>=2) && (type!=EXP || dim==3));
                        const int64_t width=type==PSD ? int64_t(dim)*(int64_t(dim)+1)/2 : dim;
                        require(width+off<INT32_MAX);
                        v.insert(v.end(),{type,off,static_cast<int>(width),0,0});
                        off+=static_cast<int>(width);
                    } while (take(','));
                    require(take(']'));
                }
            } else skip(0);
        } while (take(','));
        if (!data.empty() && i && data[i-1]!='}') require(take('}'));
        require(found);
        return v;
    }
private:
    std::string data;
    size_t i=0;
    void whitespace() {
        while (i<data.size() && (data[i]==' ' || data[i]=='\t' || data[i]=='\r' || data[i]=='\n')) ++i;
    }
    bool take(char c) {
        whitespace();
        if (i<data.size() && data[i]==c) { ++i; return true; }
        return false;
    }
    std::string string() {
        require(take('"'));
        std::string s;
        while (i<data.size()) {
            char c=data[i++];
            if (c=='"') return s;
            if (c=='\\') {
                require(i<data.size());
                c=data[i++];
                if (c=='u') {
                    require(i+4<=data.size());
                    uint32_t u=0;
                    auto r=std::from_chars(data.data()+i,data.data()+i+4,u,16);
                    require(r.ec==std::errc() && r.ptr==data.data()+i+4);
                    i+=4;
                    unicode(s,u);
                    continue;
                }
                if (c=='n') c='\n';
                else if (c=='r') c='\r';
                else if (c=='t') c='\t';
                else if (c=='b') c='\b';
                else if (c=='f') c='\f';
            }
            s.push_back(c);
        }
        throw std::runtime_error("unterminated JSON string");
    }
    std::string_view primitive() {
        whitespace();
        size_t b=i;
        while (i<data.size()) {
            const char c=data[i];
            if (c==','||c==']'||c=='}'||c==' '||c=='\t'||c=='\n'||c=='\r') break;
            ++i;
        }
        require(i>b);
        return std::string_view(data).substr(b,i-b);
    }
    void skip(int depth) {
        require(depth<=100);
        whitespace();
        require(i<data.size());
        if (data[i]=='"') { string(); return; }
        if (take('{')) {
            if (take('}')) return;
            do { string(); require(take(':')); skip(depth+1); } while (take(','));
            require(take('}'));
        } else if (take('[')) {
            if (take(']')) return;
            do { skip(depth+1); } while (take(','));
            require(take(']'));
        } else primitive();
    }
};

struct Matrix {
    std::vector<double> v;
    std::vector<int> p,i;
    void canonical(int n,int m) {
        require(p.size()==static_cast<size_t>(n)+1 && i.size()==v.size() && p.front()==0 &&
                p.back()>=0 && static_cast<size_t>(p.back())==v.size() && std::is_sorted(p.begin(),p.end()));
        for (int r:i) require(r>=0 && r<m);
        canonical_csc(n,p.data(),i.data(),v.data());
        v.resize(p.back()); i.resize(p.back());
    }
};

Bytes npy_header(std::string_view dtype,std::string_view shape) {
    std::string str="{'descr': '";
    str.append(dtype);
    str+="', 'fortran_order': False, 'shape': ";
    str.append(shape);
    str+=", }";
    const size_t padded=((10+str.size()+1+63)/64)*64-10;
    Bytes v(padded+10,' ');
    std::memcpy(v.data(),"\x93NUMPY\x01\x00",8);
    v[8]=padded&255; v[9]=padded>>8;
    std::memcpy(v.data()+10,str.data(),str.size());
    v.back()='\n';
    return v;
}

void save(const char *output,int status,const std::vector<double> &x,
          const std::vector<double> &s,const std::vector<double> &z) {
    const char *status_name[]={"unresolved","solved","primal_infeasible","dual_infeasible"};
    const std::string json=std::string("{\"schema_version\":1,\"status\":\"")+status_name[status]+"\"}";
    std::vector<uint32_t> u(json.begin(),json.end());
    Zip zip(output,true);
    zip.write("metadata_json.npy",npy_header("<U"+std::to_string(u.size()),"()"),u.data(),4*u.size());
    auto vector = [&](const char *n,const std::vector<double> &v) {
        zip.write(n,npy_header("<f8","("+std::to_string(v.size())+",)"),v.data(),8*v.size());
    };
    if (status==1 || status==3) { vector("x.npy",x); vector("s.npy",s); }
    if (status==1 || status==2) vector("z.npy",z);
}

int solve_psd2(const char *out,const Matrix &A,const Matrix &P,const std::vector<double> &q,
               const std::vector<double> &b,const std::vector<int> &blocks,double seconds,int debug) {
    const int n=q.size(), m=b.size(), nb=blocks.size()/5;
    Matrix a;
    a.p.resize(n+1);
    a.i.reserve(A.i.size()); a.v.reserve(A.v.size());
    std::vector<int> rmap(m,-1),cones=blocks,ids;
    std::vector<double> bb=b,x(n),s(m),z(m);
    constexpr double f=.7071067811865475244;
    for (int k=0;k<nb;++k) {
        int *u=cones.data()+5*k;
        if (u[0]!=PSD || u[2]!=3) continue;
        u[0]=SOC;
        const int l=u[1];
        rmap[l]=rmap[l+1]=rmap[l+2]=l;
        ids.push_back(l);
        bb[l]=(b[l]+b[l+2])*f;
        bb[l+1]=(b[l]-b[l+2])*f;
        bb[l+2]=b[l+1];
    }
    auto push=[&](int i,double v) { a.i.push_back(i); a.v.push_back(v); };
    for (int j=0;j<n;++j) {
        a.p[j]=a.i.size();
        for (int l=A.p[j];l<A.p[j+1];++l) {
            const int u=A.i[l],r=rmap[u];
            const double e=A.v[l];
            if (r<0) push(u,e);
            else if (u==r+1) push(r+2,e);
            else { push(r,f*e); push(r+1,(u==r ? f : -f)*e); }
        }
    }
    a.p[n]=a.i.size();
    canonical_csc(n,a.p.data(),a.i.data(),a.v.data());
    bool exp=false;
    for (int k=0;k<nb;++k) exp|=cones[5*k]==EXP;
    const int st=fast_ipm(n,m,nb,cones.data(),a.p.data(),a.i.data(),a.v.data(),P.p.data(),
                          P.i.data(),P.v.data(),q.data(),bb.data(),seconds,0,.984,.55,
                          8,85,debug,1,exp ? 3e-12 : 1e-8,x.data(),s.data(),z.data());
    if (st<1 || st>3) return 0;
    auto lift=[&](std::vector<double> &v) {
        for (int j:ids) {
            double a=v[j],b=v[j+1],c=v[j+2];
            v[j]=f*(a+b); v[j+1]=c; v[j+2]=f*(a-b);
        }
    };
    if (st!=2) lift(s);
    if (st!=3) lift(z);
    if (!fast_check(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),
                    P.v.data(),q.data(),b.data(),st,x.data(),s.data(),z.data())) return 0;
    save(out,st,x,s,z);
    return 1;
}

int solve_faces(const Matrix &A,const Matrix &P,const std::vector<double> &q,
                const std::vector<double> &b,const std::vector<int> &blocks,double seconds,int debug,
                std::vector<double> &x,std::vector<double> &s,std::vector<double> &z) {
    const int n=q.size(),m=b.size(),nb=blocks.size()/5;
    if (m>480000) return 0;
    std::vector<unsigned char> present(m);
    for (int k:A.i) present[k]=1;
    int nchange=0;
    for (int k=0;k<nb;++k) {
        const int *u=blocks.data()+5*k;
        nchange+=(u[0]==SOC && ((!present[u[1]] && b[u[1]]==0.) || u[2]==2)) ||
                 (u[0]==EXP && !present[u[1]+1] && b[u[1]+1]==0.);
    }
    if (!nchange) return 0;
    struct Row { int i=-1,j=-1; double a=1.,b=0.; };
    std::vector<Row> map(m);
    std::vector<int> cone,close;
    std::vector<std::pair<int,int>> apex;
    constexpr double f=.7071067811865475244;
    int mr=0;
    bool exp=false;
    auto append=[&](int kind,int d) {
        cone.insert(cone.end(),{kind,mr,d,0,0});
        mr+=d;
    };
    for (int k=0;k<nb;++k) {
        int t=blocks[5*k],j=blocks[5*k+1],d=blocks[5*k+2];
        if (t==SOC && !present[j] && b[j]==0.) {
            for (int l=1;l<d;++l) map[j+l].i=mr+l-1;
            apex.emplace_back(j,d);
            append(ZERO,d-1);
        } else if (t==SOC && d==2) {
            map[j]=Row{mr,mr+1,f,f};
            map[j+1]=Row{mr,mr+1,f,-f};
            append(NONNEG,2);
        } else if (t==EXP && !present[j+1] && b[j+1]==0.) {
            map[j]=Row{mr,-1,-1.,0.};
            map[j+2].i=mr+1;
            close.push_back(j);
            append(NONNEG,2);
        } else {
            for (int l=0;l<d;++l) map[j+l].i=mr+l;
            append(t,d);
            exp|=t==EXP;
        }
    }
    Matrix a;
    a.p.resize(n+1);
    a.i.reserve(A.i.size()); a.v.reserve(A.v.size());
    std::vector<double> br(mr),sr(mr),zr(mr);
    for (int j=0;j<m;++j) {
        const auto &r=map[j];
        if (r.i>=0) br[r.i]+=r.a*b[j];
        if (r.j>=0) br[r.j]+=r.b*b[j];
    }
    auto push=[&](int i,double v) { a.i.push_back(i); a.v.push_back(v); };
    for (int j=0;j<n;++j) {
        a.p[j]=a.i.size();
        for (int l=A.p[j];l<A.p[j+1];++l) {
            const auto &r=map[A.i[l]];
            if (r.i>=0) push(r.i,r.a*A.v[l]);
            if (r.j>=0) push(r.j,r.b*A.v[l]);
        }
    }
    a.p[n]=a.i.size();
    canonical_csc(n,a.p.data(),a.i.data(),a.v.data());
    const int nc=cone.size()/5;
    if (debug>=2) std::fprintf(stderr,"native fixed-face reduction, %d blocks\n",nchange);
    int st=fast_simple(n,mr,nc,cone.data(),a.p.data(),a.i.data(),a.v.data(),P.p.data(),
                       P.i.data(),P.v.data(),q.data(),br.data(),x.data(),sr.data(),zr.data());
    if (st<1 || st>3)
        st=fast_ipm(n,mr,nc,cone.data(),a.p.data(),a.i.data(),a.v.data(),P.p.data(),
                    P.i.data(),P.v.data(),q.data(),br.data(),seconds,0,.984,.55,8,75,
                    debug,1,exp ? 3e-12 : 1e-8,x.data(),sr.data(),zr.data());
    if (st<1 || st>3) return 0;
    auto lift=[&](const std::vector<double> &from,std::vector<double> &to) {
        for (int j=0;j<m;++j) {
            const auto &r=map[j];
            to[j]=(r.i>=0 ? r.a*from[r.i] : 0.)+(r.j>=0 ? r.b*from[r.j] : 0.);
        }
    };
    if (st!=2) lift(sr,s);
    if (st!=3) {
        lift(zr,z);
        for (auto [j,d]:apex) {
            double v=0.;
            for (int k=1;k<d;++k) v=std::hypot(v,z[j+k]);
            z[j]=v;
        }
        double mx=1.;
        if (!close.empty()) for (double v:A.v) mx=std::max(mx,std::abs(v));
        for (int j:close) {
            const double u=-z[j];
            if (u<=0.) continue;
            if (z[j+2]<=0.)
                z[j+2]=2e-13/(close.size()*(1+std::max(mx,std::abs(b[j+2]))));
            if (!(z[j+2]>0.)) return 0;
            z[j+1]=u*(std::log(u)-std::log(z[j+2])-1.);
        }
    }
    return fast_check(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),
                      P.v.data(),q.data(),b.data(),st,x.data(),s.data(),z.data());
}

int solve_path(const char *in,const char *out,Clock::time_point start,int debug) {
    std::vector<int> blocks;
    int64_t azip=-1;
    bool metadata=false, quadratic=true, exp=false, poly=true, eq_only=true,has_psd2=false;
    {
        Zip zip(in);
        while (zip.next()) {
            auto key=zip.name();
            if (key=="metadata_json.npy") {
                blocks=Json(Npy(zip.read()).text()).cones();
                metadata=true;
            } else if (key=="P_data.npy" && zip.size()<1024) quadratic=Npy(zip.read()).bytes()!=0;
            else if (key=="A_data.npy") { azip=zip.size(); zip.skip(); }
            else zip.skip();
        }
    }
    require(metadata);
    for (size_t i=0;i<blocks.size();i+=5) {
        const int t=blocks[i];
        if (t==PSD && blocks[i+2]>3) return 0;
        has_psd2 |= t==PSD && blocks[i+2]==3;
        exp |= t==EXP;
        poly &= t==ZERO || t==NONNEG || (t==PSD && blocks[i+2]==1);
        eq_only &= t==ZERO;
    }
    // The LP backend owns general polyhedra. Inexpensive small models can
    // still benefit from the direct tests for bounds and free columns.
    if (poly && !quadratic && azip>32'768) return 0;
    Matrix A,P;
    std::vector<double> q,b;
    unsigned flags=0;
    {
        Zip zip(in);
        while (zip.next()) {
            auto k=zip.name();
            if (k=="q.npy") { q=Npy(zip.read()).doubles(); flags|=1; }
            else if (k=="b.npy") { b=Npy(zip.read()).doubles(); flags|=2; }
            else if (k=="A_data.npy") { A.v=Npy(zip.read()).doubles(); flags|=4; }
            else if (k=="A_indices.npy") { A.i=Npy(zip.read()).integers(); flags|=8; }
            else if (k=="A_indptr.npy") { A.p=Npy(zip.read()).integers(); flags|=16; }
            else if (k=="P_data.npy") { P.v=Npy(zip.read()).doubles(); flags|=32; }
            else if (k=="P_indices.npy") { P.i=Npy(zip.read()).integers(); flags|=64; }
            else if (k=="P_indptr.npy") { P.p=Npy(zip.read()).integers(); flags|=128; }
            else zip.skip();
            if (flags==255) break;
        }
    }
    require(flags==255);
    const int n=q.size(),m=b.size(), nb=blocks.size()/5;
    require((nb ? blocks[5*(nb-1)+1]+blocks[5*(nb-1)+2] : 0)==m);
    if (!n) return 0;
    A.canonical(n,m); P.canonical(n,n);
    auto elapsed=[&](){return std::chrono::duration<double>(Clock::now()-start).count();};
    const double nz=A.v.size()+P.v.size(), size=n+m;
    const bool small=size<16000 && nz<160000;
    const double longrun=std::min(50.,1.2+6e-6*nz+8e-5*size);
    double short_time=std::min(.845-elapsed(),.22+6e-6*nz+1.5e-4*size);
    if (has_psd2)
        return solve_psd2(out,A,P,q,b,blocks,small ? std::clamp(short_time,.06,.36) :
                          std::min(8.,longrun),debug);
    std::vector<double> x(n),s(m),z(m);
    int st=0;
    if (poly || nz<=500000.) {
        st=fast_simple(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                       q.data(),b.data(),x.data(),s.data(),z.data());
    }
    if (st>=1 && st<=3) {
        save(out,st,x,s,z);
        return 1;
    }
    if (poly && !quadratic) return 0;
    if (n>=180 && P.v.size()>=14ULL*n) {
        double w=std::min(8.,.4+.40*longrun);
        if (small) w=std::max(.13,std::min(.44,.66-elapsed()));
        st=fast_low_rank(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                         q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
        if (st>=1 && st<=3) {
            save(out,st,x,s,z);
            return 1;
        }
    }
    if (poly && !P.v.empty() && P.v.size()<=q.size()) {
        double w=small ? .095 : std::min(1.1,.16+1e-6*nz);
        st=fast_diagonal(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                         q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
        if (st>=1 && st<=3) {
            save(out,st,x,s,z);
            return 1;
        }
    }
    if (poly && P.v.size()>q.size() && A.v.size()<=b.size()) {
        double w=std::min(.31,.085+9e-9*nz);
        st=fast_box_qp(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                       q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
        if (st>=1 && st<=3) {
            save(out,st,x,s,z);
            return 1;
        }
    }
    if (n>=15 && !exp) {
        double w=small ? std::max(.08,std::min(.42,.68-elapsed())) : .7*longrun;
        st=fast_reduce(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                       q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
        if (st>=1 && st<=3) {
            save(out,st,x,s,z);
            return 1;
        }
    }
    if (poly && !eq_only && n>=1250 && n<=6400 && m<7LL*n &&
        P.v.size()>.16*double(n)*n && elapsed()<1.8) {
        return 3; // A dense active-set trial before the generic saddle solve.
    }
    auto solve = [&](double seconds,int mode,double r,double delta,int eql) {
        return fast_ipm(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),
                        P.p.data(),P.i.data(),P.v.data(),q.data(),b.data(),seconds,mode,delta,
                        .55,eql,100,debug,1,r,x.data(),s.data(),z.data());
    };
    short_time=std::min(short_time,.845-elapsed());
    st=solve(small ? std::max(.085,short_time) : longrun,0,exp ? 3e-12 : 1e-8,.985,8);
    if (!(st>=1 && st<=3) && !poly && (elapsed()<.61 || (!small && elapsed()<8.))) {
        const double t=small ? std::min(.18,.75-elapsed()) : std::min(3.,longrun*.4);
        const int res=solve_faces(A,P,q,b,blocks,t,debug,x,s,z);
        if (res) st=res;
    }
    if (!(st>=1 && st<=3) && eq_only && P.v.size()==q.size() && (elapsed()<.63 || !small)) {
        double w=small ? std::max(.075,.80-elapsed()) : std::min(6.,.6*longrun);
        int sr=fast_equality_qp(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),
                                P.v.data(),q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
        if (sr>=1 && sr<=3) st=sr;
        else st=0;
    }
    if (!(st>=1 && st<=3) && !poly && (elapsed()<.61 || !small))
        st=solve(small ? std::max(.06,.30-elapsed()) : .65*longrun,
                 exp ? 1 : 0,exp ? 1e-9 : 3e-10,.975,12);
    if (!(st>=1 && st<=3) && exp && n>=15 && (elapsed()<.62 || !small)) {
        double w=small ? std::max(.065,.77-elapsed()) : .6*longrun;
        st=fast_reduce(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                       q.data(),b.data(),w,debug,x.data(),s.data(),z.data());
    }
    if (!(st>=1 && st<=3) && poly && n>=500 && !P.v.empty() && (elapsed()<.49 || !small)) {
        if (st==4 && elapsed()<.32)
            st=solve(small ? std::max(.06,.50-elapsed()) : std::min(2.3,.26*longrun),
                     0,3e-10,.978,13);
        double w=small ? std::max(.075,.79-elapsed()) : std::min(4.5,.45*longrun);
        if (!(st>=1 && st<=3))
            st=fast_admm(n,m,nb,blocks.data(),A.p.data(),A.i.data(),A.v.data(),P.p.data(),P.i.data(),P.v.data(),
                         q.data(),b.data(),w,debug,1,1800,st==4,x.data(),s.data(),z.data());
    }
    if (st>=1 && st<=3) {
        save(out,st,x,s,z);
        if (debug) std::fprintf(stderr,"native process pipeline %.4fs, status %d\n",elapsed(),st);
        return 1;
    }
    return 2; // Native solver ran, but did not verify a result.
}
} // namespace

int main(int argc,char **argv) {
    const auto started=Clock::now();
    const char *in=nullptr,*out=nullptr,*python=nullptr;
    for (int j=1;j<argc;++j) {
        const std::string_view a=argv[j];
        if (j+1>=argc) return 2;
        if (a=="--input") in=argv[++j];
        else if (a=="--output") out=argv[++j];
        else if (a=="--fallback") python=argv[++j];
        else return 2;
    }
    if (!in || !out || !python) return 2;
    int st=0;
    const char *dbg=std::getenv("CONIC_DEBUG");
    try {
        st=solve_path(in,out,started,dbg ? std::atoi(dbg):0);
        if (st==1) return 0;
    } catch (const std::exception &e) {
        if (dbg && std::atoi(dbg)>0) std::fprintf(stderr,"native reader: %s\n",e.what());
    }
    if (st==2 || st==3) {
        const double e=std::chrono::duration<double>(Clock::now()-started).count();
        const auto d=std::to_string(e);
        setenv(st==2 ? "CONIC_NATIVE_TIME" : "CONIC_PRE_TIME",d.c_str(),1);
    }
    execlp("python","python",python,"--input",in,"--output",out,static_cast<char *>(nullptr));
    return 2;
}
