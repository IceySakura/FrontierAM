#include <cerrno>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include "native.cpp"

struct JsonScalar {
    bool is_string=false;
    std::string text;
    double number=0;
};

// A scalar-object JSON parser, matching the protocol's metadata grammar.
class JsonObjectParser {
    const std::string &s;
    size_t p=0;
    void ws() { while (p<s.size() && std::isspace((unsigned char)s[p])) ++p; }
    void expect(char c) {
        ws();
        if (p==s.size() || s[p++]!=c) throw std::runtime_error("JSON syntax");
    }
    std::string string() {
        expect('"');
        std::string out;
        while (p<s.size()) {
            unsigned char c=s[p++];
            if (c=='"') return out;
            if (c<32) throw std::runtime_error("JSON string");
            if (c!='\\') { out.push_back(c); continue; }
            if (p==s.size()) throw std::runtime_error("JSON escape");
            c=s[p++];
            switch (c) {
                case '"': case '\\': case '/': out.push_back(c); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned code=0;
                    for (int i=0;i<4;++i) {
                        if (p==s.size()) throw std::runtime_error("JSON unicode");
                        char h=s[p++];
                        unsigned v=(h>='0'&&h<='9')?h-'0':
                            (h>='a'&&h<='f')?h-'a'+10:
                            (h>='A'&&h<='F')?h-'A'+10:16;
                        if (v==16) throw std::runtime_error("JSON unicode");
                        code=code*16+v;
                    }
                    if (code<128) out.push_back(code);
                    else if (code<2048) {
                        out.push_back(0xc0|(code>>6)); out.push_back(0x80|(code&63));
                    } else {
                        out.push_back(0xe0|(code>>12));
                        out.push_back(0x80|((code>>6)&63)); out.push_back(0x80|(code&63));
                    }
                    break;
                }
                default: throw std::runtime_error("JSON escape");
            }
        }
        throw std::runtime_error("JSON string termination");
    }
    double number() {
        ws();
        size_t start=p;
        if (p<s.size() && s[p]=='-') ++p;
        if (p==s.size()) throw std::runtime_error("JSON number");
        if (s[p]=='0') ++p;
        else {
            if (s[p]<'1'||s[p]>'9') throw std::runtime_error("JSON number");
            while (p<s.size() && std::isdigit((unsigned char)s[p])) ++p;
        }
        if (p<s.size() && s[p]=='.') {
            ++p; size_t first=p;
            while (p<s.size() && std::isdigit((unsigned char)s[p])) ++p;
            if (p==first) throw std::runtime_error("JSON fraction");
        }
        if (p<s.size() && (s[p]=='e'||s[p]=='E')) {
            ++p;
            if (p<s.size() && (s[p]=='+'||s[p]=='-')) ++p;
            size_t first=p;
            while (p<s.size() && std::isdigit((unsigned char)s[p])) ++p;
            if (p==first) throw std::runtime_error("JSON exponent");
        }
        std::string token=s.substr(start,p-start);
        char *end;
        double x=std::strtod(token.c_str(),&end);
        if (*end || !std::isfinite(x)) throw std::runtime_error("JSON numeric range");
        return x;
    }
public:
    explicit JsonObjectParser(const std::string &text):s(text) {}
    std::map<std::string,JsonScalar> parse() {
        std::map<std::string,JsonScalar> result;
        expect('{');
        ws();
        if (p<s.size() && s[p]=='}') ++p;
        else {
            while (true) {
                auto key=string();
                expect(':');
                ws();
                JsonScalar v;
                if (p<s.size() && s[p]=='"') { v.is_string=true; v.text=string(); }
                else v.number=number();
                if (!result.emplace(key,std::move(v)).second)
                    throw std::runtime_error("duplicate JSON field");
                ws();
                if (p<s.size() && s[p]=='}') { ++p; break; }
                expect(',');
            }
        }
        ws();
        if (p!=s.size()) throw std::runtime_error("trailing JSON bytes");
        return result;
    }
};

template<class T> static void read_items(T *data,size_t count) {
    if (count && std::fread(data,sizeof(T),count,stdin)!=count)
        throw std::runtime_error("incomplete protocol input");
}

static void write_result(const std::vector<double> &y) {
    for (double x:y)
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite result");
    if (std::fwrite(y.data(),sizeof(double),y.size(),stdout)!=y.size() ||
        std::fflush(stdout)) throw std::runtime_error("output failure");
}

struct Coefficients {
    std::vector<double> a,s,atail,stail;
    std::vector<long double> la,ls;
    explicit Coefficients(long double z) {
        if (z==0) {
            a={1};s={1};atail={0};stail={0};
            la={1};ls={1};
            return;
        }
        int m=std::max(24,int(std::sqrt(2*z*90)+120));
        std::vector<long double> c(m+2,0);
        if (z<0.001L) {
            long double lead=std::exp(-z);
            for (int k=0;k<=m;++k) {
                long double term=1, sum=1;
                for (int j=1;j<30;++j) {
                    term*=z*z/(4*j*(j+k));
                    sum+=term;
                    if (term<1e-25L*sum) break;
                }
                c[k]=lead*sum;
                lead*=z/(2*(k+1));
            }
        } else {
            c[m]=1;
            for (int k=m;k>0;--k) c[k-1]=c[k+1]+(2*k/z)*c[k];
            long double norm=c[0];
            for (int k=1;k<=m;++k) norm+=2*c[k];
            for (auto &x:c) x/=norm;
        }
        a.resize(m+1);s.assign(m+1,0);
        la.resize(m+1);ls.assign(m+1,0);
        atail.assign(m+1,0);stail.assign(m+1,0);
        for (int k=0;k<=m;++k) a[k]=la[k]=(k==0?c[k]:2*c[k]);
        s[0]=ls[0]=c[0]+c[1];
        long double tail=0, distance=0;
        for (int k=m-1;k>=1;--k) {
            tail+=2*c[k+1];
            distance+=tail;
            s[k]=ls[k]=2*distance/z;
        }
        long double ta=0,ts=0;
        for (int k=m-1;k>=0;--k) {
            ta+=a[k+1]; ts+=s[k+1];
            atail[k]=ta; stail[k]=ts;
        }
    }
};

static void precise_small(int n,const uint64_t *row,const uint32_t *col,
                          const double *data,const double *b0,const double *b1,
                          double *y,double t,double upper,double atol) {
    long double rho=(long double)upper*1.000001L;
    Coefficients cf((long double)t*rho/2);
    double norm0=cblas_dnrm2(n,b0,1),norm1=cblas_dnrm2(n,b1,1);
    int degree=cf.a.size()-1;
    for (int k=0;k<int(cf.a.size());++k)
        if (norm0*cf.atail[k]+t*norm1*cf.stail[k]<=0.002*atol) {
            degree=k;break;
        }
    if (degree==0) {
        for (int i=0;i<n;++i) y[i]=cf.la[0]*b0[i]+(long double)t*cf.ls[0]*b1[i];
        return;
    }
    std::vector<long double> v(n,0),w(n),delta(n,0),correction(n);
    std::vector<int> sign(n);
    for (int i=0;i<n;++i) sign[i]=(b0[i]!=0?b0[i]:b1[i])<0?-1:1;
    for (int i=0;i<n;++i) {
        LongSum z;
        for (uint64_t j=row[i];j<row[i+1];++j)
            z.add((long double)data[j]*sign[i]*sign[col[j]]);
        correction[i]=z.value;
    }
    auto dot=[&](int i) {
        long double z=correction[i]*v[i],xi=sign[i]*v[i];
        for (uint64_t j=row[i];j<row[i+1];++j)
            if (col[j]!=uint32_t(i))
                z+=(long double)data[j]*(v[col[j]]-sign[col[j]]*xi);
        return (2/rho)*z;
    };
    for (int i=0;i<n;++i)
        v[i]=delta[i]=cf.la[degree]*b0[i]+(long double)t*cf.ls[degree]*b1[i];
    for (int k=degree-1;k>=1;--k) {
        for (int i=0;i<n;++i) {
            delta[i]=delta[i]-2*dot(i)+cf.la[k]*b0[i]+(long double)t*cf.ls[k]*b1[i];
            w[i]=v[i]+delta[i];
        }
        v.swap(w);
    }
    for (int i=0;i<n;++i)
        y[i]=delta[i]-dot(i)+cf.la[0]*b0[i]+(long double)t*cf.ls[0]*b1[i];
}

int main() {
    try {
#ifdef F_SETPIPE_SZ
        if (!std::getenv("SOLVER_SMALL_PIPES")) {
            (void)::fcntl(0,F_SETPIPE_SZ,1<<20);
            (void)::fcntl(1,F_SETPIPE_SZ,1<<20);
        }
#endif
        std::fwrite("READY\n",1,6,stdout);
        std::fflush(stdout);
        char magic[8];
        read_items(magic,8);
        if (std::memcmp(magic,"FAMEXP2\n",8)) throw std::runtime_error("protocol magic");
        uint32_t length;
        read_items(&length,1);
        if (length>4096 || !length) throw std::runtime_error("metadata length");
        std::string json(length,' ');
        read_items(json.data(),length);
        auto meta=JsonObjectParser(json).parse();
        auto number=[&](const char *key) {
            auto &v=meta.at(key);
            if (v.is_string) throw std::runtime_error("numeric metadata expected");
            return v.number;
        };
        int n=number("n"), nz=number("nnz"), requests=number("requests");
        double t=number("t"), rtol=number("rtol"), atol=number("atol");
        if (n<1||n>120000||nz<0||nz>1000000||(requests!=1&&requests!=16))
            throw std::runtime_error("metadata range");
        std::vector<uint64_t> row(n+1);
        std::vector<uint32_t> col(nz);
        std::vector<double> data(nz);
        read_items(row.data(),row.size());
        read_items(col.data(),col.size());
        read_items(data.data(),data.size());
        Solver solver(n,row.data(),col.data(),data.data(),t,requests,rtol);
        Coefficients cf(solver.direct?0:(long double)t*solver.upper/2);
        std::vector<double> b0(n),b1(n),y(n);
        bool use_krylov=!solver.direct && t*solver.upper>1500;
        if (std::getenv("SOLVER_KRYLOV") && std::strcmp(std::getenv("SOLVER_KRYLOV"),"0")==0)
            use_krylov=false;
        for (int req=0;req<requests;++req) {
            read_items(b0.data(),n);read_items(b1.data(),n);
            bool source_only=std::all_of(b0.begin(),b0.end(),[](double x) { return x==0; });
            bool initial_only=std::all_of(b1.begin(),b1.end(),[](double x) { return x==0; });
            if (source_only && initial_only) {
                std::fill(y.begin(),y.end(),0);
                write_result(y);
                continue;
            }
            double lower=0;
            int degree=0;
            int taylor_degree=-1;
            if (!solver.direct && t>0 && solver.upper>0) {
                if ((source_only || solver.zero_rows_only(b0.data())) &&
                    solver.zero_rows_only(b1.data())) {
                    for (int i=0;i<n;++i) y[i]=b0[i]+t*b1[i];
                    write_result(y);
                    continue;
                }
                double norm0=source_only?0:cblas_dnrm2(n,b0.data(),1);
                double norm1=initial_only?0:cblas_dnrm2(n,b1.data(),1);
                long double loss=(long double)t*solver.gauge_residual*
                    (norm0+0.5*t*norm1)/n;
                if (loss<1+t) {
                    long double mean=0;
                    for (int i=0;i<n;++i) {
                        int old=solver.permutation.empty()?i:solver.permutation[i];
                        mean+=solver.gauge[i]*((long double)b0[old]+(long double)t*b1[old]);
                    }
                    lower=std::max(0.L,std::abs(mean)/n-loss);
                }
                for (int i:solver.zero_rows) {
                    long double magnitude=std::abs((long double)b0[i])
                        +t*std::abs((long double)b1[i]);
                    long double known=std::abs((long double)b0[i]+(long double)t*b1[i])
                        -1e-18L*magnitude;
                    lower=std::max((long double)lower,std::max(0.L,known)*(1-1e-12L));
                }
                long double spectral_eta=(long double)t*solver.upper;
                long double emin=std::exp(-spectral_eta);
                long double pmin=spectral_eta==0?1:-std::expm1(-spectral_eta)/spectral_eta;
                long double norm_lower=std::max(emin*norm0-t*norm1,t*pmin*norm1-norm0);
                lower=std::max((long double)lower,
                    norm_lower/std::sqrt((long double)n)*(1-1e-8L));
                if (source_only && norm1>0 && t*solver.infty_bound>1.25 &&
                    t*norm1/std::sqrt((long double)n)>lower+3*atol/rtol) {
                    long double quadratic=0;
                    for (int i=0;i<n;++i)
                        quadratic+=(long double)solver.row_absolute[i]*b1[i]*b1[i];
                    long double mu=std::min((long double)solver.upper,
                        quadratic/((long double)norm1*norm1)*(1+1e-8L));
                    long double z=(long double)t*mu;
                    long double phi=z==0?1:-std::expm1(-z)/z;
                    lower=std::max((long double)lower,
                        t*phi*norm1/std::sqrt((long double)n)*(1-1e-8L));
                }
                long double eta=(long double)t*solver.infty_bound;
                if (eta>0 && eta<=1.25L) {
                    long double max0=0,max1=0,maxy=0;
                    for (int i=0;i<n;++i) {
                        max0=std::max(max0,std::abs((long double)b0[i]));
                        max1=std::max(max1,std::abs((long double)b1[i]));
                        maxy=std::max(maxy,std::abs((long double)b0[i]+(long double)t*b1[i]));
                    }
                    long double term=eta/2, phi_error=0,phi_tail=0,phi_tail2=0;
                    for (int j=1;j<=30;++j) {
                        phi_error+=term;
                        if (j>=2) phi_tail+=term;
                        if (j>=3) phi_tail2+=term;
                        term*=eta/(j+2);
                    }
                    long double error=std::expm1(eta)*max0+t*phi_error*max1;
                    lower=std::max((long double)lower,maxy-error);
                    long double exp_tail=0,exp_tail2=0;
                    term=eta*eta/2;
                    for (int j=2;j<=32;++j) {
                        exp_tail+=term;
                        if (j>=3) exp_tail2+=term;
                        term*=eta/(j+1);
                    }
                    long double tolerance=0.6L*(atol+rtol*lower);
                    if (error*(1+1e-10L)<=tolerance) taylor_degree=0;
                    long double remainder=(exp_tail*max0+t*phi_tail*max1)*(1+1e-10L);
                    if (taylor_degree<0 && remainder<=tolerance) taylor_degree=1;
                    remainder=(exp_tail2*max0+t*phi_tail2*max1)*(1+1e-10L);
                    if (taylor_degree<0 && remainder<=tolerance) taylor_degree=2;
                }
                double target=0.02*(atol+rtol*lower);
                degree=cf.a.size()-1;
                for (int k=0;k<int(cf.a.size());++k)
                    if (norm0*cf.atail[k]+t*norm1*cf.stail[k]<=target) {
                        degree=k;break;
                    }
            }
            int krylov=0;
            if (use_krylov) {
                krylov=solver.krylov(b0.data(),b1.data(),y.data(),rtol,atol,64,source_only);
                if (!krylov) use_krylov=false;
            }
            if (!krylov) {
                if (taylor_degree>=0 && taylor_degree<degree) {
                    double z=t*solver.upper/2;
                    double la[3]={1,0,0},ls[3]={1,0,0};
                    if (taylor_degree>=1) {
                        la[0]-=z;la[1]=z;
                        ls[0]-=z/2;ls[1]=z/2;
                    }
                    if (taylor_degree>=2) {
                        double zz=z*z;
                        la[0]+=0.75*zz;la[1]-=zz;la[2]=0.25*zz;
                        ls[0]+=zz/4;ls[1]-=zz/3;ls[2]=zz/12;
                    }
                    degree=taylor_degree;
                    solver.solve(b0.data(),b1.data(),y.data(),degree,la,ls,
                                 source_only,initial_only);
                } else
                    solver.solve(b0.data(),b1.data(),y.data(),degree,cf.a.data(),cf.s.data(),
                                 source_only,initial_only);
            }
            if (rtol<=1e-10 && n<=512 && t>0 && solver.upper>0 && !solver.rank_one) {
                double magnitude=0,ymag=0;
                for (int i=0;i<n;++i) {
                    magnitude=std::max(magnitude,std::abs(b0[i])+t*std::abs(b1[i]));
                    ymag=std::max(ymag,std::abs(y[i]));
                }
                if (ymag<0.01*magnitude)
                    precise_small(n,row.data(),col.data(),data.data(),b0.data(),b1.data(),
                                  y.data(),t,solver.upper,atol);
            }
            for (int i:solver.zero_rows)
                y[i]=(long double)b0[i]+(long double)t*b1[i];
            if (std::getenv("SOLVER_STATS"))
                std::fprintf(stderr,"degree=%d krylov=%d eta=%.6g lower=%.6g\n",
                             degree,krylov,t*solver.upper,lower);
            write_result(y);
        }
        std::_Exit(0);
    } catch (const std::exception &e) {
        std::fprintf(stderr,"%s\n",e.what());
        return 1;
    }
}
