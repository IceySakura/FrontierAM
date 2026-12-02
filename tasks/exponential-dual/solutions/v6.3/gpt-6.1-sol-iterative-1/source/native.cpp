#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <cblas.h>
#include <lapacke.h>

struct Component {
    std::vector<int> nodes;
    std::vector<double> exponential, source;
};

struct PairCoefficients {
    double e0,e1,eo,s0,s1,so;
};

struct LongSum {
    long double value=0,correction=0;
    void add(long double x) {
        long double y=x-correction,next=value+y;
        correction=(next-value)-y;
        value=next;
    }
};

static PairCoefficients pair_coefficients(long double a,long double d,long double b,double t) {
    auto functions=[&](long double x) {
        double z=(long double)t*x;
        double em1=std::expm1(-z);
        return std::pair<long double,long double>(
            1+em1,z==0?t:t*(-em1/z));
    };
    if (b==0 && a==d) {
        auto f=functions(a);
        return {(double)f.first,(double)f.first,0,
                (double)f.second,(double)f.second,0};
    }
    long double gap=std::hypot(a-d,2*b);
    long double high=(a+d+gap)/2;
    long double low=high>0?(a*d-b*b)/high:0;
    low=std::max(0.L,low);
    auto lo=functions(low);
    if (gap==0) return {(double)lo.first,(double)lo.first,0,
                       (double)lo.second,(double)lo.second,0};
    auto hi=functions(high);
    long double ea=(lo.first+hi.first)/2,ed=(hi.first-lo.first)/gap;
    long double sa=(lo.second+hi.second)/2,sd=(hi.second-lo.second)/gap;
    return {(double)(ea+ed*(a-d)/2),(double)(ea-ed*(a-d)/2),(double)(ed*b),
            (double)(sa+sd*(a-d)/2),(double)(sa-sd*(a-d)/2),(double)(sd*b)};
}

struct Solver {
    int n;
    double t, upper, infty_bound, null_residual, gauge_residual;
    std::vector<uint32_t> row, col;
    std::vector<double> val;
    std::vector<double> row_absolute;
    std::vector<int> zero_rows;
    std::vector<Component> components;
    bool direct = false;
    bool paired_direct=false;
    bool rank_one=false;
    std::vector<double> rank_column;
    std::vector<int> rank_nodes;
    long double rank_norm=0,rank_exp_delta=0,rank_source_delta=0;
    std::vector<uint32_t> pair_neighbor;
    std::vector<double> exp_diag,exp_off,source_diag,source_off;
    std::vector<double> v, w, delta;
    std::vector<double> basis;
    bool centered=false, nontrivial_gauge=false;
    std::vector<int8_t> gauge;
    std::vector<double> row_correction;
    std::vector<int> permutation;
    std::vector<double> perm_b0,perm_b1,perm_y;

    inline double row_dot(int i, const double *x) const {
        double sum=centered?row_correction[i]*x[i]:0;
        if (centered) {
            double xi=x[i];
            if (nontrivial_gauge) {
                xi*=gauge[i];
                for (uint32_t j=row[i];j<row[i+1];++j)
                    sum+=val[j]*(x[col[j]]-gauge[col[j]]*xi);
            } else {
                for (uint32_t j=row[i];j<row[i+1];++j)
                    sum+=val[j]*(x[col[j]]-xi);
            }
        } else {
            for (uint32_t j=row[i];j<row[i+1];++j) sum+=val[j]*x[col[j]];
        }
        return sum;
    }

    inline long double row_dot_long(int i, const double *x) const {
        long double sum=centered?(long double)row_correction[i]*x[i]:0;
        if (centered) {
            long double xi=(long double)x[i]*gauge[i];
            for (uint32_t j=row[i];j<row[i+1];++j)
                sum+=(long double)val[j]*((long double)x[col[j]]-gauge[col[j]]*xi);
        } else {
            for (uint32_t j=row[i];j<row[i+1];++j)
                sum+=(long double)val[j]*x[col[j]];
        }
        return sum;
    }

    Solver(int n_, const uint64_t *rp, const uint32_t *ci,
           const double *av, double time, int requests=1,
           double precision=1e-10) : n(n_), t(time) {
        size_t nz = rp[n];
        gauge.assign(n,1);
        if (t==0) {
            upper=infty_bound=null_residual=gauge_residual=0;
            return;
        }
        row.resize(n+1);
        for (int i=0; i<=n; ++i) row[i] = rp[i];
        if (nz) {
            col.assign(ci,ci+nz);
            val.assign(av,av+nz);
        }
        std::vector<int> parent(n), sizes(n,1);
        std::iota(parent.begin(),parent.end(),0);
        auto root = [&](int a) {
            while (parent[a] != a) {
                parent[a] = parent[parent[a]];
                a = parent[a];
            }
            return a;
        };
        std::vector<double> rowsum(n,0.0);
        upper = 0.0;
        long double residual_sq=0;
        size_t active_rows=0;
        bool possible_small=true;
        for (int i=0; i<n; ++i) {
            long double signed_sum=0;
            for (uint32_t j=row[i]; j<row[i+1]; ++j) {
                rowsum[i] += std::abs(val[j]);
                signed_sum+=val[j];
                if (possible_small && val[j] != 0.0) {
                    int a=root(i), b=root(col[j]);
                    if (a!=b) {
                        if (sizes[a]<sizes[b]) std::swap(a,b);
                        parent[b]=a;
                        sizes[a]+=sizes[b];
                        if (n>128 && sizes[a]>32) possible_small=false;
                    }
                }
            }
            residual_sq+=signed_sum*signed_sum;
            if (rowsum[i]>0) ++active_rows;
            else zero_rows.push_back(i);
            upper=std::max(upper,rowsum[i]);
        }
        null_residual=std::sqrt(residual_sq)+1e-13*upper*std::sqrt(double(n));
        gauge_residual=null_residual;
        infty_bound=upper*(1+1e-10);
        if (upper==0) return;
        if (active_rows>=3 && active_rows*active_rows<=nz) {
            size_t nonzero=0;
            for (double x:val) nonzero+=x!=0;
            if (nonzero==active_rows*active_rows) {
                int pivot=-1;
                double diagonal=0;
                for (int i=0;i<n;++i)
                    for (uint32_t j=row[i];j<row[i+1];++j)
                        if (col[j]==uint32_t(i) && val[j]>diagonal) {
                            diagonal=val[j];pivot=i;
                        }
                if (pivot>=0) {
                    std::vector<double> column(n,0);
                    for (int i=0;i<n;++i)
                        for (uint32_t j=row[i];j<row[i+1];++j)
                            if (col[j]==uint32_t(pivot)) column[i]=val[j];
                    bool exact=true;
                    // Products of two binary64 values are exact in binary128.
                    for (int i=0;i<n && exact;++i)
                        for (uint32_t j=row[i];j<row[i+1];++j)
                            if ((__float128)val[j]*diagonal!=
                                (__float128)column[i]*column[col[j]]) {
                                exact=false;break;
                            }
                    if (exact) {
                        direct=rank_one=true;
                        rank_column.swap(column);
                        LongSum norm;
                        for (int i=0;i<n;++i) if (rank_column[i]!=0) {
                            rank_nodes.push_back(i);
                            norm.add((long double)rank_column[i]*rank_column[i]);
                        }
                        rank_norm=norm.value;
                        long double z=(long double)t*rank_norm/diagonal;
                        rank_exp_delta=std::expm1(-z);
                        if (z<0.1L) {
                            long double term=-z/2,delta=term;
                            for (int k=2;k<=30;++k) {
                                term*=-z/(k+1);delta+=term;
                            }
                            rank_source_delta=t*delta;
                        } else rank_source_delta=t*(-std::expm1(-z)/z-1);
                        return;
                    }
                }
            }
        }
        int largest=0;
        if (possible_small)
            for (int i=0; i<n; ++i) largest=std::max(largest,sizes[root(i)]);
        if (possible_small && largest<=2) {
            direct=paired_direct=true;
            pair_neighbor.resize(n);
            exp_diag.resize(n);exp_off.resize(n);
            source_diag.resize(n);source_off.resize(n);
            for (int i=0;i<n;++i) {
                int neighbor=i;
                double a=0,b=0,d=0;
                for (uint32_t j=row[i];j<row[i+1];++j) {
                    if (col[j]==uint32_t(i)) a=val[j];
                    else if (val[j]!=0) { neighbor=col[j];b=val[j]; }
                }
                if (neighbor<i) continue;
                if (neighbor==i) d=a;
                else
                    for (uint32_t j=row[neighbor];j<row[neighbor+1];++j)
                        if (col[j]==uint32_t(neighbor)) d=val[j];
                auto c=pair_coefficients(a,d,b,t);
                pair_neighbor[i]=neighbor;pair_neighbor[neighbor]=i;
                exp_diag[i]=c.e0;exp_diag[neighbor]=c.e1;
                source_diag[i]=c.s0;source_diag[neighbor]=c.s1;
                exp_off[i]=exp_off[neighbor]=c.eo;
                source_off[i]=source_off[neighbor]=c.so;
            }
            return;
        }
        if (possible_small && (largest<=32 || n<=128)) {
            direct=true;
            std::vector<int> ids(n,-1), local(n);
            for (int i=0; i<n; ++i) {
                int r=root(i);
                if (ids[r]<0) {
                    ids[r]=components.size();
                    components.emplace_back();
                }
                Component &c=components[ids[r]];
                local[i]=c.nodes.size();
                c.nodes.push_back(i);
            }
            for (auto &c:components) {
                int m=c.nodes.size();
                std::vector<double> a(m*m,0.0), eig(m);
                for (int r=0; r<m; ++r) {
                    int i=c.nodes[r];
                    for (uint32_t j=row[i]; j<row[i+1]; ++j)
                        if (val[j] != 0.0)
                            a[r+local[col[j]]*m]=val[j];
                }
                if (m<=2) {
                    c.exponential.resize(m*m);
                    c.source.resize(m*m);
                    auto v=pair_coefficients(a[0],m==1?a[0]:a[3],m==1?0:a[1],t);
                    c.exponential[0]=v.e0;c.source[0]=v.s0;
                    if (m==2) {
                        c.exponential[1]=c.exponential[2]=v.eo;
                        c.exponential[3]=v.e1;
                        c.source[1]=c.source[2]=v.so;
                        c.source[3]=v.s1;
                    }
                    continue;
                }
                auto original=a;
                int info=LAPACKE_dsyev(LAPACK_COL_MAJOR,'V','U',m,a.data(),m,eig.data());
                if (info) std::abort();
                for (int k=0;k<m;++k) if (eig[k]<1e-7*upper) {
                    long double rayleigh=0;
                    for (int i=0;i<m;++i) {
                        long double x=0;
                        for (int j=0;j<m;++j)
                            x+=(long double)original[i+j*m]*a[j+k*m];
                        rayleigh+=(long double)a[i+k*m]*x;
                    }
                    eig[k]=std::max(0.L,rayleigh);
                }
                c.exponential.assign(m*m,0.0);
                c.source.assign(m*m,0.0);
                for (int k=0; k<m; ++k) {
                    double z=t*std::max(0.0,eig[k]);
                    double em1=std::expm1(-z);
                    double e=1+em1;
                    double s=(z==0.0)?t:t*(-em1/z);
                    for (int i=0; i<m; ++i)
                        for (int j=0; j<m; ++j) {
                            double p=a[i+k*m]*a[j+k*m];
                            c.exponential[i*m+j]+=e*p;
                            c.source[i*m+j]+=s*p;
                        }
                }
            }
            return;
        }
        // Collatz bounds on |L| are rigorous spectral upper bounds for L.
        if (t*upper>20.0) {
            std::vector<double> weights(n), next(n);
            for (int i=0; i<n; ++i) weights[i]=rowsum[i]+upper*1e-6;
            for (int it=0; it<4; ++it) {
                double bound=0.0, mx=0.0;
                for (int i=0; i<n; ++i) {
                    double s=0;
                    for (uint32_t j=row[i]; j<row[i+1]; ++j)
                        s+=std::abs(val[j])*weights[col[j]];
                    bound=std::max(bound,s/weights[i]);
                    next[i]=s+upper*1e-10;
                    mx=std::max(mx,next[i]);
                }
                upper=std::min(upper,bound*(1.0+1e-13));
                if (mx>0)
                    for (int i=0; i<n; ++i) weights[i]=next[i]/mx;
            }
        }
        upper *= 1.000001;
        bool reorder=n>4096 && t*upper>(requests>1?500:5000);
        if (const char *flag=std::getenv("SOLVER_REORDER")) reorder=std::strcmp(flag,"1")==0;
        if (reorder) {
            std::vector<int> degree(n,0),seeds(n),order,neighbors;
            uint64_t old_span=0,edges=0;
            for (int i=0;i<n;++i)
                for (uint32_t j=row[i];j<row[i+1];++j)
                    if (col[j]!=uint32_t(i) && val[j]!=0) {
                        ++degree[i];++edges;
                        old_span+=std::abs(int(col[j])-i);
                    }
            int max_degree=*std::max_element(degree.begin(),degree.end());
            if (edges && uint64_t(max_degree)*n<=16*edges &&
                old_span>edges*uint64_t(n)/50) {
                std::iota(seeds.begin(),seeds.end(),0);
                std::sort(seeds.begin(),seeds.end(),[&](int a,int b) {
                    return degree[a]==degree[b]?a<b:degree[a]<degree[b];
                });
                std::vector<uint8_t> seen(n,0);
                order.reserve(n);
                for (int seed:seeds) if (!seen[seed]) {
                    size_t head=order.size();
                    seen[seed]=1;order.push_back(seed);
                    for (;head<order.size();++head) {
                        int i=order[head];
                        neighbors.clear();
                        for (uint32_t j=row[i];j<row[i+1];++j) {
                            int k=col[j];
                            if (k!=i && val[j]!=0 && !seen[k]) {
                                seen[k]=1;neighbors.push_back(k);
                            }
                        }
                        std::sort(neighbors.begin(),neighbors.end(),[&](int a,int b) {
                            return degree[a]==degree[b]?a<b:degree[a]<degree[b];
                        });
                        order.insert(order.end(),neighbors.begin(),neighbors.end());
                    }
                }
                std::reverse(order.begin(),order.end());
                std::vector<int> inverse(n);
                for (int i=0;i<n;++i) inverse[order[i]]=i;
                uint64_t new_span=0;
                for (int i=0;i<n;++i)
                    for (uint32_t j=row[i];j<row[i+1];++j)
                        if (col[j]!=uint32_t(i) && val[j]!=0)
                            new_span+=std::abs(inverse[i]-inverse[col[j]]);
                if (new_span*2<old_span) {
                    std::vector<uint32_t> nr(n+1),nc;
                    std::vector<double> nv;
                    std::vector<std::pair<uint32_t,double>> entries;
                    nc.reserve(nz);nv.reserve(nz);
                    for (int i=0;i<n;++i) {
                        int old=order[i];
                        entries.clear();nr[i]=nc.size();
                        for (uint32_t j=row[old];j<row[old+1];++j)
                            entries.emplace_back(inverse[col[j]],val[j]);
                        std::sort(entries.begin(),entries.end(),[](const auto &a,const auto &b) {
                            return a.first<b.first;
                        });
                        for (const auto &entry:entries) {
                            nc.push_back(entry.first);nv.push_back(entry.second);
                        }
                    }
                    nr[n]=nc.size();
                    row.swap(nr);col.swap(nc);val.swap(nv);
                    permutation.swap(order);
                    perm_b0.resize(n);perm_b1.resize(n);perm_y.resize(n);
                }
            }
        }
        bool near_null=null_residual<=1e-11*infty_bound*std::sqrt(double(n));
        if ((t*upper>1000 || t*infty_bound>1e7*precision) &&
            !(std::getenv("SOLVER_CENTERED") &&
                             std::strcmp(std::getenv("SOLVER_CENTERED"),"0")==0)) {
            bool signed_edges=false;
            if (!near_null)
                for (int i=0;i<n;++i)
                    for (uint32_t j=row[i];j<row[i+1];++j)
                        if (col[j]!=uint32_t(i) && val[j]>0) signed_edges=true;
            bool consistent=true;
            if (signed_edges) {
                std::fill(gauge.begin(),gauge.end(),0);
                std::vector<int> queue;
                queue.reserve(n);
                for (int seed=0;seed<n && consistent;++seed) if (!gauge[seed]) {
                    queue.clear(); queue.push_back(seed); gauge[seed]=1;
                    for (size_t head=0;head<queue.size() && consistent;++head) {
                        int i=queue[head];
                        for (uint32_t j=row[i];j<row[i+1];++j) {
                            int k=col[j];
                            if (k==i || val[j]==0) continue;
                            int8_t sign=(val[j]<0?gauge[i]:-gauge[i]);
                            if (!gauge[k]) { gauge[k]=sign;queue.push_back(k); }
                            else if (gauge[k]!=sign) { consistent=false;break; }
                        }
                    }
                }
            }
            if (consistent) {
                centered=true;
                std::vector<uint32_t> nr(n+1),nc;
                std::vector<double> nv;
                nc.reserve(nz);nv.reserve(nz);
                row_correction.resize(n);
                long double r2=0;
                for (int i=0;i<n;++i) {
                    nr[i]=nc.size();
                    LongSum correction;
                    nontrivial_gauge=nontrivial_gauge || gauge[i]!=1;
                    for (uint32_t j=row[i];j<row[i+1];++j) {
                        correction.add((long double)val[j]*gauge[i]*gauge[col[j]]);
                        if (col[j]!=uint32_t(i) && val[j]!=0) {
                            nc.push_back(col[j]);
                            nv.push_back(upper>1e-200?val[j]*(2.0/upper):(val[j]/upper)*2);
                        }
                    }
                    r2+=correction.value*correction.value;
                    row_correction[i]=correction.value*(2.0L/upper);
                }
                nr[n]=nc.size();
                row.swap(nr);col.swap(nc);val.swap(nv);
                gauge_residual=std::sqrt(r2)+1e-13*upper*std::sqrt(double(n));
            } else std::fill(gauge.begin(),gauge.end(),1);
        }
        if (!centered && upper>0)
            for (double &a:val) a=upper>1e-200?a*(2.0/upper):(a/upper)*2;
        v.resize(n);
        w.resize(n);
        delta.resize(n);
        row_absolute=std::move(rowsum);
    }

    bool zero_rows_only(const double *x) const {
        if (row_absolute.empty()) return false;
        for (int i=0;i<n;++i)
            if (x[i]!=0 && row_absolute[i]!=0) return false;
        return true;
    }

    template<bool SourceOnly,bool InitialOnly>
    void polynomial_core(const double *b0,const double *b1,double *y,
                         int m,const double *a,const double *s) {
        if (m==0) {
            double s0=0,a0=0;
            if constexpr (!InitialOnly) s0=t*s[0];
            if constexpr (!SourceOnly) a0=a[0];
            for (int i=0;i<n;++i) {
                double value=0;
                if constexpr (!SourceOnly) value=a0*b0[i];
                if constexpr (!InitialOnly) value+=s0*b1[i];
                y[i]=value;
            }
            return;
        }
        double sm=0,am=0;
        if constexpr (!InitialOnly) sm=t*s[m];
        if constexpr (!SourceOnly) am=a[m];
        for (int i=0;i<n;++i) {
            double value=0;
            if constexpr (!SourceOnly) value=am*b0[i];
            if constexpr (!InitialOnly) value+=sm*b1[i];
            v[i]=delta[i]=value;
        }
        // Reinsch's form of Clenshaw is stable at the zero eigenvalue.
        for (int k=m-1;k>=1;--k) {
            double sk=0,ak=0;
            if constexpr (!InitialOnly) sk=t*s[k];
            if constexpr (!SourceOnly) ak=a[k];
            for (int i=0;i<n;++i) {
                double d=delta[i]-2*row_dot(i,v.data());
                if constexpr (!SourceOnly) d+=ak*b0[i];
                if constexpr (!InitialOnly) d+=sk*b1[i];
                delta[i]=d;w[i]=v[i]+d;
            }
            v.swap(w);
        }
        double s0=0,a0=0;
        if constexpr (!InitialOnly) s0=t*s[0];
        if constexpr (!SourceOnly) a0=a[0];
        for (int i=0;i<n;++i) {
            double value=delta[i]-row_dot(i,v.data());
            if constexpr (!SourceOnly) value+=a0*b0[i];
            if constexpr (!InitialOnly) value+=s0*b1[i];
            y[i]=value;
        }
    }

    void solve_core(const double *b0, const double *b1, double *y,
                    int m, const double *a, const double *s,bool source_only=false,
                    bool initial_only=false) {
        if (t==0.0) {
            for (int i=0;i<n;++i) y[i]=b0[i];
            return;
        }
        if (direct) {
            if (rank_one) {
                LongSum dot0,dot1;
                for (int i:rank_nodes) {
                    dot0.add((long double)rank_column[i]*b0[i]);
                    dot1.add((long double)rank_column[i]*b1[i]);
                }
                long double coefficient=(rank_exp_delta*dot0.value+
                    rank_source_delta*dot1.value)/rank_norm;
                for (int i=0;i<n;++i)
                    y[i]=(long double)b0[i]+(long double)t*b1[i]+rank_column[i]*coefficient;
                return;
            }
            if (paired_direct) {
                if (source_only)
                    for (int i=0;i<n;++i)
                        y[i]=source_diag[i]*b1[i]+source_off[i]*b1[pair_neighbor[i]];
                else if (initial_only)
                    for (int i=0;i<n;++i)
                        y[i]=exp_diag[i]*b0[i]+exp_off[i]*b0[pair_neighbor[i]];
                else
                    for (int i=0;i<n;++i) {
                        uint32_t j=pair_neighbor[i];
                        y[i]=exp_diag[i]*b0[i]+exp_off[i]*b0[j]
                            +source_diag[i]*b1[i]+source_off[i]*b1[j];
                    }
                return;
            }
            if (source_only) {
                for (const auto &c:components) {
                    int m=c.nodes.size();
                    for (int i=0;i<m;++i) {
                        double x=0;
                        for (int j=0;j<m;++j) x+=c.source[i*m+j]*b1[c.nodes[j]];
                        y[c.nodes[i]]=x;
                    }
                }
                return;
            }
            if (initial_only) {
                for (const auto &c:components) {
                    int m=c.nodes.size();
                    for (int i=0;i<m;++i) {
                        double x=0;
                        for (int j=0;j<m;++j) x+=c.exponential[i*m+j]*b0[c.nodes[j]];
                        y[c.nodes[i]]=x;
                    }
                }
                return;
            }
            for (const auto &c:components) {
                int m=c.nodes.size();
                for (int i=0; i<m; ++i) {
                    double x=0;
                    for (int j=0; j<m; ++j)
                        x+=c.exponential[i*m+j]*b0[c.nodes[j]]
                            +c.source[i*m+j]*b1[c.nodes[j]];
                    y[c.nodes[i]]=x;
                }
            }
            return;
        }
        if (upper==0.0) {
            for (int i=0;i<n;++i) y[i]=b0[i]+t*b1[i];
            return;
        }
        if (source_only) polynomial_core<true,false>(b0,b1,y,m,a,s);
        else if (initial_only) polynomial_core<false,true>(b0,b1,y,m,a,s);
        else polynomial_core<false,false>(b0,b1,y,m,a,s);
    }

    int krylov_core(const double *b0, const double *b1, double *y,
                    double rtol, double atol, int cap,bool source_only=false) {
        if (direct || upper==0 || t==0) return 0;
        const double eta=t*upper;
        basis.resize(size_t(n)*(cap+1));
        std::vector<double> rhs(n), work(n), prev(n), h(cap*cap,0.0), coeff(cap+1);
        if (source_only) for (int i=0;i<n;++i) rhs[i]=t*b1[i];
        else
            for (int i=0;i<n;++i) {
                long double z=row_dot_long(i,b0);
                rhs[i]=(long double)t*b1[i]-(long double)eta*z/2;
            }
        double norm=cblas_dnrm2(n,rhs.data(),1);
        if (norm==0) {
            for (int i=0;i<n;++i) y[i]=b0[i];
            return 1;
        }
        for (int i=0;i<n;++i) basis[i]=rhs[i]/norm;
        int small=0;
        bool have_prev=false;
        double previous_change=0,previous_beta=0;
        for (int j=0;j<cap;++j) {
            const double *q=basis.data()+size_t(j)*n;
            for (int i=0;i<n;++i) work[i]=row_dot(i,q)*0.5;
            double original=cblas_dnrm2(n,work.data(),1);
            cblas_dgemv(CblasColMajor,CblasTrans,n,j+1,1.0,basis.data(),n,
                        work.data(),1,0.0,coeff.data(),1);
            for (int i=0;i<=j;++i) h[i+j*cap]=h[j+i*cap]=coeff[i];
            cblas_dgemv(CblasColMajor,CblasNoTrans,n,j+1,-1.0,basis.data(),n,
                        coeff.data(),1,1.0,work.data(),1);
            double beta=cblas_dnrm2(n,work.data(),1);
            if (beta<0.7*original) {
                cblas_dgemv(CblasColMajor,CblasTrans,n,j+1,1.0,basis.data(),n,
                            work.data(),1,0.0,coeff.data(),1);
                for (int i=0;i<=j;++i) {
                    h[i+j*cap]+=coeff[i];
                    h[j+i*cap]=h[i+j*cap];
                }
                cblas_dgemv(CblasColMajor,CblasNoTrans,n,j+1,-1.0,basis.data(),n,
                            coeff.data(),1,1.0,work.data(),1);
                beta=cblas_dnrm2(n,work.data(),1);
            }
            int m=j+1;
            bool breakdown=beta<2e-16;
            if ((m>=16 || beta==0) && (m%8==0 || breakdown || m==cap)) {
                std::vector<double> a(m*m), eig(m), weights(m,0.0);
                for (int c=0;c<m;++c)
                    for (int r=0;r<m;++r) a[r+c*m]=h[r+c*cap];
                if (LAPACKE_dsyev(LAPACK_COL_MAJOR,'V','U',m,a.data(),m,eig.data()))
                    return 0;
                for (int l=0;l<m;++l) {
                    double z=eta*std::max(0.0,eig[l]);
                    double f=z==0?1.0:-std::expm1(-z)/z;
                    double c=norm*f*a[l*m];
                    for (int i=0;i<m;++i) weights[i]+=a[i+l*m]*c;
                }
                if (!source_only) for (int i=0;i<n;++i) y[i]=b0[i];
                cblas_dgemv(CblasColMajor,CblasNoTrans,n,m,1.0,basis.data(),n,
                            weights.data(),1,source_only?0.0:1.0,y,1);
                double ymax=0, change=0;
                for (int i=0;i<n;++i) {
                    ymax=std::max(ymax,std::abs(y[i]));
                    if (have_prev) change=std::max(change,std::abs(y[i]-prev[i]));
                }
                double tol=atol+rtol*ymax;
                if (have_prev && change<0.003*tol) ++small;
                else small=0;
                if (breakdown || small>=2) return m;
                if (m==48 && cap>48 && have_prev && change>300*tol &&
                    change>0.3*previous_change && beta>0.5*previous_beta)
                    return 0;
                for (int i=0;i<n;++i) prev[i]=y[i];
                previous_change=change;previous_beta=beta;
                have_prev=true;
            }
            if (breakdown) return 0;
            double *next=basis.data()+size_t(m)*n;
            for (int i=0;i<n;++i) next[i]=work[i]/beta;
        }
        return 0;
    }

    void solve(const double *b0,const double *b1,double *y,
               int m,const double *a,const double *s,bool source_only=false,
               bool initial_only=false) {
        if (permutation.empty()) {
            solve_core(b0,b1,y,m,a,s,source_only,initial_only);
        } else {
            if (!source_only)
                for (int i=0;i<n;++i) perm_b0[i]=b0[permutation[i]];
            if (!initial_only)
                for (int i=0;i<n;++i) perm_b1[i]=b1[permutation[i]];
            solve_core(source_only?b0:perm_b0.data(),initial_only?b1:perm_b1.data(),perm_y.data(),
                       m,a,s,source_only,initial_only);
            for (int i=0;i<n;++i) y[permutation[i]]=perm_y[i];
        }
    }

    int krylov(const double *b0,const double *b1,double *y,
               double rtol,double atol,int cap,bool source_only=false) {
        if (permutation.empty()) return krylov_core(b0,b1,y,rtol,atol,cap,source_only);
        if (!source_only)
            for (int i=0;i<n;++i) perm_b0[i]=b0[permutation[i]];
        for (int i=0;i<n;++i) perm_b1[i]=b1[permutation[i]];
        int result=krylov_core(source_only?b0:perm_b0.data(),perm_b1.data(),perm_y.data(),
                               rtol,atol,cap,source_only);
        if (result) for (int i=0;i<n;++i) y[permutation[i]]=perm_y[i];
        return result;
    }
};

extern "C" {
void *solver_create(int n, const uint64_t *row, const uint32_t *col,
                    const double *val, double t) {
    return new Solver(n,row,col,val,t);
}
double solver_upper(void *p) { return static_cast<Solver*>(p)->upper; }
double solver_null_residual(void *p) { return static_cast<Solver*>(p)->null_residual; }
int solver_direct(void *p) { return static_cast<Solver*>(p)->direct; }
void solver_solve(void *p, const double *b0, const double *b1, double *y,
                  int m, const double *a, const double *s) {
    static_cast<Solver*>(p)->solve(b0,b1,y,m,a,s);
}
void solver_destroy(void *p) { delete static_cast<Solver*>(p); }
int solver_krylov(void *p, const double *b0, const double *b1, double *y,
                   double rtol, double atol, int cap) {
    return static_cast<Solver*>(p)->krylov(b0,b1,y,rtol,atol,cap);
}
}
