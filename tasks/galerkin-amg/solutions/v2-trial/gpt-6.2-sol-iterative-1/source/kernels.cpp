#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <queue>
#include <unordered_set>
#include <utility>
#include <vector>

using I = int32_t;
using std::vector;
using Entry = std::pair<double, I>;

struct CSR {
    const I *ptr, *idx;
    const double *val;
};

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

static double jitter(I i, int seed) {
    return hash32(uint32_t(i) + 0x9e3779b9u * uint32_t(seed)) * 0x1p-32;
}

// Heaviest-root quotient. An outgoing edge prefers higher weight, then the
// same total order of unordered endpoint pairs at both endpoints.
extern "C" int heaviest_roots(I n, CSR a, const double *pin, I degree_cap,
                              I *state, I *labels) {
    vector<vector<I>> adj(n);
    vector<I> pick(n,n), color(n,-1), queue, left,right;
    vector<char> low(n), fine(n);
    for (I i = 0; i < n; ++i) low[i] = a.ptr[i+1]-a.ptr[i]-1 <= degree_cap;
    for (I i = 0; i < n; ++i) {
        if (!low[i]) continue;
        Entry best = {std::max(0.,pin[i]),n};
        for (I e = a.ptr[i]; e < a.ptr[i+1]; ++e) {
            const I j=a.idx[e];
            if (i==j) continue;
            // For fixed i, ordering unordered pairs lexicographically is
            // the same as ordering their other endpoint.
            best=std::max(best,Entry(-a.val[e],j));
        }
        pick[i]=best.second;
        if (best.second < n && low[best.second]) {
            adj[i].push_back(best.second);
            adj[best.second].push_back(i);
        }
    }
    for (I i = 0; i < n; ++i) {
        if (!low[i] || color[i] >= 0) continue;
        color[i]=0;
        queue.clear(); left.clear(); right.clear();
        queue.push_back(i);
        for (size_t k=0; k<queue.size(); ++k) {
            const I u=queue[k];
            (color[u] ? right : left).push_back(u);
            for (I j : adj[u]) {
                if (color[j] < 0) {
                    color[j]=1-color[u];
                    queue.push_back(j);
                } else if (color[j] == color[u]) return -1;
            }
        }
        const auto &use = left.size() >= right.size() ? left : right;
        for (I j : use) fine[j]=1;
    }
    if (std::all_of(fine.begin(),fine.end(),[](char x){return x;})) fine[0]=0;
    I nc=0;
    for (I i=0; i<n; ++i) state[i]=fine[i] ? -1 : nc++;
    for (I i=0; i<n; ++i) labels[i] = fine[i] ? (pick[i] < n ? state[pick[i]] : -1) : state[i];
    return nc;
}

// Reserve a prescribed amount of diagonal mass at each F row.
extern "C" int select_cf(I n, CSR a, const double *d, const double *g,
                         double theta, int rule, int seed, I *state) {
    vector<I> order(n);
    vector<double> pr(n), internal(n);
    std::iota(order.begin(), order.end(), 0);
    for (I i = 0; i < n; ++i) {
        double m = 0., abs_sum = 0., s = 0.;
        int degree = 0;
        for (I e = a.ptr[i]; e < a.ptr[i + 1]; ++e) {
            I j = a.idx[e];
            if (j == i) continue;
            const double w = std::min(1., std::abs(a.val[e]) / d[i]);
            abs_sum += w;
            m = std::max(m, w);
            s += w*w;
            ++degree;
        }
        if (rule == 0) pr[i] = 2.0 * (degree - abs_sum) / (degree + 3.) + 2.0 * m;
        if (rule == 1) pr[i] = -2.0 * std::log1p(s * degree);
        if (rule == 2) pr[i] = -std::log1p(degree) + 0.5 * m;
        if (rule == 3) pr[i] = 0.;
        if (rule == 4) pr[i] = -std::log1p(degree) - m;
        pr[i] += .60 * jitter(i, seed) + .75 * g[i];
    }
    std::sort(order.begin(), order.end(), [&](I i, I j) {
        return pr[i] != pr[j] ? pr[i] > pr[j] : i < j;
    });
    std::fill(state, state + n, -1);
    I nf = 0;
    for (I i : order) {
        double s = 0.;
        bool ok = true;
        for (I e = a.ptr[i]; e < a.ptr[i + 1]; ++e) {
            const I j = a.idx[e];
            if (state[j] != 0) continue;
            const double w = std::abs(a.val[e]);
            s += w;
            if (internal[j] + w > theta * d[j]) {
                ok = false;
                break;
            }
        }
        if (!ok || s > theta * d[i]) continue;
        state[i] = 0;
        internal[i] = s;
        ++nf;
        for (I e = a.ptr[i]; e < a.ptr[i + 1]; ++e) {
            const I j = a.idx[e];
            if (j != i && state[j] == 0) internal[j] += std::abs(a.val[e]);
        }
    }
    if (nf == n) state[order.back()] = -1;
    I nc = 0;
    for (I i = 0; i < n; ++i) state[i] = state[i] < 0 ? nc++ : -1;
    return nc;
}

extern "C" void peel_order(I n, CSR a, const double *d, const I *cf,
                            int variant, I *out) {
    vector<double> remain(n), key(n);
    vector<I> version(n);
    vector<char> done(n);
    struct Item {
        double score;
        I i, v;
        bool operator<(const Item &b) const {
            return score != b.score ? score > b.score : i > b.i;
        }
    };
    I pos=0;
    for (int side=0; side<2; ++side) {
        const I begin=pos;
        std::priority_queue<Item> pq;
        for (I i=0;i<n;++i) {
            if (int(cf[i]<0)!=side) continue;
            double w=0.;
            for (I e=a.ptr[i];e<a.ptr[i+1];++e) {
                const I j=a.idx[e];
                if (j!=i && int(cf[j]<0)==side) w+=std::abs(a.val[e]);
            }
            remain[i]=w;
            key[i]=1./d[i];
            pq.push({w*key[i],i,0});
        }
        while(!pq.empty()) {
            auto z=pq.top();
            pq.pop();
            const I i=z.i;
            if (done[i] || z.v!=version[i]) continue;
            done[i]=1;
            out[pos++]=i;
            for (I e=a.ptr[i];e<a.ptr[i+1];++e) {
                const I j=a.idx[e];
                if (j==i || done[j] || int(cf[j]<0)!=side) continue;
                remain[j]=std::max(0.,remain[j]-std::abs(a.val[e]));
                pq.push({remain[j]*key[j],j,++version[j]});
            }
        }
        if (variant==1 || (variant==2 && side==1)) std::reverse(out+begin,out+pos);
    }
}

static void take_top(vector<Entry> &v, int k) {
    if (int(v.size()) > k) {
        std::nth_element(v.begin(), v.begin() + k, v.end(), std::greater<Entry>());
        v.resize(k);
    }
}

extern "C" void mass_rows(I n, CSR a, const I *cf, const double *d,
                          const double *g, int cap, double target,
                          I *cols, double *vals) {
    vector<Entry> candidates;
    std::fill(cols,cols+size_t(n)*cap,-1);
    std::fill(vals,vals+size_t(n)*cap,0.);
    for (I i=0; i<n; ++i) {
        const size_t off=size_t(i)*cap;
        if (cf[i]>=0) {
            cols[off]=cf[i]; vals[off]=1.;
            continue;
        }
        candidates.clear();
        if (g[i]>0.) candidates.emplace_back(g[i],-1);
        for (I e=a.ptr[i]; e<a.ptr[i+1]; ++e) {
            const I j=a.idx[e];
            if (cf[j]>=0 && a.val[e]<0.)
                candidates.emplace_back(-a.val[e],cf[j]);
        }
        if (candidates.empty()) {
            cols[off]=-2;
            continue;
        }
        take_top(candidates,cap);
        std::sort(candidates.begin(),candidates.end(),std::greater<Entry>());
        double sum=0.;
        int k=0;
        while (k<int(candidates.size()) && sum < target*d[i]) sum+=candidates[k++].first;
        if (sum < .5*d[i] && k>1) {
            k=1;
            sum=candidates[0].first;
        }
        int col=0;
        for (int j=0;j<k;++j) if (candidates[j].second>=0) {
            cols[off+col]=candidates[j].second;
            vals[off+col]=candidates[j].first/sum;
            ++col;
        }
    }
}

// A facility objective on short, strength-weighted paths, not on matrix order.
extern "C" int select_facilities(I n, CSR q, const double *g, double ratio,
                                 int rad, int variant, int seed, const double *priority,
                                 I *state) {
    const int keep = 32;
    vector<vector<Entry>> rev(n);
    vector<Entry> cur, nxt;
    vector<double> work(n), near(n), scores(n), multiplier(n);
    vector<I> touched, chosen;
    for (I i = 0; i < n; ++i) {
        cur.clear();
        cur.emplace_back(1., i);
        for (int k = 0; k < rad; ++k) {
            nxt.clear();
            touched.clear();
            for (auto [v, j] : cur) {
                if (!work[j]) touched.push_back(j);
                work[j] = std::max(work[j], v);
                for (I e = q.ptr[j]; e < q.ptr[j+1]; ++e) {
                    const I h = q.idx[e];
                    const double w = q.val[e];
                    const double s = v * (variant == 2 ? std::sqrt(w) : w);
                    if (s < 1e-5) continue;
                    if (!work[h]) touched.push_back(h);
                    work[h] = std::max(work[h], s);
                }
            }
            for (I j : touched) {
                nxt.emplace_back(work[j], j);
                work[j] = 0.;
            }
            take_top(nxt, keep);
            cur.swap(nxt);
        }
        double sum = 0.;
        for (auto [v, j] : cur) sum += v;
        const double row_weight = (1. - .60 * g[i]) / (variant == 1 ? std::sqrt(sum) : 1.);
        for (auto [v, j] : cur) {
            const double s = row_weight * v;
            rev[j].emplace_back(s, i);
            scores[j] += s;
        }
    }
    std::priority_queue<Entry> pq;
    for (I i = 0; i < n; ++i) {
        multiplier[i] = (1. + .22 * jitter(i, seed)) * priority[i];
        pq.emplace(scores[i] * multiplier[i], i);
    }
    std::fill(state, state + n, -1);
    const I nc = std::clamp(I(std::llround(n * ratio)), I(1), n - 1);
    while (I(chosen.size()) < nc && !pq.empty()) {
        auto [old, j] = pq.top();
        pq.pop();
        double s = 0.;
        for (auto [v, i] : rev[j]) s += std::max(0., v - near[i]);
        s *= multiplier[j];
        if (!pq.empty() && s + 1e-11 < pq.top().first) {
            pq.emplace(s, j);
            continue;
        }
        chosen.push_back(j);
        for (auto [v, i] : rev[j]) near[i] = std::max(near[i], v);
    }
    std::sort(chosen.begin(), chosen.end());
    for (I k = 0; k < I(chosen.size()); ++k) state[chosen[k]] = k;
    return I(chosen.size());
}

extern "C" int select_rs(I n, CSR q, const double *d, const double *g,
                         double theta, int rule, int seed, I *state) {
    vector<vector<I>> s(n), st(n);
    vector<double> w(n), move(n), score(n);
    for (I i = 0; i < n; ++i) {
        double mx = 0.;
        for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) mx = std::max(mx, q.val[e]);
        if (!mx) continue;
        for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) {
            const I j = q.idx[e];
            if (q.val[e] >= theta * mx) {
                s[i].push_back(j);
                st[j].push_back(i);
            }
        }
    }
    std::priority_queue<Entry> pq;
    for (I i = 0; i < n; ++i) {
        state[i] = 0;
        const int in = int(st[i].size());
        w[i] = (rule == 2 ? .75 + .4*std::min(1., std::log1p(d[i])/4.) : 1.)
             * (1. + .27*jitter(i, seed));
        if (rule == 1) move[i] = .62;
        else if (rule == 2) move[i] = .24;
        else move[i] = 1.;
        score[i] = (in + .34) * w[i] * (1. - .65*g[i]);
        pq.push({score[i],i});
    }
    while (!pq.empty()) {
        auto [v,i] = pq.top();
        pq.pop();
        if (state[i] != 0 || v != score[i]) continue;
        state[i] = 1;
        for (I j : st[i]) {
            if (state[j] != 0) continue;
            state[j] = -1;
            for (I h : s[j]) {
                if (state[h] != 0 || h == i) continue;
                score[h] += move[h] * w[h];
                pq.push({score[h],h});
            }
        }
        for (I j : s[i]) {
            if (state[j] == 0) {
                score[j] -= .55 * move[j] * w[j];
                pq.push({score[j],j});
            }
        }
    }
    I nc = 0;
    for (I i = 0; i < n; ++i) state[i] = state[i] == 1 ? nc++ : -1;
    return nc;
}

// Greedy agglomeration. Cluster budgets discourage absorbing a large
// degree-balanced patch into a neighboring high-volume component.
extern "C" int select_clusters(I n, CSR q, const double *g, const double *priority,
                               double ratio, int rule, int seed, I *state, I *labels) {
    struct Edge { I i, j; double s; };
    vector<Edge> edges;
    vector<double> mass(n, 1.), val(n), rank(n), intra(n);
    vector<I> size(n, 1), parent(n), root(n);
    for (I i = 0; i < n; ++i) {
        parent[i] = root[i] = i;
        for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) mass[i] += q.val[e];
        for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) {
            I j = q.idx[e];
            if (j > i) edges.push_back({i,j,q.val[e] * (1.+.15*jitter(i^j,seed))});
        }
        rank[i] = priority[i] * (1. + .12*jitter(i,seed)) * (1. - .65*g[i]);
        if (rule == 1) rank[i] *= std::sqrt(mass[i]);
    }
    auto find = [&](I i) {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    };
    std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) {
        return a.s > b.s;
    });
    const I target = std::clamp(I(std::llround(n*ratio)), I(1), n-1);
    const int unit = int(std::ceil(1. / ratio));
    I k = n;
    for (int pass = 0; pass < 4 && k > target; ++pass) {
        int cap = (pass+1)*unit;
        if (pass == 0) cap = std::max(3, unit/2);
        for (const Edge &e : edges) {
            I i = find(e.i), j = find(e.j);
            if (i == j || size[i]+size[j] > cap) continue;
            if (size[i] < size[j]) std::swap(i,j);
            parent[j] = i;
            size[i] += size[j];
            if (--k <= target) break;
        }
    }
    for (I i = 0; i < n; ++i) {
        const I p = find(i);
        for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) {
            I j = q.idx[e];
            if (find(j) == p) intra[i] += q.val[e];
        }
        val[i] = rank[i] * (.20 + intra[i]) / std::pow(mass[i], rule == 2 ? .65 : .20);
        if (val[i] > val[root[p]]) root[p] = i;
    }
    std::fill(state,state+n,-1);
    for (I i = 0; i < n; ++i) if (parent[i] == i) state[root[i]] = 0;
    I nc = 0;
    for (I i = 0; i < n; ++i) if (state[i] == 0) state[i] = nc++;
    for (I i = 0; i < n; ++i) labels[i] = state[root[find(i)]];
    return nc;
}

// Extract vertex-disjoint strong paths, then select evenly spaced anchors.
// The two line weights come from series resistances on each path.
extern "C" int select_lines(I n, CSR q, CSR a, double ratio, double threshold,
                            int rule, int seed, I *state, I *cols, double *vals) {
    struct Edge { I i,j; double strength,w; };
    vector<Edge> edges;
    vector<double> peak(n);
    vector<I> parent(n), size(n,1), deg(n), left(n,-1), right(n,-1);
    vector<double> wl(n), wr(n);
    std::iota(parent.begin(),parent.end(),0);
    for (I i=0;i<n;++i)
        for (I e=q.ptr[i];e<q.ptr[i+1];++e) peak[i]=std::max(peak[i],q.val[e]);
    for (I i=0;i<n;++i) {
        for (I e=q.ptr[i];e<q.ptr[i+1];++e) {
            I j=q.idx[e];
            if (i>=j) continue;
            const I *it=std::lower_bound(q.idx+q.ptr[j],q.idx+q.ptr[j+1],i);
            if (it==q.idx+q.ptr[j+1] || *it!=i) continue;
            const double u=q.val[e], v=q.val[it-q.idx];
            if (u<threshold*peak[i] || v<threshold*peak[j]) continue;
            const I *at=std::lower_bound(a.idx+a.ptr[i],a.idx+a.ptr[i+1],j);
            if (at==a.idx+a.ptr[i+1] || *at!=j) continue;
            const double w=std::abs(a.val[at-a.idx]);
            if (w<=0.) continue;
            double s=std::sqrt(u*v) * (1.+.14*jitter(i^j,seed));
            if(rule==1) s/=std::sqrt(peak[i]*peak[j]);
            edges.push_back({i,j,s,w});
        }
    }
    auto find = [&](I i) {
        while(parent[i]!=i) {parent[i]=parent[parent[i]]; i=parent[i];}
        return i;
    };
    std::sort(edges.begin(),edges.end(),[](const Edge &a,const Edge &b){
        return a.strength>b.strength;
    });
    auto connect = [&](I i, I j, double w) {
        if(deg[i]==0) {left[i]=j;wl[i]=w;}
        else {right[i]=j;wr[i]=w;}
        ++deg[i];
    };
    for (const auto &e:edges) {
        if (deg[e.i]==2 || deg[e.j]==2) continue;
        I x=find(e.i), y=find(e.j);
        if (x==y) continue;
        if(size[x]<size[y]) std::swap(x,y);
        parent[y]=x; size[x]+=size[y];
        connect(e.i,e.j,e.w); connect(e.j,e.i,e.w);
    }
    vector<char> visited(n);
    vector<I> nodes,loc;
    vector<double> dr;
    std::fill(state,state+n,-1);
    std::fill(cols,cols+2*size_t(n),-1);
    std::fill(vals,vals+2*size_t(n),0.);
    I nc=0;
    for(I first=0;first<n;++first) {
        if (deg[first]==2 || visited[first]) continue;
        nodes.clear(); dr.clear(); loc.clear();
        I i=first, prev=-1;
        double d=0.;
        while(i>=0) {
            nodes.push_back(i); dr.push_back(d); visited[i]=1;
            const bool go_left=left[i]!=prev;
            I j=go_left?left[i]:right[i];
            if(j>=0) d+=1./std::max(go_left?wl[i]:wr[i],1e-100);
            prev=i; i=j;
        }
        const I len=nodes.size();
        const I k=std::clamp(I(std::floor(len*ratio+(rule==2?.77:.5))),I(1),len);
        for(I h=0;h<k;++h) {
            I p=(2*h+1)*len/(2*k);
            if (rule==2 && len>=6 && k>=2) p=(h*(len-1)+(k-1)/2)/(k-1);
            loc.push_back(p);
            state[nodes[p]]=nc++;
        }
        I v=0;
        for(I h=0;h<len;++h) {
            while(v+1<k && loc[v+1]<=h) ++v;
            const I j=nodes[h];
            if(h<=loc[v] || v+1==k) {
                cols[2*j]=state[nodes[loc[v]]]; vals[2*j]=1.;
            } else {
                const I p=loc[v], t=loc[v+1];
                const double a=std::clamp((dr[h]-dr[p])/std::max(1e-100,dr[t]-dr[p]),0.,1.);
                cols[2*j]=state[nodes[p]];
                cols[2*j+1]=state[nodes[t]];
                vals[2*j]=1.-a; vals[2*j+1]=a;
            }
        }
    }
    return nc;
}

// Truncated absorbing walks supply only the interpolation pattern and initial
// values. The graph passed here need not be the matrix used in the cycle.
extern "C" void harmonic_pattern(I n, I nc, CSR q, const I *cf, int k,
                                  int extra, int steps, I *outj, double *outv) {
    const int kw = std::max(extra, k);
    vector<Entry> tmp, base;
    vector<I> curj(size_t(n)*kw, -1), nxtj(curj);
    vector<double> curv(size_t(n)*kw, 0.), nxtv(curv), work(nc);
    vector<I> touched;
    for (I i = 0; i < n; ++i) {
        if (cf[i] >= 0) {
            curj[size_t(i)*kw] = nxtj[size_t(i)*kw] = cf[i];
            curv[size_t(i)*kw] = nxtv[size_t(i)*kw] = 1.;
        }
    }
    for (int it = 0; it < steps; ++it) {
        const int width = it + 3 < steps ? kw : k;
        bool change = false;
        for (I i = 0; i < n; ++i) {
            if (cf[i] >= 0) continue;
            touched.clear();
            for (I e = q.ptr[i]; e < q.ptr[i+1]; ++e) {
                I j = q.idx[e];
                const double w = q.val[e];
                if (w == 0.) continue;
                const size_t oj = size_t(j)*kw;
                for (int p = 0; p < kw && curj[oj+p] >= 0; ++p) {
                    I h = curj[oj+p];
                    if (!work[h]) touched.push_back(h);
                    work[h] += w * curv[oj+p];
                }
            }
            tmp.clear();
            for (I j : touched) {
                tmp.emplace_back(work[j], j);
                work[j] = 0.;
            }
            take_top(tmp, width);
            std::sort(tmp.begin(), tmp.end(), std::greater<Entry>());
            const size_t oi = size_t(i)*kw;
            if (tmp.empty()) {
                if (curj[oi] != -1) change = true;
            } else if (curj[oi] != tmp[0].second || std::abs(curv[oi] - tmp[0].first) > 1e-12) {
                change = true;
            }
            for (int p = 0; p < int(tmp.size()); ++p) {
                nxtj[oi+p] = tmp[p].second;
                nxtv[oi+p] = tmp[p].first;
            }
            if (int(tmp.size()) < kw) nxtj[oi+tmp.size()] = -1;
        }
        curj.swap(nxtj);
        curv.swap(nxtv);
        if (!change && it >= 2) break;
    }
    for (I i = 0; i < n; ++i) {
        for (int p = 0; p < k; ++p) {
            I h = curj[size_t(i)*kw + p];
            outj[size_t(i)*k + p] = h;
            outv[size_t(i)*k + p] = h < 0 ? 0. : curv[size_t(i)*kw + p];
            if (h < 0) {
                for (int z = p+1; z < k; ++z) {
                    outj[size_t(i)*k+z] = -1;
                    outv[size_t(i)*k+z] = 0.;
                }
                break;
            }
        }
    }
}

// Admit extra destinations on the tentative transfer, charging their
// symbolic Galerkin pairs as the local supports grow.
extern "C" void symbolic_budget(I n, I nc, CSR a, const double *d, int k,
                                 double fill, double asym, I *col, double *val) {
    if (k<=1) return;
    using Key = uint64_t;
    auto pair_key=[](I i,I j) {
        return (uint64_t(std::min(i,j))<<32)|uint32_t(std::max(i,j));
    };
    std::unordered_set<Key> used;
    size_t target=0;
    const size_t m=a.ptr[n];
    used.reserve(m*2+1);
    for (I i=0;i<n;++i) {
        I h=col[size_t(i)*k];
        if(h<0) continue;
        used.insert(pair_key(h,h));
        for(I e=a.ptr[i];e<a.ptr[i+1];++e) {
            I s=col[size_t(a.idx[e])*k];
            if(s>=0 && s!=h) used.insert(pair_key(s,h));
        }
    }
    const size_t coarse_size=nc;
    const size_t natural=(fill*m>coarse_size) ? size_t((fill*m+coarse_size)*.5) : coarse_size;
    target=std::max(used.size(),natural);
    vector<char> accept(size_t(n)*k);
    vector<I> deg(nc), scratch;
    for(Key e:used) {
        const I i=e>>32,j=uint32_t(e);
        ++deg[i]; if(i!=j) ++deg[j];
    }
    for(I i=0;i<n;++i) if(col[size_t(i)*k]>=0) accept[size_t(i)*k]=1;
    auto pairs_at = [&](I i,I h,bool only_base) {
        scratch.clear();
        for (I e=a.ptr[i];e<a.ptr[i+1];++e) {
            const size_t off=size_t(a.idx[e])*k;
            for(int p=0;p<(only_base?1:k);++p) {
                I j=col[off+p];
                if(j>=0 && accept[off+p] && used.find(pair_key(h,j))==used.end())
                    scratch.push_back(j);
            }
        }
        std::sort(scratch.begin(),scratch.end());
        scratch.erase(std::unique(scratch.begin(),scratch.end()),scratch.end());
        return scratch.size();
    };
    struct Choice { I i; int p; double s; };
    vector<Choice> choices;
    for(I i=0;i<n;++i) {
        const size_t base=size_t(i)*k;
        if (col[base]<0 || val[base]<=0.) continue;
        for(int p=1;p<k;++p) {
            const I j=col[base+p];
            if(j<0 || val[base+p]<=0.) continue;
            const size_t change=pairs_at(i,j,true);
            const double fraction=val[base+p]/val[base];
            const double s=std::pow(std::min(fraction,1.1),.9)
                /std::pow(1.+change,.65)
                /std::pow(1.+deg[j],asym);
            choices.push_back({i,p,s});
        }
    }
    std::sort(choices.begin(),choices.end(),[](const Choice &a,const Choice &b){
        return a.s>b.s;
    });
    for (auto q:choices) {
        const size_t p=size_t(q.i)*k+q.p;
        const I j=col[p];
        const size_t delta=pairs_at(q.i,j,false);
        if(delta>target-used.size()) continue;
        accept[p]=1;
        for (I h:scratch) used.insert(pair_key(j,h));
    }
    for(size_t p=0;p<size_t(n)*k;++p) if(!accept[p]) {
        col[p]=-1;
        val[p]=0.;
    }
}

struct IJW { I i, j; double w; };

// Matrix-free projected conjugate gradients on a frozen CSR pattern.
extern "C" void refine_pattern(I n, CSR a, const double *d, const I *cf,
                                const I *ptr, const I *idx, const double *mode,
                                int its, double *x) {
    const I m = ptr[n];
    vector<double> r(m, 0.), p(m, 0.), y(m, 0.), coeff(m);
    vector<double> ir(m);
    vector<IJW> edges;
    vector<I> f;
    for (I i = 0; i < n; ++i) {
        if (cf[i] >= 0 || ptr[i+1] - ptr[i] <= 1) continue;
        f.push_back(i);
        double norm = 0.;
        for (I h = ptr[i]; h < ptr[i+1]; ++h) norm += mode[idx[h]] * mode[idx[h]];
        norm = 1. / std::sqrt(std::max(norm, 1e-90));
        for (I h = ptr[i]; h < ptr[i+1]; ++h) {
            coeff[h] = mode[idx[h]] * norm;
            ir[h] = 1. / d[i];
            r[h] = -d[i]*x[h];
        }
        for (I e = a.ptr[i]; e < a.ptr[i+1]; ++e) {
            const I j = a.idx[e];
            if (i == j) continue;
            I h = ptr[i], t = ptr[j];
            while (h < ptr[i+1] && t < ptr[j+1]) {
                if (idx[h] < idx[t]) ++h;
                else if (idx[t] < idx[h]) ++t;
                else {
                    const double w = a.val[e];
                    r[h] -= w*x[t];
                    if (cf[j] < 0 && ptr[j+1] - ptr[j] > 1) edges.push_back({h,t,w});
                    ++h; ++t;
                }
            }
        }
    }
    auto project = [&](vector<double> &b) {
        for (I i : f) {
            double u = 0.;
            for (I h = ptr[i]; h < ptr[i+1]; ++h) u += coeff[h]*b[h];
            for (I h = ptr[i]; h < ptr[i+1]; ++h) b[h] -= u*coeff[h];
        }
    };
    auto dp = [&](const vector<double> &v, const vector<double> &w) {
        double u = 0.;
        for (I i : f) for (I h = ptr[i]; h < ptr[i+1]; ++h) u += v[h]*w[h];
        return u;
    };
    project(r);
    for (I i : f) for (I h = ptr[i]; h < ptr[i+1]; ++h) p[h] = r[h]*ir[h];
    double rho = dp(r,p);
    const double tol = rho*1e-13;
    for (int it = 0; it < its && rho > tol; ++it) {
        for (I i : f) for (I h = ptr[i]; h < ptr[i+1]; ++h) y[h] = d[i]*p[h];
        for (auto [h,t,w] : edges) y[h] += w*p[t];
        project(y);
        const double den = dp(p,y);
        if (den <= 0. || !std::isfinite(den)) break;
        const double alpha = rho/den;
        double newrho = 0.;
        for (I i : f) for (I h = ptr[i]; h < ptr[i+1]; ++h) {
            x[h] += alpha*p[h];
            r[h] -= alpha*y[h];
            newrho += r[h]*r[h]*ir[h];
        }
        const double beta = newrho/rho;
        for (I i : f) for (I h = ptr[i]; h < ptr[i+1]; ++h)
            p[h] = ir[h]*r[h] + beta*p[h];
        rho = newrho;
    }
}

struct Level {
    CSR a, p, t;
    const I *perm;
    const double *dinv, *weights;
    I n, nc, kind, nu, gamma;
};

static void gs(const Level &l, const double *b, double *x, bool rev) {
    const CSR a = l.a;
    for (I h = 0; h < l.n; ++h) {
        const I k = rev ? l.n - h - 1 : h;
        const I i = l.perm ? l.perm[k] : k;
        double s = b[i];
        for (I e = a.ptr[i]; e < a.ptr[i+1]; ++e) s -= a.val[e] * x[a.idx[e]];
        x[i] += l.dinv[i] * s;
    }
}

static void jac(const Level &l, const double *b, double *x, double *r, bool rev) {
    const CSR a = l.a;
    for (I z = 0; z < l.nu; ++z) {
        const double fac = l.weights ? l.weights[rev ? l.nu-z-1 : z] : 1.;
        for (I i = 0; i < l.n; ++i) {
            double s = b[i];
            for (I e = a.ptr[i]; e < a.ptr[i+1]; ++e) s -= a.val[e] * x[a.idx[e]];
            r[i] = l.dinv[i]*s;
        }
        for (I i = 0; i < l.n; ++i) x[i] += fac*r[i];
    }
}

static double rowdot(CSR a, I i, const double *x) {
    double s = 0.;
    for (I e = a.ptr[i]; e < a.ptr[i+1]; ++e) s += a.val[e] * x[a.idx[e]];
    return s;
}

static void rec(const Level *l, const Level *end, const double *inv,
                const double *b, double *x, double *work) {
    if (l == end) {
        const I n = (l-1)->nc;
        for (I i = 0; i < n; ++i) {
            double s = 0.;
            for (I j = 0; j < n; ++j) s += inv[size_t(i)*n+j]*b[j];
            x[i] = s;
        }
        return;
    }
    double *r = work, *bc = r + l->n, *xc = bc + l->nc;
    double *w = xc + l->nc;
    std::fill(x, x + l->n, 0.);
    if (l->kind == 0) for (I z = 0; z < l->nu; ++z) gs(*l,b,x,false);
    else jac(*l,b,x,r,false);
    for (I i = 0; i < l->n; ++i) r[i] = b[i] - rowdot(l->a,i,x);
    for (I i = 0; i < l->nc; ++i) bc[i] = rowdot(l->t,i,r);
    rec(l+1,end,inv,bc,xc,w);
    if (l->gamma == 2 && l+1 != end) {
        for (I i = 0; i < l->nc; ++i) bc[i] -= rowdot((l+1)->a,i,xc);
        rec(l+1,end,inv,bc,r,w);
        for (I i = 0; i < l->nc; ++i) xc[i] += r[i];
    }
    for (I i = 0; i < l->n; ++i) x[i] += rowdot(l->p,i,xc);
    if (l->kind == 0) for (I z = 0; z < l->nu; ++z) gs(*l,b,x,true);
    else jac(*l,b,x,r,true);
}

extern "C" void apply_cycle(const Level *ls, int len, const double *inv,
                            const double *b, double *x, double *work) {
    rec(ls,ls+len,inv,b,x,work);
}

extern "C" void smooth_error(const Level *l, const double *x, double *out, int reverse) {
    const I n=l->n;
    vector<double> z(n,0.), work(n);
    std::copy(x,x+n,out);
    if(l->kind==0) for(I it=0; it<l->nu; ++it) gs(*l,z.data(),out,reverse!=0);
    else jac(*l,z.data(),out,work.data(),reverse!=0);
}
