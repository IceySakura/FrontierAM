#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <sys/uio.h>
#include <utility>
#include <vector>
#include "periodic.hpp"
#include "reorder.hpp"
#include "shifted.hpp"

// GNU libmvec vector ABI on the specified Linux x86-64 target.
extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" __m256d _ZGVdN4v_expm1(__m256d);

namespace {
using Vec = std::vector<double>;
using Wide = long double;
using WVec = std::vector<Wide>;

struct TransformTables {
    static constexpr int high = 8192;
    std::array<std::complex<Wide>,high> root;
    std::array<Wide,high+1> lo, hi;

    void init() {
        const Wide step = std::acos(-1.0L) / high;
        for (int j = 0; j <= high; ++j) {
            const Wide angle = step*j;
            const Wide v = std::sin(0.5L*angle);
            const Wide u = std::cos(0.5L*angle);
            lo[j] = v*v;
            hi[j] = u*u;
            if (j < high) root[j] = {std::cos(angle),-std::sin(angle)};
        }
        lo[0] = hi[high] = 0;
        lo[high] = hi[0] = 1;
    }
};

TransformTables transform_tables;

void transfer(int fd, void* buffer, size_t count, bool output = false) {
    auto* p = static_cast<char*>(buffer);
    while (count != 0) {
        const ssize_t got = output ? write(fd, p, count) : read(fd, p, count);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) throw std::runtime_error("short I/O");
        p += got;
        count -= static_cast<size_t>(got);
    }
}

template<class T> iovec io_array(std::vector<T>& a) {
    return {a.data(), a.size() * sizeof(T)};
}

template<size_t N> void read_blocks(std::array<iovec,N> blocks) {
    unsigned first = 0;
    while (first < N) {
        while (first < N && blocks[first].iov_len == 0) ++first;
        if (first == N) return;
        const ssize_t got = readv(STDIN_FILENO,blocks.data()+first,static_cast<int>(N-first));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) throw std::runtime_error("short I/O");
        size_t remain = static_cast<size_t>(got);
        while (first < N && remain >= blocks[first].iov_len) {
            remain -= blocks[first].iov_len;
            ++first;
        }
        if (first < N && remain) {
            blocks[first].iov_base = static_cast<char*>(blocks[first].iov_base)+remain;
            blocks[first].iov_len -= remain;
        }
    }
}

// The header is a flat JSON object. Tokenize its keys and string/number values.
struct Header {
    int n = 0, nnz = 0, requests = 0;
    double t = 0, rtol = 0, atol = 0;

    explicit Header(const std::string& json) {
        const char* p = json.c_str();
        const auto space = [&]() {
            while (*p == ' ' || *p == '\r' || *p == '\n' || *p == '\t') ++p;
        };
        const auto token = [&](char expected) {
            space();
            if (*p != expected) throw std::runtime_error("invalid header");
            ++p;
        };
        const auto string = [&]() {
            std::string s;
            token('"');
            while (*p && *p != '"') {
                unsigned char c = *p++;
                if (c == '\\') {
                    c = *p++;
                    if (c == 'u') {
                        unsigned code = 0;
                        for (int j = 0; j < 4; ++j) {
                            const char h = *p++;
                            if (h >= '0' && h <= '9') code = 16 * code + (h - '0');
                            else if (h >= 'a' && h <= 'f') code = 16 * code + (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') code = 16 * code + (h - 'A' + 10);
                            else throw std::runtime_error("invalid JSON escape");
                        }
                        c = code < 128 ? code : '?';
                    }
                }
                s.push_back(c);
            }
            token('"');
            return s;
        };
        token('{');
        for (;;) {
            const std::string key = string();
            token(':');
            space();
            if (*p == '"') {
                string();
            } else {
                char* end = nullptr;
                const double value = std::strtod(p, &end);
                if (p == end) throw std::runtime_error("invalid JSON number");
                p = end;
                if (key == "n") n = static_cast<int>(value);
                else if (key == "nnz") nnz = static_cast<int>(value);
                else if (key == "requests") requests = static_cast<int>(value);
                else if (key == "t") t = value;
                else if (key == "rtol") rtol = value;
                else if (key == "atol") atol = value;
            }
            space();
            if (*p == '}') break;
            token(',');
        }
        if (n < 1 || n > 120000 || nnz < 0 || nnz > 1000000 ||
            (requests != 1 && requests != 16) || t < 0 || rtol <= 0 || atol <= 0)
            throw std::runtime_error("invalid metadata");
    }
};

template<class Real>
Real phi(Real x) {
    return x == 0 ? 1 : -std::expm1(-x) / x;
}

struct Coeffs {
    Vec e, p, etail, ptail;
    WVec ew, pw;

    void init(Wide a, Wide b, bool inverse = false, bool keep_wide = false) {
        const Wide v = (b - a) / 2;
        // The Skellam Chernoff bound places the transform grid well
        // beyond all significant modes, including for the source integral.
        const int modes = inverse ? 112 : static_cast<int>(std::ceil(std::sqrt(128 * v) + 65));
        int half = 16;
        while (half <= modes) half <<= 1;
        const int size = 2 * half;
        if (half > TransformTables::high) throw std::runtime_error("invalid spectral interval");
        using C = std::complex<Wide>;
        std::vector<C> f(size);
        const int stride = TransformTables::high/half;
        for (int j = 0; j <= half; ++j) {
            const int q = j*stride;
            if (inverse) {
                const Wide x = transform_tables.hi[q];
                if (x > 0) {
                    const Wide rate = famexp::ShiftedInverse::shift * transform_tables.lo[q] / x;
                    f[j] = C(std::exp(-rate), phi(rate));
                }
            } else {
                const Wide x = a + (2*v)*transform_tables.lo[q];
                f[j] = C(std::exp(-x), phi(x));
            }
            if (j != 0 && j != half) f[size-j] = f[j];
        }
        for (int i = 1, j = 0; i < size; ++i) {
            int bit = size >> 1;
            while (j & bit) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) std::swap(f[i], f[j]);
        }
        for (int len = 2; len <= size; len <<= 1)
            for (int i = 0; i < size; i += len)
                for (int j = 0; j < len / 2; ++j) {
                    const C u = f[i + j];
                    const C w = f[i + j + len / 2] *
                        transform_tables.root[((2*TransformTables::high)/len)*j];
                    f[i + j] = u + w;
                    f[i + j + len / 2] = u - w;
                }
        e.resize(modes + 1);
        p.resize(modes + 1);
        etail.assign(modes + 1, 0);
        ptail.assign(modes + 1, 0);
        if (keep_wide) {
            ew.resize(modes+1);
            pw.resize(modes+1);
        }
        for (int j = modes; j >= 0; --j) {
            const Wide scale = j == 0 ? 0.5L / half : 1.0L / half;
            Wide ce = scale * f[j].real(), cp = scale * f[j].imag();
            if (!inverse) {
                ce = std::max<Wide>(0,ce);
                cp = std::max<Wide>(0,cp);
            }
            e[j] = static_cast<double>(ce);
            p[j] = static_cast<double>(cp);
            if (keep_wide) {
                ew[j] = ce;
                pw[j] = cp;
            }
            if (j < modes) {
                etail[j] = etail[j + 1] + std::abs(e[j + 1]);
                ptail[j] = ptail[j + 1] + std::abs(p[j + 1]);
            }
        }
    }

    double tail(int m, double n0, double n1) const {
        return etail[m]*n0 + ptail[m]*n1;
    }

    int degree(double n0, double n1, double goal, int lo = 0) const {
        int hi = static_cast<int>(e.size())-1;
        while (lo < hi) {
            const int mid = (lo+hi)/2;
            if (tail(mid,n0,n1) <= goal) hi = mid;
            else lo = mid+1;
        }
        return lo;
    }
};

Coeffs fixed_rational;

// One or two entries in a connected component. Functions are evaluated
// at the two eigenvalues and expressed using their orthogonal projectors.
template<class Real>
struct Local {
    int j;
    Real e0, e1, p0, p1;
};

struct FastLocal {
    Vec ed, eo, pd, po;
    std::vector<int> mate;
    Vec coupling;
    bool adjacent = true, diagonal = true;
    bool ready() const { return !ed.empty(); }

    static __m256d phiv(__m256d x) {
        const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.);
        const __m256d iszero = _mm256_cmp_pd(x,zero,_CMP_EQ_OQ);
        const __m256d y = _ZGVdN4v_expm1(_mm256_sub_pd(zero,x));
        return _mm256_blendv_pd(_mm256_div_pd(_mm256_sub_pd(zero,y),
            _mm256_blendv_pd(x,one,iszero)),one,iszero);
    }

    void init(const Vec& diag, double t, std::vector<int> mates, Vec off) {
        mate = std::move(mates);
        coupling = std::move(off);
        const int n = static_cast<int>(mate.size());
        ed.resize(n); eo.resize(n); pd.resize(n); po.resize(n);
        for (int i = 0; i < n; ++i) {
            if (mate[i] >= 0) {
                diagonal = false;
                adjacent &= mate[i] == (i^1);
            }
        }
        const __m256d vt = _mm256_set1_pd(t), half = _mm256_set1_pd(0.5);
        const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.);
        int i = 0;
        for (; i + 3 < n; i += 4) {
            const __m256d a = _mm256_loadu_pd(diag.data()+i);
            if (diagonal) {
                const __m256d lam = _mm256_mul_pd(vt,a);
                _mm256_storeu_pd(ed.data()+i,_ZGVdN4v_exp(_mm256_sub_pd(zero,lam)));
                _mm256_storeu_pd(pd.data()+i,_mm256_mul_pd(vt,phiv(lam)));
                continue;
            }
            double oth[4];
            for (int j = 0; j < 4; ++j) {
                const int p = mate[i+j];
                oth[j] = p < 0 ? diag[i+j] : diag[p];
            }
            const __m256d b = _mm256_loadu_pd(oth), off = _mm256_loadu_pd(coupling.data()+i);
            const __m256d ctr = _mm256_mul_pd(half,_mm256_add_pd(a,b));
            const __m256d df = _mm256_mul_pd(half,_mm256_sub_pd(a,b));
            const __m256d sq = _mm256_mul_pd(off,off);
            const __m256d rad = _mm256_sqrt_pd(_mm256_fmadd_pd(df,df,sq));
            const __m256d hi = _mm256_add_pd(ctr,rad);
            const __m256d det = _mm256_sub_pd(_mm256_fmsub_pd(a,b,sq),_mm256_fmsub_pd(off,off,sq));
            const __m256d lhi = _mm256_mul_pd(vt,hi);
            const __m256d llo = _mm256_mul_pd(vt,_mm256_max_pd(zero,
                _mm256_div_pd(det,_mm256_blendv_pd(hi,one,_mm256_cmp_pd(hi,zero,_CMP_EQ_OQ)))));
            const __m256d r = _mm256_blendv_pd(rad,one,_mm256_cmp_pd(rad,zero,_CMP_EQ_OQ));
            const __m256d diag_proj = _mm256_mul_pd(half,_mm256_sub_pd(one,_mm256_div_pd(df,r)));
            const __m256d off_proj = _mm256_div_pd(_mm256_mul_pd(_mm256_set1_pd(-0.5),off),r);
            const __m256d eh = _ZGVdN4v_exp(_mm256_sub_pd(zero,lhi));
            const __m256d el = _ZGVdN4v_exp(_mm256_sub_pd(zero,llo));
            const __m256d fh = phiv(lhi), fl = phiv(llo);
            const __m256d de = _mm256_sub_pd(el,eh), dp = _mm256_sub_pd(fl,fh);
            _mm256_storeu_pd(ed.data()+i,_mm256_fmadd_pd(diag_proj,de,eh));
            _mm256_storeu_pd(eo.data()+i,_mm256_mul_pd(off_proj,de));
            _mm256_storeu_pd(pd.data()+i,_mm256_mul_pd(vt,_mm256_fmadd_pd(diag_proj,dp,fh)));
            _mm256_storeu_pd(po.data()+i,_mm256_mul_pd(vt,_mm256_mul_pd(off_proj,dp)));
        }
        for (; i < n; ++i) {
            const int j = mate[i];
            if (j < 0) {
                const Wide x = static_cast<Wide>(t)*diag[i];
                ed[i] = std::exp(-x); pd[i] = t*phi(x);
            } else {
                const Wide b = diag[i], b2 = diag[j], off = coupling[i];
                const Wide center = (b+b2)/2, diff = (b-b2)/2;
                const Wide radius = std::sqrt(diff*diff+off*off);
                const Wide hi = center+radius, lo = std::max<Wide>(0,center-radius);
                const Wide pdiag = radius == 0 ? 0 : (1-diff/radius)/2;
                const Wide poff = radius == 0 ? 0 : -off/(2*radius);
                const Wide el = std::exp(-t*lo), eh = std::exp(-t*hi);
                const Wide fl = t*phi(t*lo), fh = t*phi(t*hi);
                ed[i] = eh + pdiag*(el-eh); eo[i] = poff*(el-eh);
                pd[i] = fh + pdiag*(fl-fh); po[i] = poff*(fl-fh);
            }
        }
    }

    void eval(const Vec& b0, const Vec& b1, Vec& y) const {
        const int n = static_cast<int>(b0.size());
        if (diagonal) {
            for (int i = 0; i < n; ++i) y[i] = ed[i]*b0[i] + pd[i]*b1[i];
            return;
        }
        int i = 0;
        if (adjacent) {
            for (; i+3 < n; i += 4) {
                const __m256d b = _mm256_loadu_pd(b0.data()+i), s = _mm256_loadu_pd(b1.data()+i);
                __m256d u = _mm256_fmadd_pd(_mm256_loadu_pd(eo.data()+i),_mm256_permute_pd(b,5),
                    _mm256_mul_pd(_mm256_loadu_pd(ed.data()+i),b));
                __m256d v = _mm256_fmadd_pd(_mm256_loadu_pd(po.data()+i),_mm256_permute_pd(s,5),
                    _mm256_mul_pd(_mm256_loadu_pd(pd.data()+i),s));
                _mm256_storeu_pd(y.data()+i,_mm256_add_pd(u,v));
            }
        }
        for (; i < n; ++i) {
            const int j = mate[i] < 0 ? i : mate[i];
            y[i] = (ed[i]*b0[i]+eo[i]*b0[j]) + (pd[i]*b1[i]+po[i]*b1[j]);
        }
    }
};

struct PackedRows {
    struct Group { uint32_t begin, end; bool direct; };
    std::vector<Group> groups;
    std::vector<int32_t> offsets, indices;
    std::vector<uint16_t> indices16;
    Vec values;
    bool mostly_contiguous = false;
    double fixed_weight = 0;

    static bool likely_contiguous(int n, const std::vector<uint32_t>& row,
                                  const std::vector<uint32_t>& col) {
        const int groups = n / 4;
        const int stride = std::max(1, groups / 192);
        int same = 0, tested = 0;
        for (int g = 0; g < groups; g += stride) {
            const int i = g*4;
            const uint32_t len = row[i+1]-row[i];
            if (len == 0 || len > 64) continue;
            tested += len;
            if (row[i+2]-row[i+1] != len || row[i+3]-row[i+2] != len || row[i+4]-row[i+3] != len)
                continue;
            for (uint32_t j = 0; j < len; ++j) {
                const uint32_t c = col[row[i]+j];
                same += c+1 == col[row[i+1]+j] && c+2 == col[row[i+2]+j] && c+3 == col[row[i+3]+j];
            }
        }
        return same > 0 && 3 * same >= tested;
    }

    void prepare(int n, const std::vector<uint32_t>& row, const std::vector<uint32_t>& col,
                 const Vec& a, double fixed = 0) {
        fixed_weight = fixed;
        const int g = n / 4;
        groups.resize(g);
        uint32_t packed_nnz = 0, slots = 0;
        // Leave unusually uneven groups in CSR rather than replicating hubs.
        for (int p = 0; p < g; ++p) {
            const int i = 4*p;
            const uint32_t len = std::max({row[i+1]-row[i], row[i+2]-row[i+1],
                                           row[i+3]-row[i+2], row[i+4]-row[i+3]});
            const uint32_t sum = row[i+4]-row[i];
            if (4*len <= sum + sum/3 + 4 && len <= 80) {
                groups[p] = {slots, slots+len, false};
                slots += len;
                packed_nnz += sum;
            } else {
                groups[p] = {1,0, false};
            }
        }
        if (packed_nnz * 2 < row.back()) {
            groups.clear();
            return;
        }
        if (fixed_weight == 0) values.resize(4*slots);
        offsets.resize(slots);
        indices.reserve(4*slots);
        uint32_t contiguous = 0;
        for (int p = 0; p < g; ++p) {
            const int i = 4*p;
            auto& z = groups[p];
            uint32_t ngather = 0;
            for (uint32_t j = z.begin; j < z.end; ++j) {
                int32_t choices[4];
                int32_t first = -1;
                bool consecutive = true;
                for (int k = 0; k < 4; ++k) {
                    const uint32_t idx = row[i+k] + j-z.begin;
                    const bool valid = idx < row[i+k+1];
                    if (valid || fixed_weight != 0) {
                        const int32_t x = valid ? static_cast<int32_t>(col[idx])-k : i;
                        if (first < 0) first = x;
                        else consecutive &= first == x;
                    }
                    if (fixed_weight == 0) values[4*j+k] = valid ? a[idx] : 0.0;
                    choices[k] = valid ? static_cast<int32_t>(col[idx]) : i+k;
                }
                if (consecutive && first >= 0 && first + 3 < n) {
                    // If the valid first lane is negative, do not silently
                    // replace it with an offset found in a later lane.
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t idx = row[i+k] + j-z.begin;
                        if (idx < row[i+k+1] || fixed_weight != 0) consecutive &= choices[k] == first+k;
                    }
                } else {
                    consecutive = false;
                }
                if (consecutive) {
                    offsets[j] = first;
                    ++contiguous;
                } else {
                    offsets[j] = -1 - static_cast<int32_t>(indices.size());
                    indices.insert(indices.end(), choices, choices+4);
                    ++ngather;
                }
            }
            z.direct = ngather == 0;
        }
        mostly_contiguous = contiguous * 8 >= slots;
        if (!mostly_contiguous) {
            // A uniform gather loop saves a branch on unstructured matrices.
            std::vector<int32_t> all(4*slots);
            for (uint32_t j = 0; j < slots; ++j) {
                const int32_t off = offsets[j];
                if (off >= 0) for (int k = 0; k < 4; ++k) all[4*j+k] = off+k;
                else std::copy_n(indices.data()+(-1-off), 4, all.data()+4*j);
            }
            indices.swap(all);
            offsets.clear();
        }
        if (n <= 65536 && !indices.empty()) {
            indices16.assign(indices.begin(),indices.end());
            std::vector<int32_t>().swap(indices);
        }
    }

    template<class Index>
    static __m256d gather4(const double* x, const Index* c) {
#ifdef FAMEXP_NATIVE_GATHER
        const auto* ci = reinterpret_cast<const __m128i*>(c);
        __m128i idx;
        if constexpr (sizeof(Index)==2) idx = _mm_cvtepu16_epi32(_mm_loadl_epi64(ci));
        else idx = _mm_loadu_si128(ci);
        return _mm256_i32gather_pd(x,idx,8);
#else
        const __m128d a = _mm_loadh_pd(_mm_load_sd(x+c[0]), x+c[1]);
        const __m128d b = _mm_loadh_pd(_mm_load_sd(x+c[2]), x+c[3]);
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(a), b, 1);
#endif
    }

    template<int Diff, int ContigKind>
    __m256d product(int i, Group g, const double* __restrict x, const double* __restrict d) const {
        const __m256d xi = _mm256_loadu_pd(x+i);
        __m256d s0 = _mm256_mul_pd(_mm256_loadu_pd(d+i), xi);
        __m256d s1 = _mm256_setzero_pd();
        const auto gather = [&](int j) {
            return indices16.empty() ? gather4(x,indices.data()+j) : gather4(x,indices16.data()+j);
        };
        const auto load = [&](uint32_t j, __m256d a) {
            __m256d z;
            if constexpr (ContigKind == 2) {
                z = _mm256_loadu_pd(x+offsets[j]);
            } else if constexpr (ContigKind == 1) {
                const int32_t c = offsets[j];
                z = c >= 0 ? _mm256_loadu_pd(x+c) : gather(-1-c);
            } else {
                z = gather(static_cast<int>(4*j));
            }
            if constexpr (Diff == 1) z = _mm256_sub_pd(z, xi);
            if constexpr (Diff == 2)
                z = _mm256_add_pd(z,_mm256_xor_pd(xi,_mm256_and_pd(a,_mm256_set1_pd(-0.0))));
            return z;
        };
        const auto term = [&](uint32_t j, __m256d s) {
            const __m256d c = _mm256_loadu_pd(values.data()+4*j);
            return _mm256_fmadd_pd(c, load(j,c), s);
        };
        if constexpr (Diff == 1) {
            if (fixed_weight != 0) {
                __m256d z0 = _mm256_setzero_pd(), z1 = z0;
                uint32_t j = g.begin;
                for (; j+1 < g.end; j += 2) {
                    z0 = _mm256_add_pd(z0,load(j,z0));
                    z1 = _mm256_add_pd(z1,load(j+1,z1));
                }
                if (j < g.end) z0 = _mm256_add_pd(z0,load(j,z0));
                return _mm256_fmadd_pd(_mm256_set1_pd(fixed_weight),_mm256_add_pd(z0,z1),s0);
            }
        }
        if constexpr (ContigKind == 2) {
            const uint32_t len = g.end-g.begin, j = g.begin;
            if (len == 8 || len == 4) {
                __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
                s0 = term(j,s0);
                s1 = term(j+1,s1);
                s2 = term(j+2,s2);
                s3 = term(j+3,s3);
                if (len == 8) {
                    s0 = term(j+4,s0);
                    s1 = term(j+5,s1);
                    s2 = term(j+6,s2);
                    s3 = term(j+7,s3);
                }
                return _mm256_add_pd(_mm256_add_pd(s0,s1),_mm256_add_pd(s2,s3));
            }
        }
        uint32_t j = g.begin;
        for (; j + 1 < g.end; j += 2) {
            const __m256d a0 = _mm256_loadu_pd(values.data()+4*j);
            const __m256d a1 = _mm256_loadu_pd(values.data()+4*j+4);
            s0 = _mm256_fmadd_pd(a0, load(j,a0), s0);
            s1 = _mm256_fmadd_pd(a1, load(j+1,a1), s1);
        }
        s0 = _mm256_add_pd(s0,s1);
        if (j < g.end) {
            const __m256d a0 = _mm256_loadu_pd(values.data()+4*j);
            s0 = _mm256_fmadd_pd(a0, load(j,a0), s0);
        }
        return s0;
    }
};

struct Solver {
    const Header h;
    std::vector<uint32_t> row, col;
    std::vector<uint16_t> col16;
    std::vector<int> order;
    Vec a, d, u, v, w, source, result;
    Vec original_a, original_d;
    Vec perm_b0, perm_b1, perm_result;
    WVec wide_d;
    Wide wide_factor = 0;
    double uniform_weight = 0;
    Vec pcg_diag, pcg_r, pcg_p, pcg_q, diagonal_gain;
    Vec pcg_cross;
    std::vector<uint32_t> pcg_mate;
    FastLocal local;
    std::vector<Local<Wide>> local_wide;
    struct DensePart { int start, size; size_t coeff; };
    std::vector<DensePart> dense_parts;
    std::vector<int> dense_order;
    WVec dense_q, dense_e, dense_p;
    Coeffs c;
    Coeffs cr;
    famexp::ShiftedInverse shifted;
    PackedRows packed;
    Wide eta = 0, lower = 0, upper = 0;
    double inv_offset = 1, inv_factor = 0;
    std::unique_ptr<famexp::PeriodicSolve> periodic;
    std::vector<int> active_rows, active_ends;
    std::vector<unsigned char> active_mark;
    int differences = 0;
    bool taylor = false;

    // Brauer's two-row refinement of the upper Gershgorin bound. Pairs
    // not containing the largest row cannot exceed the second row bound.
    static double two_row_upper(const Vec& d, const Vec& r) {
        int peak = 0;
        double first = -1, second = -1, max_diag = 0;
        const int n = static_cast<int>(d.size());
        for (int i = 0; i < n; ++i) {
            const double g = d[i]+r[i];
            max_diag = std::max(max_diag,d[i]);
            if (g > first) { second = first; first = g; peak = i; }
            else second = std::max(second,g);
        }
        double bound = std::max(second,max_diag);
        if (n < 2 || first <= (1+5e-4)*bound) return first;
        for (int i = 0; i < n; ++i) {
            if (i == peak) continue;
            const double x = r[i]*r[peak];
            if ((bound-d[i])*(bound-d[peak]) < x) {
                const double df = 0.5*(d[peak]-d[i]);
                bound = std::max(bound,0.5*(d[peak]+d[i])+std::sqrt(df*df+x));
            }
        }
        return bound;
    }

    explicit Solver(const Header& head) : h(head), row(h.n + 1), col(h.nnz),
        a(h.nnz), source(h.n), result(h.n) {
        {
            std::vector<uint64_t> r64(h.n + 1);
            read_blocks(std::array{iovec{r64.data(),r64.size()*sizeof(uint64_t)},io_array(col),io_array(a)});
            for (int i = 0; i <= h.n; ++i) row[i] = r64[i];
        }
        if (h.t == 0) return;
        d.resize(h.n);
        Vec radii(h.n);
        std::vector<int> mate(h.n, -1);
        Vec coupling(h.n);
        bool small_blocks = true;
        bool positive_off = false;
        bool uniform_off = true;
        double first_off = 0;
        int balanced = 0;
        uint32_t longest = 0;
        double min_bound = std::numeric_limits<double>::infinity(), max_bound = 0;
        for (int i = 0; i < h.n; ++i) {
            double radius = 0;
            longest = std::max(longest, row[i+1] - row[i]);
            for (uint32_t j = row[i]; j < row[i + 1]; ++j) {
                if (col[j] == static_cast<uint32_t>(i)) {
                    d[i] = a[j];
                } else if (a[j] != 0) {
                    radius += std::abs(a[j]);
                    positive_off |= a[j] > 0;
                    if (first_off == 0) first_off = a[j];
                    else uniform_off &= first_off == a[j];
                    if (mate[i] >= 0) small_blocks = false;
                    mate[i] = static_cast<int>(col[j]);
                    coupling[i] = a[j];
                }
            }
            const double diag = d[i];
            radii[i] = radius;
            balanced += std::abs(diag - radius) <= 0.02 * std::abs(diag);
            min_bound = std::min(min_bound, diag - radius);
            max_bound = std::max(max_bound, std::abs(diag) + radius);
        }
        const Wide inflate = (8 + 2.0L*longest) * std::numeric_limits<double>::epsilon();
        upper = max_bound * (1 + inflate);
        lower = std::max<Wide>(0, min_bound - inflate * max_bound);
        eta = h.t * upper;
        if (small_blocks) {
            local.init(d,h.t,std::move(mate),std::move(coupling));
            return;
        }
        if (h.n <= 48 || (longest <= 16 && eta >= (h.requests == 1 ? 32 : 10) && dense_components(12))) {
            if (dense_order.empty()) {
                dense_order.resize(h.n);
                std::iota(dense_order.begin(),dense_order.end(),0);
                dense_parts.push_back({0,h.n,0});
            }
            init_dense_parts();
            return;
        }
        if (longest <= 32 && eta > (h.requests == 1 ? 140 : 45)) {
            periodic = famexp::periodic_solve(h.n,h.t,h.rtol<1e-9,row,col,a);
            if (periodic) return;
        }
        bool prefer_grouped = false;
#ifndef FAMEXP_DISABLE_REORDER
        if (h.n >= 16000 && h.nnz > 2*h.n && eta > (h.requests == 1 ? 2200 : 380)) {
            order = famexp::locality_order(row,col);
        }
#endif
#ifndef FAMEXP_DISABLE_GROUPED
        bool unit_group = false;
#ifndef FAMEXP_DISABLE_GROUP_UNIFORM
        unit_group = uniform_off && !positive_off && balanced * 4 >= 3*h.n &&
            eta > (h.requests == 1 ? 5000 : 2000);
#endif
        if ((!uniform_off || unit_group) && h.n >= 4800 && h.nnz >= 5*h.n && h.nnz <= 32*h.n &&
            eta > (h.requests == 1 ? 2600 : 800) && !PackedRows::likely_contiguous(h.n,row,col)) {
            famexp::group_by_length(order,row);
            prefer_grouped = true;
        }
#endif
        if (!order.empty()) {
            famexp::permute_csr(order,row,col,a,d,radii);
            perm_b0.resize(h.n);
            perm_b1.resize(h.n);
            perm_result.resize(h.n);
        }
        taylor = eta <= 1;
        if (eta > 40) {
            // Gershgorin on a positive diagonal similarity, choosing weights
            // from the absolute row sums. Keep the smaller certified bound.
            Vec weight(h.n), radius(h.n);
            const double floor = 0.06 * max_bound;
            for (int i = 0; i < h.n; ++i)
                weight[i] = 1 + (std::abs(d[i]) + radii[i]) / floor;
            const auto radii_for_weights = [&]() {
                for (int i = 0; i < h.n; ++i) {
                    double s = 0;
                    for (uint32_t j = row[i]; j < row[i+1]; ++j)
                        if (col[j] != static_cast<uint32_t>(i))
                            s += std::abs(a[j]) * weight[col[j]];
                    radius[i] = s / weight[i];
                }
                return two_row_upper(d,radius);
            };
            const double improved = std::min(two_row_upper(d,radii), radii_for_weights());
            upper = std::min(upper, improved * (1 + 2*inflate));
            if (eta > 1100 && improved < 0.88*max_bound && h.nnz > 1000) {
                const double base = 0.12 * max_bound;
                for (int i = 0; i < h.n; ++i)
                    weight[i] = 1 + weight[i]*(std::abs(d[i])+radius[i])/base;
                upper = std::min(upper, radii_for_weights() * (1 + 2*inflate));
            }
        }
        const bool retain_wide = !taylor && h.rtol < 1e-9 && eta >= 8;
        if (!taylor) c.init(h.t * lower, h.t * upper, false, retain_wide);
        if (eta >= 80) {
            diagonal_gain.resize(h.n);
            for (int i = 0; i < h.n; ++i) diagonal_gain[i] = 1. / (1. + h.t*d[i]);
        }
        if (!taylor && balanced * 4 >= 3 * h.n) differences = positive_off ? 2 : 1;
#ifndef FAMEXP_DISABLE_SHIFTED
        if (eta > (h.requests == 1 ? 50000 : 16000) && h.n >= 500 &&
            h.nnz <= h.n * 28 && h.rtol >= 1e-9) {
            unsigned nearby = 0;
            const int neighborhood = std::max(32,h.n/20);
            for (int i = 0; i < h.n; ++i)
                for (uint32_t j = row[i]; j < row[i+1]; ++j)
                    nearby += std::abs(static_cast<int>(col[j])-i) <= neighborhood;
            if (nearby >= 0.55 * h.nnz) {
                cr = fixed_rational;
                const double goal = 0.002 * h.rtol / std::sqrt(double(h.n));
                const int poly_degree = c.degree(1,1,goal), rat_degree = cr.degree(1,1,goal);
                const double win = (h.requests == 1 ? 0.23 : 0.42) * poly_degree;
                const size_t cap = std::min<size_t>(2500000, size_t(win*(h.nnz+2.*h.n) / rat_degree));
                const double flop_cap = std::min(2.0e8, 0.18 * h.requests * poly_degree * h.nnz);
                shifted.prepare(h.n,h.t,row,col,a,d,cap,flop_cap);
            }
        }
#endif
#ifndef FAMEXP_DISABLE_PCGRAT
        if (!shifted.valid && h.rtol >= 1e-9 && eta > 15000 && h.n >= 500 && positive_off) {
            if (cr.e.empty()) cr = fixed_rational;
            pcg_diag.resize(h.n);
            for (int i = 0; i < h.n; ++i) {
                pcg_diag[i] = 1. / (1. + (h.t/famexp::ShiftedInverse::shift)*d[i]);
            }
            pcg_r.resize(h.n);
            pcg_p.resize(h.n);
            pcg_q.resize(h.n);
#ifndef FAMEXP_DISABLE_BLOCK_PCG
            pcg_match();
#endif
            inv_offset = static_cast<double>(1 + h.t*lower/famexp::ShiftedInverse::shift);
            inv_factor = static_cast<double>(h.t*(upper-lower)/(4*famexp::ShiftedInverse::shift));
        }
#endif
        const Wide factor = taylor ? h.t : 4 / (upper - lower);
        const Wide shift = taylor ? 0 : lower;
        if (uniform_off) uniform_weight = static_cast<double>(factor*first_off);
        if (retain_wide) {
            original_d = d;
            original_a.resize(h.nnz);
            wide_d.resize(h.n);
            wide_factor = factor;
        }
        uint32_t j = 0;
        for (int i = 0; i < h.n; ++i) {
            const uint32_t start = row[i];
            row[i] = j;
            Wide diagonal = d[i];
            for (uint32_t k = start; k < row[i + 1]; ++k) {
                if (col[k] != static_cast<uint32_t>(i) && a[k] != 0) {
                    if (differences) diagonal -= std::abs(a[k]);
                    col[j] = col[k];
                    if (retain_wide) original_a[j] = a[k];
                    a[j] = static_cast<double>(factor * a[k]);
                    ++j;
                }
            }
            d[i] = static_cast<double>(factor * (diagonal - shift));
            if (retain_wide) wide_d[i] = diagonal - shift;
        }
        row[h.n] = j;
        if (h.n <= 65536 && eta > 18) col16.assign(col.begin(),col.begin()+j);
        u.resize(h.n);
        v.resize(h.n);
        w.resize(h.n);
#ifndef FAMEXP_DISABLE_PACKED
        if (!taylor && h.n >= 512 && (eta >= 18 || (h.requests > 1 && eta >= 3)) &&
            (prefer_grouped || PackedRows::likely_contiguous(h.n,row,col)))
            packed.prepare(h.n, row, col, a, differences == 1 ? uniform_weight : 0.);
#endif
    }

    template<class Real>
    void local_init(std::vector<Local<Real>>& blocks, const std::vector<int>& mate, const Vec& coupling) {
        blocks.resize(h.n);
        const Real time = h.t;
        for (int i = 0; i < h.n; ++i) {
            const int j = mate[i];
            const Real b = time * d[i];
            if (j < 0) {
                blocks[i] = {i, b == 0 ? Real(1) : std::exp(-b), 0, time * phi(b), 0};
            } else if (j > i) {
                const Real d2 = time * d[j], off = time * coupling[i];
                const Real center = (b + d2) * Real(0.5), diff = (b - d2) * Real(0.5);
                const Real radius = std::sqrt(diff*diff + off*off);
                if (radius == 0) {
                    const Real e = std::exp(-center), p = time * phi(center);
                    blocks[i] = {i, e, 0, p, 0};
                    blocks[j] = {j, e, 0, p, 0};
                    continue;
                }
                const Real lo = std::max<Real>(0, center - radius), hi = center + radius;
                const Real pdiag = (1 - diff / radius) * Real(0.5), poff = -off / (2 * radius);
                const Real el = std::exp(-lo), eh = std::exp(-hi);
                const Real fl = time * phi(lo), fh = time * phi(hi);
                const Real eo = poff * (el - eh), fo = poff * (fl - fh);
                blocks[i] = {j, eh + pdiag * (el - eh), eo, fh + pdiag * (fl - fh), fo};
                blocks[j] = {i, el - pdiag * (el - eh), eo, fl - pdiag * (fl - fh), fo};
            }
        }
    }

    template<class Real>
    void local_solve(const std::vector<Local<Real>>& blocks, const Vec& b0, const Vec& b1) {
        for (int i = 0; i < h.n; ++i) {
            const auto& z = blocks[i];
            result[i] = (z.e0 * b0[i] + z.e1 * b0[z.j]) + (z.p0 * b1[i] + z.p1 * b1[z.j]);
        }
    }

    bool dense_components(int limit) {
        std::vector<unsigned char> seen(h.n);
        dense_order.reserve(h.n);
        size_t offset = 0;
        for (int root = 0; root < h.n; ++root) {
            if (seen[root]) continue;
            const int start = static_cast<int>(dense_order.size());
            dense_order.push_back(root);
            seen[root] = 1;
            for (int j = start; j < static_cast<int>(dense_order.size()); ++j) {
                const int i = dense_order[j];
                for (uint32_t k = row[i]; k < row[i+1]; ++k) {
                    const int l = static_cast<int>(col[k]);
                    if (a[k] == 0 || seen[l]) continue;
                    if (static_cast<int>(dense_order.size())-start >= limit) {
                        dense_order.clear();
                        dense_parts.clear();
                        return false;
                    }
                    dense_order.push_back(l);
                    seen[l] = 1;
                }
            }
            const int size = static_cast<int>(dense_order.size())-start;
            dense_parts.push_back({start,size,offset});
            offset += static_cast<size_t>(size)*size;
        }
        return true;
    }

    // Cyclic Jacobi in extended precision on one inexpensive component.
    static void jacobi_dense(int n, Wide* dmat, Wide* q) {
        for (int i = 0; i < n; ++i) q[i*n + i] = 1;
        const Wide eps = std::numeric_limits<Wide>::epsilon() / 4;
        for (int sweep = 0; sweep < 32; ++sweep) {
            bool changed = false;
            for (int i = 0; i < n; ++i) for (int j = i+1; j < n; ++j) {
                const Wide g = dmat[i*n + j], x = dmat[i*n + i], y = dmat[j*n + j];
                if (std::abs(g) <= eps * (std::abs(x) + std::abs(y))) continue;
                changed = true;
                const Wide diff = (y - x) / 2;
                const Wide z = g / (diff + std::copysign(std::hypot(diff, g), diff));
                const Wide c0 = 1 / std::sqrt(1 + z*z);
                const Wide s0 = z * c0;
                dmat[i*n+i] = x - z*g;
                dmat[j*n+j] = y + z*g;
                dmat[i*n+j] = dmat[j*n+i] = 0;
                for (int k = 0; k < n; ++k) {
                    if (k != i && k != j) {
                        const Wide ki = dmat[k*n+i], kj = dmat[k*n+j];
                        dmat[i*n+k] = dmat[k*n+i] = c0*ki - s0*kj;
                        dmat[j*n+k] = dmat[k*n+j] = s0*ki + c0*kj;
                    }
                    const Wide ki = q[k*n+i], kj = q[k*n+j];
                    q[k*n+i] = c0*ki - s0*kj;
                    q[k*n+j] = s0*ki + c0*kj;
                }
            }
            if (!changed) break;
        }
    }

    void init_dense_parts() {
        const DensePart& last = dense_parts.back();
        dense_q.resize(last.coeff+last.size*last.size);
        dense_e.resize(h.n);
        dense_p.resize(h.n);
        std::vector<int> local_index(h.n);
        for (const DensePart& part : dense_parts)
            for (int j = 0; j < part.size; ++j)
                local_index[dense_order[part.start+j]] = j;
        std::array<Wide,48*48> block;
        for (const DensePart& part : dense_parts) {
            const int m = part.size;
            std::fill_n(block.data(),m*m,0.);
            for (int i = 0; i < m; ++i) {
                const int r = dense_order[part.start+i];
                for (uint32_t j = row[r]; j < row[r+1]; ++j)
                    if (a[j] != 0)
                        block[i*m+local_index[col[j]]] = W(a[j])*h.t;
            }
            jacobi_dense(m,block.data(),dense_q.data()+part.coeff);
            for (int i = 0; i < m; ++i) {
                const Wide lambda = std::max<Wide>(0,block[i*m+i]);
                dense_e[part.start+i] = std::exp(-lambda);
                dense_p[part.start+i] = h.t*phi(lambda);
            }
        }
    }

    void solve_dense_parts(const Vec& b0, const Vec& b1) {
        std::array<Wide,48> spectral;
        for (const DensePart& part : dense_parts) {
            const int m = part.size;
            const int* ix = dense_order.data()+part.start;
            const Wide* q = dense_q.data()+part.coeff;
            for (int j = 0; j < m; ++j) {
                Wide s0 = 0, s1 = 0;
                for (int i = 0; i < m; ++i) {
                    s0 += q[i*m+j]*b0[ix[i]];
                    s1 += q[i*m+j]*b1[ix[i]];
                }
                spectral[j] = dense_e[part.start+j]*s0+dense_p[part.start+j]*s1;
            }
            for (int i = 0; i < m; ++i) {
                Wide sum = 0;
                for (int j = 0; j < m; ++j) sum += q[i*m+j]*spectral[j];
                result[ix[i]] = static_cast<double>(sum);
            }
        }
    }

    static Wide W(double a) { return static_cast<Wide>(a); }

    static double apply_sign(double x, double sign) {
        uint64_t bits, s;
        std::memcpy(&bits, &x, sizeof(bits));
        std::memcpy(&s, &sign, sizeof(s));
        bits ^= s & (uint64_t(1)<<63);
        std::memcpy(&x, &bits, sizeof(x));
        return x;
    }

    template<int Diff, class Ind>
    double product_rows(int i, const double* __restrict x, const Ind* __restrict index) const {
        const double xi = x[i];
        uint32_t j = row[i], end = row[i+1];
        if (uniform_weight != 0) {
            const auto get = [&](uint32_t k) {
                if constexpr (Diff == 1) return x[index[k]] - xi;
                else if constexpr (Diff == 2) return x[index[k]] + apply_sign(xi,uniform_weight);
                else return x[index[k]];
            };
            double u0 = 0, u1 = 0, u2 = 0, u3 = 0;
            for (; j+3 < end; j += 4) {
                u0 += get(j);
                u1 += get(j+1);
                u2 += get(j+2);
                u3 += get(j+3);
            }
            double total = (u0+u1)+(u2+u3);
            for (; j < end; ++j) total += get(j);
            return d[i]*xi + uniform_weight*total;
        }
        double s0 = d[i] * xi, s1 = 0, s2 = 0, s3 = 0;
        const auto neighbor = [&](uint32_t k) {
            if constexpr (Diff == 1) return x[index[k]] - xi;
            else if constexpr (Diff == 2) return x[index[k]] + apply_sign(xi,a[k]);
            else return x[index[k]];
        };
        for (; j + 3 < end; j += 4) {
            s0 += a[j] * neighbor(j);
            s1 += a[j+1] * neighbor(j+1);
            s2 += a[j+2] * neighbor(j+2);
            s3 += a[j+3] * neighbor(j+3);
        }
        double sum = (s0 + s1) + (s2 + s3);
        for (; j < end; ++j) sum += a[j] * neighbor(j);
        return sum;
    }

    template<int Diff>
    double product(int i, const double* __restrict x) const {
        if (col16.empty()) return product_rows<Diff>(i,x,col.data());
        return product_rows<Diff>(i,x,col16.data());
    }

    static double sum4(__m256d v) {
        const __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v),_mm256_extractf128_pd(v,1));
        return _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s,s));
    }

    template<int Diff, bool Dot>
    double inverse_matvec(const double* __restrict x, double* __restrict z) const {
        double scalar_sum = 0;
        const auto single = [&](int i) {
            z[i] = inv_offset*x[i] + inv_factor*product<Diff>(i,x);
            if constexpr (Dot) scalar_sum += x[i]*z[i];
        };
        __m256d v_sum = _mm256_setzero_pd();
        const __m256d factor = _mm256_set1_pd(inv_factor);
        const __m256d offset = _mm256_set1_pd(inv_offset);
        int i = 0;
        for (const auto g : packed.groups) {
            if (g.begin > g.end) {
                single(i); single(i+1); single(i+2); single(i+3);
            } else {
                __m256d q;
                if (!packed.mostly_contiguous) q = packed.product<Diff,0>(i,g,x,d.data());
                else if (g.direct) q = packed.product<Diff,2>(i,g,x,d.data());
                else q = packed.product<Diff,1>(i,g,x,d.data());
                const __m256d xx = _mm256_loadu_pd(x+i);
                const __m256d zz = _mm256_fmadd_pd(factor,q,_mm256_mul_pd(offset,xx));
                _mm256_storeu_pd(z+i,zz);
                if constexpr (Dot) v_sum = _mm256_fmadd_pd(xx,zz,v_sum);
            }
            i += 4;
        }
        for (; i < h.n; ++i) single(i);
        if constexpr (Dot) scalar_sum += sum4(v_sum);
        return scalar_sum;
    }

    void pcg_match() {
        Vec root(h.n), edge(h.n);
        std::vector<uint32_t> mate(h.n);
        const double s = h.t/famexp::ShiftedInverse::shift;
        for (int i = 0; i < h.n; ++i) root[i] = std::sqrt(pcg_diag[i]);
        for (int i = 0; i < h.n; ++i) {
            mate[i] = i;
            double best = 0.40;
            for (uint32_t q = row[i]; q < row[i+1]; ++q) {
                const uint32_t j = col[q];
                if (j == static_cast<uint32_t>(i)) continue;
                const double w = (s*a[q]*root[i])*root[j];
                if (std::abs(w) > best && std::abs(w) < 0.9999995) {
                    best = std::abs(w);
                    mate[i] = j;
                    edge[i] = w;
                }
            }
        }
        int matched = 0;
        for (int i = 0; i < h.n; ++i)
            matched += (mate[i] != static_cast<uint32_t>(i) && mate[mate[i]] == static_cast<uint32_t>(i));
        if (matched * 6 < h.n) return;
        pcg_mate.resize(h.n);
        pcg_cross.resize(h.n);
        for (int i = 0; i < h.n; ++i) {
            const uint32_t j = mate[i];
            if (j == static_cast<uint32_t>(i) || mate[j] != static_cast<uint32_t>(i)) {
                pcg_mate[i] = i;
                continue;
            }
            // Use the same normalized coupling at both ends.
            const double w = edge[std::min<uint32_t>(i,j)];
            const double det = (1-w)*(1+w);
            pcg_diag[i] /= det;
            pcg_cross[i] = (-w/det)*root[i]*root[j];
            pcg_mate[i] = j;
        }
    }

    struct Accum {
        Wide sum = 0, correction = 0, magnitude = 0;
        void add(Wide x) {
            const Wide s = sum+x;
            correction += std::abs(sum) >= std::abs(x) ? (sum-s)+x : (x-s)+sum;
            sum = s;
            magnitude += std::abs(x);
        }
        void term(double u, double v) {
            const double p = u*v;
            add(p);
            add(std::fma(u,v,-p));
        }
        Wide envelope(Wide size) const {
            const Wide e = std::numeric_limits<Wide>::epsilon();
            return std::abs(sum+correction)*(1+4*e) + 16*size*size*e*e*magnitude + 1e-300L;
        }
    };

    bool stationary(const Vec& b0, const Vec& b1) {
        Wide r0 = 0, r1 = 0;
        const Wide t = h.t;
        const Wide lim = 0.16L*h.atol;
        for (int i = 0; i < h.n; ++i) {
            Accum e0, e1;
            e0.term(original_d[i],b0[i]);
            e1.term(original_d[i],b1[i]);
            for (uint32_t j = row[i]; j < row[i+1]; ++j) {
                e0.term(original_a[j],b0[col[j]]);
                e1.term(original_a[j],b1[col[j]]);
            }
            const Wide len = 1+row[i+1]-row[i];
            const Wide q0 = t*e0.envelope(len);
            const Wide q1 = (t*t/2)*e1.envelope(len);
            r0 += q0*q0;
            r1 += q1*q1;
            if (r0+r1 > lim*lim) return false;
        }
        if (std::sqrt(r0)+std::sqrt(r1) > lim) return false;
        for (int i = 0; i < h.n; ++i) result[i] = std::fma(h.t,b1[i],b0[i]);
        return true;
    }

    template<int Diff>
    void eval_wide(const Vec& b0, const Vec& b1, int m) {
        WVec x(h.n), next(h.n), delta(h.n), sr(h.n);
        for (int i = 0; i < h.n; ++i) sr[i] = W(h.t)*b1[i];
        const auto input = [&](int j, int i) {
            return c.ew[j]*b0[i] + c.pw[j]*sr[i];
        };
        const auto mult = [&](int i) {
            const Wide xi = x[i];
            Wide s0 = wide_d[i]*xi, s1 = 0;
            uint32_t j = row[i], end = row[i+1];
            const auto get = [&](uint32_t k) {
                if constexpr (Diff == 1) return x[col[k]] - xi;
                else if constexpr (Diff == 2) return x[col[k]] + (original_a[k]<0 ? -xi : xi);
                else return x[col[k]];
            };
            for (; j+1 < end; j += 2) {
                s0 += W(original_a[j])*get(j);
                s1 += W(original_a[j+1])*get(j+1);
            }
            if (j < end) s0 += W(original_a[j])*get(j);
            return wide_factor*(s0+s1);
        };
        if (m == 0) {
            for (int i = 0; i < h.n; ++i) result[i] = static_cast<double>(input(0,i));
            return;
        }
        for (int i = 0; i < h.n; ++i) x[i] = delta[i] = input(m,i);
        for (int j = m-1; j >= 1; --j) {
            for (int i = 0; i < h.n; ++i) {
                const Wide z = delta[i] + input(j,i) - mult(i);
                next[i] = x[i] + z;
                delta[i] = z;
            }
            x.swap(next);
        }
        for (int i = 0; i < h.n; ++i)
            result[i] = static_cast<double>(delta[i] + input(0,i) - 0.5L*mult(i));
    }

    template<int Diff>
    double pcg_apply(const double* b, double* x, const double* previous,
                     double target, int& budget) {
        const int n = h.n;
        double* __restrict r = pcg_r.data();
        double* __restrict p = pcg_p.data();
        double* __restrict q = pcg_q.data();
        const double* __restrict dinv = pcg_diag.data();
        const bool block = !pcg_cross.empty();
        const auto precond = [&](double* __restrict dst) {
            double dp = 0;
            for (int i = 0; i < n; ++i) {
                dst[i] = dinv[i]*r[i]+pcg_cross[i]*r[pcg_mate[i]];
                dp += dst[i]*r[i];
            }
            return dp;
        };
        double rho = 0, rn2 = 0;
        double old_scale = 0;
#ifndef FAMEXP_DISABLE_WARM
        if (previous) {
            double pp = 0, bp = 0, bb = 0;
            for (int i = 0; i < n; ++i) {
                pp += previous[i]*previous[i];
                bp += previous[i]*b[i];
                bb += b[i]*b[i];
            }
            if (pp > 0 && bp*bp > 0.36*pp*bb) old_scale = bp/pp;
        }
#else
        (void) previous;
#endif
        const double t2 = target*target;
        if (old_scale != 0 && std::isfinite(old_scale)) {
            for (int i = 0; i < n; ++i) {
                x[i] *= old_scale;
                r[i] = b[i] - old_scale*(previous[i]-r[i]);
                p[i] = dinv[i]*r[i];
                rn2 += r[i]*r[i];
                rho += r[i]*p[i];
            }
            if (rn2 <= t2) {
                if (budget <= 0) return std::numeric_limits<double>::infinity();
                --budget;
                rn2 = rho = 0;
                inverse_matvec<Diff,false>(x,q);
                for (int i = 0; i < n; ++i) {
                    r[i] = b[i]-q[i];
                    p[i] = dinv[i]*r[i];
                    rn2 += r[i]*r[i];
                    rho += r[i]*p[i];
                }
                if (rn2 <= t2) return std::sqrt(rn2);
            }
        } else {
            std::fill_n(x,n,0.);
            for (int i = 0; i < n; ++i) {
                r[i] = b[i];
                p[i] = dinv[i]*r[i];
                rn2 += r[i]*r[i];
                rho += r[i]*p[i];
            }
            if (rn2 <= t2) return std::sqrt(rn2);
        }
        if (block) rho = precond(p);
        for (int j = 0; j < 108 && budget > 0; ++j) {
            --budget;
            const double pq = inverse_matvec<Diff,true>(p,q);
            if (!(pq > 0) || !(rho > 0) || !std::isfinite(pq)) break;
            const double s = rho/pq;
            const __m256d step = _mm256_set1_pd(s);
            __m256d nr = _mm256_setzero_pd(), rr2 = nr;
            int i = 0;
            for (; i+3 < n; i += 4) {
                const __m256d ap = _mm256_loadu_pd(p+i), aq = _mm256_loadu_pd(q+i);
                const __m256d ri = _mm256_fnmadd_pd(step,aq,_mm256_loadu_pd(r+i));
                const __m256d xi = _mm256_fmadd_pd(step,ap,_mm256_loadu_pd(x+i));
                _mm256_storeu_pd(x+i,xi);
                _mm256_storeu_pd(r+i,ri);
                const __m256d sq = _mm256_mul_pd(ri,ri);
                rr2 = _mm256_add_pd(rr2,sq);
                nr = _mm256_fmadd_pd(_mm256_loadu_pd(dinv+i),sq,nr);
            }
            double nrho = sum4(nr);
            rn2 = sum4(rr2);
            for (; i < n; ++i) {
                x[i] += s*p[i];
                r[i] -= s*q[i];
                const double rr = r[i]*r[i];
                rn2 += rr;
                nrho += dinv[i]*rr;
            }
            if (rn2 <= t2 || (j % 40 == 39)) {
                // Verify the true residual in the unpreconditioned system.
                if (budget <= 0) break;
                --budget;
                rho = 0;
                rn2 = 0;
                inverse_matvec<Diff,false>(x,q);
                for (int i = 0; i < n; ++i) {
                    r[i] = b[i] - q[i];
                    p[i] = dinv[i]*r[i];
                    rn2 += r[i]*r[i];
                    rho += r[i]*p[i];
                }
                if (rn2 <= t2) return std::sqrt(rn2);
                if (block) rho = precond(p);
            } else {
                if (block) {
                    nrho = precond(q);
                    const double b = nrho/rho;
                    for (int i = 0; i < n; ++i) p[i] = q[i] + b*p[i];
                } else {
                    const double b = nrho/rho;
                    for (int i = 0; i < n; ++i) p[i] = dinv[i]*r[i] + b*p[i];
                }
                rho = nrho;
            }
        }
        return std::numeric_limits<double>::infinity();
    }

    double eval_inverse(const Vec& b0, int m, double target = 0, int budget = 0) {
        const auto g = [&](int j, int i) {
            return cr.e[j]*b0[i] + cr.p[j]*source[i];
        };
        bool had_solve = false;
        const auto solve = [&]() {
            if (shifted.valid) {
                shifted.apply(u.data(), w.data());
                return 0.;
            }
            const double* prev = had_solve ? v.data() : nullptr;
            had_solve = true;
            if (differences == 1) return pcg_apply<1>(u.data(),w.data(),prev,target,budget);
            if (differences == 2) return pcg_apply<2>(u.data(),w.data(),prev,target,budget);
            return pcg_apply<0>(u.data(),w.data(),prev,target,budget);
        };
        if (m == 0) {
            for (int i = 0; i < h.n; ++i) result[i] = g(0,i);
            return 0.;
        }
        for (int i = 0; i < h.n; ++i) {
            u[i] = g(m,i);
            v[i] = 0;
        }
        double err = 0;
        for (int j = m-1; j >= 1; --j) {
            const double res = solve();
            if (!std::isfinite(res)) return res;
            err += 4*res;
            for (int i = 0; i < h.n; ++i) v[i] = (4*w[i]-2*u[i]-v[i]) + g(j,i);
            u.swap(v);
        }
        const double res = solve();
        if (!std::isfinite(res)) return res;
        for (int i = 0; i < h.n; ++i) result[i] = (2*w[i]-u[i]-v[i]) + g(0,i);
        return err + 2*res;
    }

    void eval_taylor(const Vec& b0, const Vec& b1, int m) {
        double sj = 1.0 / (m + 1);
        for (int i = 0; i < h.n; ++i) u[i] = b0[i] + (h.t * sj) * b1[i];
        for (int j = m - 1; j >= 0; --j) {
            const double s = 1.0 / (j + 1);
            for (int i = 0; i < h.n; ++i)
                v[i] = (b0[i] + (h.t * s) * b1[i]) - s * product<false>(i, u.data());
            v.swap(u);
        }
        result.swap(u);
    }

    template<int Diff, bool Exp, bool Phi, int PackMode>
    void eval_cheb(const double* __restrict b0, const double* __restrict p1, int m) {
        const auto input = [&](int j, int i) {
            if constexpr (Exp && Phi) return c.e[j] * b0[i] + c.p[j] * p1[i];
            else if constexpr (Exp) return c.e[j] * b0[i];
            else return c.p[j] * p1[i];
        };
        if (m == 0) {
            for (int i = 0; i < h.n; ++i) result[i] = input(0, i);
            return;
        }
        for (int i = 0; i < h.n; ++i) u[i] = w[i] = input(m, i);
        for (int j = m - 1; j >= 1; --j) {
            const double* __restrict prev = u.data();
            double* __restrict next = v.data();
            double* __restrict delta = w.data();
            const auto scalar = [&](int i) {
                const double z = (delta[i] + input(j, i)) - product<Diff>(i, prev);
                next[i] = prev[i] + z;
                delta[i] = z;
            };
            int i = 0;
            if constexpr (PackMode != 0) {
                const __m256d c0 = _mm256_set1_pd(Exp ? c.e[j] : 0.0);
                const __m256d c1 = _mm256_set1_pd(Phi ? c.p[j] : 0.0);
                for (const auto z : packed.groups) {
                    if (z.begin > z.end) {
                        scalar(i); scalar(i+1); scalar(i+2); scalar(i+3);
                    } else {
                        __m256d q;
                        if constexpr (PackMode == 2) {
                            q = z.direct ? packed.product<Diff, 2>(i,z,prev,d.data()) :
                                           packed.product<Diff, 1>(i,z,prev,d.data());
                        } else {
                            q = packed.product<Diff, 0>(i,z,prev,d.data());
                        }
                        __m256d add;
                        if constexpr (Exp) {
                            add = _mm256_mul_pd(c0, _mm256_loadu_pd(b0+i));
                            if constexpr (Phi) add = _mm256_fmadd_pd(c1, _mm256_loadu_pd(p1+i), add);
                        } else {
                            add = _mm256_mul_pd(c1, _mm256_loadu_pd(p1+i));
                        }
                        const __m256d dd = _mm256_sub_pd(_mm256_add_pd(_mm256_loadu_pd(delta+i),add),q);
                        _mm256_storeu_pd(delta+i,dd);
                        _mm256_storeu_pd(next+i,_mm256_add_pd(_mm256_loadu_pd(prev+i),dd));
                    }
                    i += 4;
                }
            }
            for (; i < h.n; ++i) scalar(i);
            v.swap(u);
        }
        for (int i = 0; i < h.n; ++i)
            result[i] = (w[i] + input(0, i)) - 0.5 * product<Diff>(i, u.data());
    }

    template<int Diff, int PackMode>
    void cheb_body(const Vec& b0, int m, double n0, double n1) {
        if (n0 == 0) eval_cheb<Diff, false, true, PackMode>(b0.data(), source.data(), m);
        else if (n1 == 0) eval_cheb<Diff, true, false, PackMode>(b0.data(), source.data(), m);
        else eval_cheb<Diff, true, true, PackMode>(b0.data(), source.data(), m);
    }

    template<int Diff>
    void cheb_dispatch(const Vec& b0, int m, double n0, double n1) {
        if (packed.groups.empty()) cheb_body<Diff, 0>(b0,m,n0,n1);
        else if (packed.mostly_contiguous) cheb_body<Diff, 2>(b0,m,n0,n1);
        else cheb_body<Diff, 1>(b0,m,n0,n1);
    }

    bool prepare_active(const Vec& b0, int m) {
        active_mark.assign(h.n,0);
        active_rows.clear();
        for (int i = 0; i < h.n; ++i)
            if (b0[i] != 0 || source[i] != 0) {
                active_rows.push_back(i);
                active_mark[i] = 1;
            }
        active_ends.assign(m+1,static_cast<int>(active_rows.size()));
        int begin = 0;
        for (int j = 1; j <= m; ++j) {
            const int end = static_cast<int>(active_rows.size());
            for (int p = begin; p < end; ++p) {
                const int i = active_rows[p];
                for (uint32_t k = row[i]; k < row[i+1]; ++k) {
                    const int l = static_cast<int>(col[k]);
                    if (!active_mark[l]) {
                        active_mark[l] = 1;
                        active_rows.push_back(l);
                    }
                }
            }
            const int size = static_cast<int>(active_rows.size());
            if (size > h.n/3) return false;
            active_ends[j] = size;
            begin = end;
            if (size == end) {
                std::fill(active_ends.begin()+j+1,active_ends.end(),size);
                break;
            }
        }
        return true;
    }

    template<int Diff>
    void eval_active(const Vec& b0, int m) {
        const auto input = [&](int j, int i) {
            return c.e[j]*b0[i] + c.p[j]*source[i];
        };
        std::fill(result.begin(),result.end(),0.);
        if (m == 0) {
            for (int a = 0; a < active_ends[0]; ++a) {
                const int i = active_rows[a];
                result[i] = input(0,i);
            }
            return;
        }
        std::fill(u.begin(),u.end(),0.);
        std::fill(v.begin(),v.end(),0.);
        std::fill(w.begin(),w.end(),0.);
        for (int a = 0; a < active_ends[0]; ++a) {
            const int i = active_rows[a];
            u[i] = w[i] = input(m,i);
        }
        for (int j = m-1; j >= 1; --j) {
            const int end = active_ends[m-j];
            for (int a = 0; a < end; ++a) {
                const int i = active_rows[a];
                const double z = w[i]+input(j,i)-product<Diff>(i,u.data());
                w[i] = z;
                v[i] = u[i]+z;
            }
            u.swap(v);
        }
        for (int a = 0; a < active_ends[m]; ++a) {
            const int i = active_rows[a];
            result[i] = w[i]+input(0,i)-0.5*product<Diff>(i,u.data());
        }
    }

    void solve(const Vec& b0, const Vec& b1) {
        if (h.t == 0) {
            std::copy(b0.begin(), b0.end(), result.begin());
            return;
        }
        if (local.ready()) {
            local.eval(b0,b1,result);
            if (h.rtol < 1e-9 && h.atol + h.rtol*output_norm() < 2e-14*(1+h.t)) {
                double m0 = 0, m1 = 0;
                for (int i = 0; i < h.n; ++i) {
                    m0 = std::max(m0,std::abs(b0[i]));
                    m1 = std::max(m1,std::abs(b1[i]));
                }
                if (h.atol + h.rtol*output_norm() < 2e-14*(m0+h.t*m1)) {
                    if (local_wide.empty()) local_init(local_wide,local.mate,local.coupling);
                    local_solve(local_wide,b0,b1);
                }
            }
            return;
        }
        if (!dense_e.empty()) {
            solve_dense_parts(b0,b1);
            return;
        }
        if (periodic) {
            periodic->apply(b0,b1,result);
            return;
        }
        double max0 = 0, max1 = 0, guess = 0, n0 = 0, n1 = 0;
        int occupied = 0;
        for (int i = 0; i < h.n; ++i) {
            const double q0 = b0[i], q1 = source[i] = h.t * b1[i];
            max0 = std::max(max0, std::abs(q0));
            max1 = std::max(max1, std::abs(q1));
            guess = std::max(guess, std::abs(q0 + q1));
            n0 += q0 * q0;
            n1 += q1 * q1;
            occupied += q0 != 0 || q1 != 0;
        }
        if (max0 == 0 && max1 == 0) {
            std::fill(result.begin(), result.end(), 0);
            return;
        }
        if (!original_d.empty() && guess < 1e-8*(max0+max1) && stationary(b0,b1)) return;
        if (taylor) {
            double tail = static_cast<double>(eta);
            const auto bound = [&](int m) {
                return tail * (max0 + max1 / (m+2)) / (1 - static_cast<double>(eta) / (m+2));
            };
            int m = 0;
            while (bound(m) > 0.55 * (h.atol + h.rtol * guess) && m < 32)
                tail *= static_cast<double>(eta) / (++m + 1);
            eval_taylor(b0, b1, m);
            const double current = output_norm();
            if (bound(m) > 0.72 * (h.atol + h.rtol * current) && m < 32) {
                while (bound(m) > 0.55 * (h.atol + h.rtol * current) && m < 32)
                    tail *= static_cast<double>(eta) / (++m + 1);
                eval_taylor(b0, b1, m);
            }
            return;
        }
        n0 = std::sqrt(n0);
        n1 = std::sqrt(n1);
        double proxy = guess;
        if (!diagonal_gain.empty()) {
            proxy = 0;
            for (int i = 0; i < h.n; ++i) {
                const double gain = diagonal_gain[i];
                proxy = std::max(proxy,gain*(std::abs(source[i])+gain*std::abs(b0[i])));
            }
        }
        const double nominal = h.atol + h.rtol * std::min(0.24*guess, 0.55*proxy);
        const double aim = h.rtol < 1e-9 ? 0.20 : 0.28;
        const double acceptance = h.rtol < 1e-9 ? 0.43 : 0.58;
        int m = c.degree(n0,n1,aim*nominal);
        bool subset = h.n >= 1024 && occupied <= std::min(2048,h.n/64) && prepare_active(b0,m);
        if (shifted.valid && !subset) {
            int r = cr.degree(n0,n1,0.12*nominal);
            eval_inverse(b0,r);
            double threshold = h.atol + h.rtol * output_norm();
            if (cr.tail(r,n0,n1) > 0.25*threshold) {
                r = cr.degree(n0,n1,0.12*threshold,r);
                eval_inverse(b0,r);
                threshold = h.atol + h.rtol * output_norm();
            }
            if (threshold > 8e-14*(max0+max1) &&
                std::all_of(result.begin(),result.end(),[](double x) { return std::isfinite(x); }))
                return;
        }
        if (!pcg_diag.empty() && !subset) {
            const double iter_tol = h.atol + 0.85*h.rtol*proxy;
            const int r = cr.degree(n0,n1,0.21*iter_tol);
            const int allowed = static_cast<int>(0.86*m*row.back()/(row.back()+3.*h.n));
            if (allowed >= 6*r) {
                // In exact arithmetic the inverse has norm <= 1, so
                // each inner residual bounds the corresponding solve error.
                const double estimated = eval_inverse(b0,r,0.56*iter_tol/std::max(1,4*r),allowed);
                const double threshold = h.atol+h.rtol*output_norm();
#ifdef FAMEXP_DIAGNOSTIC
                std::fprintf(stderr, "pcg rational m=%d/%d budget=%d err=%g tol=%g\n",r,m,allowed,estimated,threshold);
#endif
                if (estimated + cr.tail(r,n0,n1) <= 0.7*threshold &&
                    threshold > 8e-14*(max0+max1) &&
                    std::all_of(result.begin(),result.end(),[](double x) { return std::isfinite(x); }))
                    return;
                pcg_diag.clear();
            }
        }
        const auto eval = [&]() {
            if (subset) {
                if (differences == 1) eval_active<1>(b0,m);
                else if (differences == 2) eval_active<2>(b0,m);
                else eval_active<0>(b0,m);
            } else if (differences == 1) cheb_dispatch<1>(b0, m, n0, n1);
            else if (differences == 2) cheb_dispatch<2>(b0, m, n0, n1);
            else cheb_dispatch<0>(b0, m, n0, n1);
        };
        eval();
        const double threshold = h.atol + h.rtol * output_norm();
        if (c.tail(m,n0,n1) > acceptance * threshold && m+1 < static_cast<int>(c.e.size())) {
            m = c.degree(n0,n1,aim*threshold,m);
            if (subset) subset = prepare_active(b0,m);
#ifdef FAMEXP_DIAGNOSTIC
            std::fprintf(stderr,"Chebyshev degree retry %d\n",m);
#endif
            eval();
        }
        if (!original_d.empty() && output_norm() < 0.018*std::min(max0,max1)) {
            m = c.degree(n0,n1,0.10*(h.atol + h.rtol*output_norm()),m);
            if (differences == 1) eval_wide<1>(b0,b1,m);
            else if (differences == 2) eval_wide<2>(b0,b1,m);
            else eval_wide<0>(b0,b1,m);
        }
    }

    double output_norm() const {
        double norm = 0;
        for (double y : result) norm = std::max(norm, std::abs(y));
        return norm;
    }

    double* request(const Vec& b0, const Vec& b1) {
        if (order.empty()) {
            solve(b0,b1);
            return result.data();
        }
        for (int i = 0; i < h.n; ++i) {
            perm_b0[i] = b0[order[i]];
            perm_b1[i] = b1[order[i]];
        }
        solve(perm_b0,perm_b1);
        for (int i = 0; i < h.n; ++i) perm_result[order[i]] = result[i];
        return perm_result.data();
    }
};
} // namespace

int main() {
    try {
        transform_tables.init();
        fixed_rational.init(0,1,true);
#ifdef F_SETPIPE_SZ
        (void) fcntl(STDIN_FILENO,F_SETPIPE_SZ,1<<20);
        (void) fcntl(STDOUT_FILENO,F_SETPIPE_SZ,1<<20);
#endif
        char ready[] = "READY\n";
        transfer(STDOUT_FILENO, ready, 6, true);
        char magic[8];
        transfer(STDIN_FILENO, magic, sizeof(magic));
        if (std::memcmp(magic, "FAMEXP2\n", sizeof(magic)) != 0) return 1;
        uint32_t len;
        transfer(STDIN_FILENO, &len, sizeof(len));
        if (len > 4096) return 1;
        std::string json(len, '\0');
        transfer(STDIN_FILENO, json.data(), len);
        const Header h(json);
        Solver solver(h);
        Vec a(h.n), b(h.n);
        for (int j = 0; j < h.requests; ++j) {
            read_blocks(std::array{io_array(a),io_array(b)});
            double* out = a.data();
            if (h.t != 0) out = solver.request(a,b);
            transfer(STDOUT_FILENO,out,h.n*sizeof(double),true);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
