#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <utility>
#include <vector>

namespace famexp {

inline void group_by_length(std::vector<int>& order, const std::vector<uint32_t>& row) {
    const int n = static_cast<int>(row.size())-1;
    if (order.empty()) {
        order.resize(n);
        std::iota(order.begin(),order.end(),0);
    }
    constexpr int tile = 64;
    for (int i = 0; i < n; i += tile) {
        const auto compare = [&](int x, int y) {
            return row[x+1]-row[x] < row[y+1]-row[y];
        };
        std::stable_sort(order.begin()+i,order.begin()+std::min(i+tile,n),compare);
    }
}

// Reverse Cuthill-McKee on the nonzero pattern, accepted only if it
// substantially improves a cache-locality proxy.
inline std::vector<int> locality_order(const std::vector<uint32_t>& row,
                                       const std::vector<uint32_t>& col) {
    const int n = static_cast<int>(row.size()) - 1;
    const auto score = [&](const std::vector<int>& rank) {
        uint64_t s = 0, total = 0;
        for (int i = 0; i < n; i += 3) {
            const int v = rank.empty() ? i : rank[i];
            for (uint32_t k = row[i]; k < row[i+1]; ++k) {
                const int j = static_cast<int>(col[k]);
                if (j == i) continue;
                const int w = rank.empty() ? j : rank[j];
                const int d = std::abs(v-w);
                s += (d <= 128 ? 3 : 0) + (d <= 512 ? 2 : 0) + (d <= 2048 ? 1 : 0);
                ++total;
            }
        }
        return total ? static_cast<double>(s)/total : 6.;
    };
    const double before = score({});
    if (before > 3.1) return {};
    std::vector<int> roots(n), rank(n,-1), order, layer;
    order.reserve(n);
    const auto degree = [&](int i) { return row[i+1]-row[i]; };
    std::iota(roots.begin(),roots.end(),0);
    std::sort(roots.begin(),roots.end(),[&](int i,int j) {
        return degree(i)<degree(j) || (degree(i)==degree(j) && i<j);
    });
    size_t visits = 0;
    for (int root : roots) {
        if (rank[root] >= 0) continue;
        rank[root] = 0;
        order.push_back(root);
        while (visits < order.size()) {
            const int i = order[visits++];
            layer.clear();
            for (uint32_t k = row[i]; k < row[i+1]; ++k) {
                const int j = static_cast<int>(col[k]);
                if (rank[j] < 0) {
                    rank[j] = 0;
                    layer.push_back(j);
                }
            }
            std::sort(layer.begin(),layer.end(),[&](int i,int j) { return degree(i)<degree(j); });
            order.insert(order.end(),layer.begin(),layer.end());
        }
    }
    std::reverse(order.begin(),order.end());
    for (int i = 0; i < n; ++i) rank[order[i]] = i;
    const double after = score(rank);
    if (after < std::max(before+0.70, before*1.45)) return {};
    return order;
}

inline void permute_csr(const std::vector<int>& order,
                        std::vector<uint32_t>& row, std::vector<uint32_t>& col,
                        std::vector<double>& val, std::vector<double>& diag,
                        std::vector<double>& abs_off_sums) {
    const int n = static_cast<int>(order.size());
    std::vector<uint32_t> pos(n), r(n+1), c(col.size());
    std::vector<double> a(val.size()), d(n), sums(n);
    for (int i = 0; i < n; ++i) pos[order[i]] = i;
    std::vector<std::pair<uint32_t,double>> scratch;
    uint32_t p = 0;
    for (int i = 0; i < n; ++i) {
        const int j = order[i];
        const uint32_t len = row[j+1]-row[j];
        scratch.resize(len);
        for (uint32_t k = 0; k < len; ++k) scratch[k] = {pos[col[row[j]+k]],val[row[j]+k]};
        std::sort(scratch.begin(),scratch.end());
        r[i] = p;
        for (const auto& ent : scratch) {
            c[p] = ent.first;
            a[p++] = ent.second;
        }
        d[i] = diag[j];
        sums[i] = abs_off_sums[j];
    }
    r[n] = p;
    row.swap(r);
    col.swap(c);
    val.swap(a);
    diag.swap(d);
    abs_off_sums.swap(sums);
}

} // namespace famexp
