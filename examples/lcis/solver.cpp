// Compile with -DHYBRID to use the sorted-input branch.
#include <algorithm>
#include <iostream>
#include <vector>
using Array = std::vector<int>;

int one_row(const Array& a, const Array& b) {
    Array d(b.size(), 0);
    for (int x : a) {
        int best = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            if (b[j] < x) best = std::max(best, d[j]);
            if (b[j] == x) d[j] = std::max(d[j], best + 1);
        }
    }
    return *std::max_element(d.begin(), d.end());
}

#ifdef HYBRID
int shared_keys(const Array& a, const Array& b) {
    size_t i = 0, j = 0;
    int count = 0;
    while (i < a.size() && j < b.size()) {
        int key = std::min(a[i], b[j]);
        if (a[i] == b[j]) ++count;
        while (i < a.size() && a[i] == key) ++i;
        while (j < b.size() && b[j] == key) ++j;
    }
    return count;
}
#endif

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int q, n;
    std::cin >> q;
    while (q--) {
        std::cin >> n;
        Array a(n), b(n);
        for (int& x : a) std::cin >> x;
        for (int& x : b) std::cin >> x;
#ifdef HYBRID
        if (std::is_sorted(a.begin(), a.end()) && std::is_sorted(b.begin(), b.end())) {
            std::cout << shared_keys(a, b) << '\n';
            continue;
        }
#endif
        std::cout << one_row(a, b) << '\n';
    }
}
