// Undirected assortativity and rich-club coefficients with MATLAB BCT conventions.
#include "pagani/metrics.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>

namespace pagani {

namespace {
constexpr double undefined = std::numeric_limits<double>::quiet_NaN();
}

double assortativity(const Csr& g, bool weighted) {
    if (g.nnz() == 0) return undefined;

    std::vector<double> endpoint_value(g.n);
    for (std::uint32_t u = 0; u < g.n; ++u) {
        endpoint_value[u] = weighted
            ? std::accumulate(g.V.begin() + g.R[u], g.V.begin() + g.R[u + 1], 0.0)
            : g.degree(u);
    }

    // The marginal samples each node once per incident edge. Center in two
    // passes to avoid subtracting nearly equal raw second moments.
    const double origin = endpoint_value[g.C.front()];
    double mean_offset = 0.0;
    for (std::uint32_t u = 0; u < g.n; ++u)
        mean_offset += (endpoint_value[u] - origin) * g.degree(u);
    mean_offset /= static_cast<double>(g.nnz());

    double covariance = 0.0, variance = 0.0;
    for (std::uint32_t u = 0; u < g.n; ++u) {
        const double centered = (endpoint_value[u] - origin) - mean_offset;
        variance += g.degree(u) * centered * centered;
        for (auto e = g.R[u]; e < g.R[u + 1]; ++e) {
            const auto v = g.C[e];
            if (u < v)
                covariance += centered * ((endpoint_value[v] - origin) - mean_offset);
        }
    }
    return variance > 0.0 ? std::clamp(2.0 * covariance / variance, -1.0, 1.0) : undefined;
}

RichClub::RichClub(const Csr& g, bool weighted, std::uint32_t max_level)
    : weighted_(weighted), last_level_(g.n, 0), club_sizes_(max_level, 0) {
    if (!max_level) return;
    const std::uint32_t offset = weighted ? 0 : 1;
    for (std::uint32_t u = 0; u < g.n; ++u) {
        if (g.degree(u) > offset) {
            const auto level = std::min(g.degree(u) - offset, max_level);
            last_level_[u] = level;
            ++club_sizes_[level - 1];
        }
    }
    for (auto k = club_sizes_.size() - 1; k > 0; --k)
        club_sizes_[k - 1] += club_sizes_[k];

    if (weighted_) {
        // BCT counts both directions in its numerator and denominator.
        // Each undirected edge contributes one weight here; the factor of two cancels.
        std::vector<float> ranked;
        ranked.reserve(g.nnz() / 2);
        for (std::uint32_t u = 0; u < g.n; ++u)
            for (auto e = g.R[u]; e < g.R[u + 1]; ++e)
                if (u < g.C[e]) ranked.push_back(g.V[e]);
        std::sort(ranked.begin(), ranked.end(), std::greater<float>{});
        strongest_weight_.resize(ranked.size() + 1, 0.0);
        for (std::size_t i = 0; i < ranked.size(); ++i)
            strongest_weight_[i + 1] = strongest_weight_[i] + ranked[i];
    }
}

std::vector<double> RichClub::coefficients(const Csr& g) const {
    struct Totals {
        std::size_t edges = 0;
        double weight = 0.0;
    };
    std::vector<Totals> buckets(club_sizes_.size());
    for (std::uint32_t u = 0; u < g.n; ++u) {
        if (!last_level_[u]) continue;
        for (auto e = g.R[u]; e < g.R[u + 1]; ++e) {
            auto v = g.C[e];
            if (u >= v || !last_level_[v]) continue;
            // Edge stays in the club through the lower of its endpoints' levels.
            auto& bin = buckets[std::min(last_level_[u], last_level_[v]) - 1];
            ++bin.edges;
            if (weighted_) bin.weight += g.V[e];
        }
    }

    Totals club;
    std::vector<double> values(buckets.size(), undefined);
    for (auto k = buckets.size(); k-- > 0;) {
        club.edges += buckets[k].edges;
        club.weight += buckets[k].weight;
        const double nodes = club_sizes_[k];
        if (weighted_) {
            if (nodes < g.n && club.edges)
                values[k] = club.weight / strongest_weight_[club.edges];
        } else if (nodes >= 2.0) {
            values[k] = (2.0 * static_cast<double>(club.edges)) / (nodes * (nodes - 1.0));
        }
    }
    return values;
}

}  // namespace pagani
