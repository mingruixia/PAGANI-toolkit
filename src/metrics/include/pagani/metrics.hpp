// PAGANI Toolkit - CPU implementations of graph metrics.
//
// Conventions (kept from PAGANI 2.0 unless stated):
//  * networks are undirected, stored symmetrically in CSR
//  * mean values are averaged over all N nodes (nodes with degree < 2 have Cp = 0)
//  * characteristic path length Lp = 1 / global efficiency (harmonic mean),
//    so disconnected pairs contribute 0 and are allowed
//  * weighted path lengths use distance = 1 / weight
#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "pagani/graph.hpp"

namespace pagani {

// ------------------------------------------------------------------ degree
// Unweighted: number of neighbours.  Weighted: strength (sum of weights).
std::vector<float> degree_centrality(const Csr& g, bool weighted);

// --------------------------------------------------------------- clustering
enum class ClusteringType {
    Binary,   // Watts & Strogatz
    Barrat,   // Barrat et al. 2004 (PAGANI weighted type 1)
    Onnela,   // Onnela et al. 2005 (PAGANI weighted type 2), weights scaled by max weight
};
// Returns mean clustering over all nodes; nodal values in `nodal` (size N).
double clustering(const Csr& g, ClusteringType type, std::vector<float>& nodal);

// Binary local efficiency on each node's induced neighbourhood. Nodes of
// degree < 2 and unreachable neighbour pairs contribute zero.
// Returns the mean across all nodes and fills nodal in CSR node order.
double local_efficiency_binary(const Csr& g, std::vector<float>& nodal);

// Modified BCT weighted local efficiency (efficiency_wei(W, 2)) on a
// symmetric network with positive finite weights. Optional max-weight
// normalization applies to the entire network.
double local_efficiency_weighted(const Csr& g, std::vector<float>& nodal,
                                 bool normalize_weights = false);

// --------------------------------------------------------------- efficiency
struct EfficiencyResult {
    double lp = 0.0;                 // 1 / global efficiency (inf if no edges)
    double global_efficiency = 0.0;
    std::vector<float> nodal;        // nodal efficiency, sum_j 1/d_ij / (N-1)
    bool connected = true;
    std::uint32_t isolated = 0;      // nodes with no neighbour
};
// BFS for unweighted networks, Dijkstra (distance = 1/w) for weighted ones.
EfficiencyResult efficiency(const Csr& g, bool weighted, bool want_nodal = true);
// Assemble an EfficiencyResult from per-node sums of inverse distances.
EfficiencyResult efficiency_from_inverse_sums(const std::vector<double>& inv_sum, bool connected,
                                              std::uint32_t isolated);

// -------------------------------------------------------------- betweenness
// Brandes' algorithm on the unweighted network.  Every ordered pair (s,t) is
// counted, i.e. values are twice the undirected-pair convention (as in BCT
// betweenness_bin and PAGANI 2.0).
std::vector<double> betweenness_binary(const Csr& g);

// Positive symmetric weighted CSR, length = 1 / weight. Uses the same
// unnormalized, ordered-pair convention as betweenness_binary.
// A shortest-path arc must go from smaller to larger distance. Its
// distance sum must match the destination within relative tolerance.
inline constexpr double kWeightedBetweennessRelativeTolerance = 1e-12;
std::vector<double> betweenness_weighted(const Csr& g);
// Validate symmetric positive weights and return FP64 reciprocal edge lengths.
std::vector<double> weighted_betweenness_lengths(const Csr& g);

// Newman assortativity (BCT flag 0), using degrees or strengths as endpoints.
// All undirected edges contribute equally. Requires a validated symmetric CSR.
double assortativity(const Csr& g, bool weighted);

// BCT rich_club_bu uses degree > k; rich_club_wu uses degree >= k.
// The constructor prepares thresholds and weight ranks for a validated graph.
// Reuse it for that graph or a rewire preserving its degrees and weight multiset.
class RichClub {
public:
    RichClub(const Csr& g, bool weighted, std::uint32_t max_level);
    std::vector<double> coefficients(const Csr& g) const;
    const std::vector<std::uint32_t>& club_sizes() const { return club_sizes_; }
private:
    bool weighted_;
    std::vector<std::uint32_t> last_level_;
    std::vector<std::uint32_t> club_sizes_;
    std::vector<double> strongest_weight_;
};

// ----------------------------------------------------- eigenvector centrality
// Leading eigenvector (unit L2 norm, non-negative) and eigenvalue.
struct EigenResult {
    std::vector<double> vector;
    double value = 0.0;
    int iterations = 0;
    bool converged = false;
};
EigenResult eigenvector_centrality(const Csr& g, bool weighted, double tol = 1e-6, int max_iter = 10000);

// ------------------------------------------------------------- modularity
struct Partition {
    std::vector<int> module;   // 1-based module id per node; 0 for isolated nodes
    int num_modules = 0;
    double q = 0.0;
};
// Newman modularity Q of a partition (module ids as above; isolated nodes are
// ignored since they have no edges).
double modularity_q(const Csr& g, bool weighted, const std::vector<int>& module);

// Louvain method (Blondel et al. 2008).  Node visiting order is shuffled with
// `rng` in every pass.
Partition louvain(const Csr& g, bool weighted, std::mt19937_64& rng);

// Newman's leading-eigenvector method with fine tuning (Newman 2006).
// `spmv` (optional) computes y = A x for the full network; it lets callers
// provide a GPU implementation.  The default uses the CPU.
using SpmvFn = std::function<void(const std::vector<double>& x, std::vector<double>& y)>;
Partition newman_eigenvector(const Csr& g, bool weighted, const SpmvFn& spmv = nullptr);

// ------------------------------------------------ participation coefficient
// PC_i = 1 - sum_m (k_im / k_i)^2 (strengths for weighted networks).
// Normalised PC divides by (M-1)/M where M is the number of modules
// (unchanged from PAGANI 2.0).
void participation_coefficient(const Csr& g, bool weighted, const std::vector<float>& module,
                               std::vector<float>& pc, std::vector<float>& pc_normalized);

}  // namespace pagani
