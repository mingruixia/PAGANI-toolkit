// Sparse weighted path length. One CUDA block owns the distances of one source.
#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>

#include "cuda_common.hpp"
#include "pagani/gpu.hpp"
#include "weighted_distances.cuh"

namespace pagani::gpu {
namespace {
using namespace weighted_sssp;
constexpr unsigned sparse_threads = 128;
constexpr unsigned dense_threads = 512;

// Reduce the best incoming distance for one destination across its warp.
__device__ double warp_min(double value) {
    for (int offset = 16; offset; offset >>= 1)
        value = fmin(value, __shfl_down_sync(0xffffffff, value, offset));
    return value;
}

__device__ void relax_dense(Graph g, const double* min_in, unsigned source,
                            Bits* distance, int* queue, int* next, int* tag, double* snapshot) {
    constexpr unsigned threads = dense_threads;
    __shared__ unsigned outgoing[threads], cost[threads];
    __shared__ double floor_values[threads];
    __shared__ int tail;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (unsigned v = tid; v < g.n; v += threads) {
        distance[v] = __double_as_longlong(v == source ? 0.0 : CUDART_INF);
        tag[v] = 0;
    }
    if (!tid) queue[0] = source;
    __syncthreads();
    int count = 1;
    for (int round = 1; count; ++round) {
        if (!tid) tail = 0;
        for (unsigned v = tid; v < g.n; v += threads)
            snapshot[v] = __longlong_as_double(distance[v]);
        __syncthreads();

        // Small frontiers are cheap to push. In broad rounds compare the actual
        // active outgoing edge count with the cost of gathering incoming rows.
        bool pull = false;
        if (count >= 64) {
            unsigned arcs = 0;
            double least = CUDART_INF;
            for (int q = tid; q < count; q += threads) {
                const unsigned u = queue[q];
                arcs += g.rows[u + 1] - g.rows[u];
                least = fmin(least, snapshot[u]);
            }
            outgoing[tid] = arcs;
            floor_values[tid] = least;
            __syncthreads();
            for (unsigned step = threads / 2; step; step /= 2) {
                if (tid < step) {
                    outgoing[tid] += outgoing[tid + step];
                    floor_values[tid] = fmin(floor_values[tid], floor_values[tid + step]);
                }
                __syncthreads();
            }
            if (outgoing[0] > g.rows[g.n] / 20) {
                unsigned available = 0;
                for (unsigned v = tid; v < g.n; v += threads)
                    if (snapshot[v] > floor_values[0] + min_in[v])
                        available += g.rows[v + 1] - g.rows[v];
                cost[tid] = available;
                __syncthreads();
                for (unsigned step = threads / 2; step; step /= 2) {
                    if (tid < step) cost[tid] += cost[tid + step];
                    __syncthreads();
                }
                pull = cost[0] < outgoing[0];
            }
        }
        if (pull) {
            // Only the current frontier acquired shorter labels in the preceding
            // round. A new improvement into v costs at least min(frontier) +
            // min_in[v]. Rows below that bound already have an equally good path.
            // Read previous-round labels throughout: no in-place dependency.
            for (unsigned v = warp; v < g.n; v += threads / 32) {
                const double old = snapshot[v];
                if (old <= floor_values[0] + min_in[v]) continue;
                double best = old;
                for (size_t k = size_t(g.rows[v]) + lane; k < g.rows[v + 1]; k += 32)
                    best = fmin(best, snapshot[g.cols[k]] + g.length[k]);
                best = warp_min(best);
                if (!lane && best < old) {
                    distance[v] = __double_as_longlong(best);
                    next[atomicAdd(&tail, 1)] = v;
                }
            }
        } else {
            push_frontier<true>(g, distance, snapshot, queue, count, round, tag, next, &tail);
        }
        __syncthreads();
        count = tail;
        int* tmp = queue; queue = next; next = tmp;
        __syncthreads();
    }
}

template<bool wide_rows>
__global__ void inverse_distance_sums(Graph g, const double* min_in, unsigned first, Bits* distances, int* frontier,
                                      double* snapshots, double* sums, unsigned* reached) {
    constexpr unsigned threads = wide_rows ? dense_threads : sparse_threads;
    const unsigned source = first + blockIdx.x;
    if (g.rows[source] == g.rows[source + 1]) {
        if (threadIdx.x == 0) {
            sums[source] = 0;
            reached[source] = 0;
        }
        return;
    }
    const size_t base = size_t(blockIdx.x) * g.n;
    Bits* distance = distances + base;
    int* queue = frontier + 3 * base;
    int* next_queue = queue + g.n;
    int* tags = next_queue + g.n;
    if constexpr (wide_rows) {
        if (min_in)
            relax_dense(g, min_in, source, distance, queue, next_queue, tags, snapshots + base);
        else
            relax<true>(g, source, distance, queue, next_queue, tags, snapshots + base);
    } else {
        relax<false>(g, source, distance, queue, next_queue, tags, nullptr);
    }

    double sum = 0;
    unsigned count = 0;
    for (unsigned i = threadIdx.x; i < g.n; i += blockDim.x) {
        const double d = __longlong_as_double(distance[i]);
        if (i != source && isfinite(d)) {
            sum += 1.0 / d;
            ++count;
        }
    }
    __shared__ double partial[threads];
    __shared__ unsigned counts[threads];
    partial[threadIdx.x] = sum;
    counts[threadIdx.x] = count;
    __syncthreads();
    for (unsigned step = threads / 2; step; step /= 2) {
        if (threadIdx.x < step) {
            partial[threadIdx.x] += partial[threadIdx.x + step];
            counts[threadIdx.x] += counts[threadIdx.x + step];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sums[source] = partial[0];
        reached[source] = counts[0];
    }
}
}

EfficiencyResult efficiency_weighted_sparse(const Csr& g) {
    using cuda::DeviceBuffer;
    using namespace weighted_sssp;
    const size_t n = g.n;
    std::vector<double> sums(n, 0.0);
    if (!g.weighted()) throw Error("weighted path length requires a weighted network");
    if (!g.nnz()) return efficiency_from_inverse_sums(sums, n <= 1, g.n);
    cuda::DeviceInit init;
    std::vector<double> lengths;
    lengths.reserve(g.nnz());
    for (float w : g.V) {
        if (!(w > 0 && std::isfinite(w))) throw Error("weighted path length requires positive finite weights");
        lengths.push_back(1.0 / static_cast<double>(w));
    }
    DeviceBuffer<unsigned> rows(g.R.size()), cols(g.C.size()), reached(n);
    DeviceBuffer<double> weights(lengths.size()), inv(n);
    PAGANI_CUDA(cudaMemcpy(rows.get(), g.R.data(), rows.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
    PAGANI_CUDA(cudaMemcpy(cols.get(), g.C.data(), cols.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
    PAGANI_CUDA(cudaMemcpy(weights.get(), lengths.data(), weights.size()*sizeof(double), cudaMemcpyHostToDevice));
    Graph graph{rows.get(), cols.get(), weights.get(), g.n};
    const bool wide = g.nnz() / n >= 32;
    DeviceBuffer<double> min_in;
    if (wide) {
        // CSR rows are sorted. Match each u->v with the next entry of row v
        // while deriving the minimum incoming length. Only symmetric weighted
        // graphs can reuse their outgoing rows for pull without a transpose.
        auto cursor = g.R;
        bool symmetric = true;
        std::vector<double> minimum(n, std::numeric_limits<double>::infinity());
        for (unsigned u = 0; u < n && symmetric; ++u) {
            for (auto k = g.R[u]; k < g.R[u + 1]; ++k) {
                const auto v = g.C[k], reverse = cursor[v]++;
                if (reverse >= g.R[v+1] || g.C[reverse] != u || lengths[reverse] != lengths[k]) {
                    symmetric = false;
                    break;
                }
                minimum[v] = std::min(minimum[v], lengths[k]);
            }
        }
        if (symmetric) {
            min_in.resize(n);
            PAGANI_CUDA(cudaMemcpy(min_in.get(), minimum.data(), n*sizeof(double), cudaMemcpyHostToDevice));
        }
    }
    const size_t per_source = n * (sizeof(Bits) + 3*sizeof(int) + (wide ? sizeof(double) : 0));
    int device, multiprocessors;
    PAGANI_CUDA(cudaGetDevice(&device));
    PAGANI_CUDA(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    const unsigned batch = static_cast<unsigned>(std::min({n, size_t(multiprocessors)*4,
                                                          cuda::free_device_memory()/2/per_source}));
    if (!batch) throw cuda::ResourceError("insufficient GPU memory for one weighted distance vector");
    DeviceBuffer<Bits> distances(batch*n);
    DeviceBuffer<int> frontier(3*batch*n);
    DeviceBuffer<double> snapshots(wide ? batch*n : 0);
    const size_t buffer_bytes = (rows.size()+cols.size()+reached.size())*sizeof(unsigned)
                              + (weights.size()+inv.size()+min_in.size())*sizeof(double) + batch*per_source;
    std::cout << "Sparse weighted Lp: batch=" << batch << " device_buffer_bytes=" << buffer_bytes
              << " traversal=" << (min_in.size() ? "push-pull" : "push") << std::endl;
    for (unsigned first = 0; first < g.n; first += batch) {
        const unsigned count = std::min(batch, g.n-first);
        if (wide)
            inverse_distance_sums<true><<<count, dense_threads>>>(graph, min_in.get(), first, distances.get(), frontier.get(),
                                                            snapshots.get(), inv.get(), reached.get());
        else
            inverse_distance_sums<false><<<count, sparse_threads>>>(graph, nullptr, first, distances.get(), frontier.get(),
                                                             nullptr, inv.get(), reached.get());
        PAGANI_KERNEL_CHECK();
    }
    std::vector<unsigned> counts(n);
    PAGANI_CUDA(cudaMemcpy(sums.data(), inv.get(), n*sizeof(double), cudaMemcpyDeviceToHost));
    PAGANI_CUDA(cudaMemcpy(counts.data(), reached.get(), n*sizeof(unsigned), cudaMemcpyDeviceToHost));
    unsigned isolated = 0;
    for (unsigned u = 0; u < n; ++u) isolated += g.degree(u) == 0;
    const bool connected = std::all_of(counts.begin(), counts.end(), [n](unsigned c){ return c == n-1; });
    return efficiency_from_inverse_sums(sums, connected, isolated);
}
}  // namespace pagani::gpu
