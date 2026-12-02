#pragma once
#include <math_constants.h>

namespace pagani::gpu::weighted_sssp {
using Bits = unsigned long long;

struct Graph {
    const unsigned* rows;
    const unsigned* cols;
    const double* length;
    unsigned n;
};

template<bool wide_rows>
__device__ void push_frontier(Graph g, Bits* distance, const double* snapshot, const int* queue,
                              int count, int round, int* tag, int* next, int* tail) {
    constexpr int lanes = wide_rows ? 32 : 1;
    const int lane = threadIdx.x % lanes;
    for (int q = threadIdx.x / lanes; q < count; q += blockDim.x / lanes) {
        unsigned u = queue[q];
        double du;
        if constexpr (wide_rows) du = snapshot[u];
        else du = __longlong_as_double(atomicCAS(distance + u, 0ULL, 0ULL));
        for (size_t k = size_t(g.rows[u]) + lane; k < g.rows[u + 1]; k += lanes) {
            unsigned v = g.cols[k];
            double proposed = du + g.length[k];
            if constexpr (wide_rows) {
                if (proposed >= snapshot[v]) continue;
            }
            Bits candidate = __double_as_longlong(proposed);
            if (atomicMin(distance + v, candidate) > candidate &&
                atomicExch(tag + v, round) != round)
                next[atomicAdd(tail, 1)] = v;
        }
    }
}

template<bool wide_rows>
__device__ void relax(Graph g, unsigned source, Bits* distance, int* queue, int* next, int* tag,
                      double* snapshot) {
    __shared__ int tail;
    for (unsigned v = threadIdx.x; v < g.n; v += blockDim.x) {
        distance[v] = __double_as_longlong(v == source ? 0.0 : CUDART_INF);
        tag[v] = 0;
    }
    if (threadIdx.x == 0) queue[0] = source;
    __syncthreads();

    // Positive double bit patterns have the same ordering as unsigned integers.
    // Re-enqueue every improved label, at most once in the next frontier.
    int count = 1;
    for (int round = 1; count; ++round) {
        if (threadIdx.x == 0) tail = 0;
        __syncthreads();
        // Coalesce long rows across a warp. A read-only snapshot from the
        // previous round filters losing relaxations before issuing atomics.
        if constexpr (wide_rows) {
            for (unsigned v = threadIdx.x; v < g.n; v += blockDim.x)
                snapshot[v] = __longlong_as_double(distance[v]);
            __syncthreads();
        }
        push_frontier<wide_rows>(g, distance, snapshot, queue, count, round, tag, next, &tail);
        __syncthreads();
        count = tail;
        int* tmp = queue; queue = next; next = tmp;
        __syncthreads();
    }
}
}  // namespace pagani::gpu::weighted_sssp
