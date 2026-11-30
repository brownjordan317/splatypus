// Taubin smoothing with Open3D's exact arithmetic and neighbour order, in compact memory (recon/surface/taubin.py).
// Reproduces TriangleMesh::ComputeAdjacencyList + FilterSmoothTaubin and smoothing::ApplyIndexedLaplacianUpdate of
// Open3D 0.20.0 (MIT licence, https://github.com/isl-org/Open3D, cpp/open3d/geometry/TriangleMesh.cpp, Smoothing.h);
// no Open3D code is copied. Open3D keeps one std::unordered_set per vertex for the whole filter (about 350 bytes a
// vertex); here each vertex's set is built from the same insertions in the same order, read once in its iteration
// order (which fixes the summation order) and dropped, leaving a CSR list of 4-byte indices.
#include <cmath>
#include <cstdint>
#include <unordered_set>
#include <vector>

extern "C" {

// offsets[n+1] (out), neighbours[6 F] (out, compacted): returns the number of neighbour entries.
int64_t taubin_adjacency(const int32_t *tri, int64_t faces, int64_t n, int64_t *offsets, int32_t *neighbours) {
    for (int64_t v = 0; v <= n; ++v) offsets[v] = 0;
    for (int64_t t = 0; t < 3 * faces; ++t) offsets[tri[t] + 1] += 2;
    for (int64_t v = 0; v < n; ++v) offsets[v + 1] += offsets[v];
    {
        std::vector<int64_t> cursor(offsets, offsets + n);
        for (int64_t t = 0; t < faces; ++t) {  // Open3D's insertion order: corner 0 gets 1, 2; 1 gets 0, 2; 2 gets 0, 1
            const int32_t a = tri[3 * t], b = tri[3 * t + 1], c = tri[3 * t + 2];
            neighbours[cursor[a]++] = b; neighbours[cursor[a]++] = c;
            neighbours[cursor[b]++] = a; neighbours[cursor[b]++] = c;
            neighbours[cursor[c]++] = a; neighbours[cursor[c]++] = b;
        }
    }
    std::vector<int32_t> count(n);
#pragma omp parallel for schedule(dynamic, 65536)
    for (int64_t v = 0; v < n; ++v) {
        std::unordered_set<int> set;  // a fresh set, as Open3D's: its bucket history decides the iteration order
        for (int64_t k = offsets[v]; k < offsets[v + 1]; ++k) set.insert(neighbours[k]);
        int64_t k = offsets[v];
        for (int nb : set) neighbours[k++] = nb;
        count[v] = (int32_t)set.size();
    }
    int64_t out = 0;
    for (int64_t v = 0; v < n; ++v) {
        const int64_t start = offsets[v];
        offsets[v] = out;
        for (int32_t k = 0; k < count[v]; ++k) neighbours[out++] = neighbours[start + k];
    }
    offsets[n] = out;
    return out;
}

// One Laplacian pass on the positions and on up to two more vertex attributes (null to skip), weights from `ref`.
void taubin_pass(int64_t n, const int64_t *offsets, const int32_t *neighbours, const double *ref, double *next,
                 const double *prev_b, double *next_b, const double *prev_c, double *next_c, double factor) {
#pragma omp parallel for schedule(static, 65536)
    for (int64_t v = 0; v < n; ++v) {
        double sum[3] = {0., 0., 0.}, sum_b[3] = {0., 0., 0.}, sum_c[3] = {0., 0., 0.}, total = 0.;
        const double *p = ref + 3 * v;
        for (int64_t k = offsets[v]; k < offsets[v + 1]; ++k) {
            const double *q = ref + 3 * (int64_t)neighbours[k];
            const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
            const double weight = 1.0 / (std::sqrt(dx * dx + dy * dy + dz * dz) + 1e-12);
            total += weight;
            for (int i = 0; i < 3; ++i) sum[i] += weight * q[i];
            if (prev_b) for (int i = 0; i < 3; ++i) sum_b[i] += weight * prev_b[3 * (int64_t)neighbours[k] + i];
            if (prev_c) for (int i = 0; i < 3; ++i) sum_c[i] += weight * prev_c[3 * (int64_t)neighbours[k] + i];
        }
        for (int i = 0; i < 3; ++i) {
            if (total > 0.) {
                next[3 * v + i] = p[i] + factor * (sum[i] / total - p[i]);
                if (prev_b) next_b[3 * v + i] = prev_b[3 * v + i] + factor * (sum_b[i] / total - prev_b[3 * v + i]);
                if (prev_c) next_c[3 * v + i] = prev_c[3 * v + i] + factor * (sum_c[i] / total - prev_c[3 * v + i]);
            } else {
                next[3 * v + i] = p[i];
                if (prev_b) next_b[3 * v + i] = prev_b[3 * v + i];
                if (prev_c) next_c[3 * v + i] = prev_c[3 * v + i];
            }
        }
    }
}
}
