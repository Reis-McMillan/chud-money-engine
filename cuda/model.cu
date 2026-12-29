// The order model (chud_predictor.orders.OrderModel with the transformer encoder) as hand-written CUDA
// kernels, captured once into CUDA graphs and replayed per event.
//
// Batch size is one: one book state in, `max_orders` candidate orders scored.
//
// Nearly all the arithmetic is matrix products, and those run on the tensor cores: inputs and weights in half
// precision, sums in float32 (`gemm`). What carries from layer to layer (the stem's and the tokens' residual
// streams, attention scores, norms) stays float32. Training ran under bfloat16 autocast, which is coarser.
//
// Layouts: activations are (time, width) throughout, so a convolution's taps for one output position are a
// contiguous run of the input and the convolution is a matrix product with no gathering. Host buffers keep
// PyTorch's layouts (events are (channels, time)).
//
// Two graphs:
//   full: copy events/glob/orders in, encode the book, score the orders, copy the scores out
//   head: copy orders in, score them against the book already encoded, copy the scores out

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <map>
#include <string>
#include <vector>

#include "model.h"

namespace {

using namespace nvcuda;

enum Act { NONE = 0, SILU = 1, GELU_TANH = 2, GELU_ERF = 3 };

__device__ __forceinline__ float act(float v, int a) {
    if (a == SILU) return v / (1.0f + __expf(-v));
    if (a == GELU_TANH) return 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    if (a == GELU_ERF) return 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    return v;
}

__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(half* p, float v) { *p = __float2half(v); }

// Y = act(X W^T + b) on the tensor cores, for rows of X that are `ldx` halfs apart.
//
// X is (rows padded to 8s, steps * 16). W is stored tile by tile, (outputs / 32, steps, 32, 16), so that the
// piece a warp needs at each step is one contiguous kilobyte; both are zero-padded to whole tiles. A block
// computes 8 rows by 32 outputs. Its warps split the inner dimension between them and their partial sums meet
// in shared memory, where the bias, activation and residual are applied.
//
// Writes, where the pointer is not null: `pre` the value before the activation, `yf` and `yh` the value after
// the activation and residual, as float and as half, all (rows, n_out); and `stats`, per warp of every block the
// sum and the sum of squares of what it wrote, for `groupnorm`.
__global__ void gemm(const half* __restrict__ X, int ldx, const half* __restrict__ W, const float* __restrict__ b,
                     const float* __restrict__ res, float* __restrict__ pre, float* __restrict__ yf, half* __restrict__ yh,
                     float* __restrict__ stats, int rows, int n_out, int steps, int a) {
    extern __shared__ float sums[];                           // (warps, 8, 32)
    const int warps = blockDim.x / 32, warp = threadIdx.x >> 5;
    const int r0 = blockIdx.y * 8, o0 = blockIdx.x * 32;
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> c;
    wmma::fill_fragment(c, 0.0f);
    const half* w = W + (size_t)blockIdx.x * steps * 512;
    const half* x = X + (size_t)r0 * ldx;
    for (int s = warp * steps / warps, end = (warp + 1) * steps / warps; s < end; ++s) {
        wmma::fragment<wmma::matrix_a, 8, 32, 16, half, wmma::row_major> fa;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, half, wmma::col_major> fb;
        wmma::load_matrix_sync(fa, x + s * 16, ldx);
        wmma::load_matrix_sync(fb, w + s * 512, 16);
        wmma::mma_sync(c, fa, fb, c);
    }
    wmma::store_matrix_sync(sums + warp * 256, c, 32, wmma::mem_row_major);
    __syncthreads();
    float s1 = 0.0f, s2 = 0.0f;
    for (int e = threadIdx.x; e < 256; e += blockDim.x) {
        const int r = r0 + e / 32, o = o0 + e % 32;
        if (r < rows && o < n_out) {
            float v = b[o];
            for (int k = 0; k < warps; ++k) v += sums[k * 256 + e];
            const size_t at = (size_t)r * n_out + o;
            if (pre) pre[at] = v;
            v = act(v, a);
            if (res) v += res[at];
            if (yf) yf[at] = v;
            if (yh) yh[at] = __float2half(v);
            s1 += v;
            s2 += v * v;
        }
    }
    if (stats) {
        for (int k = 16; k > 0; k >>= 1) {
            s1 += __shfl_xor_sync(0xffffffffu, s1, k);
            s2 += __shfl_xor_sync(0xffffffffu, s2, k);
        }
        if ((threadIdx.x & 31) == 0) {
            float* slot = stats + 2 * ((size_t)(blockIdx.y * gridDim.x + blockIdx.x) * warps + warp);
            slot[0] = s1;
            slot[1] = s2;
        }
    }
}

// Events as the host gives them, (channels, time) float, to (time, padded channels) half.
__global__ void events_in(const float* __restrict__ ev, half* __restrict__ x, int channels, int length, int ldx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < channels * length) x[(size_t)(i % length) * ldx + i / length] = __float2half(ev[i]);
}

// The float32 matrix product, kept for the few small layers whose inputs are not worth padding to tiles.
// y[r][o] = act(b[o] + sum_i x[r][i] W[o][i]) (+ res[r][o]).
// One block per (group of RB rows, group of outputs). The input rows are staged in shared memory once; each
// warp then computes one output for all RB rows, its lanes striding the input, so a weight row is read
// coalesced and once per RB rows rather than once per row.
template <int RB>
__global__ void linear(const float* __restrict__ x, const float* __restrict__ W, const float* __restrict__ b,
                       const float* __restrict__ res, float* __restrict__ y, int rows, int n_in, int n_out, int a) {
    extern __shared__ float xs[];
    const int r0 = blockIdx.y * RB, warps = blockDim.x / 32, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < RB * n_in; i += blockDim.x) {
        const int r = r0 + i / n_in;
        xs[i] = r < rows ? x[(size_t)r * n_in + i % n_in] : 0.0f;
    }
    __syncthreads();
    const int o = blockIdx.x * warps + warp;
    if (o >= n_out) return;
    const float* w = W + (size_t)o * n_in;
    float s[RB];
    for (int q = 0; q < RB; ++q) s[q] = 0.0f;
    for (int i = lane; i < n_in; i += 32) {
        const float wi = w[i];
        for (int q = 0; q < RB; ++q) s[q] += xs[q * n_in + i] * wi;
    }
    for (int q = 0; q < RB; ++q) {
        float v = s[q];
        for (int k = 16; k > 0; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
        const int r = r0 + q;
        if (lane == 0 && r < rows) {
            v = act(v + b[o], a);
            if (res) v += res[(size_t)r * n_out + o];
            y[(size_t)r * n_out + o] = v;
        }
    }
}

// Sum of f(i) over a block's threads' strided ranges, to every thread. `tmp` holds one float per warp.
template <class F> __device__ __forceinline__ float block_sum(float* tmp, int n, F f) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += f(i);
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((threadIdx.x & 31) == 0) tmp[threadIdx.x >> 5] = s;
    __syncthreads();
    s = 0.0f;
    for (int w = 0; w < blockDim.x / 32; ++w) s += tmp[w];
    __syncthreads();
    return s;
}

// GroupNorm with one group over x (length, channels), per-channel scale and shift, to half. The mean and
// variance come from the partial sums the `gemm` that produced x left in `stats`; every block adds them up the
// same way, pairwise, then normalises its own stretch.
__global__ void groupnorm(const float* __restrict__ x, const float* __restrict__ stats, int slots, const float* __restrict__ g,
                          const float* __restrict__ b, half* __restrict__ y, int channels, int n) {
    __shared__ float t1[256], t2[256];
    float s1 = 0.0f, s2 = 0.0f;
    for (int i = threadIdx.x; i < slots; i += blockDim.x) {
        s1 += stats[2 * i];
        s2 += stats[2 * i + 1];
    }
    t1[threadIdx.x] = s1;
    t2[threadIdx.x] = s2;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) {
            t1[threadIdx.x] += t1[threadIdx.x + w];
            t2[threadIdx.x] += t2[threadIdx.x + w];
        }
        __syncthreads();
    }
    const float fm = t1[0] / n, inv = rsqrtf(t2[0] / n - fm * fm + 1e-5f);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int c = i % channels;
        y[i] = __float2half((x[i] - fm) * inv * g[c] + b[c]);
    }
}

// LayerNorm over the last dimension, one block per row, to float or half.
template <class Out>
__global__ void layernorm(const float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ b,
                          Out* __restrict__ y, int dim) {
    __shared__ float tmp[32];
    const float* xr = x + (size_t)blockIdx.x * dim;
    Out* yr = y + (size_t)blockIdx.x * dim;
    const float mean = block_sum(tmp, dim, [&](int i) { return xr[i]; }) / dim;
    const float var = block_sum(tmp, dim, [&](int i) { const float d = xr[i] - mean; return d * d; }) / dim;
    const float inv = rsqrtf(var + 1e-5f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) put(yr + i, (xr[i] - mean) * inv * g[i] + b[i]);
}

// Tokens: the globals token, then the stem's output, plus positions.
__global__ void tokens(const float* __restrict__ glob, const float* __restrict__ stem, const float* __restrict__ pos,
                       float* __restrict__ x, int steps, int d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (steps + 1) * d) return;
    const int t = i / d, j = i % d;
    x[i] = (t == 0 ? glob[j] : stem[i - d]) + pos[i];
}

// sum_i a[i * sa] b[i * sb], in four interleaved sums so that the additions do not wait on one another.
__device__ __forceinline__ float dot(const float* a, int sa, const float* b, int sb, int n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < n; i += 4) {
        s0 += a[i * sa] * b[i * sb];
        s1 += a[(i + 1) * sa] * b[(i + 1) * sb];
        s2 += a[(i + 2) * sa] * b[(i + 2) * sb];
        s3 += a[(i + 3) * sa] * b[(i + 3) * sb];
    }
    for (; i < n; ++i) s0 += a[i * sa] * b[i * sb];
    return (s0 + s1) + (s2 + s3);
}

// Self-attention without a mask. qkv is (T, 3, heads, hd) float; y is (T, heads * hd) half. One block per
// (head, group of QC queries): it copies the head's keys and values and its own queries into shared memory,
// then its threads share out the QC x T scores, the softmax over each row and the QC x hd outputs.
__global__ void attention(const float* __restrict__ qkv, half* __restrict__ y, int T, int heads, int hd, int QC) {
    extern __shared__ float sh[];                             // K (hd, T); V (T, hd); Q (QC, hd); P (QC, T); Z (QC)
    const int h = blockIdx.x, t0 = blockIdx.y * QC, d = heads * hd, n = T * hd, tid = threadIdx.x, step = blockDim.x;
    const int rows = min(QC, T - t0);
    float *K = sh, *V = K + n, *Q = V + n, *P = Q + QC * hd, *Z = P + QC * T;
    for (int i = tid; i < 2 * n + rows * hd; i += step) {
        const int part = i < 2 * n ? 1 + i / n : 0, r = i < 2 * n ? i % n : t0 * hd + i - 2 * n;
        // Keys are stored (hd, T): the threads of a warp then read neighbouring words, not words hd apart,
        // which would land in two of shared memory's 32 banks.
        sh[part == 1 ? (r % hd) * T + r / hd : i] = qkv[(size_t)(r / hd) * 3 * d + part * d + h * hd + r % hd];
    }
    __syncthreads();
    const float scale = rsqrtf((float)hd);
    for (int i = tid; i < rows * T; i += step) {
        P[i] = dot(Q + (i / T) * hd, 1, K + i % T, T, hd) * scale;
    }
    __syncthreads();
    if (tid < rows) {
        float m = -INFINITY;
        for (int j = 0; j < T; ++j) m = fmaxf(m, P[tid * T + j]);
        Z[tid] = m;
    }
    __syncthreads();
    for (int i = tid; i < rows * T; i += step) P[i] = __expf(P[i] - Z[i / T]);
    __syncthreads();
    if (tid < rows) {
        float z = 0.0f;
        for (int j = 0; j < T; ++j) z += P[tid * T + j];
        Z[tid] = 1.0f / z;
    }
    __syncthreads();
    for (int i = tid; i < rows * hd; i += step) {
        const int t = i / hd, j = i % hd;
        y[(size_t)(t0 + t) * d + h * hd + j] = __float2half(dot(P + t * T, 1, V + j, hd, T) * Z[t]);
    }
}

// The encoder's readout: the last token, the globals token and the mean over tokens.
__global__ void readout(const float* __restrict__ x, half* __restrict__ r, int T, int d) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= d) return;
    float s = 0.0f;
    for (int t = 0; t < T; ++t) s += x[t * d + j];
    r[j] = __float2half(x[(T - 1) * d + j]);
    r[d + j] = __float2half(x[j]);
    r[2 * d + j] = __float2half(s / T);
}

// The head's input: the encoded book modulated by each order's embedding, u = z (1 + o) + o.
__global__ void modulate(const float* __restrict__ z, const float* __restrict__ o, float* __restrict__ u, int orders, int w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < orders * w) u[i] = z[i % w] * (1.0f + o[i]) + o[i];
}

struct Lin { const float *W, *b; };
struct Norm { const float *g, *b; };
// A layer for `gemm`: weights in half, tile by tile, and the bias in float.
struct Gem { const half* W; const float* b; int n_out, steps; };

}  // namespace

struct CmeModel {
    CmeConfig c;
    cudaStream_t stream = nullptr;
    cudaGraph_t graphs[2] = {nullptr, nullptr};
    cudaGraphExec_t execs[2] = {nullptr, nullptr};
    float* weights = nullptr;
    std::vector<void*> device;                                   // activations and half weights
    float *h_events = nullptr, *h_glob = nullptr, *h_orders = nullptr, *h_out = nullptr, *h_z = nullptr;
    float *d_events, *d_glob, *d_orders, *d_out, *d_z;
    const float* host;                                           // the caller's weights, during build
    const float* cursor;

    // parameters, in the order the Rust side concatenates them
    Gem embed, stem_conv[3], stem_mix[3], pool, mlp1, mlp3, out;
    Lin glob0, glob2, order;
    Norm stem_norm[3], norm, head_norm;
    const float* pos;
    struct Block { Norm n1; Gem qkv, out; Norm n2; Gem mlp0, mlp2; };
    std::vector<Block> blocks;

    // Activation buffers are handed out in call order. The first pass (outside any capture) allocates them,
    // zeroed, so padding stays zero; later passes, which are captured, rewind `next` and get the same ones back.
    size_t next = 0, first = 0, head_start = 0;
    bool oom = false;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) oom = true;
        device.push_back(p);
        return p;
    }
    template <class T> T* buf(size_t n) {
        if (next < device.size()) return (T*)device[next++];
        ++next;
        return (T*)alloc(n * sizeof(T));
    }

    // Profiling: when on, wait for each kernel and add its time to its label.
    bool profiling = false;
    std::map<std::string, double> spent;
    std::chrono::steady_clock::time_point last;
    void mark(const char* label) {
        if (!profiling) return;
        cudaStreamSynchronize(stream);
        const auto now = std::chrono::steady_clock::now();
        spent[label] += std::chrono::duration<double, std::micro>(now - last).count();
        last = now;
    }

    const float* take(size_t n) { const float* p = cursor; cursor += n; return p; }
    Lin lin(size_t n_out, size_t n_in) { Lin l; l.W = take(n_out * n_in); l.b = take(n_out); return l; }
    Norm nrm(size_t n) { Norm x; x.g = take(n); x.b = take(n); return x; }
    // A Linear (k = 1) or Conv1d layer for `gemm`: PyTorch's (out, channels, k) reordered to (out, k, channels),
    // so that the taps of one output position are contiguous in a (time, channels) input; then padded, halved and
    // cut into the (32 outputs, 16 inputs) tiles `gemm` loads.
    Gem gem(int n_out, int channels, int k) {
        const float* src = host + (cursor - weights);
        const int n_in = channels * k, ld = (n_in + 15) / 16 * 16, rows = (n_out + 31) / 32 * 32;
        std::vector<half> w((size_t)rows * ld, __float2half(0.0f));
        for (int o = 0; o < n_out; ++o)
            for (int ch = 0; ch < channels; ++ch)
                for (int t = 0, i; t < k; ++t) i = t * channels + ch, w[((size_t)(o / 32) * (ld / 16) + i / 16) * 512 + (o % 32) * 16 + i % 16] = __float2half(src[((size_t)o * channels + ch) * k + t]);
        half* d = (half*)alloc(w.size() * sizeof(half));
        if (d) cudaMemcpy(d, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice);
        Gem g;
        g.W = d;
        take((size_t)n_out * n_in);
        g.b = take(n_out);
        g.n_out = n_out;
        g.steps = ld / 16;
        return g;
    }
};

namespace {

void run_linear(CmeModel* m, const char* label, const float* x, Lin l, const float* res, float* y, int rows, int n_in, int n_out, int a) {
    const int threads = 256, warps = threads / 32;
    // Rows per block, bounded by the shared memory the staged rows take.
    const int rb = rows == 1 ? 1 : n_in <= 1024 ? 8 : 4;
    dim3 grid((n_out + warps - 1) / warps, (rows + rb - 1) / rb);
    const size_t shared = (size_t)rb * n_in * sizeof(float);
    if (rb == 1) linear<1><<<grid, threads, shared, m->stream>>>(x, l.W, l.b, res, y, rows, n_in, n_out, a);
    else if (rb == 4) linear<4><<<grid, threads, shared, m->stream>>>(x, l.W, l.b, res, y, rows, n_in, n_out, a);
    else linear<8><<<grid, threads, shared, m->stream>>>(x, l.W, l.b, res, y, rows, n_in, n_out, a);
    m->mark(label);
}

// Row tiles a `gemm` block takes for this many rows, and the rows its input must be allocated for.
int padded_rows(int rows) { return (rows + 7) / 8 * 8; }

// Y = act(X W^T + b): see `gemm`. `x` holds padded_rows(rows) rows, `ldx` halfs apart. Returns the number of
// slots written to `stats`.
int run_gemm(CmeModel* m, const char* label, const half* x, int ldx, Gem g, const float* res, float* pre, float* yf, half* yh, int rows, int a, float* stats = nullptr) {
    // Warps that share the inner dimension: about a dozen steps each.
    int warps = 1;
    while (warps < 8 && g.steps > warps * 12) warps *= 2;
    dim3 grid((g.n_out + 31) / 32, (rows + 7) / 8);
    gemm<<<grid, warps * 32, warps * 256 * sizeof(float), m->stream>>>(x, ldx, g.W, g.b, res, pre, yf, yh, stats, rows, g.n_out, g.steps, a);
    m->mark(label);
    return grid.x * grid.y * warps;
}

template <class Out> void run_layernorm(CmeModel* m, const float* x, Norm n, Out* y, int rows, int dim) {
    layernorm<Out><<<rows, 128, 0, m->stream>>>(x, n.g, n.b, y, dim);
    m->mark("layernorm");
}

// Enqueue the encoder on the stream: events and globals -> z.
void encode(CmeModel* m) {
    const CmeConfig& c = m->c;
    const int d = c.width, d2 = d / 2, T = c.context / 8 + 1, hd = d / c.heads;
    cudaStream_t s = m->stream;

    const int ce = m->embed.steps * 16;                          // channels, padded
    half* ev = m->buf<half>((size_t)padded_rows(c.context) * ce);
    float* x = m->buf<float>((size_t)c.context * d2);
    events_in<<<(c.channels * c.context + 255) / 256, 256, 0, s>>>(m->d_events, ev, c.channels, c.context, ce);
    m->mark("embed");
    float* stats = m->buf<float>(2 * 8 * (size_t)(d / 32) * (c.context / 8));   // the most slots any stage writes
    int slots = run_gemm(m, "embed", ev, ce, m->embed, nullptr, nullptr, x, nullptr, c.context, NONE, stats);
    int len = c.context;
    const int widths[4] = {d2, d2, d, d};
    for (int i = 0; i < 3; ++i) {
        // Both convolutions pad two positions on the left: their inputs keep two zero rows in front.
        const int ci = widths[i], co = widths[i + 1], lo = len / 2;
        half* n = m->buf<half>((size_t)(len + 4) * ci);
        float* y = m->buf<float>((size_t)lo * co);
        half* g = m->buf<half>((size_t)(lo + 4) * co);
        float* z = m->buf<float>((size_t)lo * co);
        groupnorm<<<(ci * len + 255) / 256, 256, 0, s>>>(x, stats, slots, m->stem_norm[i].g, m->stem_norm[i].b, n + 2 * ci, ci, ci * len);
        m->mark("groupnorm");
        // y = conv(n), kernel 4, stride 2;  g = gelu(y);  z = mix(g) + y, kernel 3
        run_gemm(m, "stem conv", n, 2 * ci, m->stem_conv[i], nullptr, y, nullptr, g + 2 * co, lo, GELU_ERF);
        slots = run_gemm(m, "stem mix", g, co, m->stem_mix[i], y, nullptr, z, nullptr, lo, NONE, i < 2 ? stats : nullptr);
        x = z;
        len = lo;
    }

    const int Tp = padded_rows(T);
    float *g0 = m->buf<float>(d), *g1 = m->buf<float>(d), *tok = m->buf<float>((size_t)T * d), *alt = m->buf<float>((size_t)T * d);
    half *nb = m->buf<half>((size_t)Tp * d), *att = m->buf<half>((size_t)Tp * d), *hid = m->buf<half>((size_t)Tp * 4 * d);
    float *qkv = m->buf<float>((size_t)T * 3 * d), *fin = m->buf<float>((size_t)T * d);
    run_linear(m, "glob", m->d_glob, m->glob0, nullptr, g0, 1, c.globals, d, SILU);
    run_linear(m, "glob", g0, m->glob2, nullptr, g1, 1, d, d, NONE);
    tokens<<<(T * d + 255) / 256, 256, 0, s>>>(g1, x, m->pos, tok, T - 1, d);
    m->mark("tokens");
    for (const auto& b : m->blocks) {
        run_layernorm(m, tok, b.n1, nb, T, d);
        run_gemm(m, "qkv", nb, d, b.qkv, nullptr, nullptr, qkv, nullptr, T, NONE);
        const int QC = 8;                                        // queries per block
        attention<<<dim3(c.heads, (T + QC - 1) / QC), 512, (2 * T * hd + QC * (hd + T + 1)) * sizeof(float), s>>>(qkv, att, T, c.heads, hd, QC);
        m->mark("attention");
        run_gemm(m, "attn out", att, d, b.out, tok, nullptr, alt, nullptr, T, NONE);
        run_layernorm(m, alt, b.n2, nb, T, d);
        run_gemm(m, "mlp0", nb, d, b.mlp0, nullptr, nullptr, nullptr, hid, T, GELU_TANH);
        run_gemm(m, "mlp2", hid, 4 * d, b.mlp2, alt, nullptr, tok, nullptr, T, NONE);
    }
    half* r = m->buf<half>((size_t)padded_rows(1) * 3 * d);
    run_layernorm(m, tok, m->norm, fin, T, d);
    readout<<<(d + 255) / 256, 256, 0, s>>>(fin, r, T, d);
    m->mark("readout");
    run_gemm(m, "pool", r, 3 * d, m->pool, nullptr, nullptr, m->d_z, nullptr, 1, NONE);
}

// Enqueue the per-order head: z and orders -> out.
void head(CmeModel* m) {
    const CmeConfig& c = m->c;
    const int w = c.head_width, M = c.max_orders, Mp = padded_rows(M);
    float *o = m->buf<float>((size_t)M * w), *u = m->buf<float>((size_t)M * w);
    half *a = m->buf<half>((size_t)Mp * w), *b = m->buf<half>((size_t)Mp * w);
    run_linear(m, "head", m->d_orders, m->order, nullptr, o, M, c.features, w, NONE);
    modulate<<<(M * w + 255) / 256, 256, 0, m->stream>>>(m->d_z, o, u, M, w);
    m->mark("head");
    run_layernorm(m, u, m->head_norm, a, M, w);
    run_gemm(m, "head", a, w, m->mlp1, nullptr, nullptr, nullptr, b, M, SILU);
    run_gemm(m, "head", b, w, m->mlp3, nullptr, nullptr, nullptr, a, M, SILU);
    run_gemm(m, "head", a, w, m->out, nullptr, nullptr, m->d_out, nullptr, M, NONE);
}

bool fail(char* err, size_t n, const char* what, cudaError_t e) {
    snprintf(err, n, "%s: %s", what, cudaGetErrorString(e));
    return false;
}

bool build(CmeModel* m, const float* weights, size_t n_weights, char* err, size_t en) {
    const CmeConfig& c = m->c;
    const int d = c.width, d2 = d / 2, T = c.context / 8 + 1, w = c.head_width, M = c.max_orders;
    if (d % 32 || d % c.heads || c.context % 64 || w % 16 || 4 * d > 2048 || T > 1024 || (2 * T * (d / c.heads) + 8 * (d / c.heads + T + 1)) * sizeof(float) > 48000 || M < 1) {
        snprintf(err, en, "unsupported shape");
        return false;
    }
    cudaError_t e;
    // Spin while waiting: a blocking wait costs a wake-up, which is longer than the forward pass.
    cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    if ((e = cudaStreamCreate(&m->stream)) != cudaSuccess) return fail(err, en, "stream", e);
    if ((e = cudaMalloc(&m->weights, n_weights * sizeof(float))) != cudaSuccess) return fail(err, en, "weights", e);
    if ((e = cudaMemcpy(m->weights, weights, n_weights * sizeof(float), cudaMemcpyHostToDevice)) != cudaSuccess) return fail(err, en, "weights copy", e);

    m->host = weights;
    m->cursor = m->weights;
    m->embed = m->gem(d2, c.channels, 1);
    const int widths[4] = {d2, d2, d, d};
    for (int i = 0; i < 3; ++i) {
        m->stem_norm[i] = m->nrm(widths[i]);
        m->stem_conv[i] = m->gem(widths[i + 1], widths[i], 4);
        m->stem_mix[i] = m->gem(widths[i + 1], widths[i + 1], 3);
    }
    m->glob0 = m->lin(d, c.globals);
    m->glob2 = m->lin(d, d);
    m->pos = m->take((size_t)T * d);
    m->blocks.resize(c.layers);
    for (auto& b : m->blocks) {
        b.n1 = m->nrm(d);
        b.qkv = m->gem(3 * d, d, 1);
        b.out = m->gem(d, d, 1);
        b.n2 = m->nrm(d);
        b.mlp0 = m->gem(4 * d, d, 1);
        b.mlp2 = m->gem(d, 4 * d, 1);
    }
    m->norm = m->nrm(d);
    m->pool = m->gem(w, 3 * d, 1);
    m->order = m->lin(w, c.features);
    m->head_norm = m->nrm(w);
    m->mlp1 = m->gem(w, w, 1);
    m->mlp3 = m->gem(w, w, 1);
    m->out = m->gem(c.outputs, w, 1);
    if ((size_t)(m->cursor - m->weights) != n_weights) {
        snprintf(err, en, "the weights hold %zu floats but this shape needs %zu", n_weights, (size_t)(m->cursor - m->weights));
        return false;
    }

    const size_t ne = (size_t)c.channels * c.context, no = (size_t)M * c.features, nout = (size_t)M * c.outputs;
    struct { float** p; size_t n; } pinned[] = {{&m->h_events, ne}, {&m->h_glob, (size_t)c.globals}, {&m->h_orders, no}, {&m->h_out, nout}, {&m->h_z, (size_t)w}};
    for (auto& h : pinned) {
        if ((e = cudaMallocHost(h.p, h.n * sizeof(float))) != cudaSuccess) return fail(err, en, "pinned memory", e);
        memset(*h.p, 0, h.n * sizeof(float));
    }
    m->next = m->device.size();                                  // past the half weights
    m->d_events = m->buf<float>(ne);
    m->d_glob = m->buf<float>(c.globals);
    m->d_orders = m->buf<float>(no);
    m->d_out = m->buf<float>(nout);
    m->d_z = m->buf<float>(w);

    // One plain pass to allocate every buffer, then the captures.
    const size_t first = m->first = m->next;
    encode(m);
    m->head_start = m->next;
    head(m);
    if ((e = cudaStreamSynchronize(m->stream)) != cudaSuccess) return fail(err, en, "first pass", e);
    if (m->oom) { snprintf(err, en, "out of device memory"); return false; }

    for (int g = 0; g < 2; ++g) {
        cudaStream_t s = m->stream;
        m->next = g == CME_FULL ? first : m->head_start;
        if ((e = cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal)) != cudaSuccess) return fail(err, en, "begin capture", e);
        if (g == CME_FULL) {
            cudaMemcpyAsync(m->d_events, m->h_events, ne * sizeof(float), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(m->d_glob, m->h_glob, c.globals * sizeof(float), cudaMemcpyHostToDevice, s);
        }
        cudaMemcpyAsync(m->d_orders, m->h_orders, no * sizeof(float), cudaMemcpyHostToDevice, s);
        if (g == CME_FULL) encode(m);
        head(m);
        cudaMemcpyAsync(m->h_out, m->d_out, nout * sizeof(float), cudaMemcpyDeviceToHost, s);
        if (g == CME_FULL) cudaMemcpyAsync(m->h_z, m->d_z, w * sizeof(float), cudaMemcpyDeviceToHost, s);
        if ((e = cudaStreamEndCapture(s, &m->graphs[g])) != cudaSuccess) return fail(err, en, "end capture", e);
        if ((e = cudaGraphInstantiate(&m->execs[g], m->graphs[g], 0)) != cudaSuccess) return fail(err, en, "instantiate", e);
    }
    return true;
}

}  // namespace

extern "C" {

CmeModel* cme_create(const CmeConfig* config, const float* weights, size_t n_weights, char* err, size_t err_len) {
    CmeModel* m = new CmeModel();
    m->c = *config;
    if (!build(m, weights, n_weights, err, err_len)) {
        cme_destroy(m);
        return nullptr;
    }
    return m;
}

void cme_destroy(CmeModel* m) {
    if (!m) return;
    for (int g = 0; g < 2; ++g) {
        if (m->execs[g]) cudaGraphExecDestroy(m->execs[g]);
        if (m->graphs[g]) cudaGraphDestroy(m->graphs[g]);
    }
    for (void* p : m->device) cudaFree(p);
    cudaFree(m->weights);
    for (float* p : {m->h_events, m->h_glob, m->h_orders, m->h_out, m->h_z}) cudaFreeHost(p);
    if (m->stream) cudaStreamDestroy(m->stream);
    delete m;
}

float* cme_events(CmeModel* m) { return m->h_events; }
float* cme_glob(CmeModel* m) { return m->h_glob; }
float* cme_orders(CmeModel* m) { return m->h_orders; }
const float* cme_out(CmeModel* m) { return m->h_out; }
const float* cme_z(CmeModel* m) { return m->h_z; }

int cme_run(CmeModel* m, int graph) {
    cudaError_t e = cudaGraphLaunch(m->execs[graph], m->stream);
    if (e == cudaSuccess) e = cudaStreamSynchronize(m->stream);
    return (int)e;
}

// Run the full model `runs` times outside the graph, waiting after every kernel, and print the mean time per label.
void cme_profile(CmeModel* m, int runs) {
    m->profiling = true;
    m->spent.clear();
    for (int i = 0; i < runs; ++i) {
        m->next = m->first;
        cudaStreamSynchronize(m->stream);
        m->last = std::chrono::steady_clock::now();
        encode(m);
        head(m);
    }
    m->profiling = false;
    double total = 0;
    for (auto& kv : m->spent) total += kv.second;
    for (auto& kv : m->spent) printf("  %-10s %7.0f us  %4.1f%%\n", kv.first.c_str(), kv.second / runs, 100 * kv.second / total);
    printf("  %-10s %7.0f us (each kernel waited for, so more than the graph)\n", "total", total / runs);
}

const char* cme_error(int code) { return cudaGetErrorString((cudaError_t)code); }

}  // extern "C"
