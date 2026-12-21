// Multiply from the pages of a waeq archive on a GPU: the weights never leave their packed form.
//
// One block takes one row of a matrix, walks the row's pages, rebuilds each page's level table
// from its knot values (the same float32 operations as the CPU decoder, contraction off), and
// each thread turns its eight packed coordinates into weights and multiplies them with the
// input vector. The curve's constants are read once per block: reached through the job's
// pointers, the compiler made them a dependent load from global memory inside every division
// of every page, in the one thread that builds the table.
// A page's curve may be a page curve record in y_knots' place (docs/curve-records.md, in
// waeq's repository): a float16 maximum, which tail end holds it, the other tail's share of
// it, a curve index, and the six inner knots' residuals over that curve, bit-packed one
// record a page. The kernel that reads the knot then builds its value out of the record's
// fields instead of one float16 read: the tails from the maximum and the share, the inner
// knots from the curve's template plus the residual in a step of the maximum, each product
// exact in single precision and rounded once to float16. The running maximum goes over the
// eight lanes that hold the eight knots, which makes a page monotone; a knot that is zero is
// +0 after it. A record's pages have eight knots, so the eight lanes of a group are all
// present wherever they exchange.
// For the published pages, eight knots and sixteen levels of 512 elements in 4 bits, a second
// kernel builds eight tables at once, which keeps a page's cost at three divisions deep, and
// reads a whole page's eight table entries together: read one at a time, each waited for
// before its product, they held every thread in a chain of waits.
// For runs of rows that fill whole pages a third kernel takes eight runs at a time, pages of
// 3 to 6 bits, so the input vector, which every row read again, is read once for the eight.
// For several inputs at once, a prompt's tokens, two more kernels give every input the same
// bits as the product of that input alone, and share the work between the inputs: a page's
// table serves them all, and a thread decodes its eight coordinates once for every input.
// All buffers are device pointers; on an APU they are usually mapped host memory. The inputs
// are the exception, in the device's own memory: read where the host's memory was mapped for
// the device, they made a prompt's read three times as long and a token's 12.2 ms into 13.9.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdio>

#pragma clang fp contract(off)

constexpr int MAX_KNOTS = 16;
constexpr int MAX_LEVELS = 256;  // the levels of a page of 8 bits
constexpr int THREADS = 64;
constexpr int PER_THREAD = 8;
constexpr int GROUP = 8;                      // threads that build one page's table, one a knot
constexpr int CHUNK_PAGES = THREADS / GROUP;  // the pages whose tables a block builds at once
constexpr int TILE_RUNS = 8;                  // the runs a block of the tiled kernel takes
constexpr int COLUMNS = 4;                    // the inputs a thread of the kernels for a batch keeps sums for
constexpr int ROWS = TILE_RUNS;               // the runs a thread takes in the batch's kernel for runs of rows
constexpr int BATCH_THREADS = THREADS * TILE_RUNS / ROWS;

struct Curve {
    int knots;
    int levels;
    const float* gaps;    // knots - 1
    const float* w1;      // knots - 2
    const float* w2;      // knots - 2
    const float* basis;   // levels x 4: h00, h10, h01, h11
    const int* interval;  // levels
};

struct Job {
    const unsigned char* packed;
    const unsigned short* knots;  // float16 bits, [pages, knots]
    const float* x;               // cols
    float* y;                     // rows
    float* dense;                 // numel, only for the dense decode
    long long numel;
    long long cols;
    long long pages;
    int bits;
    int page_size;
    int round_mode;  // 0 float32, 1 float16, 2 bfloat16
    int row_step;    // the rows a run of the tiled kernel takes: one, or two that fill whole pages
    const Curve* curve;
    // The pages' curve records, in the knot values' place, with the table of curves and
    // the steps of its six inner knots; null, and the three numbers under it 0, when the
    // knot values are float16 as they lie.
    const unsigned char* records;  // one record a page, bit-packed
    const short* templates;        // int16 [curves, 6]
    const unsigned char* steps;    // uint8 [6]
    long long rec_at;              // bits of the stream before the job's first page
    int rec_bits;                  // bits a page's record: 67, 73 or 35
    int curve_bits;                // bits of a record's curve index
    int inner_bits;                // bits of a record's inner residual
};

__device__ __forceinline__ float endpoint_rule(float h_a, float h_b, float del_a, float del_b) {
    float d = ((2.0f * h_a + h_b) * del_a - h_a * del_b) / (h_a + h_b);
    d = (d * del_a <= 0.0f) ? 0.0f : d;
    bool opposite = del_a * del_b <= 0.0f;
    if (opposite && fabsf(d) > 3.0f * fabsf(del_a)) return 3.0f * del_a;
    return d;
}

// The Fritsch-Carlson tangents of one page, as the CPU decoder's PageCurve::slopes computes
// them. The gaps and weights are the block's copies in shared memory.
__device__ void tangents(int knots, const float* gaps, const float* w1, const float* w2, const float* yv,
                         float* m, float* delta) {
    for (int j = 0; j < knots - 1; ++j) delta[j] = (yv[j + 1] - yv[j]) / gaps[j];
    if (knots == 2) {
        m[0] = delta[0];
        m[1] = delta[0];
        return;
    }
    for (int j = 1; j < knots - 1; ++j) {
        float d0 = delta[j - 1];
        float d1 = delta[j];
        if (d0 * d1 > 0.0f) {
            float a = w1[j - 1];
            float b = w2[j - 1];
            m[j] = (a + b) / (a / d0 + b / d1);
        } else {
            m[j] = 0.0f;
        }
    }
    m[0] = endpoint_rule(gaps[0], gaps[1], delta[0], delta[1]);
    m[knots - 1] = endpoint_rule(gaps[knots - 2], gaps[knots - 3], delta[knots - 2], delta[knots - 3]);
}

// One level's position between its knots: the interval and the four Hermite basis values
// that combine the knot values and slopes there.
struct LevelBasis {
    int interval;
    float h00;
    float h10;
    float h01;
    float h11;
};

// The place of level `q` between its knots: its interval and the four Hermite basis values
// that combine the knot values and slopes there.
__device__ __forceinline__ LevelBasis level_basis(const Curve& curve, int q) {
    LevelBasis level{};
    const float* b = curve.basis + 4 * q;
    level.h00 = b[0];
    level.h10 = b[1];
    level.h01 = b[2];
    level.h11 = b[3];
    level.interval = curve.interval[q];
    return level;
}

// Read the curve's constants for a block: the knot gaps and the tangent weights into shared
// memory, this thread's level's basis into registers. The callers synchronize afterwards.
__device__ __forceinline__ LevelBasis read_curve(const Curve& curve, int tid, float* gaps, float* w1, float* w2) {
    for (int j = tid; j < curve.knots - 1; j += THREADS) gaps[j] = curve.gaps[j];
    if (tid < curve.knots - 2) {
        w1[tid] = curve.w1[tid];
        w2[tid] = curve.w2[tid];
    }
    return tid < curve.levels ? level_basis(curve, tid) : LevelBasis{};
}

__device__ __forceinline__ float knot_value(const unsigned short* knots, long long page, int k, int j) {
    return __half2float(*reinterpret_cast<const __half*>(&knots[page * k + j]));
}

// A field of `width` bits at `at` bits into the records, least significant bit first: the
// window of bytes the field's own bits span, shifted. Only the bytes the field reaches into
// are read, so the last field of the last page never reads past the stream, whose end may
// be the payload's.
__device__ __forceinline__ unsigned record_field(const unsigned char* records, long long at, int width) {
    long long byte = at >> 3;
    int shift = at & 7;
    unsigned window = (unsigned)records[byte];
    if (shift + width > 8) window |= (unsigned)records[byte + 1] << 8;
    if (shift + width > 16) window |= (unsigned)records[byte + 2] << 16;
    return (window >> shift) & ((1u << width) - 1u);
}

// What one lane holds of a page's record: the fields its knot comes from, as they lie.
struct RecordBits {
    unsigned maximum;  // the float16 bits of the page's maximum
    unsigned end;      // 1 when the last knot is that end, 0 when the first is
    unsigned tail;     // the other tail's share of the maximum, in 256ths
    unsigned curve;    // the page's curve in the job's table
    unsigned residual; // the knot's difference from its curve, in steps; the tails none
};

// The fields of knot `k` of the job's record of `page`.
__device__ __forceinline__ RecordBits record_fields(const Job& job, long long page, int k) {
    long long at = job.rec_at + page * job.rec_bits;
    RecordBits r;
    r.maximum = record_field(job.records, at, 16);
    r.end = record_field(job.records, at + 16, 1);
    r.tail = record_field(job.records, at + 17, 8);
    r.curve = record_field(job.records, at + 25, job.curve_bits);
    r.residual = 0u;
    if (k != 0 && k != 7) {
        r.residual = record_field(job.records, at + 25 + job.curve_bits + (k - 1) * job.inner_bits,
                                  job.inner_bits);
    }
    return r;
}

// One knot's value out of the fields a lane holds of its page's record: the tails from the
// maximum `m` (a float16) and the share signed away from the end that holds it, and +0 when
// the share is 0, whichever end; the inner knots the curve's template for them plus the
// residual, in a step of `m` (2^-step, as its bits). Every product is exact in single
// precision and is rounded once, to float16, ties to even.
__device__ __forceinline__ float record_knot_of(const Job& job, const RecordBits& r, int k) {
    unsigned short half = (unsigned short)r.maximum;
    float m = __half2float(*reinterpret_cast<const __half*>(&half));
    float y;
    if (k == 0 || k == 7) {
        float other = 0.0f;
        if (r.tail != 0u) {
            float share = (float)r.tail * m * (1.0f / 256.0f);
            other = r.end ? -share : share;
        }
        y = k == 7 ? (r.end ? m : other) : (r.end ? other : -m);
    } else {
        int whole = (int)r.residual;
        if (job.inner_bits != 0 && r.residual >= (1u << (job.inner_bits - 1)))
            whole -= 1 << job.inner_bits;
        whole += job.templates[r.curve * 6 + (k - 1)];
        float scale = __uint_as_float((127u - (unsigned)job.steps[k - 1]) << 23);
        y = m * (float)whole * scale;
    }
    return __half2float(__float2half_rn(y));
}

// The running maximum over a group's eight knot values, the lane's own after it: what makes
// a page's record monotone, a residual that was clipped or two fitted knots within a step
// having put one past its neighbour. A knot that is zero is +0 after it, the pattern 0x0000,
// whichever way it got there. All eight lanes of the group take part, and a record's pages
// have eight knots, so every lane that exchanges holds a knot of its own.
__device__ __forceinline__ float record_running_max(float y) {
#pragma unroll
    for (int d = 1; d < GROUP; d <<= 1) {
        float before = __shfl_up(y, d, GROUP);
        y = fmaxf(before, y);
    }
    return y == 0.0f ? 0.0f : y;
}

// A page's knot `k` of a job: its value after the running maximum, out of the page's record
// when the job's knots are records, else out of the float16 array of them. The call sites
// keep a whole group together (a record's knots are eight, and a group is eight threads),
// which is what the exchange above asks of them.
__device__ __forceinline__ float page_knot(const Job& job, const Curve& curve, long long page, int k) {
    if (job.records == nullptr) return knot_value(job.knots, page, curve.knots, k);
    return record_running_max(record_knot_of(job, record_fields(job, page, k), k));
}

// A page's coordinates run on from the previous page's in one bitstream, so a page starts
// on a whole byte only when its length times its width is a multiple of eight; the quick
// paths read whole groups of eight elements, and need that. Other pages go one element at
// a time, by absolute bit position.
__device__ __forceinline__ bool whole_groups(long long page_size) {
    return page_size % PER_THREAD == 0;
}

// One coordinate of `bits` bits at absolute element `pos` of the stream.
__device__ __forceinline__ unsigned coordinate(const Job& job, long long pos) {
    long long bit = pos * job.bits;
    long long byte = bit >> 3;
    long long bytes = (job.pages * job.page_size * job.bits + 7) / 8;
    unsigned window = (unsigned)job.packed[byte] | (byte + 1 < bytes ? (unsigned)job.packed[byte + 1] << 8 : 0u);
    return (window >> (bit & 7)) & ((1u << job.bits) - 1u);
}

__device__ __forceinline__ float round_level(float v, int mode) {
    if (mode == 1) return __half2float(__float2half_rn(v));
    if (mode == 2) return __bfloat162float(__float2bfloat16(v));
    return v;
}

// The page's level table from the knot values in shared memory. The callers synchronize
// before (the knots) and after (the table). A thread makes its own level first, from the basis
// it read with the curve's constants, and then one every THREADS: a curve of more levels than
// a block has threads, the pages of 7 and 8 bits, has those read from the curve as each table
// is made.
__device__ __forceinline__ void build_table(const Job& job, const Curve& curve, const LevelBasis& level,
                                            float* gaps, float* w1, float* w2, float* yv, float* m, float* delta,
                                            float* table, int tid) {
    if (tid == 0 && curve.knots > 1) tangents(curve.knots, gaps, w1, w2, yv, m, delta);
    __syncthreads();
    for (int q = tid; q < curve.levels; q += THREADS) {
        LevelBasis basis = q == tid ? level : level_basis(curve, q);
        float v;
        if (curve.knots == 1) {
            v = yv[0];
        } else {
            int i = basis.interval;
            v = ((basis.h00 * yv[i] + basis.h10 * m[i]) + basis.h01 * yv[i + 1]) + basis.h11 * m[i + 1];
        }
        table[q] = round_level(v, job.round_mode);
    }
    __syncthreads();
}

// dense = W as float32, for checking against the CPU decoder: one block takes one page.
__global__ void __launch_bounds__(THREADS) wq_dense_pages(const Job* __restrict__ jobs,
                                                          const long long* __restrict__ prefix,
                                                          int njobs) {
    long long page = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= page)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    long long local = page - prefix[lo];
    int tid = threadIdx.x;

    __shared__ float yv[MAX_KNOTS];
    __shared__ float m[MAX_KNOTS];
    __shared__ float delta[MAX_KNOTS];
    __shared__ float table[MAX_LEVELS];
    __shared__ float gaps[MAX_KNOTS];
    __shared__ float w1[MAX_KNOTS];
    __shared__ float w2[MAX_KNOTS];

    LevelBasis level = read_curve(curve, tid, gaps, w1, w2);
    if (tid < curve.knots) yv[tid] = page_knot(job, curve, local, tid);
    __syncthreads();
    build_table(job, curve, level, gaps, w1, w2, yv, m, delta, table, tid);

    long long e0 = local * job.page_size;
    int n = (int)min((long long)job.page_size, job.numel - e0);
    const unsigned char* packed = job.packed + (local * job.page_size * job.bits) / 8;
    bool groups = whole_groups(job.page_size);
    for (int base = tid * PER_THREAD; base < n; base += THREADS * PER_THREAD) {
        int count = min(PER_THREAD, n - base);
        if (groups && job.bits == 4) {
            unsigned int u = *reinterpret_cast<const unsigned int*>(packed + base / 2);
            for (int j = 0; j < count; ++j) job.dense[e0 + base + j] = table[(u >> (4 * j)) & 15u];
        } else if (groups && job.bits == 6) {
            const unsigned short* s = reinterpret_cast<const unsigned short*>(packed + base * 6 / 8);
            unsigned long long v =
                (unsigned long long)s[0] | ((unsigned long long)s[1] << 16) | ((unsigned long long)s[2] << 32);
            for (int j = 0; j < count; ++j) job.dense[e0 + base + j] = table[(v >> (6 * j)) & 63ull];
        } else {
            for (int j = 0; j < count; ++j) job.dense[e0 + base + j] = table[coordinate(job, e0 + base + j)];
        }
    }
}

// One block reduces a wave with shuffles, whatever the wave size.
__device__ __forceinline__ float wave_sum(float value) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) value += __shfl_down(value, offset);
    return value;
}

// Multiply the row's part of one page, its table ready in shared memory: eight coordinates
// a thread at a step of the whole block, rows that do not line up with eight and other
// widths one element at a time.
__device__ __forceinline__ void multiply_page(const Job& job, const float* table, const unsigned char* packed,
                                              long long page, long long in_page, long long take, long long done,
                                              int tid, float& acc) {
    // The quick paths need a row that lines up with eight elements and a page that starts
    // on a whole group.
    bool quick = (job.cols % PER_THREAD) == 0 && whole_groups(job.page_size);
    for (long long e = in_page + (long long)tid * PER_THREAD; e < in_page + take;
         e += (long long)THREADS * PER_THREAD) {
        int count = (int)min((long long)PER_THREAD, in_page + take - e);
        const float* xv = job.x + done + (e - in_page);
        if (quick && job.bits == 4) {
            unsigned int u = *reinterpret_cast<const unsigned int*>(packed + e / 2);
            for (int j = 0; j < count; ++j) acc += table[(u >> (4 * j)) & 15u] * xv[j];
        } else if (quick && job.bits == 6) {
            const unsigned short* s = reinterpret_cast<const unsigned short*>(packed + e * 6 / 8);
            unsigned long long v =
                (unsigned long long)s[0] | ((unsigned long long)s[1] << 16) | ((unsigned long long)s[2] << 32);
            for (int j = 0; j < count; ++j) acc += table[(v >> (6 * j)) & 63ull] * xv[j];
        } else {
            for (int j = 0; j < count; ++j) acc += table[coordinate(job, page * job.page_size + e + j)] * xv[j];
        }
    }
}

// y = W x with no atomic operations: one block takes one row of W and walks its pages,
// rebuilding the level table at each page boundary.
__global__ void __launch_bounds__(THREADS) wq_rows(const Job* __restrict__ jobs,
                                                   const long long* __restrict__ prefix, int njobs) {
    long long index = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= index)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    long long row = index - prefix[lo];
    long long page_size = job.page_size;
    long long start = row * job.cols;
    long long page = start / page_size;
    long long in_page = start - page * page_size;
    long long done = 0;
    int tid = threadIdx.x;
    float acc = 0.0f;

    __shared__ float yv[MAX_KNOTS];
    __shared__ float m[MAX_KNOTS];
    __shared__ float delta[MAX_KNOTS];
    __shared__ float table[MAX_LEVELS];
    __shared__ float partial[THREADS / 32];
    __shared__ float gaps[MAX_KNOTS];
    __shared__ float w1[MAX_KNOTS];
    __shared__ float w2[MAX_KNOTS];

    LevelBasis level = read_curve(curve, tid, gaps, w1, w2);
    __syncthreads();

    while (done < job.cols) {
        // The part of this page that belongs to the row.
        long long take = min(page_size - in_page, job.cols - done);
        const unsigned char* packed = job.packed + (page * page_size * job.bits) / 8;
        if (tid < curve.knots) yv[tid] = page_knot(job, curve, page, tid);
        __syncthreads();
        build_table(job, curve, level, gaps, w1, w2, yv, m, delta, table, tid);
        multiply_page(job, table, packed, page, in_page, take, done, tid, acc);
        done += take;
        page += 1;
        in_page = 0;
        __syncthreads();  // the next page overwrites the table
    }

    float wave = wave_sum(acc);
    if ((tid & (warpSize - 1)) == 0) partial[tid / warpSize] = wave;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < THREADS / warpSize; ++w) total += partial[w];
        job.y[row] = total;
    }
}

// The row's part of one page for every input of the batch, its table ready in shared memory:
// the eight weights a thread's coordinates give once, then their products with each input's
// eight values, added in the generic kernel's order into that input's sum. An input's eight
// values are read as two words of four when they line up, which the host's buffers make so
// wherever the tensor's columns are a multiple of four; a row's last values may be read past
// its end, and the buffers keep sixteen spare bytes there, which are never multiplied.
template <int COLUMNS>
__device__ __forceinline__ void multiply_page_batch(const Job& job, const float* table,
                                                    const unsigned char* packed, long long page,
                                                    long long in_page, long long take, long long done,
                                                    int tid, int m0, int count, float (&acc)[COLUMNS]) {
    bool quick = (job.cols % PER_THREAD) == 0 && whole_groups(job.page_size);
    for (long long e = in_page + (long long)tid * PER_THREAD; e < in_page + take;
         e += (long long)THREADS * PER_THREAD) {
        int n = (int)min((long long)PER_THREAD, in_page + take - e);
        float t[PER_THREAD] = {};
        if (quick && job.bits == 4) {
            unsigned int u = *reinterpret_cast<const unsigned int*>(packed + e / 2);
            for (int j = 0; j < n; ++j) t[j] = table[(u >> (4 * j)) & 15u];
        } else if (quick && job.bits == 6) {
            const unsigned short* s = reinterpret_cast<const unsigned short*>(packed + e * 6 / 8);
            unsigned long long v =
                (unsigned long long)s[0] | ((unsigned long long)s[1] << 16) | ((unsigned long long)s[2] << 32);
            for (int j = 0; j < n; ++j) t[j] = table[(v >> (6 * j)) & 63ull];
        } else {
            for (int j = 0; j < n; ++j) t[j] = table[coordinate(job, page * job.page_size + e + j)];
        }
        // The tile's inputs, their eight values each, loaded before any product. The tile's
        // last input stands for the spare columns of a short tile: their sums are made and
        // never written, and the loops stay ones the compiler unrolls whole.
        long long at = done + (e - in_page);
        bool words = (at & 3) == 0 && (job.cols & 3) == 0;
        int last = count - 1;
        float v[COLUMNS][PER_THREAD];
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
            const float* xv = job.x + (long long)(m0 + min(c, last)) * job.cols + at;
            if (words) {
                const float4* x4 = reinterpret_cast<const float4*>(xv);
                float4 a = x4[0];
                float4 b = x4[1];
                v[c][0] = a.x;
                v[c][1] = a.y;
                v[c][2] = a.z;
                v[c][3] = a.w;
                v[c][4] = b.x;
                v[c][5] = b.y;
                v[c][6] = b.z;
                v[c][7] = b.w;
            } else {
#pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) v[c][j] = j < n ? xv[j] : 0.0f;
            }
        }
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c)
#pragma unroll
            for (int j = 0; j < PER_THREAD; ++j)
                if (j < n) acc[c] += t[j] * v[c][j];
    }
}

// y = W x for `columns` inputs of each tensor at once, whatever its pages: the generic kernel's
// row, walked once for every tile of COLUMNS inputs the block takes. `x` holds the inputs end
// to end and `y` the outputs, an input's `stride` values apart. Every input's sum is the
// generic kernel's thread by thread and wave by wave, so an input's product is the same bits
// as alone.
template <int COLUMNS>
__global__ void __launch_bounds__(THREADS) wq_rows_batch(const Job* __restrict__ jobs,
                                                         const long long* __restrict__ prefix, int njobs,
                                                         int columns, int tile_block, long long stride) {
    long long index = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= index)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    long long row = index - prefix[lo];
    long long page_size = job.page_size;
    int tid = threadIdx.x;
    float acc[COLUMNS];

    __shared__ float yv[MAX_KNOTS];
    __shared__ float m[MAX_KNOTS];
    __shared__ float delta[MAX_KNOTS];
    __shared__ float table[MAX_LEVELS];
    __shared__ float partial[COLUMNS][THREADS / 32];
    __shared__ float gaps[MAX_KNOTS];
    __shared__ float w1[MAX_KNOTS];
    __shared__ float w2[MAX_KNOTS];

    LevelBasis level = read_curve(curve, tid, gaps, w1, w2);
    __syncthreads();

    // The tiles of COLUMNS inputs this block takes: those from the one its grid index names,
    // `tile_block` of them, to the last of the batch's. The last tile has fewer inputs in a
    // batch that is not a whole number of them.
    int tiles = (columns + COLUMNS - 1) / COLUMNS;
    int first_tile = blockIdx.y * tile_block;
    int last_tile = min(tiles, first_tile + tile_block);
    for (int tile = first_tile; tile < last_tile; ++tile) {
        int m0 = tile * COLUMNS;
        int count = min(COLUMNS, columns - m0);
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) acc[c] = 0.0f;
        long long page = row * job.cols / page_size;
        long long in_page = row * job.cols - page * page_size;
        long long done = 0;
        while (done < job.cols) {
            long long take = min(page_size - in_page, job.cols - done);
            const unsigned char* packed = job.packed + (page * page_size * job.bits) / 8;
            if (tid < curve.knots) yv[tid] = page_knot(job, curve, page, tid);
            __syncthreads();
            build_table(job, curve, level, gaps, w1, w2, yv, m, delta, table, tid);
            multiply_page_batch<COLUMNS>(job, table, packed, page, in_page, take, done, tid, m0, count, acc);
            done += take;
            page += 1;
            in_page = 0;
            __syncthreads();  // the next page overwrites the table
        }
        // Each input's sums reduced as the generic kernel reduces its one.
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
            if (c < count) {
                float wave = wave_sum(acc[c]);
                if ((tid & (warpSize - 1)) == 0) partial[c][tid / warpSize] = wave;
            }
        }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int c = 0; c < COLUMNS; ++c) {
                if (c < count) job.y[(long long)(m0 + c) * stride + row] = partial[c][0] + partial[c][1];
            }
        }
        // The next tile overwrites the partial sums after a barrier every thread has passed
        // once thread 0, which reads them, has come to the first page's.
    }
}

// What a thread needs of the curve to build its knot's part of any page's table: the gap
// after its knot, the weights of the tangent there, and the basis of the two levels it takes.
struct GroupConstants {
    float gap;
    float weight1;
    float weight2;
    float basis[2][4];
    int interval[2];
};

__device__ __forceinline__ GroupConstants read_group_constants(const Curve& curve, int knot) {
    GroupConstants c{};
    c.gap = knot < GROUP - 1 ? curve.gaps[knot] : 0.0f;
    if (knot > 0 && knot < GROUP - 1) {
        c.weight1 = curve.w1[knot - 1];
        c.weight2 = curve.w2[knot - 1];
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const float* b = curve.basis + 4 * (2 * knot + q);
        c.basis[q][0] = b[0];
        c.basis[q][1] = b[1];
        c.basis[q][2] = b[2];
        c.basis[q][3] = b[3];
        c.interval[q] = curve.interval[2 * knot + q];
    }
    return c;
}

// The slope at one knot of a page, from the eight knot values a group of eight lanes hold,
// one a lane: the secants and gaps it lacks come from its neighbours. The expressions are the
// generic kernel's tangents, in its order, so the value is the same bits. Every exchange is a
// statement of its own in code all eight lanes run: a shuffle only reaches the lanes that
// take part in it, so one inside a condition reads stale values.
__device__ __forceinline__ float knot_slope(float y, int knot, float gap, float weight1, float weight2) {
    float y_after = __shfl_down(y, 1, GROUP);
    float delta = knot < GROUP - 1 ? (y_after - y) / gap : 0.0f;
    float delta_before = __shfl_up(delta, 1, GROUP);
    float delta_after = __shfl_down(delta, 1, GROUP);
    float delta_before2 = __shfl_up(delta, 2, GROUP);
    float gap_after = __shfl_down(gap, 1, GROUP);
    float gap_before = __shfl_up(gap, 1, GROUP);
    float gap_before2 = __shfl_up(gap, 2, GROUP);
    float m = 0.0f;
    if (knot == 0) {
        m = endpoint_rule(gap, gap_after, delta, delta_after);
    } else if (knot == GROUP - 1) {
        m = endpoint_rule(gap_before, gap_before2, delta_before, delta_before2);
    } else if (delta_before * delta > 0.0f) {
        m = (weight1 + weight2) / (weight1 / delta_before + weight2 / delta);
    }
    return m;
}

// The sixteen levels of one page from its eight knot values, built by a group of eight
// threads that each hold one knot's value: each takes the slope at its knot and computes two
// levels into `out`, the knot values and slopes of its levels' intervals by shuffles.
__device__ __forceinline__ void group_table(float y, int knot, int round_mode, const GroupConstants& c, float* out) {
    float m = knot_slope(y, knot, c.gap, c.weight1, c.weight2);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        int lane = GROUP * (threadIdx.x / GROUP) + c.interval[q];
        float yi = __shfl(y, lane);
        float yii = __shfl(y, lane + 1);
        float mi = __shfl(m, lane);
        float mii = __shfl(m, lane + 1);
        float value = ((c.basis[q][0] * yi + c.basis[q][1] * mi) + c.basis[q][2] * yii) + c.basis[q][3] * mii;
        out[2 * knot + q] = round_level(value, round_mode);
    }
}

// The table eight threads build for one page of the first job, written to `out` (sixteen
// floats), for checking. Launched with one block; every thread takes part in the exchanges,
// as in the product kernel, the other groups working on zero knots.
__global__ void __launch_bounds__(THREADS) wq_table8(const Job* __restrict__ jobs, long long page, float* out) {
    __shared__ float table[CHUNK_PAGES][2 * GROUP];
    int tid = threadIdx.x;
    const Job& job = jobs[0];
    const Curve& curve = *job.curve;
    int knot = tid % GROUP;
    float y = 0.0f;
    if (tid < GROUP) y = page_knot(job, curve, page, tid);
    group_table(y, knot, job.round_mode, read_group_constants(curve, knot), table[tid / GROUP]);
    __syncthreads();
    if (tid < 2 * GROUP) out[tid] = table[0][tid];
}

// y = W x for the published 4-bit pages: eight knots, sixteen levels, 512 elements.
// One block takes one row and walks it in chunks of eight pages. The chunk's knots and
// coordinates are loaded first; eight threads a page then build the eight tables together;
// after one barrier every thread multiplies its eight coordinates of each page. Each thread
// adds its products in the generic kernel's order, so the products are the same bits.
__global__ void __launch_bounds__(THREADS) wq_rows8(const Job* __restrict__ jobs,
                                                    const long long* __restrict__ prefix, int njobs) {
    long long index = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= index)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    long long row = index - prefix[lo];
    constexpr long long PAGE = THREADS * PER_THREAD;
    constexpr long long PAGE_BYTES = PAGE / 2;
    long long page = row * job.cols / PAGE;
    long long in_page = row * job.cols - page * PAGE;
    // The generic kernel hands thread t the coordinates that lie its index times eight
    // after the row's start in the row's first page, and at its index times eight in every
    // later page. The same rotation keeps every partial sum in the generic kernel's order.
    int rotation = (int)(in_page / PER_THREAD);
    long long done = 0;
    int tid = threadIdx.x;
    int group = tid / GROUP;
    int knot = tid % GROUP;
    float acc = 0.0f;
    GroupConstants constants = read_group_constants(curve, knot);

    __shared__ float tables[2][CHUNK_PAGES][2 * GROUP];
    __shared__ float partial[THREADS / 32];
    int buffer = 0;

    while (done < job.cols) {
        long long pages = min((long long)CHUNK_PAGES, (job.cols - done + in_page + PAGE - 1) / PAGE);
        // The row's column of the chunk's first page start, negative when the row starts
        // inside that page.
        long long column = done - in_page;

        // The chunk's loads, all issued before any arithmetic: the knots, and each thread's
        // eight coordinates of every page with their input values. A group of eight threads
        // takes one page whole, so the group's lanes that read its knots' records run together.
        float y = 0.0f;
        if (group < pages) y = page_knot(job, curve, page + group, knot);
        unsigned int u[CHUNK_PAGES] = {};
        float xv[CHUNK_PAGES][PER_THREAD] = {};
        int first[CHUNK_PAGES] = {};
        int count[CHUNK_PAGES] = {};
#pragma unroll
        for (int k = 0; k < CHUNK_PAGES; ++k) {
            if (k < pages) {
                int slot = done == 0 && k == 0 ? (tid + rotation) % THREADS : tid;
                const unsigned char* packed = job.packed + (page + k) * PAGE_BYTES;
                u[k] = *reinterpret_cast<const unsigned int*>(packed + slot * (PER_THREAD / 2));
                // The column of the thread's first coordinate, and which of the eight lie in the row.
                long long at = column + k * PAGE + (long long)slot * PER_THREAD;
                long long skip = max(-at, 0LL);
                long long n = min((long long)PER_THREAD, job.cols - at) - skip;
                first[k] = (int)skip;
                count[k] = (int)max(n, 0LL);
                if (count[k] == PER_THREAD) {
                    const float4* x4 = reinterpret_cast<const float4*>(job.x + at);
                    float4 a = x4[0];
                    float4 b = x4[1];
                    xv[k][0] = a.x;
                    xv[k][1] = a.y;
                    xv[k][2] = a.z;
                    xv[k][3] = a.w;
                    xv[k][4] = b.x;
                    xv[k][5] = b.y;
                    xv[k][6] = b.z;
                    xv[k][7] = b.w;
                } else if (count[k] > 0) {
                    const float* x = job.x + at + skip;
#pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j)
                        if (j < count[k]) xv[k][j] = x[j];
                }
            }
        }

        // The tables, one group of eight threads a page.
        group_table(y, knot, job.round_mode, constants, tables[buffer][group]);
        __syncthreads();

        // The product: every thread its eight coordinates of each page. A page that lies whole
        // in the row has its eight table reads issued together and waited for once; read one
        // at a time, each waited for before its product, they were a third of a 27B model's
        // pass. The products are added in the same order either way.
#pragma unroll
        for (int k = 0; k < CHUNK_PAGES; ++k) {
            if (k < pages && first[k] == 0 && count[k] == PER_THREAD) {
                float t[PER_THREAD];
#pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) t[j] = tables[buffer][k][(u[k] >> (4 * j)) & 15u];
#pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) acc += t[j] * xv[k][j];
            } else if (k < pages) {
                const float* table = tables[buffer][k];
#pragma unroll
                for (int j = 0; j < PER_THREAD; ++j) {
                    if (j >= first[k] && j < first[k] + count[k]) {
                        acc += table[(u[k] >> (4 * j)) & 15u] * xv[k][j];
                    }
                }
            }
        }
        done += min(pages * PAGE - in_page, job.cols - done);
        page += pages;
        in_page = 0;
        buffer ^= 1;  // the next chunk's tables go to the other half, so one barrier is enough
    }

    float wave = wave_sum(acc);
    if ((tid & (warpSize - 1)) == 0) partial[tid / warpSize] = wave;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < THREADS / warpSize; ++w) total += partial[w];
        job.y[row] = total;
    }
}

// What a thread needs of the curve for the levels it builds of a page's table: the basis and
// the interval of each.
template <int LEVELS>
struct LevelConstants {
    float basis[LEVELS][4];
    int interval[LEVELS];
};

template <int LEVELS>
__device__ __forceinline__ LevelConstants<LEVELS> read_level_constants(const Curve& curve, int knot) {
    LevelConstants<LEVELS> c{};
#pragma unroll
    for (int q = 0; q < LEVELS; ++q) {
        const float* b = curve.basis + 4 * (LEVELS * knot + q);
        c.basis[q][0] = b[0];
        c.basis[q][1] = b[1];
        c.basis[q][2] = b[2];
        c.basis[q][3] = b[3];
        c.interval[q] = curve.interval[LEVELS * knot + q];
    }
    return c;
}

// One thread's eight packed coordinates of a page of BITS bits: BITS bytes, the first element
// in the least significant bits. They are read as a word and, from five bits, what lies after
// its four bytes: never a byte past the eight elements.
template <int BITS>
__device__ __forceinline__ unsigned int coordinates_low(const unsigned char* c) {
    if constexpr (BITS == 3) {
        return (unsigned int)c[0] | (unsigned int)c[1] << 8 | (unsigned int)c[2] << 16;
    } else {
        return *reinterpret_cast<const unsigned int*>(c);
    }
}

template <int BITS>
__device__ __forceinline__ unsigned int coordinates_high(const unsigned char* c) {
    // `c` is four bytes into the eight elements.
    if constexpr (BITS == 5) {
        return c[0];
    } else if constexpr (BITS == 6) {
        return *reinterpret_cast<const unsigned short*>(c);
    } else {
        return 0u;
    }
}

// Element `j` of those coordinates: its BITS bits. The loop that asks is unrolled, so the
// shift of each copy is a constant.
template <int BITS>
__device__ __forceinline__ unsigned int coordinate_bits(unsigned int low, unsigned int high, int j) {
    constexpr unsigned int MASK = (1u << BITS) - 1u;
    if constexpr (BITS * PER_THREAD <= 32) {
        return (low >> (BITS * j)) & MASK;
    } else {
        // Past four bits an element can straddle the word.
        return (unsigned int)((((unsigned long long)high << 32) | low) >> (BITS * j)) & MASK;
    }
}

// y = W x for runs of rows that fill whole pages, TILE_RUNS of them at a time, for pages of
// BITS bits (3 to 6) on eight knots. A run is STEP rows: one, when the rows are whole pages,
// or two that together are, a row of two and a half pages and the one after it. One block
// takes TILE_RUNS such runs and walks their pages together: a thread keeps its eight columns
// of the input for the whole block, so the input is read once for the eight runs, and eight
// threads a run build that run's table for the page, each thread the levels over its knot's
// share of them. Each level is the generic kernel's expression in the knot values and slopes
// of its interval, which the eight lanes exchange through shared memory: a group is eight
// lanes of one wave, whose stores its loads follow. A page's tables, one barrier, then its
// products for the block's runs, during which the next page's loads are issued, so no page
// waits for its data, the next page's knot value among them: it is turned into a value only
// after the page's products, so that it is not waited for where it is read. The page loop is
// unrolled two pages at a time, which keeps every buffer a constant. Each thread adds its
// products for a row in the generic kernel's order, over the generic kernel's elements, the
// columns 8 * thread + 512 * k of the row, so the products are the same bits. A row that ends
// half a page in shares that page with the next row, which is where a run of two rows pays:
// the generic kernel gives the first row's end there to threads 0 to 31 and the second row's
// start to the same threads, out of the second half's slots, exchanged through shared memory
// on that one page; the second row's pages after it lie half a page back in the input.
// `prefix` counts runs of TILE_RUNS runs, and the host sees that the jobs' rows fill their
// runs and that all the pages are of one width and step.
template <int BITS, int STEP>
__global__ void __launch_bounds__(THREADS) wq_tiles(const Job* __restrict__ jobs,
                                                     const long long* __restrict__ prefix, int njobs) {
    constexpr int LEVELS = 1 << BITS;
    constexpr int SHARE = LEVELS / GROUP;  // the levels a thread builds of a page
    constexpr int WORDS = BITS > 4 ? 2 : 1;  // the words a thread's eight coordinates take
    static_assert(GROUP * SHARE == LEVELS, "eight threads share a page's levels");
    static_assert(STEP == 1 || STEP == 2, "a run is a row, or two rows that fill whole pages");
    long long index = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= index)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    constexpr long long PAGE = THREADS * PER_THREAD;
    constexpr long long PAGE_BYTES = PAGE * BITS / 8;
    // The pages a run fills, whole ones; and for a run of two rows, the one where the first
    // row ends and the second starts: a row is that many pages and half of one.
    const long long pages = STEP * job.cols / PAGE;
    const long long half = job.cols / PAGE;
    long long first = (index - prefix[lo]) * TILE_RUNS;
    int runs = (int)min((long long)TILE_RUNS, job.numel / job.cols / STEP - first);
    int tid = threadIdx.x;
    int group = tid / GROUP;
    int knot = tid % GROUP;
    // This thread's coordinates in every run's page, its columns of the input, and the knot
    // values of the block's runs, a run's pages one after the other.
    unsigned run_bytes = (unsigned)(pages * PAGE_BYTES);
    const unsigned char* packed = job.packed + first * run_bytes + tid * BITS;
    const float4* x4 = reinterpret_cast<const float4*>(job.x);
    const unsigned short* runs_knots = job.knots + first * pages * GROUP;
    // What the page loop carries from one of its pages to the next: a knot value's float16
    // bits, or the fields of the page's record the knot comes out of, read and nothing else
    // — the value is made where the table is built.
    struct KnotIn {
        unsigned bits;
        RecordBits record;
    };
    // The thread's knot on a page of its run, read and nothing else. The page loop reads the
    // next page's right after a page's barrier, with that page's other loads, and first makes
    // a value of it after the page's products. Made where it was read, the load was waited for
    // on the spot, before the page's other loads were issued: read once, a knot value is never
    // cached, and every wave of a block stood a memory latency on every page. A thread of a
    // run the block does not fill, and a page past the run's last, read a knot that exists
    // instead, whose value is never multiplied.
    auto knot_at = [&](long long page) {
        long long run = min((long long)group, (long long)(runs > 0 ? runs - 1 : 0));
        long long at = pages > 0 ? run * pages + min(page, pages - 1) : 0;
        KnotIn in{};
        if (job.records != nullptr) {
            // The records go by the stream's own pages, which the block's runs continue:
            // the run's pages lie one run of rows further on.
            in.record = record_fields(job, at + first * pages, knot);
        } else {
            in.bits = (unsigned)runs_knots[at * GROUP + knot];
        }
        return in;
    };
    auto knot_value_of = [&](const KnotIn& in) {
        if (job.records != nullptr) return record_running_max(record_knot_of(job, in.record, knot));
        unsigned short half = (unsigned short)in.bits;
        return __half2float(*reinterpret_cast<const __half*>(&half));
    };
    // The first page's knot is read before the curve's constants, which lie two loads
    // deep: it arrives under them.
    KnotIn y = knot_at(0);
    float acc[TILE_RUNS][STEP];
    float gap = knot < GROUP - 1 ? curve.gaps[knot] : 0.0f;
    float weight1 = 0.0f;
    float weight2 = 0.0f;
    if (knot > 0 && knot < GROUP - 1) {
        weight1 = curve.w1[knot - 1];
        weight2 = curve.w2[knot - 1];
    }
    LevelConstants<SHARE> share = read_level_constants<SHARE>(curve, knot);

    __shared__ float tables[2][TILE_RUNS][LEVELS];
    __shared__ float partial[TILE_RUNS * STEP][THREADS / 32];
    __shared__ float seen_y[THREADS / GROUP][GROUP];
    __shared__ float seen_m[THREADS / GROUP][GROUP];
    // The coordinates of the page two rows share, each thread's for the thread 32 over.
    __shared__ unsigned int exchanged[STEP == 2 ? WORDS : 1][STEP == 2 ? TILE_RUNS : 1][THREADS];
    // The second row's first columns, which on the page two rows share the threads of the
    // first half multiply.
    float head[STEP == 2 ? PER_THREAD : 1];
#pragma unroll
    for (int r = 0; r < TILE_RUNS; ++r)
#pragma unroll
        for (int s = 0; s < STEP; ++s) acc[r][s] = 0.0f;

    auto table_of = [&](float y, float* out) {
        float m = knot_slope(y, knot, gap, weight1, weight2);
        seen_y[group][knot] = y;
        seen_m[group][knot] = m;
#pragma unroll
        for (int q = 0; q < SHARE; ++q) {
            int i = share.interval[q];
            float value = ((share.basis[q][0] * seen_y[group][i] + share.basis[q][1] * seen_m[group][i]) +
                           share.basis[q][2] * seen_y[group][i + 1]) +
                          share.basis[q][3] * seen_m[group][i + 1];
            out[SHARE * knot + q] = round_level(value, job.round_mode);
        }
    };
    // One thread's eight packed coordinates of a page of every run, and its eight columns of
    // the input on it. For a run of two rows a thread's columns are the first row's up to the
    // page the rows share and the second row's from half a page into it, and on that page the
    // threads of the first half also read the second row's first columns.
    auto issue = [&](long long page, float (&xv)[PER_THREAD], unsigned int (&low)[TILE_RUNS],
                     unsigned int (&high)[TILE_RUNS]) {
        // The second row's columns: half a page after the start of the page after the shared one.
        const long long at =
            STEP == 2 && page > half ? (page - half) * PAGE - PAGE / 2 + tid * PER_THREAD
                                    : page * PAGE + tid * PER_THREAD;
        if (STEP == 1 || page != half || tid < THREADS / 2) {
            float4 a = x4[at / 4];
            float4 b = x4[at / 4 + 1];
            xv[0] = a.x;
            xv[1] = a.y;
            xv[2] = a.z;
            xv[3] = a.w;
            xv[4] = b.x;
            xv[5] = b.y;
            xv[6] = b.z;
            xv[7] = b.w;
        }
        if constexpr (STEP == 2) {
            if (page == half && tid < THREADS / 2) {
                float4 a = x4[tid * PER_THREAD / 4];
                float4 b = x4[tid * PER_THREAD / 4 + 1];
                head[0] = a.x;
                head[1] = a.y;
                head[2] = a.z;
                head[3] = a.w;
                head[4] = b.x;
                head[5] = b.y;
                head[6] = b.z;
                head[7] = b.w;
            }
        }
        const unsigned char* coordinates = packed + page * PAGE_BYTES;
#pragma unroll
        for (int r = 0; r < TILE_RUNS; ++r) {
            if (r < runs) {
                const unsigned char* c = coordinates + r * run_bytes;
                low[r] = coordinates_low<BITS>(c);
                if constexpr (BITS > 4) high[r] = coordinates_high<BITS>(c + 4);
            }
        }
    };
    // One page: the block's tables for it, then, past the barrier, the next page's knot
    // and loads, then its products for the block's runs, under which the knot arrives.
    // Takes what the page's knot was read as and returns the same of the knot after it.
    auto page_of = [&](long long page, float (&table)[TILE_RUNS][LEVELS], const KnotIn& y_in,
                       float (&xv)[PER_THREAD], unsigned int (&low)[TILE_RUNS],
                       unsigned int (&high)[TILE_RUNS], float (&x_next)[PER_THREAD],
                       unsigned int (&low_next)[TILE_RUNS], unsigned int (&high_next)[TILE_RUNS]) {
        if constexpr (STEP == 2) {
            // On the page the rows share, the second row's start lies in the second half's
            // slots, which the first half's threads multiply.
            if (page == half) {
#pragma unroll
                for (int r = 0; r < TILE_RUNS; ++r) {
                    if (r < runs) {
                        exchanged[0][r][tid] = low[r];
                        if constexpr (BITS > 4) exchanged[1][r][tid] = high[r];
                    }
                }
            }
        }
        table_of(knot_value_of(y_in), table[group]);
        __syncthreads();
        KnotIn next = knot_at(page + 1);
        if (page + 1 < pages) issue(page + 1, x_next, low_next, high_next);
        // The first row of a run takes a thread's own slots on every page up to the shared
        // one, where only the first half of the block holds elements of it.
        if (STEP == 1 || page < half || (page == half && tid < THREADS / 2)) {
#pragma unroll
            for (int r = 0; r < TILE_RUNS; ++r) {
                if (r < runs) {
                    float t[PER_THREAD];
#pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j)
                        t[j] = table[r][coordinate_bits<BITS>(low[r], high[r], j)];
#pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j) acc[r][0] += t[j] * xv[j];
                }
            }
        }
        if constexpr (STEP == 2) {
            // The second row takes the pages after the shared one, a thread's own slots, and
            // on that page the second half's slots, all by the first half of the block.
            auto second = [&]() {
#pragma unroll
                for (int r = 0; r < TILE_RUNS; ++r) {
                    if (r < runs) {
                        unsigned int cl = low[r];
                        unsigned int ch = high[r];
                        if (page == half) {
                            cl = exchanged[0][r][tid + THREADS / 2];
                            if constexpr (BITS > 4) ch = exchanged[1][r][tid + THREADS / 2];
                        }
                        float t[PER_THREAD];
#pragma unroll
                        for (int j = 0; j < PER_THREAD; ++j)
                            t[j] = table[r][coordinate_bits<BITS>(cl, ch, j)];
#pragma unroll
                        for (int j = 0; j < PER_THREAD; ++j) acc[r][1] += t[j] * xv[j];
                    }
                }
            };
            if (page > half || (page == half && tid < THREADS / 2)) {
                if (page == half) {
                    // The second row's first columns stand in for the first row's last.
#pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j) xv[j] = head[j];
                }
                second();
            }
        }
        return next;
    };

    float xv[2][PER_THREAD];
    unsigned int low[2][TILE_RUNS];
    unsigned int high[2][TILE_RUNS];
    if (pages > 0) issue(0, xv[0], low[0], high[0]);
    for (long long page = 0; page + 1 < pages; page += 2) {
        KnotIn y_next = page_of(page, tables[0], y, xv[0], low[0], high[0], xv[1], low[1], high[1]);
        y = page_of(page + 1, tables[1], y_next, xv[1], low[1], high[1], xv[0], low[0], high[0]);
    }
    if (pages & 1) {
        page_of(pages - 1, tables[0], y, xv[0], low[0], high[0], xv[1], low[1], high[1]);
    }

#pragma unroll
    for (int r = 0; r < TILE_RUNS; ++r) {
        if (r < runs) {
#pragma unroll
            for (int s = 0; s < STEP; ++s) {
                float wave = wave_sum(acc[r][s]);
                if ((tid & (warpSize - 1)) == 0) partial[r * STEP + s][tid / warpSize] = wave;
            }
        }
    }
    __syncthreads();
    if (tid < TILE_RUNS * STEP && tid / STEP < runs)
        job.y[(first + tid / STEP) * STEP + tid % STEP] = partial[tid][0] + partial[tid][1];
}

// Launches it for the jobs' length of run. 0, or an error when there is no such kernel.
template <int BITS>
static int launch_tiles(const Job* jobs, const long long* prefix, int njobs, dim3 grid, dim3 block) {
    switch (jobs[0].row_step) {
        case 1:
            wq_tiles<BITS, 1><<<grid, block, 0, 0>>>(jobs, prefix, njobs);
            return 0;
        case 2:
            wq_tiles<BITS, 2><<<grid, block, 0, 0>>>(jobs, prefix, njobs);
            return 0;
        default:
            return (int)hipErrorInvalidValue;
    }
}

// y = W x for `columns` inputs of each tensor at once, for the runs the kernel above takes: a
// row, when the rows are whole pages, or two that fill whole pages, a row of an odd number of
// pages and a half and the one after it. A block takes its TILE_RUNS runs and walks their
// pages together, and the sixty-four threads build the tables as in that kernel. The products
// differ: a thread keeps a sum for every run and every one of COLUMNS inputs, and they are the
// sums of the row each run is on. It reads each input's eight columns of a page once, before
// the tables, so that they are in flight while the tables are built, and decodes a run's eight
// coordinates once for every input, a run at a time. A thread adds an input's products in that
// kernel's order over its elements, and an input's sums are reduced wave by wave as there, so
// an input's product is the same bits as alone. On the page two rows of a run share, the first
// row's sums go out and the same sixty-four then serve the second row, which begins there in
// the second half's slots, taken by the first half of the block as in that kernel.
//
// A block takes whole tiles of COLUMNS inputs, by the grid's second index, and the tables are
// built again for every tile. `x` holds the inputs end to end and `y` the outputs, an input's
// `stride` values apart.
template <int BITS, int STEP>
__global__ void __launch_bounds__(BATCH_THREADS) wq_tiles_batch(const Job* __restrict__ jobs,
                                                                const long long* __restrict__ prefix,
                                                                int njobs, int columns, int tile_block,
                                                                long long stride) {
    constexpr int LEVELS = 1 << BITS;
    constexpr int SHARE = LEVELS / GROUP;  // the levels a thread builds of a page
    constexpr int WORDS = BITS > 4 ? 2 : 1;  // the words a thread's eight coordinates take
    static_assert(GROUP * SHARE == LEVELS, "eight threads share a page's levels");
    static_assert(STEP == 1 || STEP == 2, "a run is a row, or two rows that fill whole pages");
    long long index = (long long)blockIdx.x;
    int lo = 0;
    int hi = njobs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= index)
            lo = mid;
        else
            hi = mid - 1;
    }
    const Job job = jobs[lo];
    const Curve curve = *job.curve;
    constexpr long long PAGE = THREADS * PER_THREAD;
    constexpr long long PAGE_BYTES = PAGE * BITS / 8;
    // The pages a run fills; and for a run of two rows, the one where the first row ends and
    // the second starts: a row is that many pages and half of one.
    const long long pages = STEP * job.cols / PAGE;
    const long long half = job.cols / PAGE;
    long long first = (index - prefix[lo]) * TILE_RUNS;
    int runs = (int)min((long long)TILE_RUNS, job.numel / job.cols / STEP - first);
    int tid = threadIdx.x;
    int group = tid / GROUP;
    int knot = tid % GROUP;
    float acc[TILE_RUNS][COLUMNS];
    float gap = knot < GROUP - 1 ? curve.gaps[knot] : 0.0f;
    float weight1 = 0.0f;
    float weight2 = 0.0f;
    if (knot > 0 && knot < GROUP - 1) {
        weight1 = curve.w1[knot - 1];
        weight2 = curve.w2[knot - 1];
    }
    LevelConstants<SHARE> share = read_level_constants<SHARE>(curve, knot);

    // This thread's coordinates in every run's page, and the knot values of its pages.
    unsigned run_bytes = (unsigned)(pages * PAGE_BYTES);
    const unsigned char* packed = job.packed + first * run_bytes + tid * BITS;
    const float4* x4 = reinterpret_cast<const float4*>(job.x);
    // The knot values of the block's runs, a run's pages one after the other.
    const unsigned short* runs_knots = job.knots + first * pages * GROUP;
    const long long stride4 = job.cols / 4;
    // What the page loop carries from one of its pages to the next: a knot value's float16
    // bits, or the fields of the page's record the knot comes out of, read and nothing else
    // — the value is made where the table is built.
    struct KnotIn {
        unsigned bits;
        RecordBits record;
    };
    // The thread's knot on a page of its run, read as the kernel for one input reads it:
    // right after a page's barrier, with the page's coordinates, and first made a value of
    // after the page's products, so that the load is not waited for where it is read. A
    // thread of a run the block does not fill, and a page past the run's last, read a knot
    // that exists instead, whose value is never multiplied.
    auto knot_at = [&](long long page) {
        long long run = min((long long)group, (long long)(runs > 0 ? runs - 1 : 0));
        long long at = pages > 0 ? run * pages + min(page, pages - 1) : 0;
        KnotIn in{};
        if (job.records != nullptr) {
            // The records go by the stream's own pages, which the block's runs continue:
            // the run's pages lie one run of rows further on.
            in.record = record_fields(job, at + first * pages, knot);
        } else {
            in.bits = (unsigned)runs_knots[at * GROUP + knot];
        }
        return in;
    };
    auto knot_value_of = [&](const KnotIn& in) {
        if (job.records != nullptr) return record_running_max(record_knot_of(job, in.record, knot));
        unsigned short half = (unsigned short)in.bits;
        return __half2float(*reinterpret_cast<const __half*>(&half));
    };

    __shared__ float tables[2][TILE_RUNS][LEVELS];
    __shared__ float partial[TILE_RUNS][COLUMNS][2];
    __shared__ float seen_y[CHUNK_PAGES][GROUP];
    __shared__ float seen_m[CHUNK_PAGES][GROUP];
    // The coordinates of the page two rows share, each thread's for the thread 32 over.
    __shared__ unsigned int exchanged[STEP == 2 ? WORDS : 1][STEP == 2 ? TILE_RUNS : 1][THREADS];

    auto table_of = [&](float y, float* out) {
        float m = knot_slope(y, knot, gap, weight1, weight2);
        seen_y[group][knot] = y;
        seen_m[group][knot] = m;
#pragma unroll
        for (int q = 0; q < SHARE; ++q) {
            int i = share.interval[q];
            float value = ((share.basis[q][0] * seen_y[group][i] + share.basis[q][1] * seen_m[group][i]) +
                           share.basis[q][2] * seen_y[group][i + 1]) +
                          share.basis[q][3] * seen_m[group][i + 1];
            out[SHARE * knot + q] = round_level(value, job.round_mode);
        }
    };
    // One thread's eight packed coordinates of a page, in each of the runs.
    auto issue = [&](long long page, unsigned int (&low)[TILE_RUNS], unsigned int (&high)[TILE_RUNS]) {
        const unsigned char* coordinates = packed + page * PAGE_BYTES;
#pragma unroll
        for (int r = 0; r < TILE_RUNS; ++r) {
            if (r < runs) {
                const unsigned char* c = coordinates + r * run_bytes;
                low[r] = coordinates_low<BITS>(c);
                if constexpr (BITS > 4) high[r] = coordinates_high<BITS>(c + 4);
            }
        }
    };
    // The tile's inputs whose columns start at `at` of a row: this thread's eight columns,
    // loaded before any product. The last input stands for the spare columns of a short tile:
    // their sums are made and never written, and the loops stay ones the compiler unrolls whole.
    auto load = [&](long long at, int m0, int count, float (&v)[COLUMNS][PER_THREAD]) {
        int last = count - 1;
        const float4* column = x4 + at / 4;
#pragma unroll
        for (int c = 0; c < COLUMNS; ++c) {
            float4 a = column[(long long)(m0 + min(c, last)) * stride4];
            float4 b = column[(long long)(m0 + min(c, last)) * stride4 + 1];
            v[c][0] = a.x;
            v[c][1] = a.y;
            v[c][2] = a.z;
            v[c][3] = a.w;
            v[c][4] = b.x;
            v[c][5] = b.y;
            v[c][6] = b.z;
            v[c][7] = b.w;
        }
    };
    // The products of the thread's runs with the inputs in `v`, a run at a time: a run's eight
    // weights once, then their products with every input's values, added in the kernel above's
    // order. The weights are the thread's own coordinates', or on the page two rows share,
    // for the second row, the thread 32 over's, which hold that row's start.
    auto products = [&](const float (&table)[TILE_RUNS][LEVELS], const unsigned int (&low)[TILE_RUNS],
                        const unsigned int (&high)[TILE_RUNS], const float (&v)[COLUMNS][PER_THREAD],
                        bool second_row) {
#pragma unroll
        for (int r = 0; r < TILE_RUNS; ++r) {
            if (r < runs) {
                unsigned int cl = low[r];
                unsigned int ch = high[r];
                if constexpr (STEP == 2) {
                    // The second row's start lies in the second half's slots.
                    if (second_row) {
                        cl = exchanged[0][r][tid + THREADS / 2];
                        if constexpr (BITS > 4) ch = exchanged[1][r][tid + THREADS / 2];
                    }
                }
                float t[PER_THREAD];
#pragma unroll
                for (int j = 0; j < PER_THREAD; ++j)
                    t[j] = table[r][coordinate_bits<BITS>(cl, ch, j)];
#pragma unroll
                for (int c = 0; c < COLUMNS; ++c)
#pragma unroll
                    for (int j = 0; j < PER_THREAD; ++j) acc[r][c] += t[j] * v[c][j];
            }
        }
    };
    // The sums of the runs' row `row`, reduced as the kernel above reduces its one, the two
    // waves being the two halves of the block, and written for each input of the tile.
    auto flush = [&](int row, int m0, int count) {
#pragma unroll
        for (int r = 0; r < TILE_RUNS; ++r) {
            if (r < runs) {
#pragma unroll
                for (int c = 0; c < COLUMNS; ++c) {
                    if (c < count) {
                        float wave = wave_sum(acc[r][c]);
                        if ((tid & (warpSize - 1)) == 0) partial[r][c][tid / warpSize] = wave;
                    }
                }
            }
        }
        __syncthreads();
        if (tid < runs) {
#pragma unroll
            for (int c = 0; c < COLUMNS; ++c) {
                if (c < count) {
                    job.y[(long long)(m0 + c) * stride + (first + tid) * STEP + row] =
                        partial[tid][c][0] + partial[tid][c][1];
                }
            }
        }
    };
    // One page: the inputs loaded first, then the block's tables, with the inputs in flight,
    // then the products for the rows the thread's own slots serve on it, while the next page's
    // knot and coordinates are issued. Takes what the page's knot was read as and returns the
    // same of the knot after it.
    auto page_of = [&](long long page, float (&table)[TILE_RUNS][LEVELS], const KnotIn& y_in,
                       unsigned int (&low)[TILE_RUNS], unsigned int (&high)[TILE_RUNS],
                       unsigned int (&low_next)[TILE_RUNS], unsigned int (&high_next)[TILE_RUNS],
                       int m0, int count, float (&v)[COLUMNS][PER_THREAD]) {
        // The column of the thread's first element on the page, in the row its own slots
        // serve: a run of two rows turns back half a page after the page the rows share, and
        // on that page only the first half of the block holds the first row's elements.
        const long long at =
            STEP == 2 && page > half ? (page - half) * PAGE - PAGE / 2 + tid * PER_THREAD
                                    : page * PAGE + tid * PER_THREAD;
        bool own = STEP == 1 || page != half || tid < THREADS / 2;
        if (own) load(at, m0, count, v);
        if constexpr (STEP == 2) {
            // The second row's start lies in the second half's slots, which the first half's
            // threads multiply: every thread's coordinates are kept for the thread 32 over.
            if (page == half) {
#pragma unroll
                for (int r = 0; r < TILE_RUNS; ++r) {
                    if (r < runs) {
                        exchanged[0][r][tid] = low[r];
                        if constexpr (BITS > 4) exchanged[1][r][tid] = high[r];
                    }
                }
            }
        }
        table_of(knot_value_of(y_in), table[group]);
        __syncthreads();
        KnotIn next = knot_at(page + 1);
        if (page + 1 < pages) issue(page + 1, low_next, high_next);
        if (own) products(table, low, high, v, false);
        if constexpr (STEP == 2) {
            // The first row of every run is whole with this page: its sums go out, and the
            // same sixty-four begin the second row's, with that row's first columns in place
            // of the inputs just used.
            if (page == half) {
                flush(0, m0, count);
#pragma unroll
                for (int r = 0; r < TILE_RUNS; ++r)
#pragma unroll
                    for (int c = 0; c < COLUMNS; ++c) acc[r][c] = 0.0f;
                if (tid < THREADS / 2) {
                    load(tid * PER_THREAD, m0, count, v);
                    products(table, low, high, v, true);
                }
            }
        }
        return next;
    };

    float v[COLUMNS][PER_THREAD];
    unsigned int low[2][TILE_RUNS];
    unsigned int high[2][TILE_RUNS];
    // The tiles of COLUMNS inputs this block takes, as the generic kernel's block takes them.
    int tiles = (columns + COLUMNS - 1) / COLUMNS;
    int first_tile = blockIdx.y * tile_block;
    int last_tile = min(tiles, first_tile + tile_block);
    for (int tile = first_tile; tile < last_tile; ++tile) {
        int m0 = tile * COLUMNS;
        int count = min(COLUMNS, columns - m0);
#pragma unroll
        for (int r = 0; r < TILE_RUNS; ++r)
#pragma unroll
            for (int c = 0; c < COLUMNS; ++c) acc[r][c] = 0.0f;
        issue(0, low[0], high[0]);
        KnotIn y = knot_at(0);

        for (long long page = 0; page + 1 < pages; page += 2) {
            KnotIn y_next = page_of(page, tables[0], y, low[0], high[0], low[1], high[1], m0, count, v);
            y = page_of(page + 1, tables[1], y_next, low[1], high[1], low[0], high[0], m0, count, v);
        }
        if (pages & 1) {
            page_of(pages - 1, tables[0], y, low[0], high[0], low[1], high[1], m0, count, v);
        }

        flush(STEP - 1, m0, count);
        // A tile of more inputs then walks the pages again from the first. That is in order:
        // every thread has passed the barrier above, past the last page's tables and sums.
    }
}

// Launches the batch's kernel for runs of the jobs' length. 0, or an error when there is no
// such kernel.
template <int BITS>
static int launch_tiles_batch(const Job* jobs, const long long* prefix, int njobs, dim3 grid,
                              int columns, int tile_block, long long stride) {
    switch (jobs[0].row_step) {
        case 1:
            wq_tiles_batch<BITS, 1><<<grid, dim3(BATCH_THREADS), 0, 0>>>(jobs, prefix, njobs, columns, tile_block,
                                                                         stride);
            return 0;
        case 2:
            wq_tiles_batch<BITS, 2><<<grid, dim3(BATCH_THREADS), 0, 0>>>(jobs, prefix, njobs, columns, tile_block,
                                                                         stride);
            return 0;
        default:
            return (int)hipErrorInvalidValue;
    }
}

extern "C" {

int wq_init(char* name, int capacity, int* compute_units, int* wave_size) {
    hipError_t e = hipInit(0);
    if (e != hipSuccess) return (int)e;
    e = hipSetDevice(0);
    if (e != hipSuccess) return (int)e;
    hipDeviceProp_t prop{};
    e = hipGetDeviceProperties(&prop, 0);
    if (e != hipSuccess) return (int)e;
    snprintf(name, capacity, "%s (%s)", prop.name, prop.gcnArchName);
    *compute_units = prop.multiProcessorCount;
    *wave_size = prop.warpSize;
    return 0;
}

// Pin host memory and map it for the device, which then reads it where it lies. Returns 0
// when mapped in place, a hip error code otherwise.
int wq_register(void* host, size_t bytes) {
    return (int)hipHostRegister(host, bytes, hipHostRegisterMapped | hipHostRegisterReadOnly);
}

int wq_unregister(void* host) { return (int)hipHostUnregister(host); }

int wq_device_pointer(void* host, void** dev) {
    return (int)hipHostGetDevicePointer((void**)dev, host, 0);
}

// Host memory the device reads and writes in place.
int wq_alloc_shared(size_t bytes, void** host, void** dev) {
    void* h = nullptr;
    hipError_t e = hipHostMalloc(&h, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (e != hipSuccess) return (int)e;
    void* d = nullptr;
    e = hipHostGetDevicePointer(&d, h, 0);
    if (e != hipSuccess) return (int)e;
    *host = h;
    *dev = d;
    return 0;
}

int wq_free(void* p) { return (int)hipHostFree(p); }

int wq_alloc_device(size_t bytes, void** dev) {
    void* d = nullptr;
    hipError_t e = hipMalloc(&d, bytes);
    if (e != hipSuccess) return (int)e;
    *dev = d;
    return 0;
}

int wq_free_device(void* p) { return (int)hipFree(p); }

int wq_download(void* host, const void* dev, size_t bytes) {
    return (int)hipMemcpy(host, dev, bytes, hipMemcpyDeviceToHost);
}

// Host memory copied into the device's own, the other way from wq_download.
int wq_upload(void* dev, const void* host, size_t bytes) {
    return (int)hipMemcpy(dev, host, bytes, hipMemcpyHostToDevice);
}

// The same left to the stream, in order before what is launched on it after; `host` is
// pinned, and nothing writes it again until the stream has passed the copy.
int wq_upload_async(void* dev, const void* host, size_t bytes) {
    return (int)hipMemcpyAsync(dev, host, bytes, hipMemcpyHostToDevice, 0);
}

// The compute units wq_init counted, as HIP counts them; 0 before it.
int wq_compute_units() {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return 0;
    return prop.multiProcessorCount;
}

// The product and the dense decode, as the jobs at `jobs` say. Mode 0 is the generic
// product, one block a row over `blocks` rows; mode 1 the dense decode of the jobs' pages,
// one block a page over `blocks` pages; mode 2 the product for the published pages, one
// block a row; mode 3 that for runs of rows that fill whole pages, one block a run of TILE_RUNS
// runs, for pages of 3 to 6 bits. `prefix` holds the block count before each job.
int wq_run(const Job* jobs, const long long* prefix, int njobs, long long blocks, int mode) {
    if (blocks <= 0) return 0;
    dim3 grid((unsigned int)blocks), block(THREADS);
    switch (mode) {
        case 1:
            wq_dense_pages<<<grid, block, 0, 0>>>(jobs, prefix, njobs);
            break;
        case 2:
            wq_rows8<<<grid, block, 0, 0>>>(jobs, prefix, njobs);
            break;
        case 3:
            // Every job of the launch is of one width and step, which the host makes sure of.
            int code;
            switch (jobs[0].bits) {
                case 3:
                    code = launch_tiles<3>(jobs, prefix, njobs, grid, block);
                    break;
                case 4:
                    code = launch_tiles<4>(jobs, prefix, njobs, grid, block);
                    break;
                case 5:
                    code = launch_tiles<5>(jobs, prefix, njobs, grid, block);
                    break;
                case 6:
                    code = launch_tiles<6>(jobs, prefix, njobs, grid, block);
                    break;
                default:
                    return (int)hipErrorInvalidValue;
            }
            if (code != 0) return code;
            break;
        default:
            wq_rows<<<grid, block, 0, 0>>>(jobs, prefix, njobs);
    }
    return (int)hipGetLastError();
}

// The product for `columns` inputs of each tensor at once, as the jobs at `jobs` say. Mode 4
// is the generic kernel for a batch, one block a row over `blocks` rows; mode 5 the kernel for
// runs of rows on pages of 3 to 6 bits, one block a run of TILE_RUNS runs over `blocks` runs
// of TILE_RUNS. Each block takes whole tiles of COLUMNS of the `columns` inputs, by
// `tile_block`: the grid's first index is the block's row or run, its second the first of its
// tiles. Each job's inputs
// end to end at `x` and its outputs at `y`, an input's `stride` values apart; `prefix` holds
// the block count before each job. The host sees that every job of the second is of one width
// of page and of one length of run.
//
// `tile_block` is how many tiles of COLUMNS inputs a block takes, the first of them by the
// grid's second index: the host chooses it, for the launch to have blocks enough, and says
// why where it does.
int wq_run_batch(const Job* jobs, const long long* prefix, int njobs, long long blocks, int mode,
                 int columns, int tile_block, long long stride) {
    if (blocks <= 0 || columns <= 0) return 0;
    const long long tiles = (columns + COLUMNS - 1) / COLUMNS;
    tile_block = (int)max(1LL, min(tiles, (long long)tile_block));
    dim3 grid((unsigned int)blocks, (unsigned int)((tiles + tile_block - 1) / tile_block));
    if (mode == 4) {
        wq_rows_batch<COLUMNS><<<grid, dim3(THREADS), 0, 0>>>(jobs, prefix, njobs, columns, tile_block,
                                                              stride);
    } else if (mode == 5) {
        // Every job of the launch is of one width, which the host makes sure of.
        int code;
        switch (jobs[0].bits) {
            case 3:
                code = launch_tiles_batch<3>(jobs, prefix, njobs, grid, columns, tile_block, stride);
                break;
            case 4:
                code = launch_tiles_batch<4>(jobs, prefix, njobs, grid, columns, tile_block, stride);
                break;
            case 5:
                code = launch_tiles_batch<5>(jobs, prefix, njobs, grid, columns, tile_block, stride);
                break;
            case 6:
                code = launch_tiles_batch<6>(jobs, prefix, njobs, grid, columns, tile_block, stride);
                break;
            default:
                return (int)hipErrorInvalidValue;
        }
        if (code != 0) return code;
    } else {
        return (int)hipErrorInvalidValue;
    }
    return (int)hipGetLastError();
}

// The table of page `page` of the first job, into `out` (sixteen floats).
int wq_table(const Job* jobs, long long page, float* out) {
    wq_table8<<<dim3(1), dim3(THREADS), 0, 0>>>(jobs, page, out);
    return (int)hipGetLastError();
}

// Writes `value` where the host can read it: queued last, it tells the host the stream is done.
__global__ void wq_flag(unsigned int* flag, unsigned int value) { if (threadIdx.x == 0) *flag = value; }

int wq_mark(unsigned int* flag, unsigned int value) {
    wq_flag<<<dim3(1), dim3(64), 0, 0>>>(flag, value);
    return (int)hipGetLastError();
}

// Does nothing: the price of a launch by itself, queued after the others of its stream.
__global__ void wq_nothing() {}

int wq_launch_nothing() {
    wq_nothing<<<dim3(1), dim3(64), 0, 0>>>();
    return (int)hipGetLastError();
}

int wq_sync() { return (int)hipDeviceSynchronize(); }

int wq_stream_sync() { return (int)hipStreamSynchronize(0); }

const char* wq_error_string(int code) { return hipGetErrorString((hipError_t)code); }

}  // extern "C"
