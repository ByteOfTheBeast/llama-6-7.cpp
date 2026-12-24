#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across N GPUs (CUDA or ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on N GPUs in the
// same process (N = 2 uses the dedicated fast paths, N > 2 the P2P ring).
// Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
#ifdef GGML_USE_HIP
            // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
            __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(100);
#else
            NO_DEVICE_CODE;
#endif // GGML_USE_HIP
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// P2P ring path add: the received chunk is the peer's already-reduced value
// (each element is reduced exactly once, on the chunk owner, and broadcast),
// so a plain local add is all that is needed -- no round-trip through the
// wire type for cross-device bit-equivalence.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_ring_add_kernel(
        T_dst        * __restrict__ dst,
        const T_wire * __restrict__ wire,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(dst[i]) + ggml_cuda_cast<float>(wire[i]));
    }
}

// n > 2, reduce step s > 0: the peer's chunk lives in its T_dst tensor (only
// step 0's chunk is pre-converted to the wire type), so the receiver pulls
// it full-precision and applies the wire round-trip here.  The rounding is a
// pure function of the value, so the result is bit-identical to a sender-
// side convert.
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_ring_add_round_kernel(
        T_dst     * __restrict__ dst,
        const T_dst * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const float v = ggml_cuda_cast<float>(ggml_cuda_cast<T_wire>(ggml_cuda_cast<float>(src[i])));
        dst[i] = ggml_cuda_cast<T_dst>(ggml_cuda_cast<float>(dst[i]) + v);
    }
}

// Prefill push route, BF16 wire, peer half: the ring's allgather value in
// one kernel -- the peer's own half pulled F32 (a) plus my local BF16 wire
// (bf16 of my non-own half), written directly into the tensor region.  The
// ring computes this on the chunk owner and copies it around; both devices
// compute it here from the same operands, so the shards stay bit-identical.
// Writing the tensor (never a middle staging region) keeps the kernel away
// from the access pattern that faults on this P100 box.
static __global__ void ggml_cuda_ar_pf_peer_add_kernel(
        float * __restrict__ dst, const float * __restrict__ a,
        const nv_bfloat16 * __restrict__ wire, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        dst[i] = a[i] + ggml_cuda_cast<float>(wire[i]);
    }
}

// P2P ring path convert: convert a slice's send half from the tensor type to
// the wire type into the ring_send staging buffer.
template <typename T_src, typename T_wire>
static __global__ void ggml_cuda_ar_ring_convert_kernel(
        const T_src * __restrict__ src,
        T_wire      * __restrict__ wire,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        wire[i] = ggml_cuda_cast<T_wire>(src[i]);
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

// Per-device ring staging size: one in-flight chunk at the widest wire type.
// A ring slice holds n chunks (one per device), each fitting one staging
// allocation; slices keep the in-flight P2P transfers short enough that the
// add kernels stay hidden behind the copy engines on ~3 GB/s PCIe links.
static constexpr size_t GGML_CUDA_AR_RING_BUF_BYTES = 8 * 1024 * 1024; // 8 MB

// Wire bytes (kernel type) at which the P2P ring path takes over from the
// host-staging paths.  0 forces the ring for every size.  Override via
// GGML_CUDA_AR_RING_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_RING_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB

// Default P2P readback-fence cap: one page.  The P100 stale-write state is
// per-mapping (measured: a 4 KB read after a 2.5 MB P2P write is
// bit-identical to a full-destination read, 3/3 PPL runs), so one page
// suffices while keeping the fence off the critical path.  Override via
// GGML_CUDA_AR_READBACK_BYTES (0 = full destination).
static constexpr size_t GGML_CUDA_AR_READBACK_BYTES_DEFAULT = 4096;

// Prefill push path (N=2): per-device staging for the wire-converted
// partial.  Each device converts its partial to the wire type and pushes it
// to the peer's pf_buf on a dedicated copy stream; the peer adds each chunk
// in place on its AR stream as the chunk lands.  One phase, S_wire bytes per
// direction; the ring needs (S_wire + S_dst)/2 plus the allgather phase.
static constexpr size_t GGML_CUDA_AR_PF_BUF_BYTES = 8 * 1024 * 1024;
static constexpr int    GGML_CUDA_AR_PF_MAX_CHUNKS = 8;

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    uint64_t call_count;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // P2P ring path: direct GPU-to-GPU exchange, no host staging.
    bool     p2p;
    bool     host_staging;     // chunked-kernel + copy-engine paths are available (cc >= 70)
    size_t   ring_threshold;   // wire bytes at which the ring takes over; 0 = always
    size_t   ring_buf_bytes;   // per-device ring staging size (one in-flight chunk)
    uint8_t * ring_buf[GGML_CUDA_MAX_DEVICES];   // received chunk (peer -> this device)
    uint8_t * ring_send[GGML_CUDA_MAX_DEVICES];  // wire-type send staging (this device -> peer)
    cudaEvent_t ring_send_ev[GGML_CUDA_MAX_DEVICES];  // send half ready (sender's AR stream)
    cudaEvent_t ring_red_ev[GGML_CUDA_MAX_DEVICES];   // round-1 add done (receiver's AR stream)
    cudaEvent_t ring_copy_ev[GGML_CUDA_MAX_DEVICES];  // reduced half in my tensor (receiver's AR stream)

    // Prefill push path (N=2): wire-converted partials pulled from the peer.
    // See the route header in ggml_cuda_ar_allreduce_pf_push for the
    // cross-stream ordering (pf_conv_ev / pf_pulled_ev / pf_read_done /
    // pf_pulled_all).
    size_t     pf_buf_bytes;
    bool       pf_push;
    int        pf_chunks;
    uint8_t *  pf_send[GGML_CUDA_MAX_DEVICES];   // my wire partial (this device -> peer)
    uint8_t *  pf_buf[GGML_CUDA_MAX_DEVICES];    // peer's wire partial lands here
    cudaStream_t pf_copy[GGML_CUDA_MAX_DEVICES]; // per-device pull (copy) stream
    cudaEvent_t pf_conv_ev[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_PF_MAX_CHUNKS];   // chunk c converted in my pf_send (AR stream)
    cudaEvent_t pf_pulled_ev[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_PF_MAX_CHUNKS]; // peer chunk c landed in my pf_buf (my copy stream)
    cudaEvent_t pf_read_done[GGML_CUDA_MAX_DEVICES]; // done reading pf_buf (AR stream, after last add)
    cudaEvent_t pf_pulled_all[GGML_CUDA_MAX_DEVICES]; // my pull of the peer finished (my copy stream; peer's pf_send fully read)

    // P2P readback fence: pinned host staging for the stream-ordered D2H
    // reads that follow every P2P write (see ggml_cuda_ar_p2p_readback).
    char *   p2p_readback[GGML_CUDA_MAX_DEVICES];
    size_t   p2p_readback_bytes[GGML_CUDA_MAX_DEVICES];

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventSynchronize(p->ev_pool[i][slot].ker));
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

// ---------------------------------------------------------------------------
// P2P readback fence.
//
// On PCIe P2P paths that traverse the host root complex (P100 pairs wired
// PHB-style), a cudaMemcpyPeerAsync write can complete from the stream's
// point of view while the receiving side still serves stale data to the
// compute engine.  A stream-ordered host read (D2H) of the same buffer
// refreshes the state, so the consumer that follows on the AR stream (add
// kernel or compute handoff) sees the P2P-written data.  The read result is
// discarded host-side.  The default cap is GGML_CUDA_AR_READBACK_BYTES_DEFAULT
// (one page): the stale state proved per-mapping on the P100, so a single
// page refreshes it, while a full-destination read costs ~1 ms per 2.5 MB AR
// on a gen3 x4 host link.  GGML_CUDA_AR_READBACK_BYTES overrides the cap
// (0 = read the whole destination, the conservative setting).  The caller
// must have p->devices[dev] current.
static bool ggml_cuda_ar_p2p_readback(ggml_cuda_ar_pipeline * p, int dev, const void * dptr, size_t nbytes) {
    if (nbytes == 0) {
        return true;
    }
    static size_t cap = GGML_CUDA_AR_READBACK_BYTES_DEFAULT;
    static bool cap_init = false;
    if (!cap_init) {
        cap_init = true;
        if (const char * s = getenv("GGML_CUDA_AR_READBACK_BYTES")) {
            cap = std::strtoull(s, nullptr, 10);
        }
    }
    if (cap > 0 && nbytes > cap) {
        nbytes = cap;
    }
    if (p->p2p_readback_bytes[dev] < nbytes) {
        const size_t want = std::max(nbytes, p->ring_buf_bytes);
        if (p->p2p_readback[dev] != nullptr) {
            CUDA_CHECK(cudaFreeHost(p->p2p_readback[dev]));
        }
        if (cudaHostAlloc(&p->p2p_readback[dev], want, cudaHostAllocDefault) != cudaSuccess) {
            GGML_LOG_ERROR("%s: pinned readback alloc (%zu bytes) failed on device %d\n",
                           __func__, want, p->devices[dev]);
            return false;
        }
        p->p2p_readback_bytes[dev] = want;
    }
    CUDA_CHECK(cudaMemcpyAsync(p->p2p_readback[dev], dptr, nbytes,
                               cudaMemcpyDeviceToHost, p->streams[dev]));
    return true;
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Functional P2P pair check (test-before-enable)
// ---------------------------------------------------------------------------
//
// GP100 quirk (measured on the P100 trio, PIX-connected pair): calling
// cudaDeviceEnablePeerAccess permanently breaks P2P between that pair --
// cudaMemcpyPeerAsync then transfers nothing (no error, destination keeps
// its old contents) for the rest of the process, in both directions, and
// cudaDeviceDisablePeerAccess does not restore it.  cudaDeviceCanAccessPeer
// still reports 1.  Pairs whose P2P already works implicitly (no enable
// call) are unaffected.  The quirk was not observed on PHB-linked pairs.
//
// Therefore pairs are functionally tested BEFORE any enable call: a pair
// that passes is left implicit; only failing pairs are enabled and
// re-tested.  The test mirrors the ring's usage: patterned H2D fills,
// cudaMemcpyPeerAsync on the destination device's non-blocking stream,
// D2H comparison.

namespace {

static bool ggml_cuda_ar_p2p_dir_test(
        int src_dev, int dst_dev,
        void * buf_src, void * buf_dst, cudaStream_t dst_stream,
        const std::vector<float> & pat, float canary) {
    const size_t bytes = pat.size() * sizeof(float);
    std::vector<float> canary_pat(pat.size());
    for (size_t i = 0; i < pat.size(); ++i) {
        canary_pat[i] = pat[i] + canary;
    }
    ggml_cuda_set_device(src_dev);
    CUDA_CHECK(cudaMemcpy(buf_src, pat.data(), bytes, cudaMemcpyHostToDevice));
    ggml_cuda_set_device(dst_dev);
    CUDA_CHECK(cudaMemcpy(buf_dst, canary_pat.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaStreamSynchronize(dst_stream));

    cudaError_t rc = cudaMemcpyPeerAsync(buf_dst, dst_dev, buf_src, src_dev, bytes, dst_stream);
    if (rc != cudaSuccess) {
        // Peer access not (yet) enabled, or unsupported; clear the sticky
        // error and report failure so the caller can try enabling.
        CUDA_CHECK(cudaGetLastError());
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(dst_stream));
    std::vector<float> back(pat.size());
    CUDA_CHECK(cudaMemcpy(back.data(), buf_dst, bytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < pat.size(); ++i) {
        if (back[i] != pat[i]) {
            return false; // silent transfer loss (GP100 PIX quirk) or corruption
        }
    }
    return true;
}

} // namespace

bool ggml_cuda_ar_p2p_pair_ensure(int dev_a, int dev_b) {
    if (dev_a == dev_b) {
        return true;
    }
    const int n = 16384; // 64 KB per direction
    std::vector<float> pat(n);
    for (int i = 0; i < n; ++i) {
        pat[i] = (float) (i + 3);
    }

    float *        buf_a = nullptr;
    float *        buf_b = nullptr;
    cudaStream_t   st_a  = nullptr;
    cudaStream_t   st_b  = nullptr;
    bool ok = false;
    do {
        ggml_cuda_set_device(dev_a);
        if (cudaMalloc(&buf_a, n * sizeof(float)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st_a, cudaStreamNonBlocking) != cudaSuccess) {
            break;
        }
        ggml_cuda_set_device(dev_b);
        if (cudaMalloc(&buf_b, n * sizeof(float)) != cudaSuccess ||
            cudaStreamCreateWithFlags(&st_b, cudaStreamNonBlocking) != cudaSuccess) {
            break;
        }
        // Phase 1: implicit P2P (no enable calls yet).
        ok = ggml_cuda_ar_p2p_dir_test(dev_a, dev_b, buf_a, buf_b, st_b, pat, 1e7f) &&
             ggml_cuda_ar_p2p_dir_test(dev_b, dev_a, buf_b, buf_a, st_a, pat, 1e7f);
        // Phase 2: only pairs that do not work implicitly get explicit peer
        // access (both directions; already-enabled is the re-init steady
        // state), then re-test.
        if (!ok) {
            ggml_cuda_set_device(dev_a);
            const cudaError_t rca = cudaDeviceEnablePeerAccess(dev_b, 0);
            ggml_cuda_set_device(dev_b);
            const cudaError_t rcb = cudaDeviceEnablePeerAccess(dev_a, 0);
            (void) cudaGetLastError(); // clear sticky (e.g. PeerAccessAlreadyEnabled)
            if ((rca != cudaSuccess && rca != cudaErrorPeerAccessAlreadyEnabled) ||
                (rcb != cudaSuccess && rcb != cudaErrorPeerAccessAlreadyEnabled)) {
                ok = false;
            } else {
                ok = ggml_cuda_ar_p2p_dir_test(dev_a, dev_b, buf_a, buf_b, st_b, pat, 2e7f) &&
                     ggml_cuda_ar_p2p_dir_test(dev_b, dev_a, buf_b, buf_a, st_a, pat, 2e7f);
            }
        }
    } while (false);

    ggml_cuda_set_device(dev_b);
    if (st_b) {
        cudaStreamSynchronize(st_b);
        cudaStreamDestroy(st_b);
    }
    if (buf_b) {
        cudaFree(buf_b);
    }
    ggml_cuda_set_device(dev_a);
    if (st_a) {
        cudaStreamSynchronize(st_a);
        cudaStreamDestroy(st_a);
    }
    if (buf_a) {
        cudaFree(buf_a);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices < 2 || n_devices > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_DEBUG("%s: internal AllReduce needs 2..%d devices (got %zu); "
                       "falling back\n", __func__, GGML_CUDA_MAX_DEVICES, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD); the P2P ring path works on any CC.
    bool cc_ok = true;
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            cc_ok = false;
        }
    }

    // P2P ring path: direct GPU-to-GPU memory exchange over PCIe.  Every
    // (device, peer) pair needs the capability check plus a functional
    // transfer test (see ggml_cuda_ar_p2p_pair_ensure for the GP100/PIX
    // test-before-enable note: on some systems the enable call itself
    // silently breaks the pair's P2P, so pairs that work implicitly are
    // left un-enabled).
    bool p2p_ok = true;
    {
        for (size_t i = 0; p2p_ok && i < n_devices; ++i) {
            for (size_t j = i + 1; j < n_devices; ++j) {
                int can = 0;
                if (cudaDeviceCanAccessPeer(&can, devices[i], devices[j]) != cudaSuccess || !can ||
                    cudaDeviceCanAccessPeer(&can, devices[j], devices[i]) != cudaSuccess || !can) {
                    p2p_ok = false;
                    break;
                }
                p2p_ok = ggml_cuda_ar_p2p_pair_ensure(devices[i], devices[j]);
            }
        }
    }

    // The host-staging paths (chunked kernel + copy engine) are 2-GPU only;
    // with more devices P2P is the only in-tree option.
    if (n_devices > 2 && !p2p_ok) {
        GGML_LOG_DEBUG("%s: internal AllReduce for %zu devices needs P2P (the "
                       "host-staging paths are 2-GPU only); falling back\n",
                       __func__, n_devices);
        return nullptr;
    }

    if (!cc_ok && !p2p_ok) {
        GGML_LOG_DEBUG("%s: internal AllReduce needs P2P or compute capability >= %d "
                       "(devices %d/%d); falling back\n",
                       __func__, GGML_CUDA_CC_VOLTA, devices[0], devices[1]);
        return nullptr;
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->buf_bytes        = GGML_CUDA_AR_MAX_BYTES;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    p->p2p              = p2p_ok;
    p->host_staging     = cc_ok;
    p->ring_buf_bytes   = GGML_CUDA_AR_RING_BUF_BYTES;
    // Wire bytes at which the ring takes over from the host-staging paths.
    // Below the threshold the call falls back to the meta backend's butterfly
    // (the ring's fixed per-AR overhead only pays off on bandwidth-bound
    // transfers).  0 = ring for every size.
    p->ring_threshold   = p2p_ok
        ? ggml_cuda_ar_env_u64("GGML_CUDA_AR_RING_THRESHOLD", GGML_CUDA_AR_RING_THRESHOLD_DEFAULT)
        : 0;
    // Prefill push route (N=2): off by default (measured ~0.6-0.7% slower
    // than the ring on prefill, see P100-NOTES 34.2); set
    // GGML_CUDA_AR_PREFILL_PUSH=1 to use it for ring-sized ARs.
    p->pf_buf_bytes = GGML_CUDA_AR_PF_BUF_BYTES;
    p->pf_push      = []() {
        const char * e = std::getenv("GGML_CUDA_AR_PREFILL_PUSH");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    p->pf_chunks    = []() {
        const char * e = std::getenv("GGML_CUDA_AR_PREFILL_PUSH_CHUNKS");
        int k = (e && *e) ? std::atoi(e) : 4;
        return std::max(1, std::min(GGML_CUDA_AR_PF_MAX_CHUNKS, k));
    }();
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        // Copy-engine-only events; a P2P-ring-only pipeline skips them.
        if (cc_ok) {
            if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                               __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                               __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    if (cc_ok) {
        // Arrival ring: cache-line padded so each GPU's int is on its own line.
        const size_t arrival_bytes =
            (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
            GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                           __func__, arrival_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        ggml_cuda_set_device(p->devices[0]);
        if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                           __func__, arrival_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }

        // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the
        // chunked kernel can write the next slot's data while the peer is
        // still reading the previous slot's. Indexed by (slot * buf_bytes) at
        // the call site.
        const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
        for (size_t i = 0; i < n_devices; ++i) {
            if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                               __func__, host_buf_total);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        // Copy-engine path: pinned host staging + device scratch, sized for
        // the largest tensor we accept on this path
        // (GGML_CUDA_AR_COPY_MAX_BYTES).  dev_tmp is single-buffered;
        // cross-AR safety is enforced by an explicit cross-stream wait in
        // copy_impl on the prior AR's add_kernel-done event.
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                               __func__, p->copy_bytes);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                               __func__, p->copy_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    // P2P ring path: per-device device-side staging + cross-device events,
    // created with the owning device current (tree convention).
    if (p->p2p) {
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(reinterpret_cast<void **>(&p->ring_buf[i]), p->ring_buf_bytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&p->ring_send[i]), p->ring_buf_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for P2P ring staging failed (%zu bytes) on device %d\n",
                               __func__, p->ring_buf_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaEventCreateWithFlags(&p->ring_send_ev[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->ring_red_ev[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->ring_copy_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                GGML_LOG_ERROR("%s: event creation for P2P ring failed on device %d\n",
                               __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        // Prefill push path: wire staging, push streams, chunk events.
        // pf_read_done starts satisfied: recorded on the idle AR stream, so
        // the first push of the first AR needs no wait.
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaStreamCreateWithFlags(&p->pf_copy[i], cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->pf_read_done[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p->pf_pulled_all[i], cudaEventDisableTiming) != cudaSuccess) {
                GGML_LOG_ERROR("%s: stream/event creation for prefill push failed on device %d\n",
                               __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            for (int c = 0; c < GGML_CUDA_AR_PF_MAX_CHUNKS; ++c) {
                if (cudaEventCreateWithFlags(&p->pf_conv_ev[i][c], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&p->pf_pulled_ev[i][c], cudaEventDisableTiming) != cudaSuccess) {
                    GGML_LOG_ERROR("%s: chunk event creation for prefill push failed on device %d\n",
                                   __func__, p->devices[i]);
                    ggml_cuda_ar_pipeline_free(p);
                    return nullptr;
                }
            }
            if (cudaMalloc(reinterpret_cast<void **>(&p->pf_send[i]), p->pf_buf_bytes) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&p->pf_buf[i]), p->pf_buf_bytes) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for prefill push staging failed (%zu bytes) on device %d\n",
                               __func__, p->pf_buf_bytes, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            CUDA_CHECK(cudaEventRecord(p->pf_read_done[i], p->streams[i]));
        }
    }

    if (p->p2p) {
        GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, P2P ring AllReduce "
                      "(%zu MB wire staging per GPU)%s\n",
                      __func__, n_devices, p->ring_buf_bytes >> 20,
                      cc_ok ? ", host-staging paths for small tensors" : "");
    } else {
        GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                      "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU\n",
                      __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20);
    }

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->streams[i]) {
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
        if (p->pf_copy[i]) {
            CUDA_CHECK(cudaStreamSynchronize(p->pf_copy[i]));
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        if (p->p2p) {
            ggml_cuda_set_device(p->devices[i]);
            if (p->ring_buf[i])   { CUDA_CHECK(cudaFree(p->ring_buf[i])); }
            if (p->ring_send[i])  { CUDA_CHECK(cudaFree(p->ring_send[i])); }
            if (p->ring_send_ev[i]) { CUDA_CHECK(cudaEventDestroy(p->ring_send_ev[i])); }
            if (p->ring_red_ev[i])  { CUDA_CHECK(cudaEventDestroy(p->ring_red_ev[i])); }
            if (p->ring_copy_ev[i]) { CUDA_CHECK(cudaEventDestroy(p->ring_copy_ev[i])); }
            if (p->p2p_readback[i]) { CUDA_CHECK(cudaFreeHost(p->p2p_readback[i])); }
            if (p->pf_send[i]) { CUDA_CHECK(cudaFree(p->pf_send[i])); }
            if (p->pf_buf[i])  { CUDA_CHECK(cudaFree(p->pf_buf[i])); }
            if (p->pf_copy[i]) { CUDA_CHECK(cudaStreamDestroy(p->pf_copy[i])); }
            for (int c = 0; c < GGML_CUDA_AR_PF_MAX_CHUNKS; ++c) {
                if (p->pf_conv_ev[i][c])   { CUDA_CHECK(cudaEventDestroy(p->pf_conv_ev[i][c])); }
                if (p->pf_pulled_ev[i][c]) { CUDA_CHECK(cudaEventDestroy(p->pf_pulled_ev[i][c])); }
            }
            if (p->pf_read_done[i]) { CUDA_CHECK(cudaEventDestroy(p->pf_read_done[i])); }
            if (p->pf_pulled_all[i]) { CUDA_CHECK(cudaEventDestroy(p->pf_pulled_all[i])); }
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// P2P ring all-reduce (N devices): the reduced value of each chunk is
// computed exactly once, on the chunk owner (device d owns chunk d), and
// broadcast around the ring d -> (d+1) mod n -> ... -> d.
//
//   reduce-scatter (n-1 steps): in step s, device d sends chunk (d-1-s) mod n
//            (wire type) to its successor and adds the chunk it receives into
//            its local copy.  Every (device, chunk) pair is added exactly
//            once; after the final step device d holds the fully reduced
//            chunk d.  For n = 2 this is the original two-round exchange
//            (device 0 sends the second half, device 1 the first).
//   allgather (n-1 steps): in step s, device d forwards the fully reduced
//            chunk (d-s) mod n it holds (its own after reduce-scatter, the
//            previous step's arrival otherwise) to its successor, which
//            stores it in the matching slot.  Full-precision (T_dst) moves
//            only, so the reduced value travels without re-rounding and
//            every device ends bit-identical.
//
// All work for device i runs on its AR stream (streams[i]); P2P copies are
// enqueued with the RECVING device current.  Tensors larger than the slice
// cap (n chunks of ring_buf_bytes wire) are processed by an outer loop over
// disjoint element ranges; the ring buffers hold one in-flight chunk, so
// slices cannot overlap.  Per-step cross-stream events: ring_send_ev (the
// step-0 wire conversion is done), ring_red_ev (this device's add of its
// received chunk is done -- the successor waits on its predecessor's),
// ring_copy_ev (this device's tensor slot is written -- later reads of it
// wait on it).  The ev_pool h2d/ker handoff orders each compute stream
// behind the ring work for the next AR.
static void ggml_cuda_ar_verify_pre(ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors, int64_t ne);
static void ggml_cuda_ar_verify_post(ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors, int64_t ne,
                                     const char * where);

template <typename T_dst, typename T_wire>
static bool ggml_cuda_ar_allreduce_ring(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        bool                    use_bf16) {
    GGML_ASSERT(p->p2p);
    GGML_ASSERT(ne > 0);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const int n = p->n_devices;
    const int slot = ggml_cuda_ar_acquire_slot(p).slot;

    ggml_backend_cuda_context * cuda_ctx[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
    }

    // Inactive shards contribute zeros.  F32 tensors with the BF16 round-trip
    // active were already zeroed up-front by the dispatcher; zero the rest
    // here on the compute stream, ahead of wait_for_compute.
    if (!use_bf16) {
        const size_t zero_bytes = ggml_nbytes(tensors[0]);
        for (int i = 0; i < n; ++i) {
            if (!compute[i]) {
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, zero_bytes, cuda_ctx[i]->stream()));
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_pre(p, tensors, ne);
    }

    const size_t  wire_size = sizeof(T_wire);
    const size_t  dst_size  = sizeof(T_dst);
    // Reduce steps s > 0 pull the peer's chunk full-precision (see below),
    // so the per-device staging must fit the wider of the two types.
    const size_t  move_unit = (sizeof(T_wire) != sizeof(T_dst)) ? std::max(wire_size, dst_size) : wire_size;
    const int64_t max_slice_elems = (int64_t) ((size_t) n * p->ring_buf_bytes / move_unit);
    GGML_ASSERT(max_slice_elems > 1);

    const int block_size = 256;

    for (int64_t start = 0; start < ne; start += max_slice_elems) {
        const int64_t n_total = std::min(max_slice_elems, ne - start);
        // Split the slice into n contiguous chunks (chunk c = piece c); the
        // last chunk takes the remainder.  Every chunk fits the per-device
        // ring staging at the widest in-flight type.
        const int64_t chunk_base = n_total / n;
        GGML_ASSERT((size_t) (chunk_base + 1) * move_unit <= p->ring_buf_bytes);
        const auto chunk_offs  = [chunk_base](int c) { return (int64_t) c * chunk_base; };
        const auto chunk_elems = [chunk_base, n_total, n](int c) -> int64_t {
            return (c == n - 1) ? n_total - (int64_t) (n - 1) * chunk_base : chunk_base;
        };

        // (1) sender prep: device d converts the chunk it sends at reduce
        // step 0, (d-1) mod n, to the wire type on its own stream (so the
        // send below needs no extra cross-stream event), then records the
        // readiness marker its successor waits on.
        for (int d = 0; d < n; ++d) {
            ggml_cuda_set_device(p->devices[d]);
            if (sizeof(T_wire) != sizeof(T_dst)) {
                const int c_send = (d - 1 + n) % n;
                const T_dst * src = reinterpret_cast<const T_dst *>(tensors[d]->data) + start + chunk_offs(c_send);
                T_wire * wire = reinterpret_cast<T_wire *>(p->ring_send[d]);
                int nelem = (int) chunk_elems(c_send);
                int nb = (nelem + block_size - 1) / block_size;
                if (nb > 1024) { nb = 1024; }
                ggml_cuda_ar_ring_convert_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[d]>>>(
                    src, wire, nelem);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaEventRecord(p->ring_send_ev[d], p->streams[d]));
        }

        // (2) reduce-scatter, steps s = 0..n-2: device d pulls the chunk its
        // predecessor sends (chunk (d-2-s) mod n) into its own ring_buf,
        // fences it, and adds it into its local copy, all on its own stream
        // after the predecessor's readiness marker (step 0: the wire
        // conversion, later: the predecessor's previous-step add).
        //
        // Step 0 moves the sender's wire-converted chunk.  Later steps move
        // the peer's chunk straight from its T_dst tensor: a sender-side
        // convert for s > 0 would need per-step staging events, so the pull
        // is full-precision and the add kernel applies the wire round-trip
        // (bit-identical to a sender-side convert, see
        // ggml_cuda_ar_ring_add_round_kernel).
        for (int s = 0; s < n - 1; ++s) {
            for (int d = 0; d < n; ++d) {
                const int pred = (d - 1 + n) % n;
                const int c    = (d - 2 - s + 2 * n) % n;
                ggml_cuda_set_device(p->devices[d]);
                CUDA_CHECK(cudaStreamWaitEvent(p->streams[d],
                    s == 0 ? p->ring_send_ev[pred] : p->ring_red_ev[pred]));

                const bool wire_staged = (s == 0 && sizeof(T_wire) != sizeof(T_dst));
                const size_t move_bytes = (size_t) chunk_elems(c) * (wire_staged ? wire_size : dst_size);
                if (wire_staged) {
                    CUDA_CHECK(cudaMemcpyPeerAsync(
                        p->ring_buf[d], p->devices[d],
                        p->ring_send[pred], p->devices[pred],
                        move_bytes,
                        p->streams[d]));
                } else {
                    const T_dst * src =
                        reinterpret_cast<const T_dst *>(tensors[pred]->data) + start + chunk_offs(c);
                    CUDA_CHECK(cudaMemcpyPeerAsync(
                        p->ring_buf[d], p->devices[d],
                        src, p->devices[pred],
                        move_bytes,
                        p->streams[d]));
                }

                // Readback fence: refresh the receiver-side state for the
                // chunk the add kernel is about to read (see
                // ggml_cuda_ar_p2p_readback).
                if (!ggml_cuda_ar_p2p_readback(p, d, p->ring_buf[d], move_bytes)) {
                    return false;
                }

                T_dst * dst = reinterpret_cast<T_dst *>(tensors[d]->data) + start + chunk_offs(c);
                int nelem = (int) chunk_elems(c);
                int nb = (nelem + block_size - 1) / block_size;
                if (nb > 1024) { nb = 1024; }
                if (wire_staged || sizeof(T_wire) == sizeof(T_dst)) {
                    ggml_cuda_ar_ring_add_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[d]>>>(
                        dst, reinterpret_cast<const T_wire *>(p->ring_buf[d]), nelem);
                } else {
                    ggml_cuda_ar_ring_add_round_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[d]>>>(
                        dst, reinterpret_cast<const T_dst *>(p->ring_buf[d]), nelem);
                }
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(p->ring_red_ev[d], p->streams[d]));
            }
        }

        // (3) allgather, steps s = 0..n-2: device d forwards the fully
        // reduced chunk (d-s) mod n it holds to its successor, which stores
        // it in the matching slot.  Full-precision (T_dst) moves only, so
        // every device ends with the identical reduced tensor.
        for (int s = 0; s < n - 1; ++s) {
            for (int d = 0; d < n; ++d) {
                const int pred = (d - 1 + n) % n;
                const int c    = (d - 1 - s + 2 * n) % n;
                ggml_cuda_set_device(p->devices[d]);
                CUDA_CHECK(cudaStreamWaitEvent(p->streams[d],
                    s == 0 ? p->ring_red_ev[pred] : p->ring_copy_ev[pred]));

                CUDA_CHECK(cudaMemcpyPeerAsync(
                    reinterpret_cast<T_dst *>(tensors[d]->data) + start + chunk_offs(c), p->devices[d],
                    reinterpret_cast<const T_dst *>(tensors[pred]->data) + start + chunk_offs(c), p->devices[pred],
                    (size_t) chunk_elems(c) * dst_size,
                    p->streams[d]));
                CUDA_CHECK(cudaEventRecord(p->ring_copy_ev[d], p->streams[d]));
            }
        }
    }

    // Readback fence for the allgather P2P writes: refresh the receiver-side
    // state for the full tensor before the compute streams read it.  Each
    // device first waits on its successor's final arrival event -- the
    // successor's last allgather step reads this device's tensor, and the
    // handoff below must not release the compute stream (which the next
    // subgraph can use to overwrite the tensor) before that read has
    // completed.
    for (int d = 0; d < n; ++d) {
        const int succ = (d + 1) % n;
        ggml_cuda_set_device(p->devices[d]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->ring_copy_ev[succ]));
        if (!ggml_cuda_ar_p2p_readback(p, d, tensors[d]->data, (size_t) ne * sizeof(T_dst))) {
            return false;
        }
    }

    // Hand off to the compute streams (they pick the tensors up from here)
    // and record ker for acquire_slot's pool-wraparound sync.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
        // DEBUG: GGML_CUDA_AR_STREAM_DBG=1 -- compare the handoff stream with
        // the stream the next subgraph launches on (see ggml-cuda.cu launch log).
        if (std::getenv("GGML_CUDA_AR_STREAM_DBG")) {
            fprintf(stderr, "[ar_stream_dbg] AR#%llu dev=%d ar_stream=%p handoff_stream=%p curr_stream_no=%d slot=%d\n",
                    (unsigned long long) p->call_count, p->devices[i],
                    (void *) p->streams[i], (void *) cuda_ctx[i]->stream(),
                    (int) cuda_ctx[i]->curr_stream_no, slot);
        }
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_post(p, tensors, ne, "ring");
    }

    return true;
}

// P2P butterfly for tensors below the ring threshold: each device pulls the
// peer's full tensor into its own ring_buf (P2P copy enqueued with the
// RECV device current on the recv stream -- the platform rule for
// cudaMemcpyPeerAsync), then adds it in.  ring_send_ev orders each device's
// add behind the peer's read of its tensor, the same ordering the generic
// butterfly relies on (a device must not overwrite a tensor the peer is
// still P2P-reading).
template <typename T_dst>
static bool ggml_cuda_ar_allreduce_butterfly_p2p(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        bool                    use_bf16) {
    GGML_ASSERT(p->p2p);
    GGML_ASSERT(p->n_devices == 2);  // diagnostics path; n > 2 uses the meta fallback
    GGML_ASSERT(ne > 0);
    const size_t bytes = (size_t) ne * sizeof(T_dst);
    GGML_ASSERT(bytes <= p->ring_buf_bytes);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
    }

    // Inactive shards contribute zeros.  F32 tensors with the BF16 round-
    // trip active were already zeroed up-front by the dispatcher.
    if (!use_bf16) {
        for (int i = 0; i < 2; ++i) {
            if (!compute[i]) {
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, bytes, cuda_ctx[i]->stream()));
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_pre(p, tensors, ne);
    }

    // (1) each device pulls the peer's full tensor into its own ring_buf,
    // then marks its read done.  The pull reads the PEER's tensor, so it
    // must be ordered behind the peer's compute stream (wait_for_compute
    // only ordered our own stream against our own compute).
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].app));
        CUDA_CHECK(cudaMemcpyPeerAsync(
            p->ring_buf[i], p->devices[i],
            tensors[peer]->data, p->devices[peer],
            bytes, p->streams[i]));
        // Readback fence: refresh the receiver-side state for the chunk the
        // add kernel is about to read (see ggml_cuda_ar_p2p_readback).
        if (!ggml_cuda_ar_p2p_readback(p, i, p->ring_buf[i], bytes)) {
            return false;
        }
        CUDA_CHECK(cudaEventRecord(p->ring_send_ev[i], p->streams[i]));
    }

    // (2) add: wait for the peer's read of my tensor, then tensors[i] += ring_buf[i].
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ring_send_ev[peer]));

        T_dst * dst  = reinterpret_cast<T_dst *>(tensors[i]->data);
        const T_dst * src = reinterpret_cast<const T_dst *>(p->ring_buf[i]);
        int nb = (int) ((ne + 255) / 256);
        if (nb > 1024) { nb = 1024; }
        ggml_cuda_ar_ring_add_kernel<T_dst, T_dst><<<nb, 256, 0, p->streams[i]>>>(
            dst, src, (int) ne);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->ring_red_ev[i], p->streams[i]));
    }

    // Hand off to the compute streams (same as the ring path).
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
        if (std::getenv("GGML_CUDA_AR_STREAM_DBG")) {
            fprintf(stderr, "[ar_stream_dbg] AR#%llu dev=%d ar_stream=%p handoff_stream=%p curr_stream_no=%d slot=%d\n",
                    (unsigned long long) p->call_count, p->devices[i],
                    (void *) p->streams[i], (void *) cuda_ctx[i]->stream(),
                    (int) cuda_ctx[i]->curr_stream_no, slot);
        }
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_post(p, tensors, ne, "butterfly_p2p");
    }

    return true;
}

// ---------------------------------------------------------------------------
// Prefill push all-reduce (N=2): one-phase route for ring-sized ARs.
//
// EXACT WIRE (T_wire == T_dst -- f32 wire, native f16/bf16 tensors): each
// device pulls the peer's tensor chunks into its own pf_buf (P2P copy with
// the RECVING device current -- the ring's pattern, which the P100
// stale-write fence was validated against) on a dedicated copy stream, in
// chunks.  Its AR stream adds each chunk in place (own += peer) as soon as
// the chunk lands, so the add of chunk c overlaps the pull of chunk c+1 and
// nothing waits on the host.  One phase, S_dst bytes per direction.  The
// add is ggml_cuda_ar_ring_add_kernel and the f32 sum is commutative, so
// both shards compute the same bit-identical value.
//
// BF16 WIRE (F32 tensors with the BF16 round-trip active, use_bf16): a
// plain element-wise own += bf16(peer) would round different operands on
// the two shards (pre0 + bf16(pre1) vs pre1 + bf16(pre0)), leaving them a
// bf16 ulp apart and breaking the shard-equality invariant.  The ring keeps
// the shards bit-identical by chunk ownership: each half is reduced once,
// on its owner (own + bf16(peer)), and the reduced half is broadcast
// verbatim.  ggml_cuda_ar_allreduce_pf_bf16 reproduces that in one phase:
// each direction exchanges the peer's OWN half in F32 (pulled straight from
// the peer's tensor) plus the peer's NON-own half in BF16 (from staging) --
// the ring's total bytes in a single phase -- and each side computes both
// canonical halves: the own half in place (the ring's reduce step) and the
// peer half as received F32 + local BF16 (the ring's allgather value),
// overwriting the tensor region.  Bit-identical to the ring's (F32, BF16)
// output.
//
// CROSS-STREAM ORDERING: pf_conv_ev (staging ready -- or tensor ready in the
// unconverted case, AR stream) orders the peer's pull (its copy stream);
// pf_pulled_ev (peer data landed in my pf_buf, my copy stream) orders my
// adds (AR stream, behind the readback fence) and, whenever the peer P2P-
// reads a region I then modify in place, my add also waits on the PEER's
// pf_pulled_ev for that region; pf_read_done (done reading pf_buf, AR
// stream) orders my next-AR pull into the buffer; pf_pulled_all (my pull of
// the peer finished, my copy stream) is folded into the PEER's compute
// handoff so its ker event implies my staging and tensor are fully read --
// the pool-2 host sync in acquire_slot then orders the peer's next convert,
// exactly as the ring's event web orders ring_send reuse.

// BF16-wire (use_bf16) variant: the ring's chunk-ownership numerics in one
// phase.  See the route header above.
static bool ggml_cuda_ar_allreduce_pf_bf16(
        ggml_cuda_ar_pipeline       * p,
        ggml_backend_cuda_context * cuda_ctx[2],
        ggml_tensor               ** tensors,
        int64_t                     ne,
        int                         slot) {
    GGML_ASSERT(p->p2p);
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(ne > 1);

    const int   block_size = 256;
    const int64_t half     = ne / 2;
    const int64_t n0       = half;       // chunk 0 (device 0's half)
    const int64_t n1       = ne - half;  // chunk 1 (device 1's half)

    // Per-device half geometry (chunk d = device d's own half).
    const int64_t own_n[2]     = { n0, n1 };
    const int64_t own_start[2] = { 0, half };
    const int64_t non_n[2]     = { n1, n0 };
    const int64_t non_start[2] = { half, 0 };

    // (1) convert: each device converts its NON-own half to BF16 in
    // pf_send -- sent to the peer and the wire for my own local peer-half
    // add -- then records the readiness marker the peer's pull waits on.
    // Every event record below is enqueued in a complete loop before any
    // wait on it: a stream that waits on an event the host has not recorded
    // yet treats it as already complete and plows ahead (the ring's
    // convert/reduce/allgather loop split exists for exactly this reason).
    for (int d = 0; d < 2; ++d) {
        ggml_cuda_set_device(p->devices[d]);
        int nb = (int) ((non_n[d] + block_size - 1) / block_size);
        if (nb > 1024) { nb = 1024; }
        ggml_cuda_ar_ring_convert_kernel<float, nv_bfloat16><<<nb, block_size, 0, p->streams[d]>>>(
            reinterpret_cast<const float *>(tensors[d]->data) + non_start[d],
            reinterpret_cast<nv_bfloat16 *>(p->pf_send[d]), (int) non_n[d]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->pf_conv_ev[d][0], p->streams[d]));
    }

    // (2) pull, on the AR stream (the ring's pattern), the smaller transfer
    // first.  B: the peer's staging (bf16 of my own half); A: the peer's
    // own half straight from its tensor.  pf_buf layout: [0, b_bytes) B;
    // [b_bytes, b_bytes + a_bytes) A.  The BF16 block sits at offset 0 so
    // the own-half add reads staging the way the ring reads ring_buf, and
    // no kernel ever stores into a middle staging region -- that access
    // pattern faults with an illegal address on this P100 box.
    for (int d = 0; d < 2; ++d) {
        const int pdev = 1 - d;
        const size_t b_bytes = (size_t) own_n[d] * sizeof(nv_bfloat16);
        const size_t a_bytes = (size_t) non_n[d] * sizeof(float);
        uint8_t * const pb = p->pf_buf[d];
        ggml_cuda_set_device(p->devices[d]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->pf_conv_ev[pdev][0]));
        CUDA_CHECK(cudaMemcpyPeerAsync(
            pb, p->devices[d],
            p->pf_send[pdev], p->devices[pdev],
            b_bytes, p->streams[d]));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->pf_pulled_ev[d][0], p->streams[d]));
        CUDA_CHECK(cudaMemcpyPeerAsync(
            pb + b_bytes, p->devices[d],
            reinterpret_cast<const float *>(tensors[pdev]->data) + own_start[pdev],
            p->devices[pdev],
            a_bytes, p->streams[d]));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->pf_pulled_ev[d][1], p->streams[d]));
        CUDA_CHECK(cudaEventRecord(p->pf_pulled_all[d], p->streams[d]));
    }

    // (3) adds, both pulled events recorded by the loop above.  The own
    // half, in place (the ring's reduce step), waits on the PEER's pull A,
    // which reads this same half from my tensor until it lands; the peer
    // half (the ring's allgather value) is received F32 + local BF16,
    // written directly into the tensor region (the peer does not P2P-read
    // it, no extra wait).
    for (int d = 0; d < 2; ++d) {
        const int pdev = 1 - d;
        const size_t b_bytes = (size_t) own_n[d] * sizeof(nv_bfloat16);
        const size_t a_bytes = (size_t) non_n[d] * sizeof(float);
        uint8_t * const pb = p->pf_buf[d];
        ggml_cuda_set_device(p->devices[d]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->pf_pulled_ev[pdev][1]));
        if (!ggml_cuda_ar_p2p_readback(p, d, pb, b_bytes)) {
            return false;
        }
        int nb = (int) ((own_n[d] + block_size - 1) / block_size);
        if (nb > 1024) { nb = 1024; }
        ggml_cuda_ar_ring_add_kernel<float, nv_bfloat16><<<nb, block_size, 0, p->streams[d]>>>(
            reinterpret_cast<float *>(tensors[d]->data) + own_start[d],
            reinterpret_cast<const nv_bfloat16 *>(pb), (int) own_n[d]);
        CUDA_CHECK(cudaGetLastError());
        if (!ggml_cuda_ar_p2p_readback(p, d, pb + b_bytes, a_bytes)) {
            return false;
        }
        nb = (int) ((non_n[d] + block_size - 1) / block_size);
        if (nb > 1024) { nb = 1024; }
        ggml_cuda_ar_pf_peer_add_kernel<<<nb, block_size, 0, p->streams[d]>>>(
            reinterpret_cast<float *>(tensors[d]->data) + non_start[d],
            reinterpret_cast<const float *>(pb + b_bytes),
            reinterpret_cast<const nv_bfloat16 *>(p->pf_send[d]), (int) non_n[d]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->pf_read_done[d], p->streams[d]));
    }

    // Hand off to the compute streams.  The wait on the PEER's
    // pf_pulled_all folds the peer's reads of my tensor and staging into
    // the ker ordering (both fully read before the pool-2 host sync
    // releases the next AR).
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->pf_pulled_all[1 - i]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }

    ggml_cuda_ar_verify_post(p, tensors, ne, "pf_bf16");
    return true;
}

template <typename T_dst, typename T_wire>
static bool ggml_cuda_ar_allreduce_pf_push(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        bool                    use_bf16) {
    GGML_ASSERT(p->p2p);
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(ne > 0);

    const size_t wire_size  = sizeof(T_wire);
    const size_t nbytes     = (size_t) ne * sizeof(T_dst);
    const size_t wire_total = (size_t) ne * wire_size;

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
    }

    // Inactive shards contribute zeros.  F32 tensors with the BF16 round-
    // trip active were already zeroed up-front by the dispatcher; zero the
    // rest here, on the compute stream, ahead of wait_for_compute.
    if (!use_bf16) {
        for (int i = 0; i < 2; ++i) {
            if (!compute[i]) {
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, nbytes, cuda_ctx[i]->stream()));
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_pre(p, tensors, ne);
    }

    static bool pf_said = false;
    if (!pf_said) {
        pf_said = true;
        fprintf(stderr, "internal allreduce: prefill push route active "
                        "(%d chunk(s) per slice, GGML_CUDA_AR_PREFILL_PUSH=0 restores the ring)\n",
                p->pf_chunks);
    }

    // The BF16 round-trip needs the ring's chunk-ownership numerics; the
    // element-wise body below would leave the shards a bf16 ulp apart.
    if (use_bf16) {
        return ggml_cuda_ar_allreduce_pf_bf16(p, cuda_ctx, tensors, ne, slot);
    }

    const int block_size = 256;
    const int K = p->pf_chunks;

    for (size_t wire_start = 0; wire_start < wire_total; wire_start += p->pf_buf_bytes) {
        const size_t slice_wire = std::min(p->pf_buf_bytes, wire_total - wire_start);
        // The slice in elements (wire and dst index 1:1 positionally).
        const int64_t start   = (int64_t) (wire_start / wire_size);
        const int64_t n_total = (int64_t) (slice_wire / wire_size);
        // Chunk boundaries in elements, multiples of 256 so every chunk
        // start is 512-byte aligned for the 2-byte wire type.
        const int64_t per      = ((n_total + K - 1) / K + 255) / 256 * 256;
        const int64_t n_chunks = (n_total + per - 1) / per;

        // (1) convert: when the wire type differs from the tensor type, each
        // device converts its chunk to the wire type in pf_send on its AR
        // stream; otherwise the peer pulls the tensor directly (pf_send
        // stays untouched, the ring's allgather pattern).  Either way the
        // readiness marker the PEER's copy stream waits on is recorded.
        // With multiple slices, region c of pf_send was the peer's pull
        // source in the previous slice, so a rewrite waits on the peer's
        // pull of the old contents.
        const bool wire_staged = (sizeof(T_wire) != sizeof(T_dst));
        for (int d = 0; d < 2; ++d) {
            const int pdev = 1 - d;
            ggml_cuda_set_device(p->devices[d]);
            for (int c = 0; c < n_chunks; ++c) {
                const int64_t e0 = (int64_t) c * per;
                if (e0 >= n_total) break;
                const int64_t n = std::min(per, n_total - e0);
                if (wire_staged && wire_start > 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->pf_pulled_ev[pdev][c]));
                }
                if (wire_staged) {
                    const T_dst * src = reinterpret_cast<const T_dst *>(tensors[d]->data) + start + e0;
                    T_wire *      wire = reinterpret_cast<T_wire *>(p->pf_send[d]) + e0;
                    int nb = (int) ((n + block_size - 1) / block_size);
                    if (nb > 1024) { nb = 1024; }
                    ggml_cuda_ar_ring_convert_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[d]>>>(
                        src, wire, (int) n);
                    CUDA_CHECK(cudaGetLastError());
                }
                CUDA_CHECK(cudaEventRecord(p->pf_conv_ev[d][c], p->streams[d]));
            }
        }

        // (2) pull: device d's copy stream (d current) copies the peer's
        // chunks into d's own pf_buf -- from the peer's pf_send when the
        // wire type is staged, else straight from the peer's tensor.  The
        // stream first waits on its own pf_read_done (the buffer is free
        // from the previous AR), then per chunk on the peer's readiness
        // marker.  Chunks occupy disjoint regions of the staging buffer, so
        // d may add chunk c while its pull of chunk c+1 is in flight.
        for (int d = 0; d < 2; ++d) {
            const int pdev = 1 - d;
            ggml_cuda_set_device(p->devices[d]);
            CUDA_CHECK(cudaStreamWaitEvent(p->pf_copy[d], p->pf_read_done[d]));
            for (int c = 0; c < n_chunks; ++c) {
                const int64_t e0 = (int64_t) c * per;
                if (e0 >= n_total) break;
                const int64_t n = std::min(per, n_total - e0);
                CUDA_CHECK(cudaStreamWaitEvent(p->pf_copy[d], p->pf_conv_ev[pdev][c]));
                const char * src = wire_staged
                    ? reinterpret_cast<const char *>(p->pf_send[pdev]) + (size_t) e0 * wire_size
                    : reinterpret_cast<const char *>(tensors[pdev]->data) + (start + e0) * wire_size;
                CUDA_CHECK(cudaMemcpyPeerAsync(
                    p->pf_buf[d] + (size_t) e0 * wire_size, p->devices[d],
                    src, p->devices[pdev],
                    (size_t) n * wire_size,
                    p->pf_copy[d]));
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaEventRecord(p->pf_pulled_ev[d][c], p->pf_copy[d]));
            }
            CUDA_CHECK(cudaEventRecord(p->pf_pulled_all[d], p->pf_copy[d]));
        }

        // (3) add: on each AR stream, chunk by chunk -- wait for the pull of
        // the peer's chunk to land, and (when the peer pulls my tensor
        // directly) for the peer's pull of my chunk to finish so the
        // in-place add does not race the peer's read.  Fence the P2P write
        // (stale-read refresh, see ggml_cuda_ar_p2p_readback), then add in
        // place.
        for (int d = 0; d < 2; ++d) {
            const int pdev = 1 - d;
            ggml_cuda_set_device(p->devices[d]);
            for (int c = 0; c < n_chunks; ++c) {
                const int64_t e0 = (int64_t) c * per;
                if (e0 >= n_total) break;
                const int64_t n = std::min(per, n_total - e0);
                CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->pf_pulled_ev[d][c]));
                if (!wire_staged) {
                    CUDA_CHECK(cudaStreamWaitEvent(p->streams[d], p->pf_pulled_ev[pdev][c]));
                }
                if (!ggml_cuda_ar_p2p_readback(p, d,
                        p->pf_buf[d] + (size_t) e0 * wire_size, (size_t) n * wire_size)) {
                    return false;
                }
                T_dst * dst = reinterpret_cast<T_dst *>(tensors[d]->data) + start + e0;
                int nb = (int) ((n + block_size - 1) / block_size);
                if (nb > 1024) { nb = 1024; }
                ggml_cuda_ar_ring_add_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[d]>>>(
                    dst, reinterpret_cast<const T_wire *>(p->pf_buf[d] + (size_t) e0 * wire_size), (int) n);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaEventRecord(p->pf_read_done[d], p->streams[d]));
        }
    }

    // Hand off to the compute streams.  The wait on the PEER's
    // pf_pulled_all folds the peer's read of my pf_send into the ker
    // ordering (my pf_send fully read before the pool-2 host sync releases
    // the next AR's convert).
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->pf_pulled_all[1 - i]));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_post(p, tensors, ne, "pf_push");
    }

    return true;
}

// DEBUG: GGML_CUDA_AR_VERIFY=1 -- F32-only debug hooks.  The pre-capture
// (call after wait_for_compute, so the D2H on the AR stream is ordered
// behind the producer work) and the post-check run for the first few ARs:
// shards must agree element-wise, and each shard must equal pre0 + pre1.
struct ggml_cuda_ar_verify_state {
    uint64_t count = 0;      // ARs started (begin() increments once per AR)
    uint64_t skip = 0;
    bool skip_init = false;
    bool have_pre = false;   // pre captured for the AR currently in flight
    std::vector<std::vector<float>> pre;
    mutable bool win_init = false;
    mutable uint64_t window = 1700;
    bool enabled() {
        if (!skip_init) {
            skip_init = true;
            const char * s = std::getenv("GGML_CUDA_AR_VERIFY_SKIP");
            if (s) {
                skip = std::strtoull(s, nullptr, 10);
            }
        }
        return std::getenv("GGML_CUDA_AR_VERIFY") != nullptr;
    }
    uint64_t begin() {
        have_pre = false;
        return count++;
    }
    bool in_window(uint64_t idx) const {
        if (!win_init) {
            win_init = true;
            const char * w = std::getenv("GGML_CUDA_AR_VERIFY_WINDOW");
            if (w) {
                window = std::strtoull(w, nullptr, 10);
            }
        }
        return idx >= skip && idx < skip + window;
    }
};

static ggml_cuda_ar_verify_state & ggml_cuda_ar_verify_st() {
    static ggml_cuda_ar_verify_state st;
    return st;
}

static void ggml_cuda_ar_verify_pre(ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors, int64_t ne) {
    ggml_cuda_ar_verify_state & st = ggml_cuda_ar_verify_st();
    if (!st.enabled()) {
        return;
    }
    const uint64_t idx = st.begin();
    if (!st.in_window(idx)) {
        return;
    }
    const int n = p->n_devices;
    st.pre.resize(n);
    for (int i = 0; i < n; ++i) {
        st.pre[i].resize(ne);
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaMemcpyAsync(st.pre[i].data(), tensors[i]->data, ne * sizeof(float),
                                   cudaMemcpyDeviceToHost, p->streams[i]));
        CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
    }
    st.have_pre = true;
    if (const char * dump_prefix = std::getenv("GGML_CUDA_AR_DUMP")) {
        for (int i = 0; i < n; ++i) {
            char path[4096];
            std::snprintf(path, sizeof(path), "%s_%llu_%d.bin", dump_prefix, (unsigned long long) idx, i);
            FILE * f = std::fopen(path, "wb");
            if (f) {
                std::fwrite(st.pre[i].data(), sizeof(float), ne, f);
                std::fclose(f);
            }
        }
    }
}

static void ggml_cuda_ar_verify_post(ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors, int64_t ne,
                                     const char * where) {
    ggml_cuda_ar_verify_state & st = ggml_cuda_ar_verify_st();
    if (!st.enabled() || !st.have_pre) {
        return;
    }
    st.have_pre = false;
    const uint64_t ar_no = st.count - 1;
    const int n = p->n_devices;
    std::vector<std::vector<float>> shards(n);
    for (int i = 0; i < n; ++i) {
        shards[i].resize(ne);
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        CUDA_CHECK(cudaMemcpy(shards[i].data(), tensors[i]->data, ne * sizeof(float), cudaMemcpyDeviceToHost));
    }
    if (const char * dump_prefix = std::getenv("GGML_CUDA_AR_DUMP")) {
        for (int i = 0; i < n; ++i) {
            char path[4096];
            std::snprintf(path, sizeof(path), "%s_post_%llu_%d.bin", dump_prefix, (unsigned long long) ar_no, i);
            FILE * f = std::fopen(path, "wb");
            if (f) {
                std::fwrite(shards[i].data(), sizeof(float), ne, f);
                std::fclose(f);
            }
        }
    }
    long bad_eq = 0, bad_sum = 0, first = -1;
    for (int64_t i = 0; i < ne; ++i) {
        // All shards must be bit-identical: the reduced value is computed
        // once, on the chunk owner, and copied verbatim around the ring.
        for (int j = 1; j < n; ++j) {
            if (shards[0][i] != shards[j][i]) {
                if (first < 0) {
                    first = (long) i;
                }
                if (bad_eq < 4) {
                    fprintf(stderr, "[ar_verify] AR#%llu %s idx %lld: shard0=%.9g shard%d=%.9g\n",
                            (unsigned long) ar_no, where, (long long) i,
                            (double) shards[0][i], j, (double) shards[j][i]);
                }
                ++bad_eq;
                break;
            }
        }
        // The sum check: for n = 2 the ring adds exactly pre_a + pre_b.
        // For n > 2 the sequential chunk adds can differ from the naive sum
        // in the last ulp, so allow a tiny tolerance there.
        float want = 0.0f;
        for (int j = 0; j < n; ++j) {
            want += st.pre[j][i];
        }
        const bool sum_ok =
            (n == 2) ? (shards[0][i] == want)
                     : (std::fabs(shards[0][i] - want) <= 1e-6f * std::fmax(1.0f, std::fabs(want)));
        if (!sum_ok) {
            ++bad_sum;
        }
    }
    fprintf(stderr,
            "[ar_verify] AR#%llu %s ne=%lld: shards %s (%ld) sum %s (%ld) first %ld\n",
            (unsigned long) ar_no, where, (long long) ne,
            bad_eq ? "MISMATCH" : "equal", bad_eq,
            bad_sum ? "BAD" : "ok", bad_sum, first);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n >= 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Decide between copy-engine and chunked kernel paths based on the working
    // type's actual byte count.  No upper bound: copy_outer slices reductions
    // larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine =
        p->copy_threshold > 0 &&
        nbytes >= p->copy_threshold;

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    if (std::getenv("GGML_CUDA_AR_VERIFY") && p->call_count < 200) {
        fprintf(stderr, "[ar_verify] #%llu %s ne=%lld type=%d use_bf16=%d nbytes=%zu ring=%d flags=[",
                (unsigned long long) p->call_count,
                tensors[0]->name ? tensors[0]->name : "?",
                (long long) ne, (int) input_type, (int) use_bf16, nbytes,
                (p->p2p && (p->ring_threshold == 0 || nbytes >= p->ring_threshold)) ? 1 : 0);
        for (int i = 0; i < n; ++i) {
            fprintf(stderr, "%s%d", i ? "," : "", (int) compute_flag[i]);
        }
        fprintf(stderr, "]\n");
    }

    // P2P machines: hybrid dispatch.  Large tensors (micro-batch prefill
    // ARs) use the ring; small tensors (1-2 token decode ARs) are handed to
    // the meta backend's generic butterfly fallback, whose cross-backend
    // P2P push (ggml-cuda.cu cpy_tensor_async, sender stream) carries less
    // per-AR event/stream overhead at 20-40 KB sizes -- measured on the
    // P100 pair: ring wins the pp rows, the fallback wins tg.  (The older
    // "a peer copy enqueued on the sender's stream silently transfers
    // nothing" observation was an artifact of the IOMMU-blocked period;
    // the pattern was re-verified working post iommu=pt.)
    // GGML_CUDA_AR_FORCE_BUTTERFLY keeps the in-tree P2P butterfly for the
    // small sizes instead (diagnostics).
    if (p->p2p) {
        const size_t native_bytes = (size_t) ne * ggml_type_size(input_type);
        const bool use_ring =
            (p->ring_threshold == 0 || nbytes >= p->ring_threshold) ||
            native_bytes > p->ring_buf_bytes;
        if (use_ring) {
            // Prefill push (N=2): the one-phase push route for ring-sized
            // ARs (see ggml_cuda_ar_allreduce_pf_push).  A failure (the
            // readback-fence pinned alloc) falls through to the ring.
            if (n == 2 && p->pf_push) {
                bool ok_pf = true;
                // kernel_type is GGML_TYPE_BF16 both for native-bf16 tensors
                // and for F32 tensors with the BF16 round-trip active
                // (use_bf16) -- mirror the ring's switch exactly.
                switch (kernel_type) {
                    case GGML_TYPE_F32:
                        ok_pf = ggml_cuda_ar_allreduce_pf_push<float, float>(
                            p, backends, tensors, compute_flag, ne, use_bf16);
                        break;
                    case GGML_TYPE_F16:
                        ok_pf = ggml_cuda_ar_allreduce_pf_push<half, half>(
                            p, backends, tensors, compute_flag, ne, use_bf16);
                        break;
                    case GGML_TYPE_BF16:
                        ok_pf = use_bf16
                            ? ggml_cuda_ar_allreduce_pf_push<float, nv_bfloat16>(
                                  p, backends, tensors, compute_flag, ne, use_bf16)
                            : ggml_cuda_ar_allreduce_pf_push<nv_bfloat16, nv_bfloat16>(
                                  p, backends, tensors, compute_flag, ne, use_bf16);
                        break;
                    default:
                        GGML_ASSERT(false);
                }
                if (ok_pf) {
                    return true;
                }
            }
            bool ok_ring = true;
            switch (kernel_type) {
                case GGML_TYPE_F32:
                    ok_ring = ggml_cuda_ar_allreduce_ring<float, float>(
                        p, backends, tensors, compute_flag, ne, use_bf16);
                    break;
                case GGML_TYPE_F16:
                    ok_ring = ggml_cuda_ar_allreduce_ring<half, half>(
                        p, backends, tensors, compute_flag, ne, use_bf16);
                    break;
                case GGML_TYPE_BF16:
                    ok_ring = use_bf16
                        ? ggml_cuda_ar_allreduce_ring<float, nv_bfloat16>(
                              p, backends, tensors, compute_flag, ne, use_bf16)
                        : ggml_cuda_ar_allreduce_ring<nv_bfloat16, nv_bfloat16>(
                              p, backends, tensors, compute_flag, ne, use_bf16);
                    break;
                default:
                    GGML_ASSERT(false);
            }
            return ok_ring;
        }

        // Below the ring threshold: return false so the meta backend's
        // generic butterfly fallback handles this call (see the hybrid
        // dispatch note above).  GGML_CUDA_AR_FORCE_BUTTERFLY keeps the
        // in-tree P2P butterfly for the small sizes instead (diagnostics,
        // 2-device pipelines only; with n > 2 the fallback is the only
        // in-tree small path).
        if (n > 2 || !std::getenv("GGML_CUDA_AR_FORCE_BUTTERFLY")) {
            return false;
        }

        switch (input_type) {
            case GGML_TYPE_F32:
                return ggml_cuda_ar_allreduce_butterfly_p2p<float>(
                    p, backends, tensors, compute_flag, ne, use_bf16);
            case GGML_TYPE_F16:
                return ggml_cuda_ar_allreduce_butterfly_p2p<half>(
                    p, backends, tensors, compute_flag, ne, use_bf16);
            case GGML_TYPE_BF16:
                return ggml_cuda_ar_allreduce_butterfly_p2p<nv_bfloat16>(
                    p, backends, tensors, compute_flag, ne, use_bf16);
            default:
                GGML_ASSERT(false);
        }
        return true;
    }

    // No P2P below the ring threshold: on cc >= 70 the host-staging paths
    // below take over; on cc < 70 hand the call to the meta backend's
    // butterfly fallback (its peer copies are host-staged there, which is
    // safe -- P2P is not enabled).
    if (!p->host_staging) {
        return false;
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.  Only ev.ker is
        // still recorded at end-of-AR for acquire_slot's pool-wraparound check.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
