#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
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

// P2P ring path: wire size (bytes) of one slice -- its two halves each fit in
// one ring staging allocation.  Slices keep the in-flight P2P transfers short
// enough that the add kernels stay hidden behind the copy engines on
// ~3 GB/s PCIe links.
static constexpr size_t GGML_CUDA_AR_RING_SLICE_WIRE_BYTES = 16 * 1024 * 1024; // 16 MB

// Per-device ring staging size: one in-flight chunk (half a slice) at the
// widest wire type.
static constexpr size_t GGML_CUDA_AR_RING_BUF_BYTES =
    GGML_CUDA_AR_RING_SLICE_WIRE_BYTES / 2; // 8 MB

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
// Init / free
// ---------------------------------------------------------------------------

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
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

    // P2P ring path: direct GPU-to-GPU memory exchange over PCIe.  Both
    // capability checks and both enable calls must succeed (peer access is
    // per (device, peer) direction).  Already-enabled is the steady state when
    // the same device pair is re-initialized.
    bool p2p_ok = false;
    {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, devices[0], devices[1]) == cudaSuccess && can &&
            cudaDeviceCanAccessPeer(&can, devices[1], devices[0]) == cudaSuccess && can) {
            ggml_cuda_set_device(devices[0]);
            const cudaError_t rc0 = cudaDeviceEnablePeerAccess(devices[1], 0);
            ggml_cuda_set_device(devices[1]);
            const cudaError_t rc1 = cudaDeviceEnablePeerAccess(devices[0], 0);
            p2p_ok = (rc0 == cudaSuccess || rc0 == cudaErrorPeerAccessAlreadyEnabled) &&
                     (rc1 == cudaSuccess || rc1 == cudaErrorPeerAccessAlreadyEnabled);
        }
        (void) cudaGetLastError();  // clear sticky errors (e.g. peer access already enabled)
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
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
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
// P2P ring all-reduce (2 devices): the reduced value of each element is
// computed exactly once, on the chunk owner, and broadcast to the peer.
//
//   round 1: each device sends one half of the slice over P2P into the
//            peer's ring_buf (device 0 sends the second half, device 1 the
//            first); each receiver adds the received half into its local
//            copy of that half.
//   round 2: each device's now-reduced half is copied straight into the
//            peer's tensor, so both devices end bit-identical without any
//            cross-device rounding agreement.
//
// All work for device i runs on its AR stream (streams[i]); P2P copies are
// enqueued with the RECVING device current.  Tensors larger than the slice
// cap are processed by an outer loop over disjoint element ranges; the ring
// buffers hold one in-flight chunk, so slices cannot overlap.  The ev_pool
// h2d/ker handoff orders each compute stream behind the ring work for the
// next AR.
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

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
    }

    // Inactive shards contribute zeros.  F32 tensors with the BF16 round-trip
    // active were already zeroed up-front by the dispatcher; zero the rest
    // here on the compute stream, ahead of wait_for_compute.
    if (!use_bf16) {
        const size_t zero_bytes = ggml_nbytes(tensors[0]);
        for (int i = 0; i < 2; ++i) {
            if (!compute[i]) {
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, zero_bytes, cuda_ctx[i]->stream()));
            }
        }
    }

    for (int i = 0; i < 2; ++i) {
        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
    }

    if constexpr (std::is_same_v<T_dst, float>) {
        ggml_cuda_ar_verify_pre(p, tensors, ne);
    }

    const size_t  wire_size = sizeof(T_wire);
    const size_t  dst_size  = sizeof(T_dst);
    const int64_t max_slice_elems = (int64_t) (GGML_CUDA_AR_RING_SLICE_WIRE_BYTES / wire_size);
    GGML_ASSERT(max_slice_elems > 1);

    const int block_size = 256;

    for (int64_t start = 0; start < ne; start += max_slice_elems) {
        const int64_t n_total = std::min(max_slice_elems, ne - start);
        const int64_t n0 = n_total / 2;    // first half  (dev 1 -> dev 0)
        const int64_t n1 = n_total - n0;   // second half (dev 0 -> dev 1)
        GGML_ASSERT((size_t) n0 * wire_size <= p->ring_buf_bytes);
        GGML_ASSERT((size_t) n1 * wire_size <= p->ring_buf_bytes);

        // Device i sends the slice half at send_offs[i] with send_elems[i]
        // elements and receives the other half into ring_buf[i].
        const int64_t send_offs[2]  = { n0, 0 };
        const int64_t send_elems[2] = { n1, n0 };
        const int64_t recv_elems[2] = { n0, n1 };
        const int64_t recv_offs[2]  = { 0, n0 };

        // (1) sender prep: convert the send half to the wire type on the
        // sender's own stream (so the send below needs no cross-stream
        // event), then record the readiness marker the peer waits on.
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (sizeof(T_wire) != sizeof(T_dst)) {
                const T_dst * src = reinterpret_cast<const T_dst *>(tensors[i]->data) + start + send_offs[i];
                T_wire * wire = reinterpret_cast<T_wire *>(p->ring_send[i]);
                int nb = (int) ((send_elems[i] + block_size - 1) / block_size);
                if (nb > 1024) { nb = 1024; }
                ggml_cuda_ar_ring_convert_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[i]>>>(
                    src, wire, (int) send_elems[i]);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaEventRecord(p->ring_send_ev[i], p->streams[i]));
        }

        // (2)+(3) round 1: each device pulls the peer's send half into its
        // own ring_buf and adds it into the local copy, all on its own
        // stream after the peer's readiness marker.
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ring_send_ev[peer]));

            const T_wire * src = (sizeof(T_wire) == sizeof(T_dst))
                ? reinterpret_cast<const T_wire *>(tensors[peer]->data) + start + send_offs[peer]
                : reinterpret_cast<const T_wire *>(p->ring_send[peer]);
            T_wire * dst_wire = reinterpret_cast<T_wire *>(p->ring_buf[i]);
            CUDA_CHECK(cudaMemcpyPeerAsync(
                dst_wire, p->devices[i],
                src, p->devices[peer],
                (size_t) send_elems[peer] * wire_size,
                p->streams[i]));

            // Readback fence: refresh the receiver-side state for the chunk
            // the add kernel is about to read (see ggml_cuda_ar_p2p_readback).
            if (!ggml_cuda_ar_p2p_readback(p, i, dst_wire, (size_t) send_elems[peer] * wire_size)) {
                return false;
            }

            T_dst * dst  = reinterpret_cast<T_dst *>(tensors[i]->data) + start + recv_offs[i];
            T_wire * wire = reinterpret_cast<T_wire *>(p->ring_buf[i]);
            int nb = (int) ((recv_elems[i] + block_size - 1) / block_size);
            if (nb > 1024) { nb = 1024; }
            ggml_cuda_ar_ring_add_kernel<T_dst, T_wire><<<nb, block_size, 0, p->streams[i]>>>(
                dst, wire, (int) recv_elems[i]);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(p->ring_red_ev[i], p->streams[i]));
        }

        // (4) round 2: each device's reduced half is the half it RECEIVED and
        // added in round 1 (at recv_offs[peer] on the peer); the peer sends
        // that reduced value back into the receiver's matching slot (the
        // receiver's own send half, at send_offs[i]).  Both devices end up
        // with the identical reduced tensor.
        for (int i = 0; i < 2; ++i) {
            const int peer = 1 - i;
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ring_red_ev[peer]));

            T_dst * dst = reinterpret_cast<T_dst *>(tensors[i]->data) + start + send_offs[i];
            const T_dst * src = reinterpret_cast<const T_dst *>(tensors[peer]->data) + start + recv_offs[peer];
            CUDA_CHECK(cudaMemcpyPeerAsync(
                dst, p->devices[i],
                src, p->devices[peer],
                (size_t) send_elems[i] * dst_size,
                p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ring_copy_ev[i], p->streams[i]));
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ring_copy_ev[peer]));
        }
    }

    // Readback fence for the round-2 P2P writes: refresh the receiver-side
    // state for the full tensor before the compute streams read it.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (!ggml_cuda_ar_p2p_readback(p, i, tensors[i]->data, (size_t) ne * sizeof(T_dst))) {
            return false;
        }
    }

    // Hand off to the compute streams (they pick the tensors up from here)
    // and record ker for acquire_slot's pool-wraparound sync.
    for (int i = 0; i < 2; ++i) {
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

// DEBUG: GGML_CUDA_AR_VERIFY=1 -- F32-only debug hooks.  The pre-capture
// (call after wait_for_compute, so the D2H on the AR stream is ordered
// behind the producer work) and the post-check run for the first few ARs:
// shards must agree element-wise, and each shard must equal pre0 + pre1.
struct ggml_cuda_ar_verify_state {
    uint64_t count = 0;      // ARs started (begin() increments once per AR)
    uint64_t skip = 0;
    bool skip_init = false;
    bool have_pre = false;   // pre captured for the AR currently in flight
    std::vector<float> pre0, pre1;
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
        return idx >= skip && idx < skip + 1700;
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
    st.pre0.resize(ne);
    st.pre1.resize(ne);
    ggml_cuda_set_device(p->devices[0]);
    CUDA_CHECK(cudaMemcpyAsync(st.pre0.data(), tensors[0]->data, ne * sizeof(float),
                               cudaMemcpyDeviceToHost, p->streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(p->streams[0]));
    ggml_cuda_set_device(p->devices[1]);
    CUDA_CHECK(cudaMemcpyAsync(st.pre1.data(), tensors[1]->data, ne * sizeof(float),
                               cudaMemcpyDeviceToHost, p->streams[1]));
    CUDA_CHECK(cudaStreamSynchronize(p->streams[1]));
    st.have_pre = true;
    if (const char * dump_prefix = std::getenv("GGML_CUDA_AR_DUMP")) {
        char path[4096];
        std::snprintf(path, sizeof(path), "%s_%llu_0.bin", dump_prefix, (unsigned long long) idx);
        FILE * f0 = std::fopen(path, "wb");
        if (f0) {
            std::fwrite(st.pre0.data(), sizeof(float), ne, f0);
            std::fclose(f0);
        }
        std::snprintf(path, sizeof(path), "%s_%llu_1.bin", dump_prefix, (unsigned long long) idx);
        FILE * f1 = std::fopen(path, "wb");
        if (f1) {
            std::fwrite(st.pre1.data(), sizeof(float), ne, f1);
            std::fclose(f1);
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
    const uint64_t n = st.count - 1;
    std::vector<float> a(ne), b(ne);
    ggml_cuda_set_device(p->devices[0]);
    CUDA_CHECK(cudaStreamSynchronize(p->streams[0]));
    CUDA_CHECK(cudaMemcpy(a.data(), tensors[0]->data, ne * sizeof(float), cudaMemcpyDeviceToHost));
    ggml_cuda_set_device(p->devices[1]);
    CUDA_CHECK(cudaStreamSynchronize(p->streams[1]));
    CUDA_CHECK(cudaMemcpy(b.data(), tensors[1]->data, ne * sizeof(float), cudaMemcpyDeviceToHost));
    long bad_ab = 0, bad_sum0 = 0, bad_sum1 = 0, first = -1;
    for (int64_t i = 0; i < ne; ++i) {
        if (a[i] != b[i]) {
            if (first < 0) {
                first = (long) i;
            }
            if (bad_ab < 4) {
                fprintf(stderr, "[ar_verify] AR#%llu %s idx %lld: A=%.9g B=%.9g\n",
                        (unsigned long) n, where, (long long) i, (double) a[i], (double) b[i]);
            }
            ++bad_ab;
        }
        const float want = st.pre0[i] + st.pre1[i];
        if (a[i] != want) {
            ++bad_sum0;
        }
        if (b[i] != want) {
            ++bad_sum1;
        }
    }
    fprintf(stderr,
            "[ar_verify] AR#%llu %s ne=%lld: shards %s (%ld) sum0 %s (%ld) sum1 %s (%ld) first %ld\n",
            (unsigned long) n, where, (long long) ne,
            bad_ab ? "MISMATCH" : "equal", bad_ab,
            bad_sum0 ? "BAD" : "ok", bad_sum0,
            bad_sum1 ? "BAD" : "ok", bad_sum1, first);
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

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
        fprintf(stderr, "[ar_verify] #%llu %s ne=%lld type=%d use_bf16=%d nbytes=%zu ring=%d flags=[%d,%d]\n",
                (unsigned long long) p->call_count,
                tensors[0]->name ? tensors[0]->name : "?",
                (long long) ne, (int) input_type, (int) use_bf16, nbytes,
                (p->p2p && (p->ring_threshold == 0 || nbytes >= p->ring_threshold)) ? 1 : 0,
                (int) compute_flag[0], (int) compute_flag[1]);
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
        // dispatch note above).
        if (!std::getenv("GGML_CUDA_AR_FORCE_BUTTERFLY")) {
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
