// Stand-alone timing harness for `nemo_moe_routed` (kernels/cpu/nemo_moe_cpu.c).
//
// Maps one layer's expert records from a file (a `.kew` shard or a checkpoint
// shard) and calls the kernel with a fresh random set of experts every time,
// which is the memory traffic of real decoding: about 33 MB per call that is
// not in the CPU caches. Prints the median time per call and the implied read
// rate. Needs no GPU.
//
//   cc -O2 -pthread -I<kern-edge>/include tests/bench/bench_moe_cpu.c -ldl -o build/bench_moe_cpu
//   build/bench_moe_cpu <kernel.so> <file> <byte offset> [threads=5] [calls=400] [layers=1]
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <kern_edge_cpu_abi.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { LATENT = 768, HIDDEN = 4096, TOP_K = 10, NUM_EXPERTS = 512, MAX_BUFS = 32, MAX_THREADS = 64 };
#define RECORD_BYTES ((size_t)(2 * (HIDDEN * LATENT / 2) + HIDDEN * LATENT / 32 + LATENT * HIDDEN / 32))

typedef struct Args {
    const uint8_t* layer_bufs[MAX_BUFS];
    const float* io_x;
    const int32_t* io_ids;
    float* io_y;
    uint64_t watch_value;
    uint32_t latent, hidden, top_k, num_experts, split_slot[2], split_records[2], flags, tokens;
} Args;

typedef struct Pool {
    pthread_t threads[MAX_THREADS];
    uint32_t num;
    atomic_uint generation;
    atomic_uint next;
    atomic_uint done;
    atomic_int stop;
    uint32_t total;
    kern_cpu_task_fn_t fn;
    void* user;
} Pool;

static Pool g_pool;

static void pool_drain(uint32_t worker) {
    for (;;) {
        uint32_t c = atomic_fetch_add(&g_pool.next, 1u);
        if (c >= g_pool.total) {
            break;
        }
        g_pool.fn(worker, c, g_pool.user);
        atomic_fetch_add(&g_pool.done, 1u);
    }
}

static void* pool_main(void* arg) {
    uint32_t worker = (uint32_t)(uintptr_t)arg;
    uint32_t seen = 0;
    while (!atomic_load(&g_pool.stop)) {
        uint32_t gen = atomic_load(&g_pool.generation);
        if (gen == seen) {
            __builtin_ia32_pause();
            continue;
        }
        seen = gen;
        pool_drain(worker);
    }
    return NULL;
}

static void pool_run(void* handle, uint32_t total, kern_cpu_task_fn_t fn, void* user) {
    (void)handle;
    g_pool.total = total;
    g_pool.fn = fn;
    g_pool.user = user;
    atomic_store(&g_pool.done, 0u);
    atomic_store(&g_pool.next, 0u);
    atomic_fetch_add(&g_pool.generation, 1u);
    pool_drain(0);
    while (atomic_load(&g_pool.done) < total) {
        __builtin_ia32_pause();
    }
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void* a, const void* b) {
    double x = *(const double*)a;
    double y = *(const double*)b;
    return (x > y) - (x < y);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <kernel.so> <file> <byte offset> [threads=5] [calls=400] [layers=1]\n", argv[0]);
        return 2;
    }
    const size_t offset = strtoull(argv[3], NULL, 10);
    const uint32_t threads = argc > 4 ? (uint32_t)atoi(argv[4]) : 5u;
    const uint32_t calls = argc > 5 ? (uint32_t)atoi(argv[5]) : 400u;
    const uint32_t layers = argc > 6 ? (uint32_t)atoi(argv[6]) : 1u;
    if (threads < 1 || threads > MAX_THREADS || layers < 1 || layers > MAX_BUFS || calls < 1) {
        fprintf(stderr, "bad thread, call or layer count\n");
        return 2;
    }
    void* so = dlopen(argv[1], RTLD_NOW);
    if (so == NULL) {
        fprintf(stderr, "dlopen: %s\n", dlerror());
        return 1;
    }
    kern_cpu_op_fn_t op = (kern_cpu_op_fn_t)dlsym(so, "nemo_moe_routed");
    if (op == NULL) {
        fprintf(stderr, "nemo_moe_routed not exported\n");
        return 1;
    }
    int fd = open(argv[2], O_RDONLY);
    const size_t layer_bytes = (size_t)NUM_EXPERTS * RECORD_BYTES;
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    const size_t lead = offset % page;
    uint8_t* map = fd < 0 ? MAP_FAILED : mmap(NULL, lead + layers * layer_bytes, PROT_READ, MAP_SHARED, fd, (off_t)(offset - lead));
    if (map == MAP_FAILED) {
        perror("open/mmap");
        return 1;
    }
    static _Alignas(64) float x[LATENT], y[16 * LATENT];
    static int32_t ids[16];
    Args a;
    memset(&a, 0, sizeof a);
    for (uint32_t l = 0; l < layers; ++l) {
        a.layer_bufs[l] = map + lead + (size_t)l * layer_bytes;
    }
    a.io_x = x;
    a.io_ids = ids;
    a.io_y = y;
    a.latent = LATENT;
    a.hidden = HIDDEN;
    a.top_k = TOP_K;
    a.num_experts = NUM_EXPERTS;
    a.split_slot[0] = a.split_slot[1] = 0xFFFFFFFFu;
    a.flags = 1u | (getenv("BENCH_COLS") != NULL ? 2u : 0u);
    a.tokens = 1u;

    g_pool.num = threads;
    for (uint32_t t = 1; t < threads; ++t) {
        pthread_create(&g_pool.threads[t], NULL, pool_main, (void*)(uintptr_t)t);
    }
    KernCpuCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.abi_version = KERN_EDGE_CPU_ABI_VERSION;
    ctx.struct_size = sizeof ctx;
    ctx.num_workers = threads;
    ctx.num_numa_nodes = 1;
    ctx.parallel_for = pool_run;
    ctx.parallel_steal = pool_run;

    // BENCH_COLS (environment): the file holds W2 by columns (profiles with expert_cols).
    // BENCH_TOPK / BENCH_POOL: experts per call and how many distinct
    // experts to draw from. A pool equal to top_k keeps the weights cache-resident.
    const uint32_t top_k = getenv("BENCH_TOPK") != NULL ? (uint32_t)atoi(getenv("BENCH_TOPK")) : TOP_K;
    const uint32_t pool = getenv("BENCH_POOL") != NULL ? (uint32_t)atoi(getenv("BENCH_POOL")) : NUM_EXPERTS;
    a.top_k = top_k;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    double* times = malloc(sizeof(double) * calls);
    double checksum = 0.0;
    for (uint32_t c = 0; c < calls + 8u; ++c) {
        for (uint32_t i = 0; i < LATENT; ++i) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            x[i] = (float)((int32_t)(rng >> 40) % 2000) * 1e-3f;
        }
        for (uint32_t i = 0; i < top_k;) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            int32_t e = (int32_t)((rng >> 33) % pool);
            int dup = 0;
            for (uint32_t j = 0; j < i; ++j) {
                dup |= ids[j] == e;
            }
            if (!dup) {
                ids[i++] = e;
            }
        }
        const uint32_t slot = c % layers;
        a.watch_value = (uint64_t)(slot + 1u) << 48u;
        ctx.watch_value = a.watch_value;
        ctx.step_id = c;
        const double t0 = now_ms();
        const int32_t rc = op((const uint8_t*)&a, (uint32_t)sizeof a, &ctx);
        const double dt = now_ms() - t0;
        if (rc != 0) {
            fprintf(stderr, "kernel returned %d\n", rc);
            return 1;
        }
        if (c >= 8u) {
            times[c - 8u] = dt;
        }
        checksum += (double)y[c % LATENT];
    }
    atomic_store(&g_pool.stop, 1);
    qsort(times, calls, sizeof(double), cmp_double);
    const double med = times[calls / 2u];
    const double mb = (double)top_k * (double)RECORD_BYTES / 1e6;
    printf("{\"threads\": %u, \"calls\": %u, \"layers\": %u, \"median_ms\": %.3f, \"p10_ms\": %.3f, \"p90_ms\": %.3f, \"gb_per_s\": %.1f, "
           "\"checksum\": %.6e}\n",
           threads, calls, layers, med, times[calls / 10u], times[calls * 9u / 10u], mb / med, checksum);
    return 0;
}
