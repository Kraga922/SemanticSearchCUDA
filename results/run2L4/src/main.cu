#include "common.cuh"
#include "kernels.cuh"
#include "reference.hpp"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool launch_baseline_wrap(const float* dQ, const float* dD, float* dS,
                          int Q, int D, int K, cudaStream_t s) {
    launch_baseline(dQ, dD, dS, Q, D, K, s);
    return true;
}

bool launch_coalesced_wrap(const float* dQ, const float* dDT, float* dS,
                           int Q, int D, int K, cudaStream_t s) {
    launch_coalesced(dQ, dDT, dS, Q, D, K, s);
    return true;
}

struct KernelEntry {
    const char* name;
    bool needs_transpose;
    bool (*launch)(const float*, const float*, float*, int, int, int,
                   cudaStream_t);
    int (*blocks_per_sm)();
    int (*threads_per_block)();
    const char* description;
};

const KernelEntry kRegistry[] = {
    {"baseline", false, launch_baseline_wrap, blocks_per_sm_baseline,
     threads_per_block_baseline,
     "One thread/score; Q broadcast, uncoalesced D[j*K+k], coalesced S"},
    {"coalesced", true, launch_coalesced_wrap, blocks_per_sm_coalesced,
     threads_per_block_coalesced,
     "One thread/score; Q broadcast, coalesced D_T[k*D+j], coalesced S"},
    {"tiled", true, launch_tiled, blocks_per_sm_tiled,
     threads_per_block_tiled, "32x32 shared-memory tiled matmul"},
    {"coarsened", true, launch_coarsened, blocks_per_sm_coarsened,
     threads_per_block_coarsened,
     "32x128 tiled + C=4 register-coarsened matmul"},
    {"regtile", true, launch_regtile, blocks_per_sm_regtile,
     threads_per_block_regtile,
     "128x128 tiled + 8x8 2D register-tiled matmul (float4)"},
    {"warptile", true, launch_warptile, blocks_per_sm_warptile,
     threads_per_block_warptile,
     "128x128 block / 64x32 warp / 2x2 x (4x4) thread warp-tiled matmul"},
    {"hybrid", true, launch_hybrid, blocks_per_sm_hybrid,
     threads_per_block_hybrid,
     "256x128 warp-tiled + 8x8 reg-tiled + float4 + double-buffered smem"},
    {"miss", true, launch_miss, blocks_per_sm_miss, threads_per_block_miss,
     "Over-coarsened C=256 kernel (register spills / low occupancy)"},
};

constexpr size_t kNumKernels = sizeof(kRegistry) / sizeof(kRegistry[0]);

// Realistic off-by-k boundary bug: zeroes the last `corrupt_cols` of S.
__global__ void corrupt_last_cols_kernel(float* __restrict__ S_mat,
                                         int Q, int D, int corrupt_cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= Q || c >= corrupt_cols) return;
    const int j = D - corrupt_cols + c;
    if (j >= 0 && j < D) {
        S_mat[static_cast<size_t>(i) * D + j] = 0.0f;
    }
}

struct CliConfig {
    int Q = 1000, D = 50000, K = 384;
    uint64_t seed = 1;
    std::string kernel = "all";
    int warmup = 5, reps = 15, verify_rows = 0, gpus = 1;
    bool inject_bug = false, copy_bench = false, props = false;
    std::string csv_path;
};

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --Q <int>           Query vectors (default: 1000)\n"
        "  --D <int>           Document vectors (default: 50000)\n"
        "  --K <int>           Embedding dimension (default: 384)\n"
        "  --seed <uint64>     RNG seed (default: 1)\n"
        "  --kernel <name>     cpu|baseline|coalesced|tiled|coarsened|regtile|warptile|hybrid|miss|all\n"
        "  --warmup <int>      Warmup launches (default: 5)\n"
        "  --reps <int>        Timed repetitions (default: 15)\n"
        "  --verify-rows <int> Rows verified vs FP64 CPU ref (0=auto)\n"
        "  --gpus <int>        GPUs for Q-row data parallelism (default: 1)\n"
        "  --inject-bug        Zero last 7 cols of S to test bug detection\n"
        "  --copy-bench        Measure D2D copy bandwidth ceiling\n"
        "  --props             Print GPU properties\n"
        "  --csv <path>        Append summary rows to CSV\n"
        "  --help, -h          Show this help message\n",
        prog);
}

bool parse_int(const char* s, int& out, int min_val) {
    if (!s || !*s) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_val || v > INT_MAX) {
        return false;
    }
    out = static_cast<int>(v);
    return true;
}

bool parse_u64(const char* s, uint64_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_cli(int argc, char** argv, CliConfig& cfg, bool& show_help) {
    show_help = false;
    auto next_val = [&](int& i, const char* flag) -> const char* {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "Error: %s requires an argument.\n", flag);
            return nullptr;
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            show_help = true;
            return true;
        } else if (a == "--Q") {
            if (!parse_int(next_val(i, "--Q"), cfg.Q, 1)) return false;
        } else if (a == "--D") {
            if (!parse_int(next_val(i, "--D"), cfg.D, 1)) return false;
        } else if (a == "--K") {
            if (!parse_int(next_val(i, "--K"), cfg.K, 1)) return false;
        } else if (a == "--seed") {
            if (!parse_u64(next_val(i, "--seed"), cfg.seed)) return false;
        } else if (a == "--warmup") {
            if (!parse_int(next_val(i, "--warmup"), cfg.warmup, 0)) return false;
        } else if (a == "--reps") {
            if (!parse_int(next_val(i, "--reps"), cfg.reps, 1)) return false;
        } else if (a == "--verify-rows") {
            if (!parse_int(next_val(i, "--verify-rows"), cfg.verify_rows, 1))
                return false;
        } else if (a == "--gpus") {
            if (!parse_int(next_val(i, "--gpus"), cfg.gpus, 1)) return false;
        } else if (a == "--kernel") {
            const char* v = next_val(i, "--kernel");
            if (!v) return false;
            bool ok = (std::string(v) == "cpu" || std::string(v) == "all");
            for (size_t k = 0; k < kNumKernels; ++k) {
                if (std::string(v) == kRegistry[k].name) ok = true;
            }
            if (!ok) {
                std::fprintf(stderr, "Error: invalid --kernel '%s'.\n", v);
                return false;
            }
            cfg.kernel = v;
        } else if (a == "--inject-bug") {
            cfg.inject_bug = true;
        } else if (a == "--copy-bench") {
            cfg.copy_bench = true;
        } else if (a == "--props") {
            cfg.props = true;
        } else if (a == "--csv") {
            const char* v = next_val(i, "--csv");
            if (!v || !*v) return false;
            cfg.csv_path = v;
        } else {
            std::fprintf(stderr, "Error: unknown argument '%s'.\n", a.c_str());
            return false;
        }
    }
    return true;
}

void print_device_props(int dev, const cudaDeviceProp& p) {
    int mem_khz = 0, rt = 0, drv = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    double bw = 2.0 * mem_khz * 1000.0 * (p.memoryBusWidth / 8.0) / 1.0e9;

    std::printf("=== CUDA Device %d Properties ===\n", dev);
    std::printf("Device / CC             : %s (%d.%d)\n", p.name, p.major, p.minor);
    std::printf("SM count / Warp size    : %d / %d\n", p.multiProcessorCount, p.warpSize);
    std::printf("Max threads (SM / blk)  : %d / %d\n", p.maxThreadsPerMultiProcessor, p.maxThreadsPerBlock);
    std::printf("Regs (SM / blk)         : %d / %d\n", p.regsPerMultiprocessor, p.regsPerBlock);
    std::printf("Shared mem (SM / blk)   : %zu B (%.1f KiB) / %zu B (%.1f KiB)\n",
                p.sharedMemPerMultiprocessor, p.sharedMemPerMultiprocessor / 1024.0,
                p.sharedMemPerBlock, p.sharedMemPerBlock / 1024.0);
    std::printf("Mem clock / Bus / BW    : %.2f MHz / %d-bit / %.2f GB/s\n",
                mem_khz / 1000.0, p.memoryBusWidth, bw);
    std::printf("L2 / Global mem         : %.2f MiB / %.2f GiB\n",
                p.l2CacheSize / (1024.0 * 1024.0),
                p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::printf("CUDA runtime / driver   : %d.%d / %d.%d\n\n",
                rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
}

double run_copy_benchmark(int warmup, int reps, cudaStream_t stream) {
    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    size_t bytes = 256ULL * 1024ULL * 1024ULL;
    if (free_b < bytes * 3) bytes = (free_b / 4) & ~size_t(4095);
    if (bytes == 0) {
        std::fprintf(stderr, "Error: insufficient memory for --copy-bench.\n");
        std::exit(EXIT_FAILURE);
    }
    void *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemsetAsync(d_src, 0x3f, bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(d_dst, 0x00, bytes, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int w = 0; w < warmup; ++w) {
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<double> samples(reps);
    for (int r = 0; r < reps; ++r) {
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaDeviceSynchronize());
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples[r] = ms;
    }
    TimingStats st = compute_timing_stats(samples);
    double gbs = (2.0 * bytes) / (st.median * 1.0e-3) / 1.0e9;
    std::printf("=== D2D Copy Ceiling (--copy-bench) ===\n");
    std::printf("Buffer: %.1f MiB | Median/IQR: %.4f/%.4f ms | Ceiling: %.2f GB/s (%.2f%% of 300 GB/s)\n\n",
                bytes / (1024.0 * 1024.0), st.median, st.iqr, gbs, 100.0 * gbs / kL4PeakBwGBs);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    return gbs;
}

enum class KernelStatus { kStub, kFailed, kPassed };

struct KernelRecord {
    std::string name;
    KernelStatus status = KernelStatus::kStub;
    double rel_err = 0.0;
    TimingStats k_stats, e2e_stats;
    double h2d_ms = 0.0, tr_ms = 0.0, d2h_ms = 0.0, comm_frac = 0.0;
    double gflops = 0.0, bw_gbs = 0.0, pct_bw = 0.0, pct_copy = -1.0, pct_flops = 0.0;
    int blocks_per_sm = -1;
    double occ_pct = -1.0;
};

// One GPU's slice of query rows [q_start, q_start + q_local).
struct GpuSlice {
    int dev = 0, q_start = 0, q_local = 0;
    cudaStream_t stream = nullptr;
    float *dQ = nullptr, *dD = nullptr, *dDT = nullptr, *dS = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr;
};

void write_csv(const std::string& path, const CliConfig& cfg,
               const CpuReferenceResult& ref, const std::vector<KernelRecord>& recs,
               double base_ms, double copy_gbs, double tr_ms) {
    bool need_hdr = false;
    {
        std::ifstream fin(path, std::ios::binary | std::ios::ate);
        if (!fin.good() || fin.tellg() <= 0) need_hdr = true;
    }
    std::ofstream fout(path, std::ios::app);
    if (!fout.is_open()) {
        std::fprintf(stderr, "Error: cannot open CSV '%s'.\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (need_hdr) {
        fout << "Q,D,K,seed,gpus,kernel,status,rel_err,verify_mode,verify_rows,"
                "cpu_1t_full_ms,cpu_omp_full_ms,omp_threads,"
                "kernel_median_ms,kernel_min_ms,kernel_max_ms,kernel_iqr_ms,"
                "speedup_vs_baseline,e2e_median_ms,e2e_iqr_ms,"
                "e2e_speedup_vs_cpu_1t,e2e_speedup_vs_cpu_omp,"
                "h2d_ms,transpose_ms,d2h_ms,comm_fraction,"
                "achieved_gflops,achieved_gbs,pct_l4_bw,pct_copy_ceiling,"
                "pct_l4_flops,blocks_per_sm,occupancy_pct,copy_ceiling_gbs,"
                "standalone_transpose_ms\n";
    }
    const char* vmode = ref.is_full_verify ? "full" : "subset";
    for (const auto& r : recs) {
        const char* st = (r.status == KernelStatus::kPassed) ? "PASS"
                       : (r.status == KernelStatus::kFailed ? "FAIL" : "STUB");
        fout << cfg.Q << "," << cfg.D << "," << cfg.K << "," << cfg.seed << ","
             << cfg.gpus << "," << r.name << "," << st << ",";
        if (r.status != KernelStatus::kPassed) {
            if (r.status == KernelStatus::kStub) fout << "NA,";
            else fout << std::scientific << std::setprecision(6) << r.rel_err << std::defaultfloat << ",";
            fout << vmode << "," << ref.verify_rows.size() << ","
                 << ref.single_thread_full_ms << "," << ref.omp_full_ms << "," << ref.omp_threads
                 << ",NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,NA,"
                 << r.blocks_per_sm << "," << r.occ_pct << "," << copy_gbs << "," << tr_ms << "\n";
            continue;
        }
        double sp_b = (base_ms > 0.0) ? (base_ms / r.k_stats.median) : -1.0;
        fout << std::scientific << std::setprecision(6) << r.rel_err << std::defaultfloat << ","
             << vmode << "," << ref.verify_rows.size() << ","
             << ref.single_thread_full_ms << "," << ref.omp_full_ms << "," << ref.omp_threads << ","
             << std::fixed << std::setprecision(6)
             << r.k_stats.median << "," << r.k_stats.min << "," << r.k_stats.max << "," << r.k_stats.iqr << ","
             << sp_b << "," << r.e2e_stats.median << "," << r.e2e_stats.iqr << ","
             << (ref.single_thread_full_ms / r.e2e_stats.median) << ","
             << (ref.omp_full_ms / r.e2e_stats.median) << ","
             << r.h2d_ms << "," << r.tr_ms << "," << r.d2h_ms << "," << r.comm_frac << ","
             << r.gflops << "," << r.bw_gbs << "," << r.pct_bw << "," << r.pct_copy << ","
             << r.pct_flops << "," << r.blocks_per_sm << "," << r.occ_pct << ","
             << copy_gbs << "," << tr_ms << "\n";
    }
}

std::string fmt_x(double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(2) << v << "x";
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
    CliConfig cfg;
    bool show_help = false;
    if (!parse_cli(argc, argv, cfg, show_help)) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }
    if (show_help) {
        print_usage(argv[0]);
        return EXIT_SUCCESS;
    }

    const bool cpu_only = (cfg.kernel == "cpu");
    const bool need_gpu = !cpu_only || cfg.props || cfg.copy_bench;
    cudaDeviceProp prop0{};
    double copy_gbs = -1.0;

    if (need_gpu) {
        int ndev = 0;
        CUDA_CHECK(cudaGetDeviceCount(&ndev));
        if (cfg.gpus > ndev) {
            std::fprintf(stderr, "Error: requested --gpus %d, found %d GPU(s).\n", cfg.gpus, ndev);
            return EXIT_FAILURE;
        }
        CUDA_CHECK(cudaGetDeviceProperties(&prop0, 0));
        if (cfg.props) {
            for (int g = 0; g < cfg.gpus; ++g) {
                cudaDeviceProp gp{};
                CUDA_CHECK(cudaGetDeviceProperties(&gp, g));
                print_device_props(g, gp);
            }
        }
        if (cfg.copy_bench) {
            cudaStream_t s0 = nullptr;
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamCreate(&s0));
            copy_gbs = run_copy_benchmark(cfg.warmup, cfg.reps, s0);
            CUDA_CHECK(cudaStreamDestroy(s0));
        }
    }

    std::printf("=== Configuration ===\n"
                "Q=%d, D=%d, K=%d, seed=%llu, kernel=%s, gpus=%d, warmup=%d, reps=%d%s\n\n",
                cfg.Q, cfg.D, cfg.K, static_cast<unsigned long long>(cfg.seed),
                cfg.kernel.c_str(), cfg.gpus, cfg.warmup, cfg.reps,
                cfg.inject_bug ? ", inject-bug=ON" : "");

    std::vector<float> hQ, hD;
    generate_dataset(cfg.Q, cfg.D, cfg.K, cfg.seed, hQ, hD);
    CpuReferenceResult ref = run_cpu_reference(hQ.data(), hD.data(), cfg.Q, cfg.D, cfg.K, cfg.seed, cfg.verify_rows);

    std::printf("=== CPU FP64 Reference ===\n");
    std::printf("Verify mode             : %s (%zu of %d rows)\n",
                ref.is_full_verify ? "full" : "subset", ref.verify_rows.size(), cfg.Q);
    std::printf("Single-thread CPU time  : %.3f ms\n", ref.single_thread_ms);
    std::printf("OpenMP CPU time         : %.3f ms (%d threads)\n", ref.omp_ms, ref.omp_threads);
    if (!ref.is_full_verify) {
        std::printf("Estimated full-Q 1T/OMP : %.3f ms / %.3f ms\n",
                    ref.single_thread_full_ms, ref.omp_full_ms);
    }
    std::printf("\n");
    if (cpu_only) return EXIT_SUCCESS;

    std::vector<const KernelEntry*> selected;
    bool need_tr = false;
    for (size_t i = 0; i < kNumKernels; ++i) {
        if (cfg.kernel == "all" || cfg.kernel == kRegistry[i].name) {
            selected.push_back(&kRegistry[i]);
            if (kRegistry[i].needs_transpose) need_tr = true;
        }
    }

    // Partition Q rows across cfg.gpus GPUs and allocate per-GPU buffers.
    const int P = cfg.gpus;
    std::vector<GpuSlice> slices(P);
    const size_t bytes_D = static_cast<size_t>(cfg.D) * cfg.K * sizeof(float);
    int offset = 0;
    for (int g = 0; g < P; ++g) {
        GpuSlice& s = slices[g];
        s.dev = g;
        s.q_start = offset;
        s.q_local = cfg.Q / P + (g < (cfg.Q % P) ? 1 : 0);
        offset += s.q_local;
        if (P > 1) std::printf("GPU %d slice             : Q_local=%d rows [%d, %d)\n", g, s.q_local, s.q_start, offset);
        if (s.q_local == 0) continue;

        CUDA_CHECK(cudaSetDevice(g));
        CUDA_CHECK(cudaStreamCreate(&s.stream));
        CUDA_CHECK(cudaMalloc(&s.dQ, static_cast<size_t>(s.q_local) * cfg.K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&s.dD, bytes_D));
        CUDA_CHECK(cudaMalloc(&s.dS, static_cast<size_t>(s.q_local) * cfg.D * sizeof(float)));
        if (need_tr) CUDA_CHECK(cudaMalloc(&s.dDT, bytes_D));
        CUDA_CHECK(cudaEventCreate(&s.ev0));
        CUDA_CHECK(cudaEventCreate(&s.ev1));
        CUDA_CHECK(cudaEventCreate(&s.ev2));
        CUDA_CHECK(cudaEventCreate(&s.ev3));
        CUDA_CHECK(cudaEventCreate(&s.ev4));
        CUDA_CHECK(cudaMemcpyAsync(s.dQ, hQ.data() + static_cast<size_t>(s.q_start) * cfg.K,
                                   static_cast<size_t>(s.q_local) * cfg.K * sizeof(float),
                                   cudaMemcpyHostToDevice, s.stream));
        CUDA_CHECK(cudaMemcpyAsync(s.dD, hD.data(), bytes_D, cudaMemcpyHostToDevice, s.stream));
    }
    if (P > 1) std::printf("\n");
    for (auto& s : slices) {
        if (s.q_local == 0) continue;
        CUDA_CHECK(cudaSetDevice(s.dev));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
    }

    // Run `fn(s)` concurrently across all active GPUs and synchronize each stream.
    auto for_all_gpus = [&](auto fn) {
        if (P == 1) {
            fn(slices[0]);
            CUDA_CHECK(cudaStreamSynchronize(slices[0].stream));
            return;
        }
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static)
#endif
        for (int g = 0; g < P; ++g) {
            if (slices[g].q_local == 0) continue;
            CUDA_CHECK(cudaSetDevice(slices[g].dev));
            fn(slices[g]);
            CUDA_CHECK(cudaStreamSynchronize(slices[g].stream));
        }
    };

    double tr_med_ms = -1.0;
    if (need_tr) {
        for (int w = 0; w < cfg.warmup; ++w) {
            for_all_gpus([&](GpuSlice& s) { launch_transpose(s.dD, s.dDT, cfg.D, cfg.K, s.stream); });
        }
        std::vector<double> t_samples(cfg.reps);
        for (int r = 0; r < cfg.reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            if (P == 1) CUDA_CHECK(cudaEventRecord(slices[0].ev0, slices[0].stream));
            for_all_gpus([&](GpuSlice& s) { launch_transpose(s.dD, s.dDT, cfg.D, cfg.K, s.stream); });
            if (P == 1) {
                CUDA_CHECK(cudaEventRecord(slices[0].ev1, slices[0].stream));
                CUDA_CHECK(cudaEventSynchronize(slices[0].ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, slices[0].ev0, slices[0].ev1));
                t_samples[r] = ms;
            } else {
                t_samples[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
        TimingStats tst = compute_timing_stats(t_samples);
        tr_med_ms = tst.median;
        double t_gbs = (2.0 * bytes_D * P) / (tst.median * 1.0e-3) / 1.0e9;
        std::printf("=== Transpose Kernel (D -> D_T, %d GPU%s) ===\n", P, P > 1 ? "s" : "");
        std::printf("Median / IQR            : %.4f ms / %.4f ms (min %.4f, max %.4f)\n",
                    tst.median, tst.iqr, tst.min, tst.max);
        std::printf("Effective bandwidth     : %.2f GB/s (%.2f%% of %.0f GB/s peak)\n\n",
                    t_gbs, 100.0 * t_gbs / (kL4PeakBwGBs * P), kL4PeakBwGBs * P);
    }

    const double flops = 2.0 * cfg.Q * cfg.D * cfg.K;
    const double min_bytes = 4.0 * (static_cast<double>(cfg.Q) * cfg.K +
                                    static_cast<double>(cfg.D) * cfg.K +
                                    static_cast<double>(cfg.Q) * cfg.D);
    const double ai = flops / min_bytes;
    std::vector<float> hS(static_cast<size_t>(cfg.Q) * cfg.D, 0.0f);
    std::vector<KernelRecord> recs;
    double base_ms = -1.0;
    bool any_failed = false;

    for (const KernelEntry* entry : selected) {
        KernelRecord rec;
        rec.name = entry->name;

        // 1. Correctness check (before any timing).
        std::vector<int> ok_flags(P, 1);
#ifdef _OPENMP
#pragma omp parallel for num_threads(P) schedule(static) if (P > 1)
#endif
        for (int g = 0; g < P; ++g) {
            GpuSlice& s = slices[g];
            if (s.q_local == 0) continue;
            CUDA_CHECK(cudaSetDevice(s.dev));
            const float* dB = entry->needs_transpose ? s.dDT : s.dD;
            if (entry->needs_transpose) launch_transpose(s.dD, s.dDT, cfg.D, cfg.K, s.stream);
            size_t bytes_S = static_cast<size_t>(s.q_local) * cfg.D * sizeof(float);
            CUDA_CHECK(cudaMemsetAsync(s.dS, 0, bytes_S, s.stream));
            if (!entry->launch(s.dQ, dB, s.dS, s.q_local, cfg.D, cfg.K, s.stream)) {
                ok_flags[g] = 0;
                continue;
            }
            if (cfg.inject_bug && g == 0) {
                int cols = std::min(7, cfg.D);
                corrupt_last_cols_kernel<<<dim3(ceil_div(cols, 32), ceil_div(s.q_local, 8)),
                                           dim3(32, 8), 0, s.stream>>>(s.dS, s.q_local, cfg.D, cols);
                CUDA_CHECK(cudaGetLastError());
            }
            CUDA_CHECK(cudaMemcpyAsync(hS.data() + static_cast<size_t>(s.q_start) * cfg.D,
                                       s.dS, bytes_S, cudaMemcpyDeviceToHost, s.stream));
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
        }

        if (ok_flags[0] == 0) {
            std::printf("[%s] not implemented\n\n", entry->name);
            recs.push_back(rec);
            continue;
        }

        CUDA_CHECK(cudaSetDevice(0));
        rec.rel_err = compute_rel_err(hS.data(), ref, cfg.D);
        rec.blocks_per_sm = entry->blocks_per_sm();
        int tpb = entry->threads_per_block();
        if (rec.blocks_per_sm >= 0 && tpb > 0 && prop0.maxThreadsPerMultiProcessor > 0) {
            rec.occ_pct = 100.0 * (rec.blocks_per_sm * tpb) /
                          static_cast<double>(prop0.maxThreadsPerMultiProcessor);
        }

        bool passed = (rec.rel_err <= kRelErrTol);
        std::printf("=== Kernel: %s (%d GPU%s) ===\n", entry->name, P, P > 1 ? "s" : "");
        std::printf("Description             : %s\n", entry->description);
        std::printf("Correctness check       : %s (rel_err = %.6e, tol = %.1e)\n",
                    passed ? "PASS" : "FAIL", rec.rel_err, kRelErrTol);

        if (cfg.inject_bug) {
            if (cfg.Q == 1000 && cfg.D == 50000 && cfg.K == 384 && rec.rel_err < 10.0 * kRelErrTol) {
                std::fprintf(stderr, "ERROR: injected bug rel_err=%.6e < 10x tol\n", rec.rel_err);
                any_failed = true;
            }
            if (!passed) std::printf("check detected injected bug\n");
            else any_failed = true;
        }
        if (!passed) {
            any_failed = true;
            rec.status = KernelStatus::kFailed;
            std::printf("Timing                  : INVALID (failed check)\n\n");
            recs.push_back(rec);
            continue;
        }
        rec.status = KernelStatus::kPassed;

        // 2. Kernel-only timing.
        for (int w = 0; w < cfg.warmup; ++w) {
            for_all_gpus([&](GpuSlice& s) {
                entry->launch(s.dQ, entry->needs_transpose ? s.dDT : s.dD,
                              s.dS, s.q_local, cfg.D, cfg.K, s.stream);
            });
        }
        std::vector<double> k_samples(cfg.reps);
        for (int r = 0; r < cfg.reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            if (P == 1) CUDA_CHECK(cudaEventRecord(slices[0].ev0, slices[0].stream));
            for_all_gpus([&](GpuSlice& s) {
                entry->launch(s.dQ, entry->needs_transpose ? s.dDT : s.dD,
                              s.dS, s.q_local, cfg.D, cfg.K, s.stream);
            });
            if (P == 1) {
                CUDA_CHECK(cudaEventRecord(slices[0].ev1, slices[0].stream));
                CUDA_CHECK(cudaEventSynchronize(slices[0].ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, slices[0].ev0, slices[0].ev1));
                k_samples[r] = ms;
            } else {
                k_samples[r] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
        rec.k_stats = compute_timing_stats(k_samples);

        // 3. End-to-end timing (H2D + transpose + kernel + D2H).
        auto run_e2e = [&](bool record, std::vector<double>& h2d_g,
                           std::vector<double>& tr_g, std::vector<double>& d2h_g) {
            for_all_gpus([&](GpuSlice& s) {
                size_t bQ = static_cast<size_t>(s.q_local) * cfg.K * sizeof(float);
                size_t bS = static_cast<size_t>(s.q_local) * cfg.D * sizeof(float);
                const float* dB = entry->needs_transpose ? s.dDT : s.dD;
                if (record) CUDA_CHECK(cudaEventRecord(s.ev0, s.stream));
                CUDA_CHECK(cudaMemcpyAsync(s.dQ, hQ.data() + static_cast<size_t>(s.q_start) * cfg.K,
                                           bQ, cudaMemcpyHostToDevice, s.stream));
                CUDA_CHECK(cudaMemcpyAsync(s.dD, hD.data(), bytes_D, cudaMemcpyHostToDevice, s.stream));
                if (record) CUDA_CHECK(cudaEventRecord(s.ev1, s.stream));
                if (entry->needs_transpose) launch_transpose(s.dD, s.dDT, cfg.D, cfg.K, s.stream);
                if (record) CUDA_CHECK(cudaEventRecord(s.ev2, s.stream));
                entry->launch(s.dQ, dB, s.dS, s.q_local, cfg.D, cfg.K, s.stream);
                if (record) CUDA_CHECK(cudaEventRecord(s.ev3, s.stream));
                CUDA_CHECK(cudaMemcpyAsync(hS.data() + static_cast<size_t>(s.q_start) * cfg.D,
                                           s.dS, bS, cudaMemcpyDeviceToHost, s.stream));
                if (record) CUDA_CHECK(cudaEventRecord(s.ev4, s.stream));
            });
            if (record) {
                for (int g = 0; g < P; ++g) {
                    if (slices[g].q_local == 0) continue;
                    CUDA_CHECK(cudaSetDevice(slices[g].dev));
                    float a = 0, b = 0, c = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&a, slices[g].ev0, slices[g].ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&b, slices[g].ev1, slices[g].ev2));
                    CUDA_CHECK(cudaEventElapsedTime(&c, slices[g].ev3, slices[g].ev4));
                    h2d_g[g] = a;
                    tr_g[g] = b;
                    d2h_g[g] = c;
                }
            }
        };

        std::vector<double> d0(P), d1(P), d2(P);
        if (cfg.warmup > 0) run_e2e(false, d0, d1, d2);

        std::vector<double> e2e_s(cfg.reps), h2d_s(cfg.reps), tr_s(cfg.reps), d2h_s(cfg.reps), comm_s(cfg.reps);
        for (int r = 0; r < cfg.reps; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            run_e2e(true, d0, d1, d2);
            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (P == 1) {
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, slices[0].ev0, slices[0].ev4));
                e2e_s[r] = ms;
            } else {
                e2e_s[r] = wall_ms;
            }
            double mh = 0, mt = 0, md = 0, mc = 0;
            for (int g = 0; g < P; ++g) {
                mh = std::max(mh, d0[g]);
                mt = std::max(mt, d1[g]);
                md = std::max(md, d2[g]);
                mc = std::max(mc, d0[g] + d2[g]);
            }
            h2d_s[r] = mh;
            tr_s[r] = mt;
            d2h_s[r] = md;
            comm_s[r] = mc;
        }

        rec.e2e_stats = compute_timing_stats(e2e_s);
        rec.h2d_ms = compute_timing_stats(h2d_s).median;
        rec.tr_ms = compute_timing_stats(tr_s).median;
        rec.d2h_ms = compute_timing_stats(d2h_s).median;
        rec.comm_frac = (rec.e2e_stats.median > 0.0)
                      ? (compute_timing_stats(comm_s).median / rec.e2e_stats.median)
                      : 0.0;

        double sec = rec.k_stats.median * 1.0e-3;
        rec.gflops = (flops / sec) / 1.0e9;
        rec.bw_gbs = (min_bytes / sec) / 1.0e9;
        rec.pct_bw = 100.0 * rec.bw_gbs / (kL4PeakBwGBs * P);
        rec.pct_flops = 100.0 * rec.gflops / (kL4PeakGflops * P);
        if (copy_gbs > 0.0) rec.pct_copy = 100.0 * rec.bw_gbs / (copy_gbs * P);
        if (rec.name == "baseline") base_ms = rec.k_stats.median;

        std::printf("Kernel median / IQR     : %.4f ms / %.4f ms (min %.4f, max %.4f)\n",
                    rec.k_stats.median, rec.k_stats.iqr, rec.k_stats.min, rec.k_stats.max);
        std::printf("E2E median / IQR        : %.4f ms / %.4f ms (H2D %.4f, Tr %.4f, D2H %.4f)\n",
                    rec.e2e_stats.median, rec.e2e_stats.iqr, rec.h2d_ms, rec.tr_ms, rec.d2h_ms);
        std::printf("Comm fraction (PCIe)    : %.2f%% of E2E\n", 100.0 * rec.comm_frac);
        std::printf("E2E speedup vs CPU      : %.2fx (vs 1T), %.2fx (vs OMP %dt)\n",
                    ref.single_thread_full_ms / rec.e2e_stats.median,
                    ref.omp_full_ms / rec.e2e_stats.median, ref.omp_threads);
        std::printf("Work & AI               : %.3e FLOPs, %.3e min bytes, AI = %.2f FLOP/B\n",
                    flops, min_bytes, ai);
        std::printf("Achieved GFLOP/s        : %.2f GFLOP/s (%.2f%% of %.1f TFLOPS peak)\n",
                    rec.gflops, rec.pct_flops, (kL4PeakGflops * P) / 1000.0);
        std::printf("Achieved BW (min bytes) : %.2f GB/s (%.2f%% of %.0f GB/s peak)\n",
                    rec.bw_gbs, rec.pct_bw, kL4PeakBwGBs * P);
        if (rec.pct_copy >= 0.0) {
            std::printf("BW vs copy ceiling      : %.2f%% of %.2f GB/s\n", rec.pct_copy, copy_gbs * P);
        }
        std::printf("Theoretical occupancy   : %.1f%% (%d blks/SM x %d thr/blk, max %d/SM)\n\n",
                    rec.occ_pct, rec.blocks_per_sm, tpb, prop0.maxThreadsPerMultiProcessor);
        recs.push_back(rec);
    }

    if (!cfg.csv_path.empty()) {
        write_csv(cfg.csv_path, cfg, ref, recs, base_ms, copy_gbs, tr_med_ms);
        std::printf("Appended CSV rows to %s\n\n", cfg.csv_path.c_str());
    }

    std::printf("=== Summary Table (%d GPU%s) ===\n", P, P > 1 ? "s" : "");
    std::printf("%-11s %-8s %-11s %-10s %-11s %-11s %-12s %-12s\n",
                "kernel", "check", "median_ms", "iqr_ms", "k_vs_base",
                "e2e_ms", "e2e_vs_1t", "e2e_vs_omp");
    for (const auto& r : recs) {
        if (r.status != KernelStatus::kPassed) {
            const char* st = (r.status == KernelStatus::kStub) ? "STUB" : "FAIL";
            const char* val = (r.status == KernelStatus::kStub) ? "N/A" : "INVALID";
            std::printf("%-11s %-8s %-11s %-10s %-11s %-11s %-12s %-12s\n",
                        r.name.c_str(), st, val, val, val, val, val, val);
            continue;
        }
        std::string sb = (base_ms > 0.0) ? fmt_x(base_ms / r.k_stats.median) : "N/A";
        std::printf("%-11s %-8s %-11.4f %-10.4f %-11s %-11.4f %-12s %-12s\n",
                    r.name.c_str(), "PASS", r.k_stats.median, r.k_stats.iqr, sb.c_str(),
                    r.e2e_stats.median, fmt_x(ref.single_thread_full_ms / r.e2e_stats.median).c_str(),
                    fmt_x(ref.omp_full_ms / r.e2e_stats.median).c_str());
    }

    for (auto& s : slices) {
        if (s.q_local == 0) continue;
        CUDA_CHECK(cudaSetDevice(s.dev));
        CUDA_CHECK(cudaEventDestroy(s.ev0));
        CUDA_CHECK(cudaEventDestroy(s.ev1));
        CUDA_CHECK(cudaEventDestroy(s.ev2));
        CUDA_CHECK(cudaEventDestroy(s.ev3));
        CUDA_CHECK(cudaEventDestroy(s.ev4));
        CUDA_CHECK(cudaFree(s.dQ));
        CUDA_CHECK(cudaFree(s.dD));
        CUDA_CHECK(cudaFree(s.dS));
        if (s.dDT) CUDA_CHECK(cudaFree(s.dDT));
        CUDA_CHECK(cudaStreamDestroy(s.stream));
    }
    CUDA_CHECK(cudaSetDevice(0));

    if (cfg.inject_bug && !any_failed) {
        std::fprintf(stderr, "ERROR: --inject-bug did not fail.\n");
        return EXIT_FAILURE;
    }
    return any_failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
