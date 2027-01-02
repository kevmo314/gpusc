#include <gpusc.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    auto sz = f.tellg(); if (sz < 0) return false;
    out.resize(size_t(sz)); f.seekg(0); f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
}

static bool parse_target(const std::string& s, GpuscTargetKind& out) {
    if (s == "rdna2" || s == "gfx1030") { out = GPUSC_TARGET_RDNA2; return true; }
    if (s == "rdna3" || s == "gfx1100" || s == "amd") { out = GPUSC_TARGET_RDNA3; return true; }
    if (s == "rdna4" || s == "gfx1200") { out = GPUSC_TARGET_RDNA4; return true; }
    if (s == "sm75"  || s == "sm_75" || s == "turing") { out = GPUSC_TARGET_SM75; return true; }
    if (s == "sm80"  || s == "sm_80") { out = GPUSC_TARGET_SM80; return true; }
    if (s == "sm86"  || s == "sm_86" || s == "ampere") { out = GPUSC_TARGET_SM86; return true; }
    if (s == "sm89"  || s == "sm_89" || s == "ada" || s == "sass" || s == "nvidia") { out = GPUSC_TARGET_SM89; return true; }
    return false;
}

static const char* target_name(GpuscTargetKind t) {
    static const char* N[] = {"RDNA2 (gfx1030)", "RDNA3 (gfx1100)", "RDNA4 (gfx1200)", "SASS (sm_75)", "SASS (sm_80)", "SASS (sm_86)", "SASS (sm_89)"};
    return N[uint32_t(t) <= uint32_t(GPUSC_TARGET_SM89) ? uint32_t(t) : 1u];
}

int main(int argc, char** argv) {
    GpuscBackendKind backend = GPUSC_BACKEND_AUTO;
    GpuscTargetKind  target  = GPUSC_TARGET_RDNA3;
    bool wrap = false; std::string kpath, out_path; uint32_t repeat = 1, search = 1;
    std::vector<fs::path> inputs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            std::printf("Usage: gpusc [--target rdna2|rdna3|rdna4|sm75|sm80|sm86|sm89] [--backend auto|hip|cuda|cpu] [--hsaco|--cubin] [--repeat N] [--search N] <in.dxil|dir> [-o <out|dir>]\n");
            return 0;
        } else if (a == "--target" && i + 1 < argc) { if (!parse_target(argv[++i], target)) { std::fprintf(stderr, "Unknown target: %s\n", argv[i]); return 1; } }
        else if (a == "--backend" && i + 1 < argc) { std::string b = argv[++i]; if (b == "hip") backend = GPUSC_BACKEND_HIP; else if (b == "cuda") backend = GPUSC_BACKEND_CUDA; else if (b == "cpu") backend = GPUSC_BACKEND_CPU; else if (b != "auto") { std::fprintf(stderr, "Unknown backend: %s\n", b.c_str()); return 1; } }
        else if (a == "--hsaco" || a == "--cubin") wrap = true;
        else if (a == "--kernel" && i + 1 < argc) kpath = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) { repeat = uint32_t(std::strtoul(argv[++i], nullptr, 10)); if (!repeat) repeat = 1; }
        else if (a == "--search" && i + 1 < argc) { search = uint32_t(std::strtoul(argv[++i], nullptr, 10)); if (!search) search = 1; }
        else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if (fs::is_directory(a)) {
            for (const auto& e : fs::directory_iterator(a)) { auto ext = e.path().extension().string(); if (e.is_regular_file() && (ext == ".dxil" || ext == ".cso" || ext == ".dxo")) inputs.push_back(e.path()); }
        } else inputs.push_back(a);
    }
    if (inputs.empty()) { std::fprintf(stderr, "No input .dxil files.\n"); return 1; }
    bool is_rdna = (target <= GPUSC_TARGET_RDNA4);
    size_t njobs_sz = inputs.size() * size_t(repeat), avg_cap = njobs_sz <= 64u ? 24576u : (is_rdna ? 4096u : 8192u);
    if ((repeat && njobs_sz / repeat != inputs.size()) || njobs_sz > 0xFFFFFFFFull || njobs_sz * avg_cap > 0xFFFFFFFFull) { std::fprintf(stderr, "Batch size overflows 32-bit packed buffer limits.\n"); return 1; }

    GpuscContext* ctx = gpusc_create(backend, kpath.empty() ? nullptr : kpath.c_str());
    if (!ctx) { std::fprintf(stderr, "Failed to initialize gpusc backend.\n"); return 1; }
    std::printf("[gpusc] Backend: %s | Device: %s | Target: %s\n", gpusc_backend_name(ctx), gpusc_device_name(ctx), target_name(target));

    std::vector<std::vector<uint8_t>> files(inputs.size()); std::vector<uint8_t> packed; std::vector<uint32_t> file_off(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (!read_file(inputs[i], files[i])) { std::fprintf(stderr, "Failed to read %s\n", inputs[i].c_str()); gpusc_destroy(ctx); return 1; }
        while (packed.size() & 3u) packed.push_back(0);
        if (packed.size() + files[i].size() > 0xFFFFFFFFull) { std::fprintf(stderr, "Packed input > 4 GiB.\n"); gpusc_destroy(ctx); return 1; }
        file_off[i] = uint32_t(packed.size()); packed.insert(packed.end(), files[i].begin(), files[i].end());
    }
    uint32_t njobs = uint32_t(njobs_sz); std::vector<GpuscShaderJob> jobs(njobs);
    for (uint32_t r = 0; r < repeat; ++r) for (size_t i = 0; i < inputs.size(); ++i) jobs[r * inputs.size() + i] = {file_off[i], uint32_t(files[i].size())};

    std::vector<uint8_t> out(njobs_sz * avg_cap); std::vector<GpuscShaderResult> res(njobs); GpuscBatchStats st{};
    std::vector<GpuscTune> tunes(search); for (uint32_t i = 0; i < search; ++i) tunes[i] = gpusc_tune(target, i);
    if (gpusc_compile_search(ctx, target, packed.data(), packed.size(), jobs.data(), njobs, tunes.data(), search, out.data(), out.size(), res.data(), nullptr, nullptr, &st) != GPUSC_OK) {
        std::fprintf(stderr, "Batch compilation failed.\n"); gpusc_destroy(ctx); return 1;
    }
    std::printf("[gpusc] Compiled %u/%u shaders (failed=%u) | e2e=%.3f ms (%.0f sh/s) | kernel=%.3f ms (%.0f sh/s) | up=%.3f, down=%.3f (%u KB)\n",
                st.succeeded, njobs, st.failed, st.total_ms, st.total_ms > 0 ? njobs / (st.total_ms / 1000.0) : 0,
                st.kernel_ms, st.kernel_ms > 0 ? njobs / (st.kernel_ms / 1000.0) : 0, st.upload_ms, st.download_ms, st.output_bytes_total >> 10);

    bool write_err = false;
    if (!out_path.empty()) {
        bool single = (inputs.size() == 1 && !fs::is_directory(out_path) && repeat == 1);
        if (!single) fs::create_directories(out_path);
        const char* ext = is_rdna ? (wrap ? ".hsaco" : ".rdna") : (wrap ? ".cubin" : ".sass");
        std::vector<uint8_t> elf;
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (res[i].status != GPUSC_OK) { std::fprintf(stderr, "[gpusc] %s failed: status=%u detail=0x%x\n", inputs[i].filename().c_str(), res[i].status, res[i].error_detail); continue; }
            fs::path dst = single ? fs::path(out_path) : (fs::path(out_path) / (inputs[i].stem().string() + ext));
            std::ofstream f(dst, std::ios::binary); const uint8_t* ptr = out.data() + res[i].output_offset;
            if (wrap) {
                elf.resize(is_rdna ? gpusc_hsaco_size() : gpusc_cubin_size(res[i].output_bytes));
                size_t n = is_rdna ? gpusc_wrap_hsaco(target, ptr, res[i].output_bytes, res[i].num_vgprs, res[i].lds_bytes, elf.data(), elf.size())
                                   : gpusc_wrap_cubin(target, ptr, res[i].output_bytes, res[i].num_vgprs, res[i].lds_bytes, elf.data(), elf.size());
                if (!n || !f.write(reinterpret_cast<const char*>(elf.data()), n)) { std::fprintf(stderr, "Write failed: %s\n", dst.c_str()); write_err = true; }
            } else if (!f.write(reinterpret_cast<const char*>(ptr), res[i].output_bytes)) { std::fprintf(stderr, "Write failed: %s\n", dst.c_str()); write_err = true; }
        }
    }
    gpusc_destroy(ctx);
    return (st.failed || write_err) ? 1 : 0;
}
