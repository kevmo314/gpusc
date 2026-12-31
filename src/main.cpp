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

int main(int argc, char** argv) {
    GpuscBackendKind backend = GPUSC_BACKEND_AUTO;
    GpuscTargetKind  target  = GPUSC_TARGET_RDNA3;
    bool wrap_hsaco = false; std::string kpath, out_path; uint32_t repeat = 1;
    std::vector<fs::path> inputs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { std::printf("Usage: gpusc [--target rdna3|ptx] [--backend auto|hip|cuda|cpu] [--hsaco] [--repeat N] <in.dxil|dir> [-o <out|dir>]\n"); return 0; }
        else if (a == "--target" && i + 1 < argc) { std::string t = argv[++i]; if (t == "rdna3" || t == "amd") target = GPUSC_TARGET_RDNA3; else if (t == "ptx" || t == "nvidia") target = GPUSC_TARGET_PTX; else { std::fprintf(stderr, "Unknown target: %s\n", t.c_str()); return 1; } }
        else if (a == "--backend" && i + 1 < argc) { std::string b = argv[++i]; if (b == "hip") backend = GPUSC_BACKEND_HIP; else if (b == "cuda") backend = GPUSC_BACKEND_CUDA; else if (b == "cpu") backend = GPUSC_BACKEND_CPU; else if (b != "auto") { std::fprintf(stderr, "Unknown backend: %s\n", b.c_str()); return 1; } }
        else if (a == "--hsaco") wrap_hsaco = true;
        else if (a == "--kernel" && i + 1 < argc) kpath = argv[++i];
        else if (a == "--repeat" && i + 1 < argc) { repeat = uint32_t(std::strtoul(argv[++i], nullptr, 10)); if (!repeat) repeat = 1; }
        else if (a == "-o" && i + 1 < argc) out_path = argv[++i];
        else if (fs::is_directory(a)) {
            for (const auto& e : fs::directory_iterator(a)) { auto ext = e.path().extension().string(); if (e.is_regular_file() && (ext == ".dxil" || ext == ".cso" || ext == ".dxo")) inputs.push_back(e.path()); }
        } else inputs.push_back(a);
    }
    if (inputs.empty()) { std::fprintf(stderr, "No input .dxil files.\n"); return 1; }
    size_t njobs_sz = inputs.size() * size_t(repeat), avg_cap = (target == GPUSC_TARGET_RDNA3) ? 4096u : 16384u;
    if ((repeat && njobs_sz / repeat != inputs.size()) || njobs_sz > 0xFFFFFFFFull || njobs_sz * avg_cap > 0xFFFFFFFFull) { std::fprintf(stderr, "Batch size overflows 32-bit packed buffer limits.\n"); return 1; }

    GpuscContext* ctx = gpusc_create(backend, kpath.empty() ? nullptr : kpath.c_str());
    if (!ctx) { std::fprintf(stderr, "Failed to initialize gpusc backend.\n"); return 1; }
    std::printf("[gpusc] Backend: %s | Device: %s | Target: %s\n", gpusc_backend_name(ctx), gpusc_device_name(ctx), target == GPUSC_TARGET_RDNA3 ? "RDNA3 (gfx1100)" : "PTX 8.0");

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
    if (gpusc_compile_batch(ctx, target, packed.data(), packed.size(), jobs.data(), njobs, out.data(), out.size(), res.data(), &st) != GPUSC_OK) {
        std::fprintf(stderr, "Batch compilation failed.\n"); gpusc_destroy(ctx); return 1;
    }
    std::printf("[gpusc] Compiled %u/%u shaders (failed=%u) | e2e=%.3f ms (%.0f sh/s) | kernel=%.3f ms (%.0f sh/s) | up=%.3f, down=%.3f (%u KB)\n",
                st.succeeded, njobs, st.failed, st.total_ms, st.total_ms > 0 ? njobs / (st.total_ms / 1000.0) : 0,
                st.kernel_ms, st.kernel_ms > 0 ? njobs / (st.kernel_ms / 1000.0) : 0, st.upload_ms, st.download_ms, st.output_bytes_total >> 10);

    bool write_err = false;
    if (!out_path.empty()) {
        bool single = (inputs.size() == 1 && !fs::is_directory(out_path) && repeat == 1);
        if (!single) fs::create_directories(out_path);
        const char* ext = (target == GPUSC_TARGET_PTX) ? ".ptx" : (wrap_hsaco ? ".hsaco" : ".rdna3");
        std::vector<uint8_t> elf(wrap_hsaco ? gpusc_rdna3_hsaco_size() : 0);
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (res[i].status != GPUSC_OK) { std::fprintf(stderr, "[gpusc] %s failed: status=%u detail=0x%x\n", inputs[i].filename().c_str(), res[i].status, res[i].error_detail); continue; }
            fs::path dst = single ? fs::path(out_path) : (fs::path(out_path) / (inputs[i].stem().string() + ext));
            std::ofstream f(dst, std::ios::binary); const uint8_t* ptr = out.data() + res[i].output_offset;
            if (wrap_hsaco && target == GPUSC_TARGET_RDNA3) {
                size_t n = gpusc_wrap_rdna3_hsaco(ptr, res[i].output_bytes, res[i].num_vgprs, elf.data(), elf.size());
                if (!n || !f.write(reinterpret_cast<const char*>(elf.data()), n)) { std::fprintf(stderr, "Write failed: %s\n", dst.c_str()); write_err = true; }
            } else if (!f.write(reinterpret_cast<const char*>(ptr), res[i].output_bytes)) { std::fprintf(stderr, "Write failed: %s\n", dst.c_str()); write_err = true; }
        }
    }
    gpusc_destroy(ctx);
    return (st.failed || write_err) ? 1 : 0;
}
