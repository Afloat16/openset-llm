#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define GGML_ABORT(...) std::abort()
#define GGML_ASSERT(condition) do { if (!(condition)) std::abort(); } while (0)
using ggml_fp16_t = uint16_t;
#define GGML_CPU_FP16_TO_FP32(value) ((float) (value))
enum ggml_type { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_K, GGML_TYPE_KV4, GGML_TYPE_KV5, GGML_TYPE_KV6 };
struct ggml_tensor {
    ggml_type type;
    int64_t ne[4];
    size_t nb[4];
    void * data;
    ggml_tensor * src[5] = {};
    float op_params[3] = {1, 0, 0};
};
struct ggml_threadpool { int chunk = 0; };
struct ggml_compute_params { int ith, nth; void * wdata; size_t wsize; ggml_threadpool * threadpool; };
static void ggml_barrier(ggml_threadpool *) {}
static void ggml_threadpool_chunk_set(ggml_threadpool * pool, int value) { pool->chunk = value; }
static int ggml_threadpool_chunk_add(ggml_threadpool * pool, int value) { int old = pool->chunk; pool->chunk += value; return old; }
static size_t ggml_type_size(ggml_type type) {
    return type == GGML_TYPE_Q8_K ? 292 : type == GGML_TYPE_KV4 ? 132 : type == GGML_TYPE_KV5 ? 164 : 196;
}
#include "attn-fast.inc"

static bool forward(int positions) {
    attnf_q8k keys{}, values{};
    keys.d = values.d = 1.0f;
    for (int i = 0; i < 256; ++i) values.qs[i] = 7;
    std::vector<float> query(256 * positions, 0.25f), output(query.size());
    const size_t bytes = query.size() * sizeof(float);
    ggml_tensor q{GGML_TYPE_F32, {256,positions,1,1}, {4,1024,bytes,bytes}, query.data()};
    ggml_tensor k{GGML_TYPE_Q8_K, {256,1,1,1}, {292,292,292,292}, &keys};
    ggml_tensor v{GGML_TYPE_Q8_K, {256,1,1,1}, {292,292,292,292}, &values};
    ggml_tensor dst{GGML_TYPE_F32, {256,1,positions,1}, {4,1024,1024,bytes}, output.data()};
    dst.src[0] = &q; dst.src[1] = &k; dst.src[2] = &v;
    std::vector<uint8_t> scratch(4096);
    ggml_threadpool pool;
    ggml_compute_params params{0,1,scratch.data(),scratch.size(),&pool};
    if (!attnf_forward(&params, &dst)) return false;
    for (float actual : output) if (actual != 7.0f) return false;
    return true;
}

int main(int argc, char **) {
    constexpr int count = 8;
    const int enabled = argc == 1 ? 1 : 0;
    std::atomic<int> ready{0};
    std::atomic<bool> start{false}, passed{true};
    std::vector<std::thread> workers;
    for (int i = 0; i < count; ++i) workers.emplace_back([&] {
        ready.fetch_add(1);
        while (!start.load()) std::this_thread::yield();
        // The accessors are also exercised on scalar builds, where the F16 fast
        // path and software prefetch are unavailable.
        if (attnf_mode() != enabled || attnf_pf() != enabled || attnf_q16() != enabled ||
            !forward(1) || !forward(49)) passed.store(false);
    });
    while (ready.load() != count) std::this_thread::yield();
    start.store(true);
    for (auto & worker : workers) worker.join();
    return passed.load() ? 0 : 1;
}
