// Isolated benchmark, not part of the viewer. All variants use this same kernel.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <type_traits>

template<class T> T convert(double value) {
    // Apple Clang's bfloat lowering requires conversion through float32.
    if constexpr (std::is_same_v<T, __bf16>) return __bf16(float(value));
    else return T(value);
}

struct Settings {
    int width, height, cycle, in_place, fixed_edges, entropic;
    double blend;
};

struct Engine {
    uint64_t nonfinite = 0, out_of_range = 0;
    virtual ~Engine() = default;
    virtual void step() = 0;
    virtual void copy(double*) const = 0;
};

template<class T, class S, bool SafeNormalize = false>
struct TypedEngine : Engine {
    Settings p;
    std::vector<S> state, output;
    std::vector<T> work;
    std::vector<int> neighbors;
    T coefficient, diagonal;

    TypedEngine(const double* initial, Settings settings) : p(settings),
        state(p.width * p.height * 3), output(state.size()), work(state.size()),
        neighbors(p.width * p.height * (p.entropic ? 12 : 4)),
        coefficient(convert<T>(p.blend)), diagonal(T(T(0.5) / convert<T>(std::sqrt(2.0)))) {
        for (size_t i = 0; i < state.size(); ++i) state[i] = S(initial[i]);
        const int offsets[12][2] = {{1,0},{-1,0},{0,1},{0,-1},
            {1,-1},{1,1},{-1,-1},{-1,1},{2,0},{-2,0},{0,-2},{0,2}};
        int count = p.entropic ? 12 : 4;
        for (int y = 0; y < p.height; ++y) for (int x = 0; x < p.width; ++x)
            for (int i = 0; i < count; ++i) {
                int xx = (x + offsets[i][0] + p.width) % p.width;
                int yy = (y + offsets[i][1] + p.height) % p.height;
                neighbors[(y * p.width + x) * count + i] = (yy * p.width + xx) * 3;
            }
    }

    void step() override {
        for (size_t i = 0; i < state.size(); ++i) work[i] = convert<T>(double(state[i]));
        const int count = p.entropic ? 12 : 4;
        // Preserve the originals' x-then-y order, including old-grid mutations.
        for (int x = 0; x < p.width; ++x) for (int y = 0; y < p.height; ++y) {
            int cell = y * p.width + x, base = cell * 3;
            if (p.fixed_edges && (x == 0 || y == 0 || x == p.width - 1 || y == p.height - 1)) {
                for (int c = 0; c < 3; ++c) output[base + c] = state[base + c];
                continue;
            }
            T sums[3] = {T(0), T(0), T(0)};
            for (int i = 0; i < count; ++i) {
                T weight = !p.entropic ? T(1) : i < 4 ? T(0.5) : i < 8 ? diagonal : T(0.25);
                int neighbor = neighbors[cell * count + i];
                for (int c = 0; c < 3; ++c)
                    sums[c] = T(sums[c] + T(weight * work[neighbor + c]));
            }
            T raw[3] = {work[base], work[base + 1], work[base + 2]};
            T divisor;
            if (p.entropic) {
                raw[0] = T(raw[0] + T(coefficient * sums[2]));
                raw[1] = T(raw[1] + T(coefficient * sums[0]));
                raw[2] = T(raw[2] + T(coefficient * sums[1]));
                T minimum = std::min(raw[0], std::min(raw[1], raw[2]));
                for (int c = 0; c < 3; ++c) raw[c] = T(raw[c] - minimum);
                divisor = std::max(raw[0], std::max(raw[1], raw[2]));
            } else {
                int dominant = 0;
                if (sums[1] > sums[dominant]) dominant = 1;
                if (sums[2] > sums[dominant]) dominant = 2;
                int c = (dominant + p.cycle) % 3;
                raw[c] = T(raw[c] + T(coefficient * T(255)));
                divisor = T(T(raw[0] + raw[1]) + raw[2]);
            }
            if (p.in_place) for (int c = 0; c < 3; ++c) work[base + c] = raw[c];
            for (int c = 0; c < 3; ++c) {
                T value;
                if constexpr (SafeNormalize) value = T(T(raw[c] / divisor) * T(255));
                else value = T(T(T(255) * raw[c]) / divisor);
                double v;
                if constexpr (std::is_same_v<T, __bf16>) v = double(float(value));
                else v = double(value);
                nonfinite += !std::isfinite(v);
                out_of_range += std::isfinite(v) && (v < 0 || v > 255);
                // Define invalid-to-byte conversion instead of invoking UB:
                // NaN/-inf -> 0, +inf -> 255, finite values floor then clamp.
                output[base + c] = S(std::isnan(v) || v <= 0 ? 0 : v >= 255 ? 255 : std::floor(v));
            }
        }
        state.swap(output);
    }

    void copy(double* destination) const override {
        for (size_t i = 0; i < state.size(); ++i) destination[i] = double(state[i]);
    }
};

extern "C" {
Engine* create_engine(int variant, const double* seed, Settings p) {
    switch (variant) {
        case 0: return new TypedEngine<double, double>(seed, p);
        case 1: return new TypedEngine<double, uint8_t>(seed, p);
        case 2: return new TypedEngine<float, uint8_t>(seed, p);
        case 3: return new TypedEngine<_Float16, uint8_t>(seed, p);
        case 4: return new TypedEngine<__bf16, uint8_t>(seed, p);
        case 5: return new TypedEngine<_Float16, uint8_t, true>(seed, p);
        default: return nullptr;
    }
}
void destroy_engine(Engine* engine) { delete engine; }
void advance_engine(Engine* engine) { engine->step(); }
void copy_state(Engine* engine, double* destination) { engine->copy(destination); }
uint64_t nonfinite_count(Engine* engine) { return engine->nonfinite; }
uint64_t out_of_range_count(Engine* engine) { return engine->out_of_range; }
double time_steps(Engine* engine, int count) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) engine->step();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / count;
}
// These tiny symbols make arithmetic support easy to inspect in assembly.
_Float16 probe_fp16(_Float16 a, _Float16 b) { return _Float16(a + b); }
__bf16 probe_bf16(__bf16 a, __bf16 b) { return __bf16(a + b); }
}
