// Fused residual add + LayerNorm on CPU:  y = LayerNorm(x + residual) * weight + bias
//
// Unfused PyTorch does this as two operators. The first, add, reads x and
// residual from memory and writes the sum s back to memory. The second,
// layer_norm, reads s again and writes y. For N elements that is at least
// 5N floats of memory traffic (read 2N, write N, read N, write N).
//
// This kernel processes one row (the last dimension, e.g. 768 for DistilBERT)
// at a time. It writes x + residual into the output row, which is small
// enough to stay in the L1/L2 cache, computes the mean and variance from that
// cached row, and normalizes it in place. Main memory sees only the minimum:
// read x and residual, write y, 3N floats. No arithmetic is saved; the only
// saving is memory traffic, so the best possible speedup for a memory-bound
// operation is about 5/3.
//
// Variance uses two passes over the cached row (mean first, then the mean
// of squared deviations), which is more accurate than E[s^2] - mean^2.
// Rows are split across threads with at::parallel_for, so the kernel uses
// the same thread pool and thread count (torch.set_num_threads) as PyTorch.
// This needs the extension to be compiled AND linked with -fopenmp: the
// first version was not, the pragma inside at::parallel_for was silently
// ignored, and the kernel ran on one thread (see results/m5_fused_v1_*).

#include <torch/extension.h>
#include <ATen/Parallel.h>

#include <atomic>
#include <cmath>
#include <vector>

namespace {

void add_layernorm_rows(const float* x, const float* r, const float* w, const float* b,
                        float* y, int64_t row_begin, int64_t row_end, int64_t h, float eps) {
  for (int64_t row = row_begin; row < row_end; ++row) {
    const float* xr = x + row * h;
    const float* rr = r + row * h;
    float* yr = y + row * h;

    float sum = 0.f;
#pragma omp simd reduction(+ : sum)
    for (int64_t i = 0; i < h; ++i) {
      const float s = xr[i] + rr[i];
      yr[i] = s;
      sum += s;
    }
    const float mean = sum / static_cast<float>(h);

    float sq = 0.f;
#pragma omp simd reduction(+ : sq)
    for (int64_t i = 0; i < h; ++i) {
      const float d = yr[i] - mean;
      sq += d * d;
    }
    const float rstd = 1.f / std::sqrt(sq / static_cast<float>(h) + eps);

#pragma omp simd
    for (int64_t i = 0; i < h; ++i) {
      yr[i] = (yr[i] - mean) * rstd * w[i] + b[i];
    }
  }
}

}  // namespace

torch::Tensor fused_add_layernorm(const torch::Tensor& x, const torch::Tensor& residual,
                                  const torch::Tensor& weight, const torch::Tensor& bias,
                                  double eps) {
  TORCH_CHECK(x.device().is_cpu(), "x must be a CPU tensor");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32, "only float32 is supported");
  TORCH_CHECK(x.sizes() == residual.sizes(), "x and residual must have the same shape");
  TORCH_CHECK(x.dim() >= 1, "x must have at least one dimension");
  const int64_t h = x.size(-1);
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == h, "weight must have shape [", h, "]");
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == h, "bias must have shape [", h, "]");
  for (const auto* t : {&residual, &weight, &bias}) {
    TORCH_CHECK(t->device().is_cpu() && t->scalar_type() == torch::kFloat32,
                "all inputs must be float32 CPU tensors");
  }

  const auto xc = x.contiguous();
  const auto rc = residual.contiguous();
  const auto wc = weight.contiguous();
  const auto bc = bias.contiguous();
  auto y = torch::empty_like(xc);
  const int64_t rows = h == 0 ? 0 : xc.numel() / h;

  const float* xp = xc.data_ptr<float>();
  const float* rp = rc.data_ptr<float>();
  const float* wp = wc.data_ptr<float>();
  const float* bp = bc.data_ptr<float>();
  float* yp = y.data_ptr<float>();
  const float feps = static_cast<float>(eps);

  // grain_size: give each thread at least 16 rows so tiny inputs are not
  // split into tasks smaller than the cost of scheduling them.
  at::parallel_for(0, rows, 16, [&](int64_t begin, int64_t end) {
    add_layernorm_rows(xp, rp, wp, bp, yp, begin, end, h, feps);
  });
  return y;
}

// Test helper: how many distinct threads executed the parallel loop. Without
// -fopenmp, at::parallel_for's "#pragma omp parallel" is silently ignored and
// everything runs on one thread; this lets a test catch that.
int64_t threads_used(int64_t rows) {
  std::vector<std::atomic<int>> seen(at::get_num_threads());
  for (auto& s : seen) s = 0;
  at::parallel_for(0, rows, 16, [&](int64_t, int64_t) {
    seen[at::get_thread_num()] = 1;
    volatile double sink = 0;
    for (int i = 0; i < 200000; ++i) sink = sink + i;  // keep each task busy briefly
  });
  int64_t n = 0;
  for (auto& s : seen) n += s.load();
  return n;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("threads_used", &threads_used, "number of threads that ran a parallel_for (test helper)");
  m.def("fused_add_layernorm", &fused_add_layernorm,
        "LayerNorm(x + residual) * weight + bias, fused (CPU, float32)",
        pybind11::arg("x"), pybind11::arg("residual"), pybind11::arg("weight"),
        pybind11::arg("bias"), pybind11::arg("eps") = 1e-12);
}
