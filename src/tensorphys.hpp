// TensorPhys(https://github.com/onecu-21/TensorPhys)의 PairNet 학습을 SYCL로 옮긴 것.
// 데이터, 가중치, 그래디언트, Adam 상태, 순전파·역전파 버퍼가 전부 arena 안에 있다.
#pragma once
#include <cstdio>

#include "workloads.hpp"

struct TensorPhys : Workload {
  static constexpr int H = 48, NB = 8, PAIRS = NB * (NB - 1) / 2;
  static constexpr float DT = 0.025f, EPS = 0.15f;
  static constexpr int SAMPLE = 104;  // x[8][3] v[8][3] m[8] dq[8][3] dv[8][3]
  static constexpr int BATCH = 64, Q = BATCH * PAIRS;
  static constexpr int TRAIN = 1920, VAL = 256, ITERS = 30000;
  // 층 l의 가중치 시작 위치. 각 층은 W[out][in] 다음에 bias[out]
  static constexpr int IN[4] = {4, H, H, H}, OUT[4] = {H, H, H, 4};
  static constexpr int OFF[4] = {0, 4 * H + H, 4 * H + H + H * H + H, 4 * H + H + 2 * (H * H + H)};
  static constexpr int P = OFF[3] + H * 4 + 4;
  // arena 안의 배치 (4바이트 단위)
  static constexpr int W_ = 0, G_ = P, M_ = 2 * P, V_ = 3 * P;
  static constexpr int DATA = 4 * P, VALSET = DATA + TRAIN * SAMPLE;
  static constexpr int FEAT = VALSET + VAL * SAMPLE, Z1 = FEAT + 4 * Q, ZOUT = Z1 + 3 * H * Q;
  static constexpr int D1 = ZOUT + 4 * Q, DOUT = D1 + 3 * H * Q, END = DOUT + 4 * Q;
  static_assert(size_t(END) <= WORDS);

  int it = 0, hold = 0;
  float train_loss = 0, val_loss = 0;
  float* scratch = nullptr;  // 합계를 돌려받는 칸 2개
  sycl::queue* queue = nullptr;

  TensorPhys() : Workload("tensorphys", true) {}
  ~TensorPhys() override { if (scratch) sycl::free(scratch, *queue); }

  static void pair_of(int p, int& i, int& j) {
    for (i = 0; p >= NB - 1 - i; ++i) p -= NB - 1 - i;
    j = i + 1 + p;
  }
  static float silu(float z) { return z / (1.0f + sycl::exp(-z)); }
  static float dsilu(float z) {
    float s = 1.0f / (1.0f + sycl::exp(-z));
    return s * (1.0f + z * (1.0f - s));
  }

  // ── RK4 데이터 생성 (sim.py) ──
  static void accel(const float* x, const float* m, float* a) {
    for (int i = 0; i < NB; ++i) {
      float ax = 0, ay = 0, az = 0;
      for (int j = 0; j < NB; ++j) {
        float dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
        float inv = sycl::rsqrt(dx * dx + dy * dy + dz * dz + EPS * EPS);
        float f = m[j] * inv * inv * inv;
        ax += f * dx; ay += f * dy; az += f * dz;
      }
      a[3 * i] = ax; a[3 * i + 1] = ay; a[3 * i + 2] = az;
    }
  }
  static void rk4(const float* x, const float* v, const float* m, float* dq, float* dv) {
    constexpr int S = 10;
    float h = DT / S, cx[24], cv[24], t[24], a1[24], a2[24], a3[24], a4[24];
    for (int i = 0; i < 24; ++i) dq[i] = dv[i] = 0;
    for (int k = 0; k < S; ++k) {
      for (int i = 0; i < 24; ++i) { cx[i] = x[i] + v[i] * (k * h) + dq[i]; cv[i] = v[i] + dv[i]; }
      accel(cx, m, a1);
      for (int i = 0; i < 24; ++i) t[i] = cx[i] + 0.5f * h * cv[i];
      accel(t, m, a2);
      for (int i = 0; i < 24; ++i) t[i] = cx[i] + 0.5f * h * cv[i] + 0.25f * h * h * a1[i];
      accel(t, m, a3);
      for (int i = 0; i < 24; ++i) t[i] = cx[i] + h * cv[i] + 0.5f * h * h * a2[i];
      accel(t, m, a4);
      for (int i = 0; i < 24; ++i) {
        dq[i] += h * dv[i] + h * h / 6 * (a1[i] + a2[i] + a3[i]);
        dv[i] += h / 6 * (a1[i] + 2 * a2[i] + 2 * a3[i] + a4[i]);
      }
    }
  }
  static void make_sample(float* out, uint32_t seed) {
    uint32_t c = seed * 4096u;
    auto u = [&] { return rndf(c++); };
    float *x = out, *v = out + 24, *m = out + 48, *dq = out + 56, *dv = out + 80;
    int n = 2 + int(rnd(c++) % 7);
    float total = 0;
    for (int i = 0; i < NB; ++i) { m[i] = i < n ? 0.2f + 1.8f * u() : 0.0f; total += m[i]; }
    float scale = 0.3f + 1.5f * u(), speed = 0.7f * u() * sycl::sqrt(total / scale) / 1.7f;
    bool flat = u() < 0.5f;
    for (int i = 0; i < 24; ++i) {
      x[i] = (2 * u() - 1) * scale;
      float r1 = u() + 1e-7f, r2 = u();
      v[i] = speed * sycl::sqrt(-2 * sycl::log(r1)) * sycl::cos(6.2831853f * r2);
      if (flat && i % 3 == 2) x[i] = v[i] = 0;
    }
    for (int d = 0; d < 3; ++d) {  // 질량중심 좌표계로
      float cx = 0, cv = 0;
      for (int i = 0; i < NB; ++i) { cx += m[i] * x[3 * i + d]; cv += m[i] * v[3 * i + d]; }
      for (int i = 0; i < NB; ++i) { x[3 * i + d] -= cx / total; v[3 * i + d] -= cv / total; }
    }
    int warm = 3 * int(rnd(c++) % 40);  // 궤적의 중간 지점에서 뽑는다
    for (int s = 0; s <= warm; ++s) {
      rk4(x, v, m, dq, dv);
      if (s < warm)
        for (int i = 0; i < 24; ++i) { x[i] += v[i] * DT + dq[i]; v[i] += dv[i]; }
    }
  }

  void init(sycl::queue& q, uint32_t* mem) override {
    queue = &q;
    if (!scratch) scratch = sycl::malloc_shared<float>(2, q);
    it = hold = 0;
    train_loss = val_loss = 0;
    q.fill(mem, 0u, WORDS).wait();
    float* a = reinterpret_cast<float*>(mem);
    q.parallel_for(sycl::range<1>(TRAIN + VAL), [=](sycl::id<1> s) {
      make_sample(a + DATA + s[0] * SAMPLE, uint32_t(s[0]) + 1);
    }).wait();
    // PyTorch의 Linear 기본 초기화. 마지막 층은 작게 (model.py)
    for (int l = 0; l < 4; ++l) {
      int off = OFF[l], nw = IN[l] * OUT[l], n = nw + OUT[l], in = IN[l];
      float bound = (1.0f / sycl::sqrt(float(in))) * (l == 3 ? 0.1f : 1.0f);
      q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        bool zero = l == 3 && int(i[0]) >= nw;
        a[W_ + off + i[0]] = zero ? 0.0f : (2 * rndf(uint32_t(off + i[0]) + 777u) - 1) * bound;
      }).wait();
    }
    val_loss = evaluate(q, a);
  }

  // 배치의 특징을 만들고 4층을 통과시킨다. pick(k) = k번째 표본의 시작 위치
  template <class Pick>
  void forward(sycl::queue& q, float* a, Pick pick) {
    q.parallel_for(sycl::range<1>(Q), [=](sycl::id<1> id) {
      int p = int(id[0]), i, j;
      const float* s = a + pick(p / PAIRS);
      pair_of(p % PAIRS, i, j);
      float rr = 0, rw = 0, ww = 0;
      for (int d = 0; d < 3; ++d) {
        float r = s[3 * j + d] - s[3 * i + d], w = s[24 + 3 * j + d] - s[24 + 3 * i + d];
        rr += r * r; rw += r * w; ww += w * w;
      }
      float* f = a + FEAT + 4 * p;
      f[0] = sycl::log(rr + EPS * EPS);
      f[1] = sycl::asinh(rw);
      f[2] = sycl::log(ww + 0.01f);
      f[3] = sycl::log(s[48 + i] + s[48 + j] + 0.01f);
    });
    for (int l = 0; l < 4; ++l) {
      int off = OFF[l], in = IN[l], out = OUT[l];
      int src = l == 0 ? FEAT : Z1 + (l - 1) * H * Q, dst = l == 3 ? ZOUT : Z1 + l * H * Q;
      q.parallel_for(sycl::range<2>(Q, out), [=](sycl::id<2> id) {
        int p = int(id[0]), o = int(id[1]);
        const float* w = a + W_ + off;
        float z = w[in * out + o];
        for (int k = 0; k < in; ++k) {
          float h = a[src + p * in + k];
          z += w[o * in + k] * (l == 0 ? h : silu(h));
        }
        a[dst + p * out + o] = z;
      });
    }
  }

  // loss_fn(train.py)과 그 기울기. 돌려주는 값은 {손실 합, 존재하는 천체 수}
  template <class Pick>
  std::pair<float, float> loss(sycl::queue& q, float* a, Pick pick, bool backward) {
    float* sum = scratch;
    sum[0] = sum[1] = 0;
    q.submit([&](sycl::handler& cg) {
      auto total = sycl::reduction(sum, sycl::plus<float>());
      auto count = sycl::reduction(sum + 1, sycl::plus<float>());
      cg.parallel_for(sycl::range<1>(BATCH), total, count, [=](sycl::id<1> id, auto& total, auto& count) {
        int s = int(id[0]);
        const float* d = a + pick(s);
        const float *x = d, *v = d + 24, *m = d + 48, *dq = d + 56, *dv = d + 80;
        float pq[24] = {}, pv[24] = {}, gq[24] = {}, gv[24] = {};
        for (int p = 0; p < PAIRS; ++p) {  // 같고 반대인 충격량: 운동량 보존
          int i, j;
          pair_of(p, i, j);
          const float* o = a + ZOUT + 4 * (s * PAIRS + p);
          float sc = sycl::exp(sycl::clamp(o[0], -12.0f, 8.0f));
          for (int k = 0; k < 3; ++k) {
            float r = x[3 * j + k] - x[3 * i + k], w = v[3 * j + k] - v[3 * i + k];
            float kick = DT * sc * (r + DT * o[1] * w);
            float drift = 0.5f * DT * DT * sc * (o[2] * r + DT * o[3] * w);
            pv[3 * i + k] += m[j] * kick;  pv[3 * j + k] -= m[i] * kick;
            pq[3 * i + k] += m[j] * drift; pq[3 * j + k] -= m[i] * drift;
          }
        }
        for (int b = 0; b < NB; ++b) {
          if (m[b] <= 0) continue;
          auto term = [&](const float* pred, const float* want, float* grad, float floor, float weight) {
            float e2 = 0, t2 = 0;
            for (int k = 0; k < 3; ++k) {
              float e = pred[3 * b + k] - want[3 * b + k];
              e2 += e * e;
              t2 += want[3 * b + k] * want[3 * b + k];
            }
            float scale = weight / (sycl::sqrt(t2) + floor), norm = sycl::sqrt(e2);
            if (norm > 0)
              for (int k = 0; k < 3; ++k) grad[3 * b + k] = scale * (pred[3 * b + k] - want[3 * b + k]) / norm;
            return scale * norm;
          };
          total += term(pv, dv, gv, 0.3f * DT, 1.0f) + term(pq, dq, gq, 0.15f * DT * DT, 0.3f);
          count += 1.0f;
        }
        if (!backward) return;
        for (int p = 0; p < PAIRS; ++p) {
          int i, j;
          pair_of(p, i, j);
          const float* o = a + ZOUT + 4 * (s * PAIRS + p);
          float sc = sycl::exp(sycl::clamp(o[0], -12.0f, 8.0f));
          float g[4] = {0, 0, 0, 0};
          for (int k = 0; k < 3; ++k) {
            float r = x[3 * j + k] - x[3 * i + k], w = v[3 * j + k] - v[3 * i + k];
            float gk = m[j] * gv[3 * i + k] - m[i] * gv[3 * j + k];  // kick의 기울기
            float gd = m[j] * gq[3 * i + k] - m[i] * gq[3 * j + k];  // drift의 기울기
            g[0] += gk * DT * sc * (r + DT * o[1] * w) + gd * 0.5f * DT * DT * sc * (o[2] * r + DT * o[3] * w);
            g[1] += gk * DT * sc * DT * w;
            g[2] += gd * 0.5f * DT * DT * sc * r;
            g[3] += gd * 0.5f * DT * DT * sc * DT * w;
          }
          if (o[0] < -12.0f || o[0] > 8.0f) g[0] = 0;
          for (int k = 0; k < 4; ++k) a[DOUT + 4 * (s * PAIRS + p) + k] = g[k];
        }
      });
    }).wait();
    return {sum[0], sum[1]};
  }

  void gradients(sycl::queue& q, float* a, float count) {
    for (int l = 2; l >= 0; --l) {  // 층 l의 delta = (W[l+1]ᵀ delta[l+1]) * silu'(z[l])
      int off = OFF[l + 1], out = OUT[l + 1];
      int next = l == 2 ? DOUT : D1 + (l + 1) * H * Q;
      q.parallel_for(sycl::range<2>(Q, H), [=](sycl::id<2> id) {
        int p = int(id[0]), n = int(id[1]);
        float sum = 0;
        for (int o = 0; o < out; ++o) sum += a[W_ + off + o * H + n] * a[next + p * out + o];
        a[D1 + l * H * Q + p * H + n] = sum * dsilu(a[Z1 + l * H * Q + p * H + n]);
      });
    }
    for (int l = 0; l < 4; ++l) {
      int off = OFF[l], in = IN[l], out = OUT[l];
      int src = l == 0 ? FEAT : Z1 + (l - 1) * H * Q, delta = l == 3 ? DOUT : D1 + l * H * Q;
      q.parallel_for(sycl::range<1>(in * out + out), [=](sycl::id<1> id) {
        int k = int(id[0]), o = k < in * out ? k / in : k - in * out;
        float sum = 0;
        for (int p = 0; p < Q; ++p) {
          float h = 1.0f;  // bias
          if (k < in * out) {
            h = a[src + p * in + k % in];
            if (l > 0) h = silu(h);
          }
          sum += a[delta + p * out + o] * h;
        }
        a[G_ + off + k] = sum / count;
      });
    }
  }

  // 가중치 기울기까지 계산하고 배치의 평균 손실을 돌려준다
  float backprop(sycl::queue& q, float* a, uint32_t step_no) {
    auto pick = [=](int k) { return DATA + int(rnd(step_no * BATCH + k) % TRAIN) * SAMPLE; };
    forward(q, a, pick);
    auto [sum, count] = loss(q, a, pick, true);
    gradients(q, a, count);
    return sum / count;
  }

  void train_step(sycl::queue& q, float* a) {
    train_loss = backprop(q, a, uint32_t(it));
    float* norm2 = scratch;
    *norm2 = 0;
    q.submit([&](sycl::handler& cg) {
      cg.parallel_for(sycl::range<1>(P), sycl::reduction(norm2, sycl::plus<float>()),
                      [=](sycl::id<1> i, auto& s) { s += a[G_ + i[0]] * a[G_ + i[0]]; });
    }).wait();
    float clip = sycl::min(1.0f, 1.0f / (sycl::sqrt(*norm2) + 1e-6f));
    ++it;
    float lr = learning_rate();
    float c1 = 1 - std::pow(0.9f, float(it)), c2 = 1 - std::pow(0.999f, float(it));
    q.parallel_for(sycl::range<1>(P), [=](sycl::id<1> i) {  // AdamW
      float g = a[G_ + i[0]] * clip;
      float m = a[M_ + i[0]] = 0.9f * a[M_ + i[0]] + 0.1f * g;
      float v = a[V_ + i[0]] = 0.999f * a[V_ + i[0]] + 0.001f * g * g;
      a[W_ + i[0]] = a[W_ + i[0]] * (1 - lr * 1e-5f) - lr * (m / c1) / (sycl::sqrt(v / c2) + 1e-8f);
    });
  }

  // OneCycle: 5%까지 올렸다가 코사인으로 내린다
  float learning_rate() const {
    constexpr float MAX = 4e-3f, PI = 3.14159265f;
    float warm = 0.05f * ITERS;
    if (it < warm) return MAX * (0.04f + 0.96f * 0.5f * (1 - std::cos(PI * it / warm)));
    return MAX * 0.5f * (1 + std::cos(PI * (it - warm) / (ITERS - warm)));
  }

  // 학습에 쓰지 않은 표본의 평균 손실
  float evaluate(sycl::queue& q, float* a) {
    float total = 0, n = 0;
    for (int k = 0; k < VAL / BATCH; ++k) {
      auto pick = [=](int s) { return VALSET + (k * BATCH + s) * SAMPLE; };
      forward(q, a, pick);
      auto [sum, count] = loss(q, a, pick, false);
      total += sum;
      n += count;
    }
    return total / n;
  }

  void step(sycl::queue& q, uint32_t* mem, uint32_t frame) override {
    float* a = reinterpret_cast<float*>(mem);
    if (it >= ITERS) {
      if (++hold > 600) init(q, mem);
      return;
    }
    if (frame % 30 == 0) val_loss = evaluate(q, a);
    for (int k = 0; k < 8 && it < ITERS; ++k) train_step(q, a);
    if (it >= ITERS) val_loss = evaluate(q, a);
  }

  std::string status() const override {
    char s[96];
    std::snprintf(s, sizeof s, "step %d/%d  train %.4f  val %.4f", it, ITERS, train_loss, val_loss);
    return s;
  }
};
