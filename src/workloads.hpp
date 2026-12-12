// 모든 연산은 같은 메모리 덩어리(arena) 안에서만 일한다. 4바이트 = 화면의 픽셀 하나.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>
#include <string>

constexpr size_t WORDS = 1024 * 768;  // 3 MiB

// 인덱스로부터 늘 같은 난수를 만든다 (장치에서도 쓸 수 있게)
inline uint32_t rnd(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
inline float rndf(uint32_t x) { return (rnd(x) >> 8) * (1.0f / 16777216.0f); }  // [0, 1)

struct Workload {
  std::string name;
  bool is_float;  // "값 보기"에서 메모리를 어떻게 읽을지
  virtual void init(sycl::queue&, uint32_t* mem) = 0;
  virtual void step(sycl::queue&, uint32_t* mem, uint32_t frame) = 0;
  virtual std::string status() const { return {}; }  // 창 제목에 덧붙일 말
  virtual ~Workload() = default;
  Workload(std::string n, bool f) : name(std::move(n)), is_float(f) {}
};

// ── 1. 행렬곱: C = A × B. 한 프레임에 몇 줄씩 계산해서 C가 차오른다 ──
struct MatMul : Workload {
  static constexpr size_t N = 512, ROWS = 4;
  uint32_t row = 0, round = 0;
  MatMul() : Workload("matmul", true) {}
  void fill(sycl::queue& q, float* a) {
    uint32_t seed = round;
    q.parallel_for(sycl::range<1>(2 * N * N), [=](sycl::id<1> i) {
      size_t k = i[0] % (N * N), r = k / N, c = k % N;
      float f = 0.01f * (1 + rnd(seed) % 7);
      a[i] = i[0] < N * N ? sycl::sin(f * r) + 0.1f * rndf(i[0] + seed) : sycl::cos(f * c) + 0.1f * rndf(i[0] + seed);
    }).wait();
  }
  void init(sycl::queue& q, uint32_t* mem) override {
    row = round = 0;
    q.fill(mem, 0u, WORDS).wait();
    fill(q, reinterpret_cast<float*>(mem));
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t) override {
    float* a = reinterpret_cast<float*>(mem);
    float *b = a + N * N, *c = b + N * N;
    if (row == N) { row = 0; ++round; q.fill(c, 0.0f, N * N).wait(); fill(q, a); }
    size_t r0 = row;
    q.parallel_for(sycl::range<2>(ROWS, N), [=](sycl::id<2> id) {
      size_t r = r0 + id[0], col = id[1];
      float sum = 0;
      for (size_t k = 0; k < N; ++k) sum += a[r * N + k] * b[k * N + col];
      c[r * N + col] = sum / 64.0f;
    }).wait();
    row += ROWS;
  }
};

// ── 2. 신경망 추론: 2층 MLP. 가중치는 멈춰 있고 활성값만 바뀐다 ──
struct Mlp : Workload {
  static constexpr size_t N = 512, B = 64;  // 뉴런 수, 배치
  Mlp() : Workload("inference", true) {}
  void init(sycl::queue& q, uint32_t* mem) override {
    q.fill(mem, 0u, WORDS).wait();
    float* w = reinterpret_cast<float*>(mem);
    q.parallel_for(sycl::range<1>(2 * N * N), [=](sycl::id<1> i) {
      // 0 근처에 몰린 분포 (Box-Muller)
      float u = rndf(2 * i[0]) + 1e-7f, v = rndf(2 * i[0] + 1);
      w[i] = 0.05f * sycl::sqrt(-2.0f * sycl::log(u)) * sycl::cos(6.2831853f * v);
    }).wait();
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t frame) override {
    float* w1 = reinterpret_cast<float*>(mem);
    float *w2 = w1 + N * N, *x = w2 + N * N, *h = x + B * N, *y = h + B * N;
    q.parallel_for(sycl::range<2>(B, N), [=](sycl::id<2> id) {
      x[id[0] * N + id[1]] = sycl::sin(0.02f * id[1] * (1 + id[0] % 5) + 0.05f * frame + id[0]);
    }).wait();
    auto layer = [&](float* w, float* in, float* out) {
      q.parallel_for(sycl::range<2>(B, N), [=](sycl::id<2> id) {
        float sum = 0;
        for (size_t k = 0; k < N; ++k) sum += w[id[1] * N + k] * in[id[0] * N + k];
        out[id[0] * N + id[1]] = sycl::tanh(sum);
      }).wait();
    };
    layer(w1, x, h);
    layer(w2, h, y);
  }
};

// ── 3. 바이토닉 정렬: 노이즈가 그러데이션이 되어 간다 ──
struct Sort : Workload {
  static constexpr size_t N = 1 << 19;
  size_t k = 2, j = 1;
  uint32_t round = 0, hold = 0;
  Sort() : Workload("sort", false) {}
  void shuffle(sycl::queue& q, uint32_t* mem) {
    uint32_t seed = round * N;
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) { mem[i] = rnd(i[0] + seed) >> 8; }).wait();
    k = 2; j = 1; hold = 0;
  }
  void init(sycl::queue& q, uint32_t* mem) override {
    round = 0;
    q.fill(mem, 0u, WORDS).wait();
    shuffle(q, mem);
  }
  bool done() const { return k > N; }
  void pass(sycl::queue& q, uint32_t* mem) {
    size_t kk = k, jj = j;
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
      size_t i = id[0], other = i ^ jj;
      if (other <= i) return;
      bool up = (i & kk) == 0;
      uint32_t a = mem[i], b = mem[other];
      if ((a > b) == up) { mem[i] = b; mem[other] = a; }
    }).wait();
    j >>= 1;
    if (!j) { k <<= 1; j = k >> 1; }
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t) override {
    if (!done()) pass(q, mem);
    else if (++hold > 90) { ++round; shuffle(q, mem); }  // 정렬된 모습을 잠깐 보여 주고 다시 섞는다
  }
};

// ── 4. FFT: 길이 512 신호 256개. 한 프레임에 한 단계씩 (Stockham) ──
struct Fft : Workload {
  static constexpr size_t N = 512, ROWS = 256;
  size_t ns = 1;
  bool flip = false;
  uint32_t round = 0, hold = 0;
  Fft() : Workload("fft", true) {}
  void signal(sycl::queue& q, uint32_t* mem) {
    auto* a = reinterpret_cast<sycl::float2*>(mem);
    uint32_t r = round;
    q.parallel_for(sycl::range<2>(ROWS, N), [=](sycl::id<2> id) {
      float t = 6.2831853f * id[1] / N;
      float v = sycl::sin(t * (1 + (id[0] + r * 7) % 60)) + 0.5f * sycl::sin(t * (3 + id[0] / 2));
      a[id[0] * N + id[1]] = {v, 0.0f};
    }).wait();
    ns = 1; flip = false; hold = 0;
  }
  void init(sycl::queue& q, uint32_t* mem) override {
    round = 0;
    q.fill(mem, 0u, WORDS).wait();
    signal(q, mem);
  }
  sycl::float2* result(uint32_t* mem) const { return reinterpret_cast<sycl::float2*>(mem) + (flip ? N * ROWS : 0); }
  void stage(sycl::queue& q, uint32_t* mem) {
    auto* base = reinterpret_cast<sycl::float2*>(mem);
    auto *src = base + (flip ? N * ROWS : 0), *dst = base + (flip ? 0 : N * ROWS);
    size_t s = ns;
    q.parallel_for(sycl::range<2>(ROWS, N / 2), [=](sycl::id<2> id) {
      size_t row = id[0] * N, j = id[1];
      float ang = -6.2831853f * (j % s) / (2 * s);
      sycl::float2 u = src[row + j], v = src[row + j + N / 2];
      float c = sycl::cos(ang), sn = sycl::sin(ang);
      sycl::float2 t{v.x() * c - v.y() * sn, v.x() * sn + v.y() * c};
      size_t out = (j / s) * s * 2 + j % s;
      dst[row + out] = u + t;
      dst[row + out + s] = u - t;
    }).wait();
    ns *= 2;
    flip = !flip;
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t frame) override {
    if (ns < N) { if (frame % 8 == 0) stage(q, mem); }
    else if (++hold > 60) { ++round; signal(q, mem); }
  }
};

// ── 5. 반응-확산 (Gray-Scott): 무늬가 자란다 ──
struct GrayScott : Workload {
  static constexpr size_t W = 1024, H = 192;
  GrayScott() : Workload("reaction", true) {}
  void init(sycl::queue& q, uint32_t* mem) override {
    float* u = reinterpret_cast<float*>(mem);
    float* v = u + W * H;
    q.parallel_for(sycl::range<2>(H, W), [=](sycl::id<2> id) {
      size_t i = id[0] * W + id[1];
      bool seed = rnd((id[0] / 8) * 131 + id[1] / 8) % 37 == 0;
      u[i] = seed ? 0.5f : 1.0f;
      v[i] = seed ? 0.25f + 0.05f * rndf(i) : 0.0f;
      u[i + 2 * W * H] = u[i];
      v[i + 2 * W * H] = v[i];
    }).wait();
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t) override {
    float* base = reinterpret_cast<float*>(mem);
    for (int it = 0; it < 16; ++it) {  // 짝수 번 돌아서 결과는 늘 앞쪽에
      float* u = base + (it % 2 ? 2 * W * H : 0);
      float* nu = base + (it % 2 ? 0 : 2 * W * H);
      q.parallel_for(sycl::range<2>(H, W), [=](sycl::id<2> id) {
        size_t y = id[0], x = id[1], i = y * W + x;
        size_t l = y * W + (x + W - 1) % W, r = y * W + (x + 1) % W;
        size_t up = ((y + H - 1) % H) * W + x, dn = ((y + 1) % H) * W + x;
        const float* v = u + W * H;
        float a = u[i], b = v[i], abb = a * b * b;
        float la = u[l] + u[r] + u[up] + u[dn] - 4 * a;
        float lb = v[l] + v[r] + v[up] + v[dn] - 4 * b;
        nu[i] = a + 0.16f * la - abb + 0.035f * (1 - a);
        nu[i + W * H] = b + 0.08f * lb + abb - (0.035f + 0.060f) * b;
      }).wait();
    }
  }
};

// ── 6. N-body: 앞쪽은 입자 배열, 뒤쪽은 그 입자를 찍은 밀도 그림 ──
struct NBody : Workload {
  static constexpr size_t N = 8192, IW = 1024, IH = 704;
  static_assert(N * 8 + IW * IH <= WORDS);
  NBody() : Workload("nbody", true) {}
  void init(sycl::queue& q, uint32_t* mem) override {
    q.fill(mem, 0u, WORDS).wait();
    auto* p = reinterpret_cast<sycl::float4*>(mem);
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
      float r = 0.1f + 0.8f * sycl::sqrt(rndf(3 * i[0])), a = 6.2831853f * rndf(3 * i[0] + 1);
      float c = sycl::cos(a), s = sycl::sin(a), v = 0.55f * sycl::sqrt(r);
      p[i] = {r * c, r * s, 0.05f * (rndf(3 * i[0] + 2) - 0.5f), 1.0f / N};
      p[N + i[0]] = {-v * s, v * c, 0.0f, 0.0f};
    }).wait();
  }
  void step(sycl::queue& q, uint32_t* mem, uint32_t) override {
    auto* p = reinterpret_cast<sycl::float4*>(mem);
    auto* v = p + N;
    constexpr float dt = 0.004f;
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
      sycl::float4 me = p[i];
      float ax = 0, ay = 0, az = 0;
      for (size_t k = 0; k < N; ++k) {
        sycl::float4 o = p[k];
        float dx = o.x() - me.x(), dy = o.y() - me.y(), dz = o.z() - me.z();
        float inv = sycl::rsqrt(dx * dx + dy * dy + dz * dz + 0.002f);
        float f = o.w() * inv * inv * inv;
        ax += dx * f; ay += dy * f; az += dz * f;
      }
      v[i] += sycl::float4{ax * dt, ay * dt, az * dt, 0.0f};
    }).wait();
    float* img = reinterpret_cast<float*>(mem) + N * 8;
    q.parallel_for(sycl::range<1>(IW * IH), [=](sycl::id<1> i) { img[i] *= 0.85f; }).wait();
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
      p[i] += sycl::float4{v[i].x() * dt, v[i].y() * dt, v[i].z() * dt, 0.0f};
      int x = int(IW / 2 + p[i].x() * IH * 0.45f), y = int(IH / 2 + p[i].y() * IH * 0.45f);
      if (x < 0 || y < 0 || x >= int(IW) || y >= int(IH)) return;
      sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device> px(img[y * IW + x]);
      px.fetch_add(0.4f);
    }).wait();
  }
};

// ── 7. SHA-256: 픽셀마다 다른 nonce의 해시. 완벽한 노이즈 ──
inline uint32_t sha256_first_word(const uint32_t (&block)[16]) {
  constexpr uint32_t K[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  auto rot = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) w[i] = block[i];
  for (int i = 16; i < 64; ++i)
    w[i] = w[i - 16] + (rot(w[i - 15], 7) ^ rot(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
           (rot(w[i - 2], 17) ^ rot(w[i - 2], 19) ^ (w[i - 2] >> 10));
  uint32_t a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a, e = 0x510e527f, f = 0x9b05688c,
           g = 0x1f83d9ab, h = 0x5be0cd19;
  for (int i = 0; i < 64; ++i) {
    uint32_t t1 = h + (rot(e, 6) ^ rot(e, 11) ^ rot(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
    uint32_t t2 = (rot(a, 2) ^ rot(a, 13) ^ rot(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
  }
  return 0x6a09e667 + a;
}

struct Sha : Workload {
  Sha() : Workload("sha256", false) {}
  void init(sycl::queue& q, uint32_t* mem) override { q.fill(mem, 0u, WORDS).wait(); }
  void step(sycl::queue& q, uint32_t* mem, uint32_t frame) override {
    uint32_t start = frame * uint32_t(WORDS);
    q.parallel_for(sycl::range<1>(WORDS), [=](sycl::id<1> i) {
      uint32_t block[16] = {start + uint32_t(i[0]), 0x80000000u};
      block[15] = 32;  // 메시지 길이(비트)
      mem[i] = sha256_first_word(block);
    }).wait();
  }
};

// ── 8. 줄리아 집합: 픽셀 = 메모리가 그대로 맞아떨어지는 연산 ──
struct Julia : Workload {
  static constexpr size_t W = 1024, H = 768;
  Julia() : Workload("julia", false) {}
  void init(sycl::queue& q, uint32_t* mem) override { q.fill(mem, 0u, WORDS).wait(); }
  void step(sycl::queue& q, uint32_t* mem, uint32_t frame) override {
    float t = frame * 0.01f;
    float cx = 0.7885f * sycl::cos(t), cy = 0.7885f * sycl::sin(t);
    q.parallel_for(sycl::range<2>(H, W), [=](sycl::id<2> id) {
      float x = (id[1] - W / 2.0f) / (H / 2.4f), y = (id[0] - H / 2.0f) / (H / 2.4f);
      uint32_t n = 0;
      while (n < 255 && x * x + y * y < 4) {
        float nx = x * x - y * y + cx;
        y = 2 * x * y + cy;
        x = nx;
        ++n;
      }
      mem[id[0] * W + id[1]] = n;  // 반복 횟수 그대로. 색칠은 하지 않는다
    }).wait();
  }
};
