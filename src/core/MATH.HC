#ifndef ELIJAH_MATH_HC
#define ELIJAH_MATH_HC

#define ELIJAH_RMS_EPS    0.000001
#define ELIJAH_ROPE_THETA 10000.0
#define ELIJAH_Q8_MAX     127.0

#include "SIMD.HC"

U64 XorShift64(U64 *state) {
  U64 x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return x * 2685821657736338717;
}

F64 RandUniform(U64 *state) {
  U64 r = XorShift64(state) >> 11;
  return ToF64(r) * (1.0 / 9007199254740992.0);
}

F64 *AllocF64(I64 n) {
  return CAlloc(n * sizeof(F64));
}

U0 ZeroF64(F64 *p, I64 n) {
  MemSet(p, 0, n * sizeof(F64));
}

U0 RmsNormFwd(F64 *out, F64 *x, F64 *w, I64 rows, I64 d) {
  I64 r, i;
  F64 *xr, *orow;
  F64 ss, inv;
  for (r = 0; r < rows; r++) {
    xr = x + r * d;
    orow = out + r * d;
    ss = 0.0;
    for (i = 0; i < d; i++) ss += xr[i] * xr[i];
    inv = 1.0 / Sqrt(ss / ToF64(d) + ELIJAH_RMS_EPS);
    for (i = 0; i < d; i++) orow[i] = xr[i] * inv * w[i];
  }
}

U0 RopeInit(F64 *cos_buf, F64 *sin_buf, I64 max_seq, I64 head_dim, F64 theta, I64 orig_seq) {
  I64 half = head_dim / 2;
  I64 t, i, ilow, ihigh;
  F64 pw, base_freq, freq, ang, scale = 1.0, mscale = 1.0, low = 0.0, high = 0.0;
  F64 two_pi, denom, c_low, c_high, ramp, smooth;
  if (orig_seq > 0 && max_seq > orig_seq) {
    scale = ToF64(max_seq) / ToF64(orig_seq);
    mscale = 0.1 * Ln(scale) + 1.0;
    two_pi = 6.283185307179586;
    denom = 2.0 * Ln(theta);
    c_low = ToF64(head_dim) * Ln(ToF64(orig_seq) / (32.0 * two_pi)) / denom;
    c_high = ToF64(head_dim) * Ln(ToF64(orig_seq) / two_pi) / denom;
    ilow = 0;
    if (c_low > 0.0) ilow = ToI64(c_low);
    ihigh = ToI64(c_high);
    if (c_high > ToF64(ihigh)) ihigh++;
    if (ihigh > half - 1) ihigh = half - 1;
    low = ToF64(ilow);
    high = ToF64(ihigh);
  }
  for (i = 0; i < half; i++) {
    pw = (2.0 * ToF64(i)) / ToF64(head_dim);
    base_freq = 1.0 / Pow(theta, pw);
    freq = base_freq;
    if (scale > 1.0) {
      ramp = 1.0;
      if (high > low) {
        ramp = (ToF64(i) - low) / (high - low);
        if (ramp < 0.0) ramp = 0.0;
        if (ramp > 1.0) ramp = 1.0;
      } else if (i < ToI64(high)) {
        ramp = 0.0;
      }
      smooth = 1.0 - ramp;
      freq = (base_freq / scale) * (1.0 - smooth) + base_freq * smooth;
    }
    for (t = 0; t < max_seq; t++) {
      ang = ToF64(t) * freq;
      cos_buf[t * half + i] = Cos(ang) * mscale;
      sin_buf[t * half + i] = Sin(ang) * mscale;
    }
  }
}

U0 RopeApplyPos(F64 *x, F64 *cos_buf, F64 *sin_buf, I64 pos, I64 heads, I64 head_dim) {
  I64 half = head_dim / 2;
  F64 *c = cos_buf + pos * half;
  F64 *s = sin_buf + pos * half;
  F64 *xh;
  F64 x0, x1;
  I64 h, i;
  for (h = 0; h < heads; h++) {
    xh = x + h * head_dim;
    for (i = 0; i < half; i++) {
      x0 = xh[i];
      x1 = xh[i + half];
      xh[i] = x0 * c[i] - x1 * s[i];
      xh[i + half] = x0 * s[i] + x1 * c[i];
    }
  }
}

QMat *QuantizeMat(F64 *w, I64 n) {
  QMat *qm = MAlloc(sizeof(QMat));
  I64 i;
  F64 mx = 0.0, v, inv;
  for (i = 0; i < n; i++) {
    v = w[i];
    if (v < 0.0) v = -v;
    if (v > mx) mx = v;
  }
  if (mx < 0.000000000001) mx = 0.000000000001;
  qm->scale = mx / ELIJAH_Q8_MAX;
  inv = ELIJAH_Q8_MAX / mx;
  qm->q = MAlloc(n);
  for (i = 0; i < n; i++) qm->q[i] = ToI64(w[i] * inv);
  return qm;
}

U0 FreeQMat(QMat *qm) {
  if (!qm) return;
  Free(qm->q);
  Free(qm);
}

I64    g_xq[1024];
I16    g_xq16[1024];
I32    g_lin_dots[ELIJAH_VOCAB];
I64    g_lin_simd_max = ELIJAH_SCALAR;
I64    g_lin_simd = ELIJAH_SCALAR;
I64    g_lin_job_backend = ELIJAH_SCALAR;
F64   *g_lin_y  = NULL;
I8    *g_lin_wq = NULL;
F64    g_lin_sc = 0.0;
I64    g_lin_in = 0;
I64 g_lin_cr4 = -1;
Bool g_lin_active = FALSE;
I64    g_lin_s[ELIJAH_MAX_CORES];
I64    g_lin_e[ELIJAH_MAX_CORES];
// keep idle workers from bouncing the same cache line
#define ELIJAH_GO_STRIDE 8
I64    g_lin_go[ELIJAH_MAX_CORES * ELIJAH_GO_STRIDE];
I64    g_lin_quit   = 0;
I64    g_lin_ncores = 1;
CTask *g_lin_tasks[ELIJAH_MAX_CORES];
U0 (*g_lin_aux)(I64 cid,I64 cpu_level)=NULL;

U0 LinearRangeQ(F64 *y, I64 *xq, I8 *wq, F64 sc, I64 in_d, I64 s, I64 e) {
  I64 o, i;
  I8 *w0, *w1;
  I64 *xp;
  I64 a0, b0, x0, x1, x2, x3;
  for (o = s; o + 1 < e; o += 2) {
    w0 = wq + o * in_d;
    w1 = w0 + in_d;
    xp = xq;
    a0 = 0;
    b0 = 0;
    for (i = 0; i + 3 < in_d; i += 4) {
      x0 = xp[0]; x1 = xp[1]; x2 = xp[2]; x3 = xp[3];
      a0 += x0 * w0[0] + x1 * w0[1] + x2 * w0[2] + x3 * w0[3];
      b0 += x0 * w1[0] + x1 * w1[1] + x2 * w1[2] + x3 * w1[3];
      xp += 4;
      w0 += 4;
      w1 += 4;
    }
    for (; i < in_d; i++) {
      x0 = *xp++;
      a0 += x0 * *w0++;
      b0 += x0 * *w1++;
    }
    y[o]     = ToF64(a0) * sc;
    y[o + 1] = ToF64(b0) * sc;
  }
  for (; o < e; o++) {
    w0 = wq + o * in_d;
    xp = xq;
    a0 = 0;
    for (i = 0; i < in_d; i++) a0 += *xp++ * *w0++;
    y[o] = ToF64(a0) * sc;
  }
}

U8 *LinearBackendName(I64 backend) {
  if (backend == ELIJAH_AVX512) return "AVX-512BW";
  if (backend == ELIJAH_AVX2) return "AVX2";
  if (backend == ELIJAH_SSE2) return "SSE2";
  return "scalar";
}

I64 LinearAutoBackend() {
  // xcr0 switching eats the avx gain when the rows are split this small
  if (g_lin_ncores == 1 && g_lin_simd_max >= ELIJAH_AVX2) return ELIJAH_AVX2;
  if (g_lin_simd_max >= ELIJAH_SSE2) return ELIJAH_SSE2;
  return ELIJAH_SCALAR;
}

I64 LinearPickBackend(I64 width, I64 max_backend) {
  if (width < 8 || width > 1024 || (width & 7)) return ELIJAH_SCALAR;
  if (max_backend == ELIJAH_AVX512 && !(width & 31)) return ELIJAH_AVX512;
  if (max_backend >= ELIJAH_AVX2 && !(width & 15)) return ELIJAH_AVX2;
  if (max_backend >= ELIJAH_SSE2) return ELIJAH_SSE2;
  return ELIJAH_SCALAR;
}

U0 LinearRangeQDispatch(F64 *y, I8 *wq, F64 sc, I64 in_d, I64 s, I64 e, I64 backend) {
  I64 o;
  Bool ok = FALSE;
  if (e > s && e <= ELIJAH_VOCAB) {
    if (backend == ELIJAH_SSE2)
      ok = ElijahDotsSSE2(g_lin_dots + s, g_xq16, wq + s * in_d, in_d, e - s);
    else if (backend > ELIJAH_SSE2)
      ok = ElijahDotsAVX(g_lin_dots + s, g_xq16, wq + s * in_d, in_d, e - s, backend);
  }
  if (ok) {
    for (o = s; o < e; o++) y[o] = ToF64(g_lin_dots[o]) * sc;
  } else
    LinearRangeQ(y, g_xq, wq, sc, in_d, s, e);
}

U0 LinearWorker(I64 cid) {
  I64 backend, cpu_level = ElijahSIMDLevel();
  I64 *go = &g_lin_go[cid * ELIJAH_GO_STRIDE];
  I64 saved_cr4=-1;
  if (cpu_level>=ELIJAH_SSE2) saved_cr4=HQSSEBegin();
  if (saved_cr4<0) cpu_level=ELIJAH_SCALAR;
  while (!g_lin_quit) {
    if (*go) {
      if (g_lin_aux) g_lin_aux(cid,cpu_level);
      else {
        backend = g_lin_job_backend;
        if (backend > cpu_level) backend = LinearPickBackend(g_lin_in, cpu_level);
        LinearRangeQDispatch(g_lin_y, g_lin_wq, g_lin_sc, g_lin_in, g_lin_s[cid], g_lin_e[cid], backend);
      }
      *go = 0;
    }
    PAUSE;
  }
  if (saved_cr4>=0) HQSSEEnd(saved_cr4);
}

U0 LinearInitMP() {
  I64 c, n = mp_cnt;
  if (n > ELIJAH_MAX_CORES) n = ELIJAH_MAX_CORES;
  if (n < 1) n = 1;
  if (g_lin_active) return;
  g_lin_active = TRUE;
  g_lin_quit = 0;
  g_lin_ncores = n;
  g_lin_simd_max = ElijahSIMDLevel();
  g_lin_simd = LinearAutoBackend;
  if (g_lin_simd_max>=ELIJAH_SSE2) g_lin_cr4=HQSSEBegin();
  if (g_lin_cr4<0) {
    g_lin_simd_max=ELIJAH_SCALAR;
    g_lin_simd=ELIJAH_SCALAR;
  }
  for (c = 0; c < ELIJAH_MAX_CORES; c++) {
    g_lin_go[c * ELIJAH_GO_STRIDE] = 0;
    g_lin_tasks[c] = NULL;
  }
  for (c = 1; c < n; c++) {
    g_lin_tasks[c] = Spawn(&LinearWorker, c, "ElijahW", c);
  }
}

U0 LinearStopMP() {
  I64 c;
  if (!g_lin_active) return;
  if (g_lin_ncores > 1) {
    g_lin_quit = 1;
    for (c = 1; c < g_lin_ncores; c++) {
      if (g_lin_tasks[c]) {
        while (TaskValidate(g_lin_tasks[c])) Yield;
        g_lin_tasks[c] = NULL;
      }
    }
    g_lin_ncores = 1;
  }
  if (g_lin_cr4>=0) HQSSEEnd(g_lin_cr4);
  g_lin_cr4 = -1;
  g_lin_simd = ELIJAH_SCALAR;
  g_lin_simd_max = ELIJAH_SCALAR;
  g_lin_active = FALSE;
}

F64 LinearQuantInput(F64 *x, I64 in_d) {
  I64 i, q;
  F64 mx = 0.0, v, inv;
  if (g_lin_simd>=ELIJAH_SSE2 && !(in_d&3) && in_d>0 && in_d<=1024 && HQQuant(x,NULL,in_d,g_xq16,g_xq,&mx)) return mx;
  for (i = 0; i < in_d; i++) {
    v = x[i];
    if (v < 0.0) v = -v;
    if (v > mx) mx = v;
  }
  if (mx < 0.000000000001) mx = 0.000000000001;
  inv = ELIJAH_Q8_MAX / mx;
  if (LinearPickBackend(in_d, g_lin_simd)) {
    for (i = 0; i < in_d; i++) {
      q = ToI64(x[i] * inv);
      g_xq[i] = q;
      g_xq16[i] = q;
    }
  } else
    for (i = 0; i < in_d; i++) g_xq[i] = ToI64(x[i] * inv);
  return mx / ELIJAH_Q8_MAX;
}

U0 LinearPreparedQ(F64 *y, F64 sx, QMat *qm, I64 in_d, I64 out_d) {
  I64 c, nc = g_lin_ncores, chunk, s0, e0;
  F64 sc = sx * qm->scale;
  I64 backend = LinearPickBackend(in_d, g_lin_simd);
  if (out_d > ELIJAH_VOCAB) backend = ELIJAH_SCALAR;

  // for small avx jobs, running local beats waking the pool
  if (nc > 1 && out_d >= nc * 16 && (backend <= ELIJAH_SSE2 || in_d * out_d >= 65536)) {
    chunk = out_d / nc;
    g_lin_y = y;
    g_lin_wq = qm->q;
    g_lin_sc = sc;
    g_lin_in = in_d;
    g_lin_job_backend = backend;
    for (c = 1; c < nc; c++) {
      s0 = c * chunk;
      e0 = s0 + chunk;
      if (c == nc - 1) e0 = out_d;
      g_lin_s[c] = s0;
      g_lin_e[c] = e0;
      g_lin_go[c * ELIJAH_GO_STRIDE] = 1;
    }
    LinearRangeQDispatch(y, qm->q, sc, in_d, 0, chunk, backend);
    for (c = 1; c < nc; c++) {
      while (g_lin_go[c * ELIJAH_GO_STRIDE]) PAUSE;
    }
  } else {
    LinearRangeQDispatch(y, qm->q, sc, in_d, 0, out_d, backend);
  }
}

U0 LinearFwd1Q(F64 *y, F64 *x, QMat *qm, I64 in_d, I64 out_d) {
  F64 sx = LinearQuantInput(x, in_d);
  LinearPreparedQ(y, sx, qm, in_d, out_d);
}

class LinearJob {
  F64 *y;
  QMat *mat;
  I64 rows;
};
LinearJob *g_proj_jobs;
I64 g_proj_count,g_proj_rows,g_proj_width,g_proj_backend;
F64 g_proj_sx;

U0 LinearGroupWorker(I64 cid,I64 cpu_level) {
  I64 i,row,lo,hi,base=0,next,n=g_lin_ncores;
  I64 width=g_proj_width,backend=g_proj_backend;
  LinearJob *job;
  F64 sc;
  Bool ok;
  I8 *weight;
  I32 *dot;
  if (backend>cpu_level) backend=LinearPickBackend(width,cpu_level);
  lo=cid*g_proj_rows/n;
  hi=(cid+1)*g_proj_rows/n;
  for (i=0;i<g_proj_count && base<hi;i++) {
    job=g_proj_jobs+i;
    next=base+job->rows;
    if (next>lo) {
      I64 s=0,e=job->rows;
      if (base<lo) s=lo-base;
      if (next>hi) e=hi-base;
      sc=g_proj_sx*job->mat->scale;
      dot=g_lin_dots+base+s;
      weight=job->mat->q+s*width;
      ok=FALSE;
      if (backend==ELIJAH_SSE2)
        ok=ElijahDotsSSE2(dot,g_xq16,weight,width,e-s);
      else if (backend>ELIJAH_SSE2)
        ok=ElijahDotsAVX(dot,g_xq16,weight,width,e-s,backend);
      if (ok)
        for (row=s;row<e;row++) job->y[row]=ToF64(*dot++)*sc;
      else
        LinearRangeQ(job->y,g_xq,job->mat->q,sc,width,s,e);
    }
    base=next;
  }
}

U0 LinearGroupQ(LinearJob *jobs,I64 count,F64 sx,I64 width) {
  I64 c,rows=0,backend=LinearPickBackend(width,g_lin_simd);
  for (c=0;c<count;c++) rows+=jobs[c].rows;
  if (g_lin_ncores<2 || rows<g_lin_ncores*16 || rows>ELIJAH_VOCAB || backend!=ELIJAH_SSE2) {
    for (c=0;c<count;c++) LinearPreparedQ(jobs[c].y,sx,jobs[c].mat,width,jobs[c].rows);
    return;
  }
  g_proj_jobs=jobs;
  g_proj_count=count;
  g_proj_rows=rows;
  g_proj_width=width;
  g_proj_sx=sx;
  g_proj_backend=backend;
  g_lin_aux=&LinearGroupWorker;
  for (c=1;c<g_lin_ncores;c++) g_lin_go[c*ELIJAH_GO_STRIDE]=1;
  LinearGroupWorker(0,g_lin_simd_max);
  for (c=1;c<g_lin_ncores;c++) while (g_lin_go[c*ELIJAH_GO_STRIDE]) PAUSE;
  g_lin_aux=NULL;
}

#endif
