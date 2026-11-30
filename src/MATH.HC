#ifndef ELIJAH_MATH_HC
#define ELIJAH_MATH_HC

#define ELIJAH_RMS_EPS    0.000001
#define ELIJAH_ROPE_THETA 10000.0
#define ELIJAH_Q8_MAX     127.0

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

// q8 worker pool
I64    g_xq[1024];
F64   *g_lin_y  = NULL;
I8    *g_lin_wq = NULL;
F64    g_lin_sc = 0.0;
I64    g_lin_in = 0;
I64    g_lin_s[ELIJAH_MAX_CORES];
I64    g_lin_e[ELIJAH_MAX_CORES];
I64    g_lin_go[ELIJAH_MAX_CORES];
I64    g_lin_quit   = 0;
I64    g_lin_ncores = 1;
CTask *g_lin_tasks[ELIJAH_MAX_CORES];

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

U0 LinearWorker(I64 cid) {
  while (!g_lin_quit) {
    if (g_lin_go[cid]) {
      LinearRangeQ(g_lin_y, g_xq, g_lin_wq, g_lin_sc, g_lin_in, g_lin_s[cid], g_lin_e[cid]);
      g_lin_go[cid] = 0;
    }
    PAUSE;
  }
}

U0 LinearInitMP() {
  I64 c, n = mp_cnt;
  if (n > ELIJAH_MAX_CORES) n = ELIJAH_MAX_CORES;
  if (n < 1) n = 1;
  if (g_lin_ncores > 1) return;
  g_lin_quit = 0;
  g_lin_ncores = n;
  for (c = 0; c < ELIJAH_MAX_CORES; c++) {
    g_lin_go[c] = 0;
    g_lin_tasks[c] = NULL;
  }
  for (c = 1; c < n; c++) {
    g_lin_tasks[c] = Spawn(&LinearWorker, c, "ElijahW", c);
  }
}

U0 LinearStopMP() {
  I64 c;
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
}

U0 LinearFwd1Q(F64 *y, F64 *x, QMat *qm, I64 in_d, I64 out_d) {
  I64 i, c, nc = g_lin_ncores, chunk, s0, e0;
  F64 mx = 0.0, v, sx, inv, sc;
  for (i = 0; i < in_d; i++) {
    v = x[i];
    if (v < 0.0) v = -v;
    if (v > mx) mx = v;
  }
  if (mx < 0.000000000001) mx = 0.000000000001;
  sx = mx / ELIJAH_Q8_MAX;
  inv = ELIJAH_Q8_MAX / mx;
  for (i = 0; i < in_d; i++) g_xq[i] = ToI64(x[i] * inv);
  sc = sx * qm->scale;

  if (nc > 1 && out_d >= nc * 16) {
    chunk = out_d / nc;
    g_lin_y = y;
    g_lin_wq = qm->q;
    g_lin_sc = sc;
    g_lin_in = in_d;
    for (c = 1; c < nc; c++) {
      s0 = c * chunk;
      e0 = s0 + chunk;
      if (c == nc - 1) e0 = out_d;
      g_lin_s[c] = s0;
      g_lin_e[c] = e0;
      g_lin_go[c] = 1;
    }
    LinearRangeQ(y, g_xq, qm->q, sc, in_d, 0, chunk);
    for (c = 1; c < nc; c++) {
      while (g_lin_go[c]) PAUSE;
    }
  } else {
    LinearRangeQ(y, g_xq, qm->q, sc, in_d, 0, out_d);
  }
}

#endif
