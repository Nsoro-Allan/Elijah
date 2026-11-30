#ifndef ELIJAH_TERRY_HC
#define ELIJAH_TERRY_HC

#include "TRAINMOD.HC"

class TerryOpt {
  F64 lr;
  F64 beta;
  F64 table_beta;
  F64 wd;
  F64 target_rms;
  I64 ns_steps;
  I64 warmup_steps;
  I64 step_count;
  ElijahTrainModel *m;
  F64 *ns_scratch;
};

U0 MatMulSelfT(F64 *a, F64 *x, I64 r, I64 c) {
  I64 i, j, k, lim = c - (c & 3);
  F64 *xi, *xj;
  F64 a0, a1, a2, a3, acc;
  for (i = 0; i < r; i++) {
    xi = x + i * c;
    for (j = i; j < r; j++) {
      xj = x + j * c;
      a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0;
      for (k = 0; k < lim; k += 4) {
        a0 += xi[k]     * xj[k];
        a1 += xi[k + 1] * xj[k + 1];
        a2 += xi[k + 2] * xj[k + 2];
        a3 += xi[k + 3] * xj[k + 3];
      }
      acc = (a0 + a1) + (a2 + a3);
      while (k < c) { acc += xi[k] * xj[k]; k++; }
      a[i * r + j] = acc;
      a[j * r + i] = acc;
    }
  }
}

U0 MatMulSq(F64 *out, F64 *a, F64 *b, I64 n) {
  I64 i, j, k, lim = n - (n & 3);
  F64 *oi, *ai, *bk;
  F64 aik;
  ZeroF64(out, n * n);
  for (i = 0; i < n; i++) {
    oi = out + i * n;
    ai = a + i * n;
    for (k = 0; k < n; k++) {
      aik = ai[k];
      bk = b + k * n;
      for (j = 0; j < lim; j += 4) {
        oi[j]     += aik * bk[j];
        oi[j + 1] += aik * bk[j + 1];
        oi[j + 2] += aik * bk[j + 2];
        oi[j + 3] += aik * bk[j + 3];
      }
      while (j < n) { oi[j] += aik * bk[j]; j++; }
    }
  }
}

U0 MatMulLeftSq(F64 *out, F64 *b, F64 *x, I64 r, I64 c) {
  I64 i, j, k, lim = c - (c & 3);
  F64 *oi, *bi, *xk;
  F64 bik;
  ZeroF64(out, r * c);
  for (i = 0; i < r; i++) {
    oi = out + i * c;
    bi = b + i * r;
    for (k = 0; k < r; k++) {
      bik = bi[k];
      xk = x + k * c;
      for (j = 0; j < lim; j += 4) {
        oi[j]     += bik * xk[j];
        oi[j + 1] += bik * xk[j + 1];
        oi[j + 2] += bik * xk[j + 2];
        oi[j + 3] += bik * xk[j + 3];
      }
      while (j < c) { oi[j] += bik * xk[j]; j++; }
    }
  }
}

U0 NewtonSchulz(F64 *g, F64 *out, I64 rows, I64 cols, I64 steps, F64 *scr) {
  F64 a = 3.4445;
  F64 b = -4.7750;
  F64 c = 2.0315;
  I64 n = rows * cols;
  I64 trans = 0, r = rows, k_dim = cols;
  I64 i, j, s;
  F64 *x, *a_mat, *aa_mat, *b_mat, *bx;
  F64 norm2, nm, inv;
  if (rows > cols) {
    trans = 1;
    r = cols;
    k_dim = rows;
  }
  x = scr;
  a_mat = scr + n;
  aa_mat = a_mat + r * r;
  b_mat = aa_mat + r * r;
  bx = b_mat + r * r;
  norm2 = 0.0;
  for (i = 0; i < n; i++) norm2 += g[i] * g[i];
  nm = Sqrt(norm2) + 0.0000001;
  inv = 1.0 / nm;
  if (!trans) {
    for (i = 0; i < n; i++) x[i] = g[i] * inv;
  } else {
    for (i = 0; i < rows; i++) {
      for (j = 0; j < cols; j++) x[j * rows + i] = g[i * cols + j] * inv;
    }
  }
  for (s = 0; s < steps; s++) {
    MatMulSelfT(a_mat, x, r, k_dim);
    MatMulSq(aa_mat, a_mat, a_mat, r);
    for (i = 0; i < r * r; i++) b_mat[i] = b * a_mat[i] + c * aa_mat[i];
    MatMulLeftSq(bx, b_mat, x, r, k_dim);
    for (i = 0; i < n; i++) x[i] = a * x[i] + bx[i];
  }
  if (!trans) {
    for (i = 0; i < n; i++) out[i] = x[i];
  } else {
    for (i = 0; i < rows; i++) {
      for (j = 0; j < cols; j++) out[i * cols + j] = x[j * rows + i];
    }
  }
}

U0 MatchRms(F64 *z, I64 n, F64 target) {
  I64 i;
  F64 ss = 0.0, rms, s;
  for (i = 0; i < n; i++) ss += z[i] * z[i];
  rms = Sqrt(ss / ToF64(n));
  s = target / (rms + 0.000000000001);
  for (i = 0; i < n; i++) z[i] *= s;
}

U0 TerryUpdateMatrixScr(TerryOpt *opt, F64 *p, F64 *g, F64 *m, I64 rows, I64 cols, F64 lr, F64 eff_rms, I64 eff_ns, F64 t, F64 *scr) {
  I64 n = rows * cols, i;
  F64 bb = opt->beta, decay;
  F64 *d = scr + n * 2 + 384 * 384 * 3;
  F64 *upd = d + n;
  for (i = 0; i < n; i++) {
    m[i] = bb * m[i] + (1.0 - bb) * g[i];
    if (t >= 1.0) d[i] = bb * m[i] + g[i];
    else d[i] = (bb * t) * m[i] + g[i];
  }
  NewtonSchulz(d, upd, rows, cols, eff_ns, scr);
  MatchRms(upd, n, eff_rms);
  decay = 1.0 - lr * opt->wd;
  for (i = 0; i < n; i++) p[i] = p[i] * decay - lr * upd[i];
}

U0 TerryUpdateTable(TerryOpt *opt, F64 *p, F64 *g, F64 *m, I64 n, F64 lr, F64 eff_rms, F64 scale) {
  I64 i;
  F64 bb = opt->table_beta, sgn;
  for (i = 0; i < n; i++) {
    m[i] = bb * m[i] + (1.0 - bb) * g[i];
    sgn = 0.0;
    if (m[i] > 0.0) sgn = 1.0;
    else if (m[i] < 0.0) sgn = -1.0;
    p[i] -= lr * scale * sgn * eff_rms;
  }
}

F64 CosineLr(I64 step, I64 total, F64 peak, F64 floor, I64 warmup) {
  I64 denom;
  F64 t;
  if (warmup > 0 && step < warmup) {
    return peak * ToF64(step + 1) / ToF64(warmup);
  }
  denom = total - warmup;
  if (denom < 1) denom = 1;
  t = ToF64(step - warmup) / ToF64(denom);
  if (t < 0.0) t = 0.0;
  if (t > 1.0) t = 1.0;
  return floor + 0.5 * (peak - floor) * (1.0 + Cos(3.141592653589793 * t));
}

#endif
