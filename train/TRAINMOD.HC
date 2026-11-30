#ifndef ELIJAH_TRAINMOD_HC
#define ELIJAH_TRAINMOD_HC

#include "ELIJAH.HC"
#include "MATH.HC"
#include "BPE.HC"

F64 RandNormal(U64 *state) {
  F64 u1 = RandUniform(state);
  F64 u2 = RandUniform(state);
  if (u1 < 0.000000000001) u1 = 0.000000000001;
  return Sqrt(-2.0 * Ln(u1)) * Cos(6.283185307179586 * u2);
}

F64 Sigmoid(F64 x) {
  F64 z;
  if (x >= 0.0) {
    z = Exp(-x);
    return 1.0 / (1.0 + z);
  } else {
    z = Exp(x);
    return z / (1.0 + z);
  }
}

U0 TrainLinearFwd(F64 *y, F64 *x, F64 *w, I64 T, I64 in_d, I64 out_d) {
  I64 t, o, i, lim = in_d - (in_d & 3);
  F64 *xt, *yt, *wo;
  F64 a0, a1, a2, a3, acc;
  for (t = 0; t < T; t++) {
    xt = x + t * in_d;
    yt = y + t * out_d;
    for (o = 0; o < out_d; o++) {
      wo = w + o * in_d;
      a0 = 0.0; a1 = 0.0; a2 = 0.0; a3 = 0.0;
      for (i = 0; i < lim; i += 4) {
        a0 += xt[i]     * wo[i];
        a1 += xt[i + 1] * wo[i + 1];
        a2 += xt[i + 2] * wo[i + 2];
        a3 += xt[i + 3] * wo[i + 3];
      }
      acc = (a0 + a1) + (a2 + a3);
      while (i < in_d) {
        acc += xt[i] * wo[i];
        i++;
      }
      yt[o] = acc;
    }
  }
}

U0 TrainLinearBwd(F64 *dx, F64 *dw, F64 *dy, F64 *x, F64 *w, I64 T, I64 in_d, I64 out_d) {
  I64 t, o, i, lim = in_d - (in_d & 3);
  F64 *xt, *dyt, *dxt, *wo, *dwo;
  F64 g;
  for (t = 0; t < T; t++) {
    xt = x + t * in_d;
    dyt = dy + t * out_d;
    dxt = dx + t * in_d;
    for (o = 0; o < out_d; o++) {
      g = dyt[o];
      wo = w + o * in_d;
      dwo = dw + o * in_d;
      for (i = 0; i < lim; i += 4) {
        dxt[i]     += g * wo[i];
        dxt[i + 1] += g * wo[i + 1];
        dxt[i + 2] += g * wo[i + 2];
        dxt[i + 3] += g * wo[i + 3];
        dwo[i]     += g * xt[i];
        dwo[i + 1] += g * xt[i + 1];
        dwo[i + 2] += g * xt[i + 2];
        dwo[i + 3] += g * xt[i + 3];
      }
      while (i < in_d) {
        dxt[i] += g * wo[i];
        dwo[i] += g * xt[i];
        i++;
      }
    }
  }
}

U0 RmsNormBwd(F64 *dx, F64 *dw, F64 *dy, F64 *x, F64 *w, I64 T, I64 d) {
  I64 t, i;
  F64 *xt, *dyt, *dxt;
  F64 ss, rms, inv, inv3, dot;
  for (t = 0; t < T; t++) {
    xt = x + t * d;
    dyt = dy + t * d;
    dxt = dx + t * d;
    ss = 0.0;
    for (i = 0; i < d; i++) ss += xt[i] * xt[i];
    rms = Sqrt(ss / ToF64(d) + ELIJAH_RMS_EPS);
    inv = 1.0 / rms;
    inv3 = inv * inv * inv / ToF64(d);
    dot = 0.0;
    for (i = 0; i < d; i++) {
      dot += dyt[i] * w[i] * xt[i];
      dw[i] += dyt[i] * xt[i] * inv;
    }
    for (i = 0; i < d; i++) {
      dxt[i] += dyt[i] * w[i] * inv - xt[i] * dot * inv3;
    }
  }
}

U0 RopeApplySeq(F64 *x, F64 *cos_buf, F64 *sin_buf, I64 T, I64 heads, I64 head_dim, I64 dir) {
  I64 half = head_dim / 2;
  I64 t, h, i;
  F64 *c, *s, *xh;
  F64 x0, x1;
  for (t = 0; t < T; t++) {
    c = cos_buf + t * half;
    s = sin_buf + t * half;
    for (h = 0; h < heads; h++) {
      xh = x + (t * heads + h) * head_dim;
      for (i = 0; i < half; i++) {
        x0 = xh[i];
        x1 = xh[i + half];
        if (dir > 0) {
          xh[i] = x0 * c[i] - x1 * s[i];
          xh[i + half] = x0 * s[i] + x1 * c[i];
        } else {
          xh[i] = x0 * c[i] + x1 * s[i];
          xh[i + half] = -x0 * s[i] + x1 * c[i];
        }
      }
    }
  }
}

class ElijahTrainLayer {
  F64 *rms_att;
  F64 *wq;
  F64 *wk;
  F64 *wv;
  F64 *wo;
  F64 *q_norm;
  F64 *k_norm;
  F64 *rms_ffn;
  F64 *w_gate;
  F64 *w_up;
  F64 *w_down;
};

class ElijahTrainModel {
  I64 vocab;
  I64 layers;
  I64 dim;
  I64 q_heads;
  I64 kv_heads;
  I64 head_dim;
  I64 kv_dim;
  I64 mlp_hid;
  I64 seq;
  F64 *tok_emb;
  F64 *rms_final;
  F64 *rope_cos;
  F64 *rope_sin;
  ElijahTrainLayer l[ELIJAH_LAYERS];
};

class ElijahTrainAct {
  I64 seq;
  F64 *x;
  F64 *xb;
  F64 *xb2;
  F64 *q;
  F64 *k;
  F64 *v;
  F64 *att;
  F64 *att_out;
  F64 *gate;
  F64 *up;
  F64 *swiglu;
  F64 *mlp_out;
  F64 *logits;
  F64 *dx;
  F64 *dxb;
  F64 *dq;
  F64 *dk;
  F64 *dv;
  F64 *dgate;
  F64 *dup;
  F64 *dswiglu;
  F64 *dlogits;
  F64 *dp;
  F64 *l_x[ELIJAH_LAYERS];
  F64 *l_xb_att[ELIJAH_LAYERS];
  F64 *l_q_pre[ELIJAH_LAYERS];
  F64 *l_k_pre[ELIJAH_LAYERS];
  F64 *l_q[ELIJAH_LAYERS];
  F64 *l_k[ELIJAH_LAYERS];
  F64 *l_v[ELIJAH_LAYERS];
  F64 *l_att_out[ELIJAH_LAYERS];
  F64 *l_x_mid[ELIJAH_LAYERS];
  F64 *l_xb_ffn[ELIJAH_LAYERS];
  F64 *l_gate[ELIJAH_LAYERS];
  F64 *l_up[ELIJAH_LAYERS];
  F64 *l_swiglu[ELIJAH_LAYERS];
  F64 *final_in;
};

U0 ElijahAllocTrainModel(ElijahTrainModel *m, I64 seq_len) {
  I64 i;
  m->vocab = ELIJAH_VOCAB;
  m->layers = ELIJAH_LAYERS;
  m->dim = ELIJAH_DIM;
  m->q_heads = ELIJAH_Q_HEADS;
  m->kv_heads = ELIJAH_KV_HEADS;
  m->head_dim = ELIJAH_HEAD_DIM;
  m->kv_dim = ELIJAH_KV_DIM;
  m->mlp_hid = ELIJAH_MLP_HID;
  m->seq = seq_len;

  m->tok_emb = AllocF64(m->vocab * m->dim);
  m->rms_final = AllocF64(m->dim);
  m->rope_cos = AllocF64(m->seq * (m->head_dim / 2));
  m->rope_sin = AllocF64(m->seq * (m->head_dim / 2));

  for (i = 0; i < m->layers; i++) {
    m->l[i].rms_att = AllocF64(m->dim);
    m->l[i].wq = AllocF64(m->dim * m->dim);
    m->l[i].wk = AllocF64(m->kv_dim * m->dim);
    m->l[i].wv = AllocF64(m->kv_dim * m->dim);
    m->l[i].wo = AllocF64(m->dim * m->dim);
    m->l[i].q_norm = AllocF64(m->head_dim);
    m->l[i].k_norm = AllocF64(m->head_dim);
    m->l[i].rms_ffn = AllocF64(m->dim);
    m->l[i].w_gate = AllocF64(m->mlp_hid * m->dim);
    m->l[i].w_up = AllocF64(m->mlp_hid * m->dim);
    m->l[i].w_down = AllocF64(m->dim * m->mlp_hid);
  }
  RopeInit(m->rope_cos, m->rope_sin, m->seq, m->head_dim, ELIJAH_ROPE_THETA, ELIJAH_ORIG_SEQ);
}

U0 ElijahFreeTrainModel(ElijahTrainModel *m) {
  I64 i;
  if (!m) return;
  Free(m->tok_emb);
  Free(m->rms_final);
  Free(m->rope_cos);
  Free(m->rope_sin);
  for (i = 0; i < m->layers; i++) {
    Free(m->l[i].rms_att);
    Free(m->l[i].wq);
    Free(m->l[i].wk);
    Free(m->l[i].wv);
    Free(m->l[i].wo);
    Free(m->l[i].q_norm);
    Free(m->l[i].k_norm);
    Free(m->l[i].rms_ffn);
    Free(m->l[i].w_gate);
    Free(m->l[i].w_up);
    Free(m->l[i].w_down);
  }
}

ElijahTrainAct *ElijahAllocTrainAct(ElijahTrainModel *m, I64 max_t) {
  ElijahTrainAct *a = CAlloc(sizeof(ElijahTrainAct));
  I64 T = max_t, i;
  a->seq = T;
  a->x = AllocF64(T * m->dim);
  a->xb = AllocF64(T * m->dim);
  a->xb2 = AllocF64(T * m->dim);
  a->q = AllocF64(T * m->dim);
  a->k = AllocF64(T * m->kv_dim);
  a->v = AllocF64(T * m->kv_dim);
  a->att = AllocF64(T);
  a->att_out = AllocF64(T * m->dim);
  a->gate = AllocF64(T * m->mlp_hid);
  a->up = AllocF64(T * m->mlp_hid);
  a->swiglu = AllocF64(T * m->mlp_hid);
  a->mlp_out = AllocF64(T * m->dim);
  a->logits = AllocF64(T * m->vocab);

  a->dx = AllocF64(T * m->dim);
  a->dxb = AllocF64(T * m->dim);
  a->dq = AllocF64(T * m->dim);
  a->dk = AllocF64(T * m->kv_dim);
  a->dv = AllocF64(T * m->kv_dim);
  a->dgate = AllocF64(T * m->mlp_hid);
  a->dup = AllocF64(T * m->mlp_hid);
  a->dswiglu = AllocF64(T * m->mlp_hid);
  a->dlogits = AllocF64(T * m->vocab);
  a->dp = AllocF64(T);
  a->final_in = AllocF64(T * m->dim);
  for (i = 0; i < m->layers; i++) {
    a->l_x[i] = AllocF64(T * m->dim);
    a->l_xb_att[i] = AllocF64(T * m->dim);
    a->l_q_pre[i] = AllocF64(T * m->dim);
    a->l_k_pre[i] = AllocF64(T * m->kv_dim);
    a->l_q[i] = AllocF64(T * m->dim);
    a->l_k[i] = AllocF64(T * m->kv_dim);
    a->l_v[i] = AllocF64(T * m->kv_dim);
    a->l_att_out[i] = AllocF64(T * m->dim);
    a->l_x_mid[i] = AllocF64(T * m->dim);
    a->l_xb_ffn[i] = AllocF64(T * m->dim);
    a->l_gate[i] = AllocF64(T * m->mlp_hid);
    a->l_up[i] = AllocF64(T * m->mlp_hid);
    a->l_swiglu[i] = AllocF64(T * m->mlp_hid);
  }
  return a;
}

U0 ElijahFreeTrainAct(ElijahTrainAct *a, I64 layers) {
  I64 i;
  if (!a) return;
  Free(a->x); Free(a->xb); Free(a->xb2);
  Free(a->q); Free(a->k); Free(a->v);
  Free(a->att); Free(a->att_out);
  Free(a->gate); Free(a->up); Free(a->swiglu);
  Free(a->mlp_out); Free(a->logits);
  Free(a->dx); Free(a->dxb);
  Free(a->dq); Free(a->dk); Free(a->dv);
  Free(a->dgate); Free(a->dup);
  Free(a->dswiglu); Free(a->dlogits); Free(a->dp);
  Free(a->final_in);
  for (i = 0; i < layers; i++) {
    Free(a->l_x[i]); Free(a->l_xb_att[i]);
    Free(a->l_q_pre[i]); Free(a->l_k_pre[i]);
    Free(a->l_q[i]); Free(a->l_k[i]); Free(a->l_v[i]);
    Free(a->l_att_out[i]);
    Free(a->l_x_mid[i]); Free(a->l_xb_ffn[i]);
    Free(a->l_gate[i]); Free(a->l_up[i]); Free(a->l_swiglu[i]);
  }
  Free(a);
}

U0 ElijahZeroTrainModel(ElijahTrainModel *m) {
  I64 i;
  ZeroF64(m->tok_emb, m->vocab * m->dim);
  ZeroF64(m->rms_final, m->dim);
  for (i = 0; i < m->layers; i++) {
    ZeroF64(m->l[i].rms_att, m->dim);
    ZeroF64(m->l[i].wq, m->dim * m->dim);
    ZeroF64(m->l[i].wk, m->kv_dim * m->dim);
    ZeroF64(m->l[i].wv, m->kv_dim * m->dim);
    ZeroF64(m->l[i].wo, m->dim * m->dim);
    ZeroF64(m->l[i].q_norm, m->head_dim);
    ZeroF64(m->l[i].k_norm, m->head_dim);
    ZeroF64(m->l[i].rms_ffn, m->dim);
    ZeroF64(m->l[i].w_gate, m->mlp_hid * m->dim);
    ZeroF64(m->l[i].w_up, m->mlp_hid * m->dim);
    ZeroF64(m->l[i].w_down, m->dim * m->mlp_hid);
  }
}

U0 AccumArr(F64 *dst, F64 *src, I64 n, F64 s) {
  I64 i, lim = n - (n & 3);
  for (i = 0; i < lim; i += 4) {
    dst[i]     += src[i]     * s;
    dst[i + 1] += src[i + 1] * s;
    dst[i + 2] += src[i + 2] * s;
    dst[i + 3] += src[i + 3] * s;
  }
  while (i < n) {
    dst[i] += src[i] * s;
    i++;
  }
}

U0 ZeroAndAccumHead(ElijahTrainModel *dst, ElijahTrainModel **srcs, I64 nsrcs, F64 scale) {
  I64 w;
  ZeroF64(dst->tok_emb, dst->vocab * dst->dim);
  ZeroF64(dst->rms_final, dst->dim);
  for (w = 0; w < nsrcs; w++) {
    AccumArr(dst->tok_emb, srcs[w]->tok_emb, dst->vocab * dst->dim, scale);
    AccumArr(dst->rms_final, srcs[w]->rms_final, dst->dim, scale);
  }
}

U0 ZeroAndAccumLayer(ElijahTrainModel *dst, ElijahTrainModel **srcs, I64 nsrcs, I64 i, F64 scale) {
  I64 w;
  ElijahTrainLayer *dly = &dst->l[i];
  ElijahTrainLayer *sly;
  ZeroF64(dly->rms_att, dst->dim);
  ZeroF64(dly->wq, dst->dim * dst->dim);
  ZeroF64(dly->wk, dst->kv_dim * dst->dim);
  ZeroF64(dly->wv, dst->kv_dim * dst->dim);
  ZeroF64(dly->wo, dst->dim * dst->dim);
  ZeroF64(dly->q_norm, dst->head_dim);
  ZeroF64(dly->k_norm, dst->head_dim);
  ZeroF64(dly->rms_ffn, dst->dim);
  ZeroF64(dly->w_gate, dst->mlp_hid * dst->dim);
  ZeroF64(dly->w_up, dst->mlp_hid * dst->dim);
  ZeroF64(dly->w_down, dst->dim * dst->mlp_hid);
  for (w = 0; w < nsrcs; w++) {
    sly = &srcs[w]->l[i];
    AccumArr(dly->rms_att, sly->rms_att, dst->dim, scale);
    AccumArr(dly->wq, sly->wq, dst->dim * dst->dim, scale);
    AccumArr(dly->wk, sly->wk, dst->kv_dim * dst->dim, scale);
    AccumArr(dly->wv, sly->wv, dst->kv_dim * dst->dim, scale);
    AccumArr(dly->wo, sly->wo, dst->dim * dst->dim, scale);
    AccumArr(dly->q_norm, sly->q_norm, dst->head_dim, scale);
    AccumArr(dly->k_norm, sly->k_norm, dst->head_dim, scale);
    AccumArr(dly->rms_ffn, sly->rms_ffn, dst->dim, scale);
    AccumArr(dly->w_gate, sly->w_gate, dst->mlp_hid * dst->dim, scale);
    AccumArr(dly->w_up, sly->w_up, dst->mlp_hid * dst->dim, scale);
    AccumArr(dly->w_down, sly->w_down, dst->dim * dst->mlp_hid, scale);
  }
}

U0 ElijahAccumTrainGrad(ElijahTrainModel *dst, ElijahTrainModel *src, F64 scale) {
  I64 i;
  AccumArr(dst->tok_emb, src->tok_emb, dst->vocab * dst->dim, scale);
  AccumArr(dst->rms_final, src->rms_final, dst->dim, scale);
  for (i = 0; i < dst->layers; i++) {
    AccumArr(dst->l[i].rms_att, src->l[i].rms_att, dst->dim, scale);
    AccumArr(dst->l[i].wq, src->l[i].wq, dst->dim * dst->dim, scale);
    AccumArr(dst->l[i].wk, src->l[i].wk, dst->kv_dim * dst->dim, scale);
    AccumArr(dst->l[i].wv, src->l[i].wv, dst->kv_dim * dst->dim, scale);
    AccumArr(dst->l[i].wo, src->l[i].wo, dst->dim * dst->dim, scale);
    AccumArr(dst->l[i].q_norm, src->l[i].q_norm, dst->head_dim, scale);
    AccumArr(dst->l[i].k_norm, src->l[i].k_norm, dst->head_dim, scale);
    AccumArr(dst->l[i].rms_ffn, src->l[i].rms_ffn, dst->dim, scale);
    AccumArr(dst->l[i].w_gate, src->l[i].w_gate, dst->mlp_hid * dst->dim, scale);
    AccumArr(dst->l[i].w_up, src->l[i].w_up, dst->mlp_hid * dst->dim, scale);
    AccumArr(dst->l[i].w_down, src->l[i].w_down, dst->dim * dst->mlp_hid, scale);
  }
}

U0 InitMat(F64 *w, I64 n, F64 std, U64 *rng) {
  I64 i;
  for (i = 0; i < n; i++) w[i] = RandNormal(rng) * std;
}

U0 ElijahInitTrainWeights(ElijahTrainModel *m, U64 seed) {
  U64 rng = seed;
  I64 i;
  F64 s_d = 1.0 / Sqrt(ToF64(m->dim));
  F64 s_res = s_d / Sqrt(2.0 * ToF64(m->layers));
  F64 s_m = 1.0 / Sqrt(ToF64(m->mlp_hid)) / Sqrt(2.0 * ToF64(m->layers));
  InitMat(m->tok_emb, m->vocab * m->dim, 0.02, &rng);
  for (i = 0; i < m->dim; i++) m->rms_final[i] = 1.0;
  for (i = 0; i < m->layers; i++) {
    I64 j;
    for (j = 0; j < m->dim; j++) {
      m->l[i].rms_att[j] = 1.0;
      m->l[i].rms_ffn[j] = 1.0;
    }
    for (j = 0; j < m->head_dim; j++) {
      m->l[i].q_norm[j] = 1.0;
      m->l[i].k_norm[j] = 1.0;
    }
    InitMat(m->l[i].wq, m->dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wk, m->kv_dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wv, m->kv_dim * m->dim, s_d, &rng);
    InitMat(m->l[i].wo, m->dim * m->dim, s_res, &rng);
    InitMat(m->l[i].w_gate, m->mlp_hid * m->dim, s_d, &rng);
    InitMat(m->l[i].w_up, m->mlp_hid * m->dim, s_d, &rng);
    InitMat(m->l[i].w_down, m->dim * m->mlp_hid, s_m, &rng);
  }
}

F64 ElijahTrainFwdBwd(ElijahTrainModel *m, ElijahTrainModel *grad, ElijahTrainAct *a, I32 *toks, I32 *tgts, I64 T, I64 train_mode, I64 zero_grad) {
  I64 D = m->dim, HD = m->head_dim, QH = m->q_heads, KVH = m->kv_heads;
  I64 G = QH / KVH, MH = m->mlp_hid, V = m->vocab;
  I64 l, t, h, s, i, kvh, tid;
  I32 tgt;
  F64 hd_r = Sqrt(ToF64(HD));
  F64 scale = 1.0 / hd_r;
  F64 d0, d1, d2, d3, dot, maxv, sum, e, invs, p, g, sig, silu, dsilu, ds;
  F64 loss, invT, ptgt, dot_p, d, dscore;
  F64 *probs, *qh, *kh, *oh, *vh, *lt, *dlt, *doh, *dqh, *dvh, *dkh, *dp, *demb, *dxt;
  ElijahTrainLayer *ly, *gly;

  for (t = 0; t < T; t++) {
    tid = toks[t];
    MemCpy(a->x + t * D, m->tok_emb + tid * D, D * sizeof(F64));
  }

  for (l = 0; l < m->layers; l++) {
    ly = &m->l[l];
    MemCpy(a->l_x[l], a->x, T * D * sizeof(F64));
    RmsNormFwd(a->l_xb_att[l], a->x, ly->rms_att, T, D);
    TrainLinearFwd(a->l_q_pre[l], a->l_xb_att[l], ly->wq, T, D, D);
    TrainLinearFwd(a->l_k_pre[l], a->l_xb_att[l], ly->wk, T, D, m->kv_dim);
    TrainLinearFwd(a->l_v[l], a->l_xb_att[l], ly->wv, T, D, m->kv_dim);

    RmsNormFwd(a->l_q[l], a->l_q_pre[l], ly->q_norm, T * QH, HD);
    RmsNormFwd(a->l_k[l], a->l_k_pre[l], ly->k_norm, T * KVH, HD);
    RopeApplySeq(a->l_q[l], m->rope_cos, m->rope_sin, T, QH, HD, 1);
    RopeApplySeq(a->l_k[l], m->rope_cos, m->rope_sin, T, KVH, HD, 1);

    for (h = 0; h < QH; h++) {
      kvh = h / G;
      probs = a->att;
      for (t = 0; t < T; t++) {
        qh = a->l_q[l] + (t * QH + h) * HD;
        maxv = -1000000000.0;
        for (s = 0; s <= t; s++) {
          kh = a->l_k[l] + (s * KVH + kvh) * HD;
          d0 = 0.0; d1 = 0.0; d2 = 0.0; d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += qh[i]     * kh[i];
            d1 += qh[i + 1] * kh[i + 1];
            d2 += qh[i + 2] * kh[i + 2];
            d3 += qh[i + 3] * kh[i + 3];
          }
          dot = (d0 + d1) + (d2 + d3);
          while (i < HD) { dot += qh[i] * kh[i]; i++; }
          dot *= scale;
          probs[s] = dot;
          if (dot > maxv) maxv = dot;
        }
        sum = 0.0;
        for (s = 0; s <= t; s++) {
          e = Exp(probs[s] - maxv);
          probs[s] = e;
          sum += e;
        }
        invs = 1.0 / sum;
        for (s = 0; s <= t; s++) probs[s] *= invs;

        oh = a->l_att_out[l] + (t * QH + h) * HD;
        ZeroF64(oh, HD);
        for (s = 0; s <= t; s++) {
          p = probs[s];
          vh = a->l_v[l] + (s * KVH + kvh) * HD;
          for (i = 0; i + 3 < HD; i += 4) {
            oh[i]     += p * vh[i];
            oh[i + 1] += p * vh[i + 1];
            oh[i + 2] += p * vh[i + 2];
            oh[i + 3] += p * vh[i + 3];
          }
          while (i < HD) { oh[i] += p * vh[i]; i++; }
        }
      }
    }

    TrainLinearFwd(a->xb2, a->l_att_out[l], ly->wo, T, D, D);
    for (i = 0; i < T * D; i++) a->x[i] += a->xb2[i];

    MemCpy(a->l_x_mid[l], a->x, T * D * sizeof(F64));
    RmsNormFwd(a->l_xb_ffn[l], a->x, ly->rms_ffn, T, D);
    TrainLinearFwd(a->l_gate[l], a->l_xb_ffn[l], ly->w_gate, T, D, MH);
    TrainLinearFwd(a->l_up[l], a->l_xb_ffn[l], ly->w_up, T, D, MH);
    for (i = 0; i < T * MH; i++) {
      g = a->l_gate[l][i];
      silu = g * Sigmoid(g);
      a->l_swiglu[l][i] = silu * a->l_up[l][i];
    }
    TrainLinearFwd(a->mlp_out, a->l_swiglu[l], ly->w_down, T, MH, D);
    for (i = 0; i < T * D; i++) a->x[i] += a->mlp_out[i];
  }

  MemCpy(a->final_in, a->x, T * D * sizeof(F64));
  RmsNormFwd(a->xb, a->final_in, m->rms_final, T, D);
  TrainLinearFwd(a->logits, a->xb, m->tok_emb, T, D, V);

  loss = 0.0;
  invT = 1.0 / ToF64(T);
  for (t = 0; t < T; t++) {
    lt = a->logits + t * V;
    dlt = a->dlogits + t * V;
    maxv = -1000000000.0;
    for (i = 0; i < V; i++) if (lt[i] > maxv) maxv = lt[i];
    sum = 0.0;
    for (i = 0; i < V; i++) {
      e = Exp(lt[i] - maxv);
      dlt[i] = e;
      sum += e;
    }
    invs = 1.0 / sum;
    tgt = tgts[t];
    ptgt = dlt[tgt] * invs;
    if (ptgt < 0.000000000001) ptgt = 0.000000000001;
    loss -= Ln(ptgt);
    if (train_mode) {
      for (i = 0; i < V; i++) dlt[i] = dlt[i] * invs * invT;
      dlt[tgt] -= invT;
    }
  }
  loss *= invT;
  if (!train_mode) return loss;

  if (zero_grad) ElijahZeroTrainModel(grad);
  ZeroF64(a->dx, T * D);
  ZeroF64(a->dxb, T * D);
  TrainLinearBwd(a->dxb, grad->tok_emb, a->dlogits, a->xb, m->tok_emb, T, D, V);
  RmsNormBwd(a->dx, grad->rms_final, a->dxb, a->final_in, m->rms_final, T, D);

  for (l = m->layers - 1; l >= 0; l--) {
    ly = &m->l[l];
    gly = &grad->l[l];

    ZeroF64(a->dswiglu, T * MH);
    TrainLinearBwd(a->dswiglu, gly->w_down, a->dx, a->l_swiglu[l], ly->w_down, T, MH, D);
    for (i = 0; i < T * MH; i++) {
      g = a->l_gate[l][i];
      sig = Sigmoid(g);
      silu = g * sig;
      dsilu = sig + g * sig * (1.0 - sig);
      ds = a->dswiglu[i];
      a->dup[i] = ds * silu;
      a->dgate[i] = ds * a->l_up[l][i] * dsilu;
    }
    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->w_gate, a->dgate, a->l_xb_ffn[l], ly->w_gate, T, D, MH);
    TrainLinearBwd(a->dxb, gly->w_up, a->dup, a->l_xb_ffn[l], ly->w_up, T, D, MH);
    RmsNormBwd(a->dx, gly->rms_ffn, a->dxb, a->l_x_mid[l], ly->rms_ffn, T, D);

    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->wo, a->dx, a->l_att_out[l], ly->wo, T, D, D);
    ZeroF64(a->dq, T * D);
    ZeroF64(a->dk, T * m->kv_dim);
    ZeroF64(a->dv, T * m->kv_dim);

    for (h = 0; h < QH; h++) {
      kvh = h / G;
      probs = a->att;
      for (t = 0; t < T; t++) {
        doh = a->dxb + (t * QH + h) * HD;
        qh = a->l_q[l] + (t * QH + h) * HD;
        dqh = a->dq + (t * QH + h) * HD;

        maxv = -1000000000.0;
        for (s = 0; s <= t; s++) {
          kh = a->l_k[l] + (s * KVH + kvh) * HD;
          d0 = 0.0; d1 = 0.0; d2 = 0.0; d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += qh[i]     * kh[i];
            d1 += qh[i + 1] * kh[i + 1];
            d2 += qh[i + 2] * kh[i + 2];
            d3 += qh[i + 3] * kh[i + 3];
          }
          dot = (d0 + d1) + (d2 + d3);
          while (i < HD) { dot += qh[i] * kh[i]; i++; }
          dot *= scale;
          probs[s] = dot;
          if (dot > maxv) maxv = dot;
        }
        sum = 0.0;
        for (s = 0; s <= t; s++) {
          e = Exp(probs[s] - maxv);
          probs[s] = e;
          sum += e;
        }
        invs = 1.0 / sum;
        for (s = 0; s <= t; s++) probs[s] *= invs;

        dp = a->dp;
        dot_p = 0.0;
        for (s = 0; s <= t; s++) {
          p = probs[s];
          vh = a->l_v[l] + (s * KVH + kvh) * HD;
          dvh = a->dv + (s * KVH + kvh) * HD;
          d0 = 0.0; d1 = 0.0; d2 = 0.0; d3 = 0.0;
          for (i = 0; i + 3 < HD; i += 4) {
            d0 += doh[i]     * vh[i];
            d1 += doh[i + 1] * vh[i + 1];
            d2 += doh[i + 2] * vh[i + 2];
            d3 += doh[i + 3] * vh[i + 3];
            dvh[i]     += p * doh[i];
            dvh[i + 1] += p * doh[i + 1];
            dvh[i + 2] += p * doh[i + 2];
            dvh[i + 3] += p * doh[i + 3];
          }
          d = (d0 + d1) + (d2 + d3);
          while (i < HD) { d += doh[i] * vh[i]; dvh[i] += p * doh[i]; i++; }
          dp[s] = d;
          dot_p += p * d;
        }
        for (s = 0; s <= t; s++) {
          dscore = probs[s] * (dp[s] - dot_p) * scale;
          kh = a->l_k[l] + (s * KVH + kvh) * HD;
          dkh = a->dk + (s * KVH + kvh) * HD;
          for (i = 0; i + 3 < HD; i += 4) {
            dqh[i]     += dscore * kh[i];
            dqh[i + 1] += dscore * kh[i + 1];
            dqh[i + 2] += dscore * kh[i + 2];
            dqh[i + 3] += dscore * kh[i + 3];
            dkh[i]     += dscore * qh[i];
            dkh[i + 1] += dscore * qh[i + 1];
            dkh[i + 2] += dscore * qh[i + 2];
            dkh[i + 3] += dscore * qh[i + 3];
          }
          while (i < HD) {
            dqh[i] += dscore * kh[i];
            dkh[i] += dscore * qh[i];
            i++;
          }
        }
      }
    }

    RopeApplySeq(a->dq, m->rope_cos, m->rope_sin, T, QH, HD, -1);
    RopeApplySeq(a->dk, m->rope_cos, m->rope_sin, T, KVH, HD, -1);

    ZeroF64(a->xb, T * D);
    ZeroF64(a->xb2, T * m->kv_dim);
    RmsNormBwd(a->xb, gly->q_norm, a->dq, a->l_q_pre[l], ly->q_norm, T * QH, HD);
    RmsNormBwd(a->xb2, gly->k_norm, a->dk, a->l_k_pre[l], ly->k_norm, T * KVH, HD);

    ZeroF64(a->dxb, T * D);
    TrainLinearBwd(a->dxb, gly->wq, a->xb, a->l_xb_att[l], ly->wq, T, D, D);
    TrainLinearBwd(a->dxb, gly->wk, a->xb2, a->l_xb_att[l], ly->wk, T, D, m->kv_dim);
    TrainLinearBwd(a->dxb, gly->wv, a->dv, a->l_xb_att[l], ly->wv, T, D, m->kv_dim);
    RmsNormBwd(a->dx, gly->rms_att, a->dxb, a->l_x[l], ly->rms_att, T, D);
  }

  for (t = 0; t < T; t++) {
    tid = toks[t];
    demb = grad->tok_emb + tid * D;
    dxt = a->dx + t * D;
    for (i = 0; i < D; i++) demb[i] += dxt[i];
  }
  return loss;
}

I64 ElijahSaveTrainModel(ElijahTrainModel *m, U8 *path) {
  I64 per_layer = m->dim + m->dim * m->dim + m->kv_dim * m->dim + m->kv_dim * m->dim + m->dim * m->dim +
                  m->head_dim + m->head_dim + m->dim + m->mlp_hid * m->dim + m->mlp_hid * m->dim + m->dim * m->mlp_hid;
  I64 sz = 7 * sizeof(I64) + (m->vocab * m->dim + m->dim + m->layers * per_layer) * sizeof(F64);
  U8 *buf = MAlloc(sz);
  U8 *p = buf;
  I64 magic = 0x484A494C45;
  I64 i, n;
  MemCpy(p, &magic, sizeof(I64));     p += sizeof(I64);
  MemCpy(p, &m->vocab, sizeof(I64));  p += sizeof(I64);
  MemCpy(p, &m->layers, sizeof(I64)); p += sizeof(I64);
  MemCpy(p, &m->dim, sizeof(I64));    p += sizeof(I64);
  MemCpy(p, &m->q_heads, sizeof(I64)); p += sizeof(I64);
  MemCpy(p, &m->kv_heads, sizeof(I64)); p += sizeof(I64);
  MemCpy(p, &m->mlp_hid, sizeof(I64)); p += sizeof(I64);

  n = m->vocab * m->dim * sizeof(F64); MemCpy(p, m->tok_emb, n); p += n;
  n = m->dim * sizeof(F64);            MemCpy(p, m->rms_final, n); p += n;
  for (i = 0; i < m->layers; i++) {
    n = m->dim * sizeof(F64);          MemCpy(p, m->l[i].rms_att, n); p += n;
    n = m->dim * m->dim * sizeof(F64); MemCpy(p, m->l[i].wq, n);      p += n;
    n = m->kv_dim * m->dim * sizeof(F64); MemCpy(p, m->l[i].wk, n);   p += n;
    n = m->kv_dim * m->dim * sizeof(F64); MemCpy(p, m->l[i].wv, n);   p += n;
    n = m->dim * m->dim * sizeof(F64); MemCpy(p, m->l[i].wo, n);      p += n;
    n = m->head_dim * sizeof(F64);     MemCpy(p, m->l[i].q_norm, n);  p += n;
    n = m->head_dim * sizeof(F64);     MemCpy(p, m->l[i].k_norm, n);  p += n;
    n = m->dim * sizeof(F64);          MemCpy(p, m->l[i].rms_ffn, n); p += n;
    n = m->mlp_hid * m->dim * sizeof(F64); MemCpy(p, m->l[i].w_gate, n); p += n;
    n = m->mlp_hid * m->dim * sizeof(F64); MemCpy(p, m->l[i].w_up, n);   p += n;
    n = m->dim * m->mlp_hid * sizeof(F64); MemCpy(p, m->l[i].w_down, n); p += n;
  }
  FileWrite(path, buf, sz);
  Free(buf);
  return 0;
}

I64 ElijahLoadTrainModel(ElijahTrainModel *m, U8 *path, I64 seq_len) {
  I64 sz = 0, i, n;
  I64 magic = 0, v = 0, ly = 0, d = 0, qh = 0, kvh = 0, mh = 0;
  U8 *buf = FileRead(path, &sz);
  U8 *p;
  if (!buf) return -1;
  p = buf;
  MemCpy(&magic, p, sizeof(I64)); p += sizeof(I64);
  MemCpy(&v, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&ly, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&d, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&qh, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&kvh, p, sizeof(I64));   p += sizeof(I64);
  MemCpy(&mh, p, sizeof(I64));    p += sizeof(I64);
  if (magic != 0x484A494C45) {
    Free(buf);
    return -1;
  }
  ElijahAllocTrainModel(m, seq_len);
  n = m->vocab * m->dim * sizeof(F64); MemCpy(m->tok_emb, p, n); p += n;

  I64 per_layer = m->dim + m->dim * m->dim + m->kv_dim * m->dim + m->kv_dim * m->dim + m->dim * m->dim +
                  m->head_dim + m->head_dim + m->dim + m->mlp_hid * m->dim + m->mlp_hid * m->dim + m->dim * m->mlp_hid;
  I64 expected_base = 7 * sizeof(I64) + (v * d + d + ly * per_layer) * sizeof(F64);
  if (sz >= expected_base + (m->dim * 64 + 1) * sizeof(F64)) {
    p += (m->dim * 64 + 1) * sizeof(F64);
  }

  n = m->dim * sizeof(F64); MemCpy(m->rms_final, p, n); p += n;
  for (i = 0; i < m->layers; i++) {
    n = m->dim * sizeof(F64);              MemCpy(m->l[i].rms_att, p, n); p += n;
    n = m->dim * m->dim * sizeof(F64);     MemCpy(m->l[i].wq, p, n);      p += n;
    n = m->kv_dim * m->dim * sizeof(F64);  MemCpy(m->l[i].wk, p, n);      p += n;
    n = m->kv_dim * m->dim * sizeof(F64);  MemCpy(m->l[i].wv, p, n);      p += n;
    n = m->dim * m->dim * sizeof(F64);     MemCpy(m->l[i].wo, p, n);      p += n;
    n = m->head_dim * sizeof(F64);         MemCpy(m->l[i].q_norm, p, n);  p += n;
    n = m->head_dim * sizeof(F64);         MemCpy(m->l[i].k_norm, p, n);  p += n;
    n = m->dim * sizeof(F64);              MemCpy(m->l[i].rms_ffn, p, n); p += n;
    n = m->mlp_hid * m->dim * sizeof(F64); MemCpy(m->l[i].w_gate, p, n);  p += n;
    n = m->mlp_hid * m->dim * sizeof(F64); MemCpy(m->l[i].w_up, p, n);    p += n;
    n = m->dim * m->mlp_hid * sizeof(F64); MemCpy(m->l[i].w_down, p, n);  p += n;
  }
  Free(buf);
  return 0;
}

#endif
