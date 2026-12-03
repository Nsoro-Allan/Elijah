U0 ElijahStepReferenceKV(ElijahModel *m, ElijahAct *a, I32 tok, I64 pos) {
  I64 D = m->dim, HD = m->head_dim, QH = m->q_heads, KVH = m->kv_heads;
  I64 G = QH / KVH, MH = m->mlp_hid, V = m->vocab;
  I64 l, h, s, i, kvh;
  F64 scale = 1.0 / Sqrt(ToF64(HD));
  ElijahLayer *ly;
  F64 *k_pos, *v_pos, *qh, *kh, *vh, *oh, *probs;
  F64 dot, maxv, sum, e, invs, p, g, z, sig, sx;

  MemCpy(a->x, m->tok_emb + tok * D, D * sizeof(F64));

  for (l = 0; l < m->layers; l++) {
    ly = &m->l[l];
    RmsNormFwd(a->xb, a->x, ly->rms_att, 1, D);
    sx = LinearQuantInput(a->xb, D);
    LinearPreparedQ(a->q, sx, ly->q_wq, D, D);
    k_pos = a->l_k[l] + pos * m->kv_dim;
    v_pos = a->l_v[l] + pos * m->kv_dim;
    LinearPreparedQ(a->xb2, sx, ly->q_wk, D, m->kv_dim);
    LinearPreparedQ(v_pos, sx, ly->q_wv, D, m->kv_dim);

    RmsNormFwd(a->q, a->q, ly->q_norm, QH, HD);
    RmsNormFwd(k_pos, a->xb2, ly->k_norm, KVH, HD);
    RopeApplyPos(a->q, m->rope_cos, m->rope_sin, pos, QH, HD);
    RopeApplyPos(k_pos, m->rope_cos, m->rope_sin, pos, KVH, HD);

    probs = a->att;
    for (h = 0; h < QH; h++) {
      kvh = h / G;
      qh = a->q + h * HD;
      maxv = -1000000000.0;
      for (s = 0; s <= pos; s++) {
        kh = a->l_k[l] + (s * KVH + kvh) * HD;
        dot = 0.0;
        for (i = 0; i < HD; i += 4) {
          dot += qh[i] * kh[i] + qh[i + 1] * kh[i + 1] + qh[i + 2] * kh[i + 2] + qh[i + 3] * kh[i + 3];
        }
        dot *= scale;
        probs[s] = dot;
        if (dot > maxv) maxv = dot;
      }
      sum = 0.0;
      for (s = 0; s <= pos; s++) {
        e = Exp(probs[s] - maxv);
        probs[s] = e;
        sum += e;
      }
      invs = 1.0 / sum;
      oh = a->att_out + h * HD;
      ZeroF64(oh, HD);
      for (s = 0; s <= pos; s++) {
        p = probs[s] * invs;
        vh = a->l_v[l] + (s * KVH + kvh) * HD;
        for (i = 0; i < HD; i += 4) {
          oh[i]     += p * vh[i];
          oh[i + 1] += p * vh[i + 1];
          oh[i + 2] += p * vh[i + 2];
          oh[i + 3] += p * vh[i + 3];
        }
      }
    }

    LinearFwd1Q(a->xb2, a->att_out, ly->q_wo, D, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->xb2[i];
      a->x[i + 1] += a->xb2[i + 1];
      a->x[i + 2] += a->xb2[i + 2];
      a->x[i + 3] += a->xb2[i + 3];
    }

    RmsNormFwd(a->xb, a->x, ly->rms_ffn, 1, D);
    sx = LinearQuantInput(a->xb, D);
    LinearPreparedQ(a->gate, sx, ly->q_gate, D, MH);
    LinearPreparedQ(a->up, sx, ly->q_up, D, MH);
    for (i = 0; i < MH; i++) {
      g = a->gate[i];
      if (g >= 0.0) {
        z = Exp(-g);
        sig = 1.0 / (1.0 + z);
      } else {
        z = Exp(g);
        sig = z / (1.0 + z);
      }
      a->swiglu[i] = g * sig * a->up[i];
    }
    LinearFwd1Q(a->mlp_out, a->swiglu, ly->q_down, MH, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->mlp_out[i];
      a->x[i + 1] += a->mlp_out[i + 1];
      a->x[i + 2] += a->mlp_out[i + 2];
      a->x[i + 3] += a->mlp_out[i + 3];
    }
  }

  RmsNormFwd(a->xb, a->x, m->rms_final, 1, D);
  LinearFwd1Q(a->logits, a->xb, m->q_emb, D, V);
}
