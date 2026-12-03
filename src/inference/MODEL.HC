#ifndef ELIJAH_MODEL_HC
#define ELIJAH_MODEL_HC

#include "HOLYQUANT.HC"

ElijahAct *ElijahAllocInfer(ElijahModel *m, I64 max_seq,Bool fast_kv=FALSE) {
  ElijahAct *a = CAlloc(sizeof(ElijahAct));
  I64 i;
  a->fast_kv=fast_kv;
  a->seq = max_seq;
  a->x = AllocF64(m->dim);
  a->xb = AllocF64(m->dim);
  a->xb2 = AllocF64(m->dim);
  a->q = AllocF64(m->dim);
  if (fast_kv) a->att=AllocF64(max_seq*m->q_heads);
  else a->att=AllocF64(max_seq);
  a->att_out = AllocF64(m->dim);
  a->gate = AllocF64(m->mlp_hid);
  a->up = AllocF64(m->mlp_hid);
  a->swiglu = AllocF64(m->mlp_hid);
  a->mlp_out = AllocF64(m->dim);
  a->logits = AllocF64(m->vocab);
  if (fast_kv) {
    a->hq_key=AllocF64(m->kv_dim);
    a->hq_val=AllocF64(m->kv_dim);
    a->hq_input=CAlloc(max_seq*m->q_heads*sizeof(I16));
    a->hq_dot=CAlloc(max_seq*m->q_heads*sizeof(I32));
    for (i=0;i<m->layers;i++) {
      a->hq_k[i]=CAlloc(max_seq*m->kv_dim);
      a->hq_v[i]=CAlloc(max_seq*m->kv_dim);
      a->hq_ks[i]=AllocF64(max_seq*m->kv_heads);
      a->hq_vs[i]=AllocF64(max_seq*m->kv_heads);
    }
  } else {
    for (i=0;i<m->layers;i++) {
      a->l_k[i]=AllocF64(max_seq*m->kv_dim);
      a->l_v[i]=AllocF64(max_seq*m->kv_dim);
    }
  }
  return a;
}

U0 ElijahFreeInfer(ElijahAct *a, I64 layers) {
  I64 i;
  if (!a) return;
  Free(a->x); Free(a->xb); Free(a->xb2); Free(a->q);
  Free(a->att); Free(a->att_out);
  Free(a->gate); Free(a->up); Free(a->swiglu);
  Free(a->mlp_out); Free(a->logits);
  for (i = 0; i < layers; i++) {
    Free(a->l_k[i]); Free(a->l_v[i]);
    Free(a->hq_k[i]); Free(a->hq_v[i]);
    Free(a->hq_ks[i]); Free(a->hq_vs[i]);
  }
  Free(a->hq_key); Free(a->hq_val);
  Free(a->hq_input); Free(a->hq_dot);
  Free(a);
}

U0 ElijahFreeModel(ElijahModel *m) {
  I64 i;
  if (!m) return;
  Free(m->tok_emb);
  Free(m->rms_final);
  Free(m->rope_cos);
  Free(m->rope_sin);
  FreeQMat(m->q_emb);
  for (i = 0; i < m->layers; i++) {
    Free(m->l[i].rms_att);
    Free(m->l[i].q_norm);
    Free(m->l[i].k_norm);
    Free(m->l[i].rms_ffn);
    FreeQMat(m->l[i].q_wq);
    FreeQMat(m->l[i].q_wk);
    FreeQMat(m->l[i].q_wv);
    FreeQMat(m->l[i].q_wo);
    FreeQMat(m->l[i].q_gate);
    FreeQMat(m->l[i].q_up);
    FreeQMat(m->l[i].q_down);
  }
}

I64 ElijahLoad(ElijahModel *m, U8 *path) {
  I64 sz = 0, i, n;
  I64 magic = 0, v = 0, ly = 0, d = 0, qh = 0, kvh = 0, mh = 0;
  U8 *buf = FileRead(path, &sz);
  U8 *p;
  F64 *tmp;
  if (!buf) return -1;
  if (sz<7*sizeof(I64)) { Free(buf); return -1; }
  p = buf;
  MemCpy(&magic, p, sizeof(I64)); p += sizeof(I64);
  MemCpy(&v, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&ly, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&d, p, sizeof(I64));     p += sizeof(I64);
  MemCpy(&qh, p, sizeof(I64));    p += sizeof(I64);
  MemCpy(&kvh, p, sizeof(I64));   p += sizeof(I64);
  MemCpy(&mh, p, sizeof(I64));    p += sizeof(I64);
  if (magic != 0x484A494C45 || v!=ELIJAH_VOCAB || ly!=ELIJAH_LAYERS ||
      d!=ELIJAH_DIM || qh!=ELIJAH_Q_HEADS || kvh!=ELIJAH_KV_HEADS || mh!=ELIJAH_MLP_HID) {
    Free(buf);
    return -1;
  }

  m->vocab = v; m->layers = ly; m->dim = d;
  m->q_heads = qh; m->kv_heads = kvh;
  m->head_dim = d / qh;
  m->kv_dim = kvh * m->head_dim;
  m->mlp_hid = mh;
  m->seq = ELIJAH_SEQ;

  // skip old engram table if present in checkpoint
  I64 kvd = m->kv_dim, hd = m->head_dim, mh_sz = m->mlp_hid;
  I64 per_layer = d + d * d + kvd * d + kvd * d + d * d + hd + hd + d + mh_sz * d + mh_sz * d + d * mh_sz;
  I64 expected_base = 7 * sizeof(I64) + (v * d + d + ly * per_layer) * sizeof(F64);
  I64 legacy_bytes=(d*64+1)*sizeof(F64);
  if (sz!=expected_base && sz!=expected_base+legacy_bytes) {
    Free(buf);
    return -1;
  }

  m->tok_emb = AllocF64(m->vocab * m->dim);
  n = m->vocab * m->dim * sizeof(F64); MemCpy(m->tok_emb, p, n); p += n;
  m->q_emb = QuantizeMat(m->tok_emb, m->vocab * m->dim);

  if (sz!=expected_base) p+=legacy_bytes;

  m->rms_final = AllocF64(m->dim);
  n = m->dim * sizeof(F64); MemCpy(m->rms_final, p, n); p += n;

  m->rope_cos = AllocF64(m->seq * (m->head_dim / 2));
  m->rope_sin = AllocF64(m->seq * (m->head_dim / 2));
  RopeInit(m->rope_cos, m->rope_sin, m->seq, m->head_dim, ELIJAH_ROPE_THETA, ELIJAH_ORIG_SEQ);

  tmp = AllocF64(m->mlp_hid * m->dim);
  for (i = 0; i < m->layers; i++) {
    m->l[i].rms_att = AllocF64(m->dim);
    m->l[i].q_norm  = AllocF64(m->head_dim);
    m->l[i].k_norm  = AllocF64(m->head_dim);
    m->l[i].rms_ffn = AllocF64(m->dim);

    n = m->dim * sizeof(F64);       MemCpy(m->l[i].rms_att, p, n); p += n;
    n = m->dim * m->dim;            MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wq = QuantizeMat(tmp, n);
    n = m->kv_dim * m->dim;         MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wk = QuantizeMat(tmp, n);
    n = m->kv_dim * m->dim;         MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wv = QuantizeMat(tmp, n);
    n = m->dim * m->dim;            MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_wo = QuantizeMat(tmp, n);
    n = m->head_dim * sizeof(F64);  MemCpy(m->l[i].q_norm, p, n);  p += n;
    n = m->head_dim * sizeof(F64);  MemCpy(m->l[i].k_norm, p, n);  p += n;
    n = m->dim * sizeof(F64);       MemCpy(m->l[i].rms_ffn, p, n); p += n;
    n = m->mlp_hid * m->dim;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_gate = QuantizeMat(tmp, n);
    n = m->mlp_hid * m->dim;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_up   = QuantizeMat(tmp, n);
    n = m->dim * m->mlp_hid;        MemCpy(tmp, p, n * sizeof(F64)); p += n * sizeof(F64); m->l[i].q_down = QuantizeMat(tmp, n);
  }
  Free(tmp);
  Free(buf);
  return 0;
}


ElijahAct *g_ffn_act;
ElijahLayer *g_ffn_layer;
F64 g_ffn_sx;
I64 g_ffn_width,g_ffn_hidden;

U0 ElijahFFNWorker(I64 cid,I64 cpu_level) {
  I64 n=g_lin_ncores,width=g_ffn_width,hidden=g_ffn_hidden;
  I64 lo=cid*hidden/n,hi=(cid+1)*hidden/n,i;
  ElijahAct *a=g_ffn_act;
  QMat *gate=g_ffn_layer->q_gate,*up=g_ffn_layer->q_up;
  I32 *gd=g_lin_dots+lo,*ud=g_lin_dots+hidden+lo;
  F64 gs=g_ffn_sx*gate->scale,us=g_ffn_sx*up->scale;
  F64 g,u,z,sig;
  Bool ok=FALSE;
  if (cpu_level>=ELIJAH_SSE2 &&
      ElijahDotsSSE2(gd,g_xq16,gate->q+lo*width,width,hi-lo) &&
      ElijahDotsSSE2(ud,g_xq16,up->q+lo*width,width,hi-lo)) ok=TRUE;
  if (ok && hi>lo && !((hi-lo)&3) && HQGlu(a->swiglu+lo,gd,ud,hi-lo,gs,us)) return;
  if (!ok) {
    LinearRangeQ(a->gate,g_xq,gate->q,gs,width,lo,hi);
    LinearRangeQ(a->up,g_xq,up->q,us,width,lo,hi);
  }
  for (i=lo;i<hi;i++) {
    if (ok) {
      g=ToF64(*gd++)*gs;
      u=ToF64(*ud++)*us;
    } else {
      g=a->gate[i];
      u=a->up[i];
    }
    if (g>=0.0) {
      z=HQExpNeg(-g);
      sig=1.0/(1.0+z);
    } else {
      z=HQExpNeg(g);
      sig=z/(1.0+z);
    }
    a->swiglu[i]=g*sig*u;
  }
}

Bool ElijahFFNTry(ElijahAct *a,ElijahLayer *ly,F64 sx,I64 width,I64 hidden) {
  I64 c;
  if (g_lin_simd!=ELIJAH_SSE2 || LinearPickBackend(width,g_lin_simd)!=ELIJAH_SSE2 ||
      g_lin_ncores<2 || hidden<g_lin_ncores*16 || 2*hidden>ELIJAH_VOCAB) return FALSE;
  g_ffn_act=a;
  g_ffn_layer=ly;
  g_ffn_sx=sx;
  g_ffn_width=width;
  g_ffn_hidden=hidden;
  g_lin_aux=&ElijahFFNWorker;
  for (c=1;c<g_lin_ncores;c++) g_lin_go[c*ELIJAH_GO_STRIDE]=1;
  ElijahFFNWorker(0,g_lin_simd_max);
  for (c=1;c<g_lin_ncores;c++) while (g_lin_go[c*ELIJAH_GO_STRIDE]) PAUSE;
  g_lin_aux=NULL;
  return TRUE;
}

F64 HQNormQuant(F64 *tmp,F64 *x,F64 *w,I64 n) {
  F64 sc;
  if (g_lin_simd>=ELIJAH_SSE2 && n>0 && n<=1024 && !(n&3) && HQQuant(x,w,n,g_xq16,g_xq,&sc)) return sc;
  RmsNormFwd(tmp,x,w,1,n);
  return LinearQuantInput(tmp,n);
}

#include "REFKV.HC"

U0 ElijahStepKV(ElijahModel *m, ElijahAct *a, I32 tok, I64 pos) {
  I64 D = m->dim, HD = m->head_dim, QH = m->q_heads, KVH = m->kv_heads;
  I64 MH = m->mlp_hid, V = m->vocab;
  I64 l, i;
  F64 scale = 1.0 / Sqrt(ToF64(HD));
  ElijahLayer *ly;
  LinearJob jobs[3];
  F64 *k_pos, *v_pos;
  F64 g, z, sig, sx;

  if (!a->fast_kv) {
    ElijahStepReferenceKV(m,a,tok,pos);
    return;
  }
  MemCpy(a->x, m->tok_emb + tok * D, D * sizeof(F64));

  for (l = 0; l < m->layers; l++) {
    ly = &m->l[l];
    sx=HQNormQuant(a->xb,a->x,ly->rms_att,D);
    k_pos = a->hq_key;
    v_pos = a->hq_val;
    jobs[0].y=a->q; jobs[0].mat=ly->q_wq; jobs[0].rows=D;
    jobs[1].y=a->xb2; jobs[1].mat=ly->q_wk; jobs[1].rows=m->kv_dim;
    jobs[2].y=v_pos; jobs[2].mat=ly->q_wv; jobs[2].rows=m->kv_dim;
    LinearGroupQ(jobs,3,sx,D);

    if (HD!=32 || g_lin_simd<ELIJAH_SSE2 ||
        !HQRot(a->q,a->q,ly->q_norm,m->rope_cos+pos*16,m->rope_sin+pos*16,QH)) {
      RmsNormFwd(a->q,a->q,ly->q_norm,QH,HD);
      RopeApplyPos(a->q,m->rope_cos,m->rope_sin,pos,QH,HD);
    }
    if (HD!=32 || g_lin_simd<ELIJAH_SSE2 ||
        !HQRot(k_pos,a->xb2,ly->k_norm,m->rope_cos+pos*16,m->rope_sin+pos*16,KVH)) {
      RmsNormFwd(k_pos,a->xb2,ly->k_norm,KVH,HD);
      RopeApplyPos(k_pos,m->rope_cos,m->rope_sin,pos,KVH,HD);
    }
    HQStore(m,a,l,pos,k_pos,v_pos);
    HQAttend(m,a,l,pos,scale);

    LinearFwd1Q(a->xb2, a->att_out, ly->q_wo, D, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->xb2[i];
      a->x[i + 1] += a->xb2[i + 1];
      a->x[i + 2] += a->xb2[i + 2];
      a->x[i + 3] += a->xb2[i + 3];
    }

    sx=HQNormQuant(a->xb,a->x,ly->rms_ffn,D);
    if (!ElijahFFNTry(a,ly,sx,D,MH)) {
      jobs[0].y=a->gate; jobs[0].mat=ly->q_gate; jobs[0].rows=MH;
      jobs[1].y=a->up; jobs[1].mat=ly->q_up; jobs[1].rows=MH;
      LinearGroupQ(jobs,2,sx,D);
      for (i = 0; i < MH; i++) {
        g = a->gate[i];
        if (g >= 0.0) {
          z = HQExpNeg(-g);
          sig = 1.0 / (1.0 + z);
        } else {
          z = HQExpNeg(g);
          sig = z / (1.0 + z);
        }
        a->swiglu[i] = g * sig * a->up[i];
      }
    }
    LinearFwd1Q(a->mlp_out, a->swiglu, ly->q_down, MH, D);
    for (i = 0; i < D; i += 4) {
      a->x[i]     += a->mlp_out[i];
      a->x[i + 1] += a->mlp_out[i + 1];
      a->x[i + 2] += a->mlp_out[i + 2];
      a->x[i + 3] += a->mlp_out[i + 3];
    }
  }

  sx=HQNormQuant(a->xb,a->x,m->rms_final,D);
  LinearPreparedQ(a->logits,sx,m->q_emb,D,V);
}


#include "SAMPLE.HC"

#endif
