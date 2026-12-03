F64 g_samp_probs[ELIJAH_VOCAB];
I32 g_samp_idx[ELIJAH_VOCAB];
U8  g_samp_seen[ELIJAH_VOCAB];

I32 g_samp_tree[ELIJAH_VOCAB*2];

I32 ElijahPickSlot(I32 l,I32 r) {
  if (l<0) return r;
  if (r<0) return l;
  if (g_samp_probs[g_samp_idx[r]]>g_samp_probs[g_samp_idx[l]]) return r;
  return l;
}

U0 ElijahSamplerRefresh(I64 slot,I32 live) {
  I64 n=ELIJAH_VOCAB+slot;
  g_samp_tree[n]=live;
  while (n>1) {
    n>>=1;
    g_samp_tree[n]=ElijahPickSlot(g_samp_tree[n*2],g_samp_tree[n*2+1]);
  }
}

U0 ElijahTopKTree(I64 vocab,I64 k) {
  I64 i,j;
  I32 tmp;
  for (i=0;i<ELIJAH_VOCAB;i++) {
    g_samp_tree[ELIJAH_VOCAB+i]=-1;
    if (i<vocab) g_samp_tree[ELIJAH_VOCAB+i]=i;
  }
  for (i=ELIJAH_VOCAB-1;i>0;i--)
    g_samp_tree[i]=ElijahPickSlot(g_samp_tree[i*2],g_samp_tree[i*2+1]);
  for (i=0;i<k;i++) {
    j=g_samp_tree[1];
    tmp=g_samp_idx[i];
    g_samp_idx[i]=g_samp_idx[j];
    g_samp_idx[j]=tmp;
    ElijahSamplerRefresh(i,-1);
    if (j!=i) ElijahSamplerRefresh(j,j);
  }
}

Bool g_use_god_bits=TRUE;

F64 ElijahDraw(U64 *rng) {
  if (!g_use_god_bits) return RandUniform(rng);
  GodBitsIns(24,GetTSC()>>4);
  return ToF64(GodBits(24))/16777216.0;
}

I32 ElijahSampleLogits(ElijahModel *m, ElijahAct *a, F64 temp, I64 top_k, F64 top_p, F64 rep_pen, I32 *hist, I64 hist_n, U64 *rng) {
  F64 *logits = a->logits;
  I64 V = m->vocab, i, j, k, keep, best_j;
  I32 best, tmp, tid;
  F64 best_v, maxv, sum, sub_sum, cum, w, v, r, cdf;

  MemSet(g_samp_seen, 0, V);
  if (rep_pen > 1.0 && hist && hist_n > 0) {
    for (i = 0; i < hist_n; i++) {
      tid = hist[i];
      if (tid >= 0 && tid < V) g_samp_seen[tid] = 1;
    }
  }

  if (temp>0.0 && top_k>0 && top_k<=32 && top_k<=V) {
    k=top_k;
    keep=0;
    best_v=-1.0e300;
    for (i=0;i<V;i++) {
      v=logits[i];
      if (g_samp_seen[i]) {
        if (v>0.0) v/=rep_pen;
        else v*=rep_pen;
      }
      if (keep<k || v>best_v) {
        j=keep;
        if (j==k) j--;
        else keep++;
        while (j>0 && v>g_samp_probs[g_samp_idx[j-1]]) {
          g_samp_idx[j]=g_samp_idx[j-1];
          j--;
        }
        g_samp_idx[j]=i;
        g_samp_probs[i]=v;
        best_v=g_samp_probs[g_samp_idx[keep-1]];
      }
    }
  } else {
  for (i = 0; i < V; i++) {
    v = logits[i];
    if (g_samp_seen[i] && rep_pen > 1.0) {
      if (v > 0.0) v = v / rep_pen;
      else v = v * rep_pen;
    }
    g_samp_probs[i] = v;
    g_samp_idx[i] = i;
  }

  if (temp <= 0.0) {
    best = 0;
    best_v = g_samp_probs[0];
    for (i = 1; i < V; i++) {
      if (g_samp_probs[i] > best_v) {
        best_v = g_samp_probs[i];
        best = i;
      }
    }
    return best;
  }

  k = top_k;
  if (k <= 0 || k > V) k = V;
  if (k>=4 && V<=ELIJAH_VOCAB) ElijahTopKTree(V,k);
  else {
    for (i = 0; i < k; i++) {
      best_j = i;
      for (j = i + 1; j < V; j++) {
        if (g_samp_probs[g_samp_idx[j]] > g_samp_probs[g_samp_idx[best_j]]) best_j = j;
      }
      tmp = g_samp_idx[i];
      g_samp_idx[i] = g_samp_idx[best_j];
      g_samp_idx[best_j] = tmp;
    }
  }

  }
  for (i = 0; i < k; i++) g_samp_probs[g_samp_idx[i]] /= temp;

  maxv = g_samp_probs[g_samp_idx[0]];
  sum = 0.0;
  for (i = 0; i < k; i++) {
    g_samp_probs[g_samp_idx[i]] = Exp(g_samp_probs[g_samp_idx[i]] - maxv);
    sum += g_samp_probs[g_samp_idx[i]];
  }

  keep = k;
  sub_sum = sum;
  if (top_p > 0.0 && top_p < 1.0) {
    cum = 0.0;
    sub_sum = 0.0;
    keep = 0;
    for (i = 0; i < k; i++) {
      w = g_samp_probs[g_samp_idx[i]];
      cum += w / sum;
      sub_sum += w;
      keep++;
      if (cum >= top_p) break;
    }
    if (keep < 1) {
      keep = 1;
      sub_sum = g_samp_probs[g_samp_idx[0]];
    }
  }

  r = ElijahDraw(rng) * sub_sum;
  cdf = 0.0;
  for (i = 0; i < keep; i++) {
    cdf += g_samp_probs[g_samp_idx[i]];
    if (r <= cdf) return g_samp_idx[i];
  }
  return g_samp_idx[0];
}
