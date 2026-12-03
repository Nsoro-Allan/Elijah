#ifndef ELIJAH_BPE_HC
#define ELIJAH_BPE_HC

U0 BpeInitBase(BpeTok *tok) {
  I64 i;
  U8 *s;
  tok->vocab_size = 256;
  tok->num_merges = 0;
  for (i = 0; i < 256; i++) {
    s = MAlloc(2);
    s[0] = i;
    s[1] = 0;
    tok->tok_str[i] = s;
    tok->tok_len[i] = 1;
  }
}

U0 BpeFree(BpeTok *tok) {
  I64 i;
  for (i = 0; i < tok->vocab_size; i++) {
    if (tok->tok_str[i]) {
      Free(tok->tok_str[i]);
      tok->tok_str[i] = NULL;
    }
  }
}

U0 BpeTrain(BpeTok *tok, U8 *text, I64 len, I64 target_vocab) {
  I64 sample_len = len;
  I32 *ids, *counts;
  I64 i, n, v, key, a, b, base, m_idx, l1, l2, write_i, id0, id1;
  I32 best_cnt, best_l, best_r, c, new_id;
  U8 *ns;
  if (sample_len > 65536) sample_len = 65536;
  ids = MAlloc(sample_len * sizeof(I32));
  counts = MAlloc(1024 * 1024 * sizeof(I32));
  n = sample_len;
  BpeInitBase(tok);
  for (i = 0; i < n; i++) ids[i] = text[i];
  while (tok->vocab_size < target_vocab && n > 1) {
    v = tok->vocab_size;
    MemSet(counts, 0, v * 1024 * sizeof(I32));
    for (i = 0; i < n - 1; i++) {
      id0 = ids[i];
      id1 = ids[i + 1];
      key = id0 * 1024 + id1;
      counts[key]++;
    }
    best_cnt = 1;
    best_l = -1;
    best_r = -1;
    for (a = 0; a < v; a++) {
      base = a * 1024;
      for (b = 0; b < v; b++) {
        c = counts[base + b];
        if (c > best_cnt) {
          best_cnt = c;
          best_l = a;
          best_r = b;
        }
      }
    }
    if (best_l < 0) break;
    new_id = tok->vocab_size;
    m_idx = tok->num_merges;
    tok->merges[m_idx].left = best_l;
    tok->merges[m_idx].right = best_r;
    tok->merges[m_idx].id = new_id;
    tok->num_merges++;
    l1 = tok->tok_len[best_l];
    l2 = tok->tok_len[best_r];
    ns = MAlloc(l1 + l2 + 1);
    MemCpy(ns, tok->tok_str[best_l], l1);
    MemCpy(ns + l1, tok->tok_str[best_r], l2);
    ns[l1 + l2] = 0;
    tok->tok_str[new_id] = ns;
    tok->tok_len[new_id] = l1 + l2;
    tok->vocab_size++;
    write_i = 0;
    for (i = 0; i < n; i++) {
      if (i + 1 < n && ids[i] == best_l && ids[i + 1] == best_r) {
        ids[write_i++] = new_id;
        i++;
      } else {
        ids[write_i++] = ids[i];
      }
    }
    n = write_i;
  }
  Free(counts);
  Free(ids);
}

I64 BpeEncode(BpeTok *tok, U8 *text, I64 len, I32 *out_ids) {
  I64 i, m, n = len, w;
  I32 l, r, nid;
  for (i = 0; i < len; i++) out_ids[i] = text[i];
  for (m = 0; m < tok->num_merges; m++) {
    l = tok->merges[m].left;
    r = tok->merges[m].right;
    nid = tok->merges[m].id;
    w = 0;
    for (i = 0; i < n; i++) {
      if (i + 1 < n && out_ids[i] == l && out_ids[i + 1] == r) {
        out_ids[w++] = nid;
        i++;
      } else {
        out_ids[w++] = out_ids[i];
      }
    }
    n = w;
  }
  return n;
}

I64 BpeDecode(BpeTok *tok, I32 *ids, I64 n, U8 *out_buf) {
  I64 i, pos = 0, l;
  I32 id;
  for (i = 0; i < n; i++) {
    id = ids[i];
    if (id >= 0 && id < tok->vocab_size) {
      l = tok->tok_len[id];
      MemCpy(out_buf + pos, tok->tok_str[id], l);
      pos += l;
    }
  }
  out_buf[pos] = 0;
  return pos;
}

I64 BpeSave(BpeTok *tok, U8 *path) {
  I64 sz = 2 * sizeof(I64) + tok->num_merges * sizeof(BpeMerge);
  U8 *buf = MAlloc(sz);
  U8 *p = buf;
  MemCpy(p, &tok->vocab_size, sizeof(I64)); p += sizeof(I64);
  MemCpy(p, &tok->num_merges, sizeof(I64)); p += sizeof(I64);
  MemCpy(p, tok->merges, tok->num_merges * sizeof(BpeMerge));
  FileWrite(path, buf, sz);
  Free(buf);
  return 0;
}

I64 BpeLoad(BpeTok *tok, U8 *path) {
  I64 sz = 0, vs = 0, nm = 0, m, l1, l2;
  I32 l, r, nid;
  U8 *buf = FileRead(path, &sz);
  U8 *p, *ns;
  if (!buf) return -1;
  if (sz<2*sizeof(I64)) { Free(buf); return -1; }
  p=buf;
  MemCpy(&vs,p,sizeof(I64)); p+=sizeof(I64);
  MemCpy(&nm,p,sizeof(I64)); p+=sizeof(I64);
  if (vs<256 || vs>ELIJAH_VOCAB || nm!=vs-256 ||
      sz!=2*sizeof(I64)+nm*sizeof(BpeMerge)) {
    Free(buf);
    return -1;
  }
  MemCpy(tok->merges,p,nm*sizeof(BpeMerge));
  Free(buf);
  BpeInitBase(tok);
  for (m = 0; m < nm; m++) {
    l = tok->merges[m].left;
    r = tok->merges[m].right;
    nid = tok->merges[m].id;
    if (nid!=tok->vocab_size || l<0 || l>=nid || r<0 || r>=nid) {
      BpeFree(tok);
      return -1;
    }
    l1 = tok->tok_len[l];
    l2 = tok->tok_len[r];
    if (l1+l2>65536) {
      BpeFree(tok);
      return -1;
    }
    ns = MAlloc(l1 + l2 + 1);
    MemCpy(ns, tok->tok_str[l], l1);
    MemCpy(ns + l1, tok->tok_str[r], l2);
    ns[l1 + l2] = 0;
    tok->tok_str[nid] = ns;
    tok->tok_len[nid] = l1 + l2;
    tok->vocab_size++;
  }
  tok->num_merges=nm;
  return 0;
}

#endif
