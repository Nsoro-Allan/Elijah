#ifndef ELIJAH_SFT_HC
#define ELIJAH_SFT_HC

#include "TRAIN.HC"

#define SFT_MAX_T 128

class QAPair {
  I64 off;
  I64 len;
};

class SftSample {
  I64 T;
  I32 toks[SFT_MAX_T];
  I32 tgts[SFT_MAX_T];
};

class SftWorkerArg {
  I64 tid;
  I64 num_threads;
  I64 batch;
  ElijahTrainModel *model;
  ElijahTrainModel *grad;
  ElijahTrainAct   *act;
  SftSample        *samples;
  I64 n_samples;
  U64 rng;
  F64 loss_sum;
  I64 count;
  I64 toks_done;
};

SftWorkerArg g_sft_args[ELIJAH_MAX_CORES];
I64   g_sft_go[ELIJAH_MAX_CORES];
I64   g_sft_mode = 0;
I64   g_sft_quit = 0;
I64   g_sft_ncores = 1;
CTask *g_sft_tasks[ELIJAH_MAX_CORES];

I64 ParseQA(U8 *text, I64 file_len, QAPair *pairs) {
  I64 n = 0, i = 0, start = -1, line_start = 1;
  while (i < file_len) {
    if (line_start && i + 6 < file_len && text[i] == 'S' && text[i + 1] == 'y' && text[i + 2] == 's' && text[i + 6] == ':') {
      if (start >= 0) {
        pairs[n].off = start;
        pairs[n].len = i - start;
        n++;
      }
      start = i;
    }
    if (text[i] == '\n') line_start = 1;
    else line_start = 0;
    i++;
  }
  if (start >= 0) {
    pairs[n].off = start;
    pairs[n].len = file_len - start;
    n++;
  }
  return n;
}

U0 RunSftBatchWorker(SftWorkerArg *w) {
  I64 b, idx;
  U64 u_ns = w->n_samples, r;
  F64 loss;
  ElijahZeroTrainModel(w->grad);
  w->loss_sum = 0.0;
  w->count = 0;
  w->toks_done = 0;
  for (b = w->tid; b < w->batch; b += w->num_threads) {
    r = XorShift64(&w->rng) % u_ns;
    idx = r;
    loss = ElijahTrainFwdBwd(w->model, w->grad, w->act, w->samples[idx].toks, w->samples[idx].tgts, w->samples[idx].T, 1, 0);
    w->loss_sum += loss;
    w->count++;
    w->toks_done += w->samples[idx].T;
  }
}

U0 SftPoolWorker(I64 cid) {
  while (!g_sft_quit) {
    if (g_sft_go[cid]) {
      if (g_sft_mode == 1) {
        RunSftBatchWorker(&g_sft_args[cid]);
      } else if (g_sft_mode == 2) {
        if (cid - 1 < ELIJAH_LAYERS) {
          RunOptLayer(cid - 1, cid - 1);
        }
      } else if (g_sft_mode == 3) {
        if (cid - 1 < ELIJAH_LAYERS) {
          ZeroAndAccumLayer(g_acc_dst, g_acc_srcs, g_acc_nsrcs, cid - 1, g_acc_scale);
        }
      }
      g_sft_go[cid] = 0;
    }
    PAUSE;
  }
}

U0 SftStartPool(I64 ncores) {
  I64 c;
  g_sft_quit = 0;
  g_sft_ncores = ncores;
  for (c = 0; c < ELIJAH_MAX_CORES; c++) {
    g_sft_go[c] = 0;
    g_sft_tasks[c] = NULL;
  }
  for (c = 1; c < ncores; c++) {
    g_sft_tasks[c] = Spawn(&SftPoolWorker, c, "SftW", c);
  }
}

U0 SftStopPool() {
  I64 c;
  if (g_sft_ncores > 1) {
    g_sft_quit = 1;
    for (c = 1; c < g_sft_ncores; c++) {
      if (g_sft_tasks[c]) {
        while (TaskValidate(g_sft_tasks[c])) Yield;
        g_sft_tasks[c] = NULL;
      }
    }
    g_sft_ncores = 1;
  }
}

U0 TerryStepSftMP(TerryOpt *opt, ElijahTrainModel *m, ElijahTrainModel *g, F64 lr, I64 ncores) {
  I64 i, c, eff_ns, n_par;
  F64 t = 1.0, eff_rms;
  ElijahTrainModel *mom = opt->m;
  opt->step_count++;
  if (opt->warmup_steps > 0) {
    t = ToF64(opt->step_count) / ToF64(opt->warmup_steps);
    if (t > 1.0) t = 1.0;
  }
  eff_rms = opt->target_rms * (0.2 + 0.8 * t);
  eff_ns = ToI64(ToF64(opt->ns_steps) * t + 0.5);
  if (eff_ns < 2) eff_ns = 2;

  g_opt_ptr = opt;
  g_opt_m = m;
  g_opt_g = g;
  g_opt_lr = lr;
  g_opt_eff_rms = eff_rms;
  g_opt_eff_ns = eff_ns;
  g_opt_t = t;
  g_sft_mode = 2;

  n_par = ncores - 1;
  if (n_par > m->layers) n_par = m->layers;
  for (c = 1; c <= n_par; c++) g_sft_go[c] = 1;

  TerryUpdateTable(opt, m->tok_emb, g->tok_emb, mom->tok_emb, m->vocab * m->dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->rms_final, g->rms_final, mom->rms_final, m->dim, lr, eff_rms, 1.0);
  for (i = n_par; i < m->layers; i++) RunOptLayer(i, i);

  for (c = 1; c <= n_par; c++) {
    while (g_sft_go[c]) PAUSE;
  }
}

U0 ElijahSft(I64 steps=150, I64 batch=30, I64 ncores=15, F64 peak_lr=0.003,
             U8 *in_path="elijah.bin", U8 *bpe_path="elijah_bpe.bin", U8 *qna_path="QNA.TXT", U8 *out_path="elijah_sft.bin") {
  I64 file_len = 0, n_pairs, n_samples = 0, p, i, c, step, total_toks = 0, cnt, enc_len, T, n_par;
  U8 *text;
  BpeTok *tok;
  QAPair *pairs;
  SftSample *samples;
  I32 *sc;
  ElijahTrainModel *m, *grad, *mom;
  TerryOpt *opt;
  F64 t0, sec, loss_sum, lr;

  if (ncores < 1) ncores = 1;
  if (ncores > mp_cnt) ncores = mp_cnt;
  if (ncores > ELIJAH_MAX_CORES) ncores = ELIJAH_MAX_CORES;
  if (ncores > batch) ncores = batch;

  tok = CAlloc(sizeof(BpeTok));
  if (BpeLoad(tok, bpe_path) < 0) {
    "$$RED$$missing %s$$FG$$\n", bpe_path;
    Free(tok); return;
  }
  m = CAlloc(sizeof(ElijahTrainModel));
  if (ElijahLoadTrainModel(m, in_path, ELIJAH_SEQ) < 0) {
    "$$RED$$missing %s$$FG$$\n", in_path;
    BpeFree(tok); Free(tok); Free(m); return;
  }
  text = FileRead(qna_path, &file_len);
  if (!text && !StrCmp(qna_path, "qna.txt")) text = FileRead("QNA.TXT", &file_len);
  if (!text && !StrCmp(qna_path, "QNA.TXT")) text = FileRead("qna.txt", &file_len);
  if (!text) {
    "$$RED$$missing %s$$FG$$\n", qna_path;
    ElijahFreeTrainModel(m); Free(m);
    BpeFree(tok); Free(tok); return;
  }

  pairs = MAlloc(sizeof(QAPair) * (file_len / 4 + 8));
  n_pairs = ParseQA(text, file_len, pairs);
  samples = MAlloc(sizeof(SftSample) * (n_pairs + 1));
  sc = MAlloc(4096 * sizeof(I32));
  for (p = 0; p < n_pairs; p++) {
    if (pairs[p].len < 4096) {
      enc_len = BpeEncode(tok, text + pairs[p].off, pairs[p].len, sc);
      if (enc_len >= 2 && enc_len <= SFT_MAX_T) {
        T = enc_len - 1;
        samples[n_samples].T = T;
        for (i = 0; i < T; i++) {
          samples[n_samples].toks[i] = sc[i];
          samples[n_samples].tgts[i] = sc[i + 1];
        }
        n_samples++;
      }
    }
  }
  "$$BLUE$$SFT encoded %d samples (from %d pairs) | cores=%d | batch=%d$$FG$$\n", n_samples, n_pairs, ncores, batch;
  Free(sc); Free(pairs); Free(text);
  if (n_samples < 1) {
    Free(samples); ElijahFreeTrainModel(m); Free(m); BpeFree(tok); Free(tok);
    return;
  }

  grad = CAlloc(sizeof(ElijahTrainModel));
  mom = CAlloc(sizeof(ElijahTrainModel));
  ElijahAllocTrainModel(grad, SFT_MAX_T);
  ElijahAllocTrainModel(mom, SFT_MAX_T);

  opt = CAlloc(sizeof(TerryOpt));
  opt->lr = peak_lr;
  opt->beta = 0.95;
  opt->table_beta = 0.95;
  opt->wd = 0.01;
  opt->target_rms = 0.2;
  opt->ns_steps = 5;
  opt->warmup_steps = steps / 10;
  if (opt->warmup_steps < 10) opt->warmup_steps = 10;
  opt->step_count = 0;
  opt->m = mom;
  opt->ns_scratch = AllocF64(1024 * 1024);
  for (i = 0; i < ELIJAH_LAYERS; i++) g_opt_scr[i] = AllocF64(1024 * 1024);

  for (i = 0; i < ncores; i++) {
    g_sft_args[i].tid = i;
    g_sft_args[i].num_threads = ncores;
    g_sft_args[i].batch = batch;
    g_sft_args[i].model = m;
    g_sft_args[i].grad = CAlloc(sizeof(ElijahTrainModel));
    ElijahAllocTrainModel(g_sft_args[i].grad, SFT_MAX_T);
    g_sft_args[i].act = ElijahAllocTrainAct(m, SFT_MAX_T);
    g_sft_args[i].samples = samples;
    g_sft_args[i].n_samples = n_samples;
    g_sft_args[i].rng = 424242 + i * 999983;
    g_acc_srcs[i] = g_sft_args[i].grad;
  }
  g_acc_dst = grad;
  g_acc_nsrcs = ncores;
  g_acc_scale = 1.0 / ToF64(batch);

  SftStartPool(ncores);
  DocClear;
  "$$CYAN$$ELIJAH-1.5M Native TempleOS SFT (%d cores | batch=%d | samples=%d)$$FG$$\n", ncores, batch, n_samples;
  t0 = tS;

  for (step = 0; step < steps; step++) {
    g_sft_mode = 1;
    for (c = 1; c < ncores; c++) g_sft_go[c] = 1;
    RunSftBatchWorker(&g_sft_args[0]);
    for (c = 1; c < ncores; c++) {
      while (g_sft_go[c]) PAUSE;
    }

    g_sft_mode = 3;
    n_par = ncores - 1;
    if (n_par > m->layers) n_par = m->layers;
    for (c = 1; c <= n_par; c++) g_sft_go[c] = 1;
    ZeroAndAccumHead(grad, g_acc_srcs, ncores, g_acc_scale);
    for (i = n_par; i < m->layers; i++) ZeroAndAccumLayer(grad, g_acc_srcs, ncores, i, g_acc_scale);
    for (c = 1; c <= n_par; c++) {
      while (g_sft_go[c]) PAUSE;
    }

    loss_sum = 0.0;
    cnt = 0;
    for (i = 0; i < ncores; i++) {
      loss_sum += g_sft_args[i].loss_sum;
      cnt += g_sft_args[i].count;
      total_toks += g_sft_args[i].toks_done;
    }

    lr = CosineLr(step, steps, peak_lr, peak_lr * 0.1, opt->warmup_steps);
    TerryStepSftMP(opt, m, grad, lr, ncores);

    if (step % 5 == 0 || step == steps - 1) {
      sec = tS - t0;
      if (sec < 0.001) sec = 0.001;
      "sft step %4d/%d | loss %.4f | lr %.5f | %.0f tok/s | %.1fs\n",
        step, steps, loss_sum / ToF64(cnt), lr, ToF64(total_toks) / sec, sec;
    }
    Sleep(1);
  }

  SftStopPool();
  ElijahSaveTrainModel(m, out_path);
  "$$GREEN$$saved %s (%.1fs total)$$FG$$\n", out_path, tS - t0;

  for (i = 0; i < ncores; i++) {
    ElijahFreeTrainModel(g_sft_args[i].grad);
    Free(g_sft_args[i].grad);
    ElijahFreeTrainAct(g_sft_args[i].act, m->layers);
  }
  for (i = 0; i < ELIJAH_LAYERS; i++) Free(g_opt_scr[i]);
  Free(opt->ns_scratch); Free(opt);
  ElijahFreeTrainModel(mom); Free(mom);
  ElijahFreeTrainModel(grad); Free(grad);
  ElijahFreeTrainModel(m); Free(m);
  Free(samples);
  BpeFree(tok); Free(tok);
}

"$$GREEN$$SFT.HC loaded (mp_cnt=%d).$$FG$$\n", mp_cnt;
"Run: ElijahSft(steps, batch, ncores, lr);\n";

#endif
