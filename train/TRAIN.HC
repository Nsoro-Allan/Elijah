#ifndef ELIJAH_TRAIN_HC
#define ELIJAH_TRAIN_HC

#include "TERRY.HC"

class TrainWorkerArg {
  I64 tid;
  I64 num_threads;
  I64 batch;
  I64 T;
  ElijahTrainModel *model;
  ElijahTrainModel *grad;
  ElijahTrainAct   *act;
  I32 *tokens;
  I64  num_tokens;
  I32 *toks;
  I32 *tgts;
  U64  rng;
  F64  loss_sum;
  I64  count;
};

TrainWorkerArg g_tr_args[ELIJAH_MAX_CORES];
I64   g_tr_go[ELIJAH_MAX_CORES];
I64   g_tr_mode = 0; // 1=fwd/bwd, 2=terry layer, 3=accum layer
I64   g_tr_quit = 0;
I64   g_tr_ncores = 1;
CTask *g_tr_tasks[ELIJAH_MAX_CORES];

ElijahTrainModel *g_acc_dst = NULL;
ElijahTrainModel *g_acc_srcs[ELIJAH_MAX_CORES];
I64  g_acc_nsrcs = 0;
F64  g_acc_scale = 1.0;

TerryOpt         *g_opt_ptr = NULL;
ElijahTrainModel *g_opt_m = NULL;
ElijahTrainModel *g_opt_g = NULL;
F64  g_opt_lr = 0.0;
F64  g_opt_eff_rms = 0.0;
I64  g_opt_eff_ns = 2;
F64  g_opt_t = 1.0;
F64 *g_opt_scr[ELIJAH_MAX_CORES];

U0 RunTrainBatchWorker(TrainWorkerArg *w) {
  I64 b, i, max_start, pos;
  U64 u_ms, r;
  F64 loss;
  ElijahZeroTrainModel(w->grad);
  w->loss_sum = 0.0;
  w->count = 0;
  max_start = w->num_tokens - w->T - 2;
  u_ms = max_start;
  for (b = w->tid; b < w->batch; b += w->num_threads) {
    r = XorShift64(&w->rng) % u_ms;
    pos = r;
    for (i = 0; i < w->T; i++) {
      w->toks[i] = w->tokens[pos + i];
      w->tgts[i] = w->tokens[pos + i + 1];
    }
    loss = ElijahTrainFwdBwd(w->model, w->grad, w->act, w->toks, w->tgts, w->T, 1, 0);
    w->loss_sum += loss;
    w->count++;
  }
}

U0 RunOptLayer(I64 layer, I64 scr_id) {
  ElijahTrainModel *m = g_opt_m;
  ElijahTrainModel *g = g_opt_g;
  ElijahTrainModel *mom = g_opt_ptr->m;
  TerryOpt *opt = g_opt_ptr;
  F64 lr = g_opt_lr, eff_rms = g_opt_eff_rms, t = g_opt_t;
  I64 eff_ns = g_opt_eff_ns;
  F64 *scr = g_opt_scr[scr_id];

  TerryUpdateTable(opt, m->l[layer].rms_att, g->l[layer].rms_att, mom->l[layer].rms_att, m->dim, lr, eff_rms, 1.0);
  TerryUpdateMatrixScr(opt, m->l[layer].wq, g->l[layer].wq, mom->l[layer].wq, m->dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[layer].wk, g->l[layer].wk, mom->l[layer].wk, m->kv_dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[layer].wv, g->l[layer].wv, mom->l[layer].wv, m->kv_dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[layer].wo, g->l[layer].wo, mom->l[layer].wo, m->dim, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateTable(opt, m->l[layer].q_norm, g->l[layer].q_norm, mom->l[layer].q_norm, m->head_dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->l[layer].k_norm, g->l[layer].k_norm, mom->l[layer].k_norm, m->head_dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->l[layer].rms_ffn, g->l[layer].rms_ffn, mom->l[layer].rms_ffn, m->dim, lr, eff_rms, 1.0);
  TerryUpdateMatrixScr(opt, m->l[layer].w_gate, g->l[layer].w_gate, mom->l[layer].w_gate, m->mlp_hid, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[layer].w_up, g->l[layer].w_up, mom->l[layer].w_up, m->mlp_hid, m->dim, lr, eff_rms, eff_ns, t, scr);
  TerryUpdateMatrixScr(opt, m->l[layer].w_down, g->l[layer].w_down, mom->l[layer].w_down, m->dim, m->mlp_hid, lr, eff_rms, eff_ns, t, scr);
}

U0 TrainPoolWorker(I64 cid) {
  while (!g_tr_quit) {
    if (g_tr_go[cid]) {
      if (g_tr_mode == 1) {
        RunTrainBatchWorker(&g_tr_args[cid]);
      } else if (g_tr_mode == 2) {
        if (cid - 1 < ELIJAH_LAYERS) {
          RunOptLayer(cid - 1, cid - 1);
        }
      } else if (g_tr_mode == 3) {
        if (cid - 1 < ELIJAH_LAYERS) {
          ZeroAndAccumLayer(g_acc_dst, g_acc_srcs, g_acc_nsrcs, cid - 1, g_acc_scale);
        }
      }
      g_tr_go[cid] = 0;
    }
    PAUSE;
  }
}

U0 TrainStartPool(I64 ncores) {
  I64 c;
  g_tr_quit = 0;
  g_tr_ncores = ncores;
  for (c = 0; c < ELIJAH_MAX_CORES; c++) {
    g_tr_go[c] = 0;
    g_tr_tasks[c] = NULL;
  }
  for (c = 1; c < ncores; c++) {
    g_tr_tasks[c] = Spawn(&TrainPoolWorker, c, "TrainW", c);
  }
}

U0 TrainStopPool() {
  I64 c;
  if (g_tr_ncores > 1) {
    g_tr_quit = 1;
    for (c = 1; c < g_tr_ncores; c++) {
      if (g_tr_tasks[c]) {
        while (TaskValidate(g_tr_tasks[c])) Yield;
        g_tr_tasks[c] = NULL;
      }
    }
    g_tr_ncores = 1;
  }
}

U0 TerryStepModelMP(TerryOpt *opt, ElijahTrainModel *m, ElijahTrainModel *g, F64 lr, I64 ncores) {
  I64 i, c;
  F64 t = 1.0, eff_rms;
  I64 eff_ns, n_par;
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
  g_tr_mode = 2;

  n_par = ncores - 1;
  if (n_par > m->layers) n_par = m->layers;
  for (c = 1; c <= n_par; c++) g_tr_go[c] = 1;

  TerryUpdateTable(opt, m->tok_emb, g->tok_emb, mom->tok_emb, m->vocab * m->dim, lr, eff_rms, 1.0);
  TerryUpdateTable(opt, m->rms_final, g->rms_final, mom->rms_final, m->dim, lr, eff_rms, 1.0);
  for (i = n_par; i < m->layers; i++) RunOptLayer(i, i);

  for (c = 1; c <= n_par; c++) {
    while (g_tr_go[c]) PAUSE;
  }
}

U0 ElijahTrain(I64 steps=215, I64 batch=60, I64 ncores=15, F64 peak_lr=0.015, I64 seq=128,
               U8 *init_path=NULL, U8 *corpus_path="BIBLE.TXT", U8 *out_path="elijah.bin", U8 *bpe_path="elijah_bpe.bin") {
  I64 file_len = 0, num_tokens, i, c, step, total_toks = 0, cnt, n_par;
  U8 *text;
  BpeTok *tok;
  I32 *tokens;
  ElijahTrainModel *m, *grad, *mom;
  TerryOpt *opt;
  F64 t0, sec, loss_sum, lr;

  if (ncores < 1) ncores = 1;
  if (ncores > mp_cnt) ncores = mp_cnt;
  if (ncores > ELIJAH_MAX_CORES) ncores = ELIJAH_MAX_CORES;
  if (ncores > batch) ncores = batch;

  text = FileRead(corpus_path, &file_len);
  if (!text && !StrCmp(corpus_path, "bible.txt")) text = FileRead("BIBLE.TXT", &file_len);
  if (!text && !StrCmp(corpus_path, "BIBLE.TXT")) text = FileRead("bible.txt", &file_len);
  if (!text) {
    "$$RED$$missing %s$$FG$$\n", corpus_path;
    return;
  }

  tok = CAlloc(sizeof(BpeTok));
  if (init_path) {
    if (BpeLoad(tok, bpe_path) < 0) {
      "$$RED$$missing %s$$FG$$\n", bpe_path;
      Free(text); Free(tok);
      return;
    }
    "$$CYAN$$loaded %s | seq=%d | cores=%d$$FG$$\n", bpe_path, seq, ncores;
  } else {
    "$$CYAN$$training bpe vocab=%d on %d bytes...$$FG$$\n", ELIJAH_VOCAB, file_len;
    BpeTrain(tok, text, file_len, ELIJAH_VOCAB);
    BpeSave(tok, bpe_path);
    "$$GREEN$$saved %s$$FG$$\n", bpe_path;
  }

  tokens = MAlloc(file_len * sizeof(I32));
  num_tokens = BpeEncode(tok, text, file_len, tokens);
  "$$BLUE$$encoded %d tokens (%.2fx) | cores=%d | batch=%d | seq=%d$$FG$$\n",
    num_tokens, ToF64(file_len) / ToF64(num_tokens), ncores, batch, seq;
  Free(text);

  m = CAlloc(sizeof(ElijahTrainModel));
  grad = CAlloc(sizeof(ElijahTrainModel));
  mom = CAlloc(sizeof(ElijahTrainModel));
  if (init_path) {
    if (ElijahLoadTrainModel(m, init_path, seq) < 0) {
      "$$RED$$failed to load %s$$FG$$\n", init_path;
      Free(tokens); BpeFree(tok); Free(tok);
      return;
    }
    "$$CYAN$$resumed %s$$FG$$\n", init_path;
  } else {
    ElijahAllocTrainModel(m, seq);
    ElijahInitTrainWeights(m, 7777777);
  }
  ElijahAllocTrainModel(grad, seq);
  ElijahAllocTrainModel(mom, seq);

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
    g_tr_args[i].tid = i;
    g_tr_args[i].num_threads = ncores;
    g_tr_args[i].batch = batch;
    g_tr_args[i].T = seq;
    g_tr_args[i].model = m;
    g_tr_args[i].grad = CAlloc(sizeof(ElijahTrainModel));
    ElijahAllocTrainModel(g_tr_args[i].grad, seq);
    g_tr_args[i].act = ElijahAllocTrainAct(m, seq);
    g_tr_args[i].tokens = tokens;
    g_tr_args[i].num_tokens = num_tokens;
    g_tr_args[i].toks = MAlloc(seq * sizeof(I32));
    g_tr_args[i].tgts = MAlloc(seq * sizeof(I32));
    g_tr_args[i].rng = 1337 + i * 999983;
    g_acc_srcs[i] = g_tr_args[i].grad;
  }
  g_acc_dst = grad;
  g_acc_nsrcs = ncores;
  g_acc_scale = 1.0 / ToF64(batch);

  TrainStartPool(ncores);
  DocClear;
  "$$CYAN$$ELIJAH-1.5M Native TempleOS Training (%d cores | batch=%d | seq=%d)$$FG$$\n", ncores, batch, seq;
  t0 = tS;

  for (step = 0; step < steps; step++) {
    g_tr_mode = 1;
    for (c = 1; c < ncores; c++) g_tr_go[c] = 1;
    RunTrainBatchWorker(&g_tr_args[0]);
    for (c = 1; c < ncores; c++) {
      while (g_tr_go[c]) PAUSE;
    }

    g_tr_mode = 3;
    n_par = ncores - 1;
    if (n_par > m->layers) n_par = m->layers;
    for (c = 1; c <= n_par; c++) g_tr_go[c] = 1;
    ZeroAndAccumHead(grad, g_acc_srcs, ncores, g_acc_scale);
    for (i = n_par; i < m->layers; i++) ZeroAndAccumLayer(grad, g_acc_srcs, ncores, i, g_acc_scale);
    for (c = 1; c <= n_par; c++) {
      while (g_tr_go[c]) PAUSE;
    }

    loss_sum = 0.0;
    cnt = 0;
    for (i = 0; i < ncores; i++) {
      loss_sum += g_tr_args[i].loss_sum;
      cnt += g_tr_args[i].count;
    }

    lr = CosineLr(step, steps, peak_lr, peak_lr * 0.1, opt->warmup_steps);
    TerryStepModelMP(opt, m, grad, lr, ncores);
    total_toks += batch * seq;

    if (step % 5 == 0 || step == steps - 1) {
      sec = tS - t0;
      if (sec < 0.001) sec = 0.001;
      "step %4d/%d | loss %.4f | lr %.5f | %.0f tok/s | %.1fs\n",
        step, steps, loss_sum / ToF64(cnt), lr, ToF64(total_toks) / sec, sec;
    }
    if (step > 0 && step % 25 == 0) {
      ElijahSaveTrainModel(m, out_path);
    }
    Sleep(1);
  }

  TrainStopPool();
  ElijahSaveTrainModel(m, out_path);
  "$$GREEN$$saved %s (%.1fs total)$$FG$$\n", out_path, tS - t0;

  for (i = 0; i < ncores; i++) {
    ElijahFreeTrainModel(g_tr_args[i].grad);
    Free(g_tr_args[i].grad);
    ElijahFreeTrainAct(g_tr_args[i].act, m->layers);
    Free(g_tr_args[i].toks);
    Free(g_tr_args[i].tgts);
  }
  for (i = 0; i < ELIJAH_LAYERS; i++) Free(g_opt_scr[i]);
  Free(opt->ns_scratch); Free(opt);
  ElijahFreeTrainModel(mom); Free(mom);
  ElijahFreeTrainModel(grad); Free(grad);
  ElijahFreeTrainModel(m); Free(m);
  Free(tokens);
  BpeFree(tok); Free(tok);
}

"$$GREEN$$TRAIN.HC loaded (mp_cnt=%d).$$FG$$\n", mp_cnt;
"Run: ElijahTrain(steps, batch, ncores, lr, seq);\n";

#endif
