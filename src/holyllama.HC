#include "ELIJAH.HC"
#include "MATH.HC"
#include "BPE.HC"
#include "MODEL.HC"
#include "BANNER.HC"

class ElijahSess {
  ElijahModel *m;
  ElijahAct   *act;
  BpeTok      *tok;
  U64          rng;
  I64          pos;
  I64          max_toks;
  F64          temp;
  I64          top_k;
  F64          top_p;
  F64          rep_pen;
  I32          hist[64];
  I64          hist_n;
  I64          total_toks;
  F64          total_dt;
  Bool         chat_mode;
  Bool         turn_ended;
  U8           sys_prompt[256];
};

U0 ElijahPushHist(ElijahSess *s, I32 tid) {
  I64 i;
  if (s->hist_n < 64) {
    s->hist[s->hist_n++] = tid;
  } else {
    for (i = 0; i < 63; i++) s->hist[i] = s->hist[i + 1];
    s->hist[63] = tid;
  }
}

U0 ElijahFeedToken(ElijahSess *s, I32 tid) {
  if (s->pos >= ELIJAH_SEQ - 1) s->pos = 0;
  ElijahStepKV(s->m, s->act, tid, s->pos);
  ElijahPushHist(s, tid);
  s->pos++;
}

U0 ElijahFeedStr(ElijahSess *s, U8 *str) {
  I64 slen = StrLen(str);
  I32 *ctx = MAlloc((slen + 8) * sizeof(I32));
  I64 plen = BpeEncode(s->tok, str, slen, ctx);
  I64 g;
  if (plen > ELIJAH_SEQ - 1) plen = ELIJAH_SEQ - 1;
  for (g = 0; g < plen; g++) ElijahFeedToken(s, ctx[g]);
  Free(ctx);
}

I64 ElijahStopPrefix(U8 *buf,I64 n) {
  if (n<=7 && !MemCmp(buf,"<|end|>",n)) {
    if (n==7) return 1;
    return -1;
  }
  if (n<=6 && !MemCmp(buf,"\nUser:",n)) {
    if (n==6) return 2;
    return -1;
  }
  if (n<=8 && !MemCmp(buf,"\nSystem:",n)) {
    if (n==8) return 2;
    return -1;
  }
  return 0;
}

U0 ElijahPrintChar(U8 ch) {
  if (ch == 36) "$$";
  else "%c", ch;
}

U0 ElijahPrintToken(U8 *str,I64 len) {
  U8 buf[129];
  I64 i,j=0;
  if (len<=0) return;
  if (len>64) {
    for (i=0;i<len;i++) ElijahPrintChar(str[i]);
    return;
  }
  for (i=0;i<len;i++) {
    I64 ch=str[i];
    if (ch<32 && ch!=10 && ch!=9 || ch==127) {
      for (j=0;j<len;j++) ElijahPrintChar(str[j]);
      return;
    }
    // a bare dollar starts a doldoc command
    if (ch==36) buf[j++]=36;
    buf[j++]=ch;
  }
  buf[j]=0;
  DocPrint(NULL,"%s",buf);
}

I64 ElijahStream(ElijahSess *s, U8 *prompt, I64 n_toks, Bool use_chat, F64 *out_dt, Bool quiet=FALSE) {
  U8 formatted[512];
  U8 hold[8],emit[72];
  I32 prompt_ids[512];
  I32 hold_hist[64];
  I64 en,plen=0,stop_kind=0,keep,k,hold_pos=0,hold_hist_n=0,hold_keep=0;
  U8 *ts,*hold_token=NULL,*end;
  I64 hold_n = 0, g, i, gen = 0, sl;
  F64 t0;

  if (use_chat) {
    if (s->pos) {
      if (s->turn_ended) StrPrint(formatted,"\nUser: %s\nGod:",prompt);
      else StrPrint(formatted,"<|end|>\nUser: %s\nGod:",prompt);
      plen=BpeEncode(s->tok,formatted,StrLen(formatted),prompt_ids);
      if (s->pos+plen+n_toks>ELIJAH_SEQ-1) {
        s->pos=0;
        s->hist_n=0;
        if (!quiet) "\n$$DKGRAY$$[context full, starting a new conversation]$$FG$$\n";
      }
    }
    if (!s->pos) {
      if (s->sys_prompt[0]) {
        StrPrint(formatted,"System: %s\n",s->sys_prompt);
        ElijahFeedStr(s,formatted);
      }
      StrPrint(formatted,"User: %s\nGod:",prompt);
      plen=BpeEncode(s->tok,formatted,StrLen(formatted),prompt_ids);
    }
    for (i=0;i<plen;i++) ElijahFeedToken(s,prompt_ids[i]);
    s->turn_ended=FALSE;
    if (n_toks>ELIJAH_SEQ-1-s->pos) n_toks=ELIJAH_SEQ-1-s->pos;
  } else {
    StrPrint(formatted, "%s", prompt);
    ElijahFeedStr(s, formatted);
  }

  t0=tS;
  for (g = 0; g < n_toks; g++) {
    I32 nxt = ElijahSampleLogits(s->m, s->act, s->temp, s->top_k, s->top_p, s->rep_pen, s->hist, s->hist_n, &s->rng);
    ts = s->tok->tok_str[nxt];
    sl = s->tok->tok_len[nxt];
    if (use_chat) {
      en=0;
      for (i = 0; i < sl; i++) {
        hold[hold_n++]=ts[i];
        while (hold_n && !(stop_kind=ElijahStopPrefix(hold,hold_n))) {
          emit[en++]=hold[0];
          for (k=1;k<hold_n;k++) hold[k-1]=hold[k];
          hold_n--;
        }
        if (stop_kind>0) break;
        if (en>=64) {
          if (!quiet) ElijahPrintToken(emit,en);
          en=0;
        }
      }
      if (!quiet) ElijahPrintToken(emit,en);
      if (stop_kind>0) {
        keep=i+1;
        if (stop_kind==2) {
          keep-=hold_n;
          if (keep<0) {
            s->pos=hold_pos;
            s->hist_n=hold_hist_n;
            MemCpy(s->hist,hold_hist,sizeof(hold_hist));
            if (hold_keep) {
              end=CAlloc(hold_keep+1);
              MemCpy(end,hold_token,hold_keep);
              ElijahFeedStr(s,end);
              Free(end);
            }
            keep=0;
          }
        }
        if (keep==sl) ElijahFeedToken(s,nxt);
        else if (keep>0) {
          end=CAlloc(keep+1);
          MemCpy(end,ts,keep);
          ElijahFeedStr(s,end);
          Free(end);
        }
        s->turn_ended=stop_kind==1;
        break;
      }
      if (hold_n && hold_n<=sl) {
        hold_pos=s->pos;
        hold_hist_n=s->hist_n;
        MemCpy(hold_hist,s->hist,sizeof(hold_hist));
        hold_token=ts;
        hold_keep=sl-hold_n;
      }
    } else if (!quiet) {
      ElijahPrintToken(ts,sl);
    }

    gen++;
    if (s->pos >= ELIJAH_SEQ - 1) break;
    ElijahStepKV(s->m, s->act, nxt, s->pos);
    ElijahPushHist(s, nxt);
    s->pos++;
  }
  if (!quiet && stop_kind<=0 && hold_n) ElijahPrintToken(hold,hold_n);
  *out_dt = tS - t0;
  return gen;
}

U0 ElijahPrintHelp(ElijahSess *s) {
  "$$BLUE$$Commands:$$FG$$\n";
  "  $$BROWN$$/sys <txt>$$FG$$  Set System: prompt\n";
  "  $$BROWN$$/raw$$FG$$        Toggle SFT chat vs raw ($$BLUE$$%d$$FG$$)\n", s->chat_mode;
  "  $$BROWN$$/temp <f>$$FG$$   Temperature ($$BLUE$$%.2f$$FG$$)\n", s->temp;
  "  $$BROWN$$/topk <n>$$FG$$   Top-K ($$BLUE$$%d$$FG$$)\n", s->top_k;
  "  $$BROWN$$/topp <f>$$FG$$   Top-P ($$BLUE$$%.2f$$FG$$)\n", s->top_p;
  "  $$BROWN$$/rep <f>$$FG$$    Repetition penalty ($$BLUE$$%.2f$$FG$$)\n", s->rep_pen;
  "  $$BROWN$$/len <n>$$FG$$    Max tokens ($$BLUE$$%d$$FG$$)\n", s->max_toks;
  "  $$BROWN$$/bench [quiet|long|longquiet]$$FG$$  50 sampled tokens\n";
  "  $$BROWN$$/kv [q8|f64]$$FG$$  Show or switch KV format (switching resets context)\n";
  "  $$BROWN$$/simd$$FG$$       Show Q8 backend (auto, scalar, sse2, avx2, avx512)\n";
  "  $$BROWN$$/god$$FG$$        Sample a standalone oracle reply\n";
  "  $$BROWN$$/stats$$FG$$      Throughput & KV context telemetry\n";
  "  $$BROWN$$/reset$$FG$$      Clear KV cache\n";
  "  $$BROWN$$/quit$$FG$$       Shutdown workers & exit\n";
}

U0 ElijahPrintStats(ElijahSess *s) {
  F64 avg = 0.0;
  if (s->total_dt > 0.0) avg = ToF64(s->total_toks) / s->total_dt;
  "$$BLUE$$[toks=%d | avg=%.1f tok/s | ctx=%d/%d | cores=%d]$$FG$$\n",
    s->total_toks, avg, s->pos, ELIJAH_SEQ, g_lin_ncores;
}

U0 ElijahBench(ElijahSess *s,U8 *line) {
  ElijahSess bench;
  I64 i,n,prefill=0;
  F64 dt;
  Bool quiet=FALSE, time_rng=g_use_god_bits;
  if (!StrCmp(line,"/bench quiet")) quiet=TRUE;
  else if (!StrCmp(line,"/bench long")) prefill=1920;
  else if (!StrCmp(line,"/bench longquiet")) { prefill=1920; quiet=TRUE; }
  else if (StrCmp(line,"/bench")) {
    "usage: /bench [quiet|long|longquiet]\n";
    return;
  }
  // restoring the cursor alone would leave the live cache overwritten
  MemCpy(&bench,s,sizeof(ElijahSess));
  bench.act=ElijahAllocInfer(s->m,ELIJAH_SEQ,s->act->fast_kv);
  bench.pos=0;
  bench.hist_n=0;
  bench.rng=0x5C0FFEE13;
  for (i=0;i<prefill;i++) ElijahStepKV(bench.m,bench.act,(i*93+17)%ELIJAH_VOCAB,i);
  bench.pos=prefill;
  "$$BROWN$$[bench: %d prefill | quiet=%d]$$FG$$\n",prefill,quiet;
  g_use_god_bits=FALSE;
  n=ElijahStream(&bench,"In the beginning ",50,FALSE,&dt,quiet);
  g_use_god_bits=time_rng;
  if (dt>0.0) "\n$$BLUE$$[%d sampled | %.1f tok/s | %d cores]$$FG$$\n",n,ToF64(n)/dt,g_lin_ncores;
  ElijahFreeInfer(bench.act,bench.m->layers);
}

Bool ElijahQ8KVAvailable() {
  return g_lin_simd_max>=ELIJAH_SSE2;
}

U8 *ElijahKVName(Bool fast) {
  if (fast) return "HolyQuant Q8";
  return "F64 reference";
}

U0 ElijahKVCommand(ElijahSess *s,U8 *line) {
  Bool fast=s->act->fast_kv;
  if (!StrCmp(line,"/kv q8") || !StrCmp(line,"/fast on")) fast=TRUE;
  else if (!StrCmp(line,"/kv f64") || !StrCmp(line,"/fast off")) fast=FALSE;
  else if (StrCmp(line,"/kv") && StrCmp(line,"/fast")) {
    "usage: /kv [q8|f64]\n";
    return;
  }
  if (fast && !ElijahQ8KVAvailable) {
    "HolyQuant needs SSE2\n";
    return;
  }
  if (fast!=s->act->fast_kv) {
    ElijahAct *next=ElijahAllocInfer(s->m,ELIJAH_SEQ,fast);
    ElijahFreeInfer(s->act,s->m->layers);
    s->act=next;
    s->pos=0;
    s->hist_n=0;
  }
  "$$BROWN$$[KV: %s]$$FG$$\n",ElijahKVName(s->act->fast_kv);
}

Bool ElijahHandleCmd(ElijahSess *s, U8 *line) {
  F64 dt;
  I64 n, backend;
  if (!StrCmp(line, "/help")) {
    ElijahPrintHelp(s);
    return TRUE;
  }
  if (!StrCmp(line, "/reset")) {
    s->pos = 0;
    s->hist_n = 0;
    "$$BROWN$$[KV cache cleared]$$FG$$\n";
    return TRUE;
  }
  if (!StrCmp(line, "/raw")) {
    s->chat_mode = !s->chat_mode;
    s->pos=0;
    s->hist_n=0;
    if (s->chat_mode) "$$BROWN$$[mode: System/User/God]$$FG$$\n";
    else "$$BROWN$$[mode: raw completion]$$FG$$\n";
    return TRUE;
  }
  if (!StrNCmp(line, "/sys ", 5)) {
    StrCpy(s->sys_prompt, line + 5);
    s->pos = 0;
    s->hist_n = 0;
    "$$BROWN$$[System: set, KV reset]$$FG$$\n";
    return TRUE;
  }
  if (!StrCmp(line, "/stats")) {
    ElijahPrintStats(s);
    return TRUE;
  }
  if (!StrCmp(line,"/kv") || !StrNCmp(line,"/kv ",4) ||
      !StrCmp(line,"/fast") || !StrNCmp(line,"/fast ",6)) {
    ElijahKVCommand(s,line);
    return TRUE;
  }
  if (!StrCmp(line, "/simd") || !StrNCmp(line, "/simd ", 6)) {
    backend = g_lin_simd;
    if (!StrCmp(line, "/simd auto")) backend = LinearAutoBackend;
    else if (!StrCmp(line, "/simd scalar")) backend = ELIJAH_SCALAR;
    else if (!StrCmp(line, "/simd sse2")) backend = ELIJAH_SSE2;
    else if (!StrCmp(line, "/simd avx2")) backend = ELIJAH_AVX2;
    else if (!StrCmp(line, "/simd avx512")) backend = ELIJAH_AVX512;
    else if (line[5]) {
      "usage: /simd [auto|scalar|sse2|avx2|avx512]\n";
      return TRUE;
    }
    if (backend <= g_lin_simd_max) g_lin_simd = backend;
    else "%s unavailable\n", LinearBackendName(backend);
    "$$BROWN$$[Q8: %s | CPU: %s]$$FG$$\n", LinearBackendName(g_lin_simd), LinearBackendName(g_lin_simd_max);
    return TRUE;
  }
  if (!StrNCmp(line, "/temp ", 6)) {
    s->temp = Clamp(Str2F64(line + 6), 0.0, 5.0);
    "$$BROWN$$[temp=%.2f]$$FG$$\n", s->temp;
    return TRUE;
  }
  if (!StrNCmp(line, "/topk ", 6)) {
    s->top_k = ClampI64(Str2I64(line + 6), 1, ELIJAH_VOCAB);
    "$$BROWN$$[top_k=%d]$$FG$$\n", s->top_k;
    return TRUE;
  }
  if (!StrNCmp(line, "/topp ", 6)) {
    s->top_p = Clamp(Str2F64(line + 6), 0.05, 1.0);
    "$$BROWN$$[top_p=%.2f]$$FG$$\n", s->top_p;
    return TRUE;
  }
  if (!StrNCmp(line, "/rep ", 5)) {
    s->rep_pen = Clamp(Str2F64(line + 5), 1.0, 2.5);
    "$$BROWN$$[rep_pen=%.2f]$$FG$$\n", s->rep_pen;
    return TRUE;
  }
  if (!StrNCmp(line, "/len ", 5)) {
    s->max_toks = ClampI64(Str2I64(line + 5), 1, ELIJAH_SEQ);
    "$$BROWN$$[max_toks=%d]$$FG$$\n", s->max_toks;
    return TRUE;
  }
  if (!StrCmp(line,"/bench") || !StrNCmp(line,"/bench ",7)) {
    ElijahBench(s,line);
    return TRUE;
  }
  if (!StrCmp(line,"/god")) {
    ElijahSess oracle;
    MemCpy(&oracle,s,sizeof(ElijahSess));
    oracle.act=ElijahAllocInfer(s->m,ELIJAH_SEQ,s->act->fast_kv);
    oracle.pos=0;
    oracle.hist_n=0;
    "$$PURPLE$$Oracle>$$FG$$";
    n=ElijahStream(&oracle,"Speak thy word unto me.",s->max_toks,TRUE,&dt);
    ElijahFreeInfer(oracle.act,s->m->layers);
    s->total_toks+=n;
    s->total_dt+=dt;
    if (dt>0.0) "\n$$BLUE$$[%.2fs | %.1f tok/s]$$FG$$\n",dt,ToF64(n)/dt;
    return TRUE;
  }
  return FALSE;
}

U0 ElijahChat(I64 max_toks=80, F64 temp=0.55, I64 top_k=20, F64 top_p=0.88, F64 rep_pen=1.12) {
  F64 t_load, dt;
  BpeTok *tok = MAlloc(sizeof(BpeTok));
  ElijahModel *m = MAlloc(sizeof(ElijahModel));
  ElijahSess s;
  U8 line[256];
  I64 n;

  ElijahBanner;
  t_load = tS;
  if (BpeLoad(tok, "elijah_bpe.bin") < 0) {
    "$$RED$$Error: failed to load elijah_bpe.bin$$FG$$\n";
    Free(tok); Free(m);
    return;
  }
  if (ElijahLoad(m, "elijah_sft_2048.bin") < 0) {
    if (ElijahLoad(m, "elijah_sft.bin") < 0) {
      if (ElijahLoad(m, "ELIJAH.BIN") < 0) {
        "$$RED$$Error: failed to load elijah_sft_2048.bin / elijah_sft.bin / ELIJAH.BIN$$FG$$\n";
        BpeFree(tok); Free(tok); Free(m);
        return;
      }
    }
  }

  if (m->vocab!=tok->vocab_size) {
    "$$RED$$Error: checkpoint and tokenizer vocab sizes differ$$FG$$\n";
    ElijahFreeModel(m);
    BpeFree(tok);
    Free(tok); Free(m);
    return;
  }

  s.m = m;
  s.tok = tok;
  LinearInitMP;
  s.act = ElijahAllocInfer(m, ELIJAH_SEQ, ElijahQ8KVAvailable);
  s.rng = GetTSC() ^ 0x9E3779B97F4A7C15;
  s.pos = 0;
  s.hist_n = 0;
  s.max_toks = max_toks;
  s.temp = temp;
  s.top_k = top_k;
  s.top_p = top_p;
  s.rep_pen = rep_pen;
  s.total_toks = 0;
  s.total_dt = 0.0;
  s.chat_mode = TRUE;
  s.turn_ended = FALSE;
  StrCpy(s.sys_prompt, "Speak as God.");

  "$$GREEN$$ELIJAH-1.5M$$FG$$ $$BLUE$$(%s KV | %s | %d ctx | %d cores | %.2fs)$$FG$$  $$DKGRAY$$/help$$FG$$\n",
    ElijahKVName(s.act->fast_kv), LinearBackendName(g_lin_simd), ELIJAH_SEQ, g_lin_ncores, tS - t_load;

  while (TRUE) {
    "$$GREEN$$User>$$FG$$ ";
    GetS(line, 255);
    if (!StrCmp(line, "/quit")) break;
    if (!(line[0] == '/' && ElijahHandleCmd(&s, line))) {
      "$$PURPLE$$God>$$FG$$";
      n = ElijahStream(&s, line, s.max_toks, s.chat_mode, &dt);
      s.total_toks += n;
      s.total_dt += dt;
      "\n$$DKGRAY$$[%.2fs | %.1f tok/s | ctx=%d/%d]$$FG$$\n",
        dt, ToF64(n) / dt, s.pos, ELIJAH_SEQ;
    }
  }

  LinearStopMP();
  ElijahFreeInfer(s.act, m->layers);
  ElijahFreeModel(m);
  BpeFree(tok);
  Free(tok);
  Free(m);
  "$$DKGRAY$$[shutdown clean]$$FG$$\n";
}

#ifndef ELIJAH_NO_AUTORUN
ElijahChat(80, 0.55, 20, 0.88, 1.12);
#endif
