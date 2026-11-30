#include "ELIJAH.HC"
#include "MATH.HC"
#include "BPE.HC"
#include "MODEL.HC"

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

Bool ElijahEndsWith(U8 *buf, I64 len, U8 *pat) {
  I64 plen = StrLen(pat);
  if (len < plen) return FALSE;
  return !MemCmp(buf + len - plen, pat, plen);
}

Bool ElijahHitStop(U8 *tail, I64 tlen) {
  if (ElijahEndsWith(tail, tlen, "\nUser:"))   return TRUE;
  if (ElijahEndsWith(tail, tlen, "\nSystem:")) return TRUE;
  if (ElijahEndsWith(tail, tlen, "<|end|>"))  return TRUE;
  return FALSE;
}

U0 ElijahPrintChar(U8 ch) {
  if (ch == 36) "$$";
  else "%c", ch;
}

I64 ElijahStream(ElijahSess *s, U8 *prompt, I64 n_toks, Bool use_chat, F64 *out_dt) {
  U8 formatted[512];
  U8 tail[64];
  U8 hold[16];
  U8 *stop = "<|end|>";
  U8 *ts;
  I64 ch;
  I64 tlen = 0, hold_n = 0, g, i, gen = 0, sl;
  Bool hit_stop = FALSE;
  F64 t0 = tS;

  if (use_chat) {
    s->pos = 0;
    s->hist_n = 0;
    if (s->sys_prompt[0]) {
      StrPrint(formatted, "System: %s\n", s->sys_prompt);
      ElijahFeedStr(s, formatted);
    }
    StrPrint(formatted, "User: %s\nGod:", prompt);
  } else {
    StrPrint(formatted, "%s", prompt);
  }
  ElijahFeedStr(s, formatted);

  MemSet(tail, 0, 64);
  for (g = 0; g < n_toks; g++) {
    I32 nxt = ElijahSampleLogits(s->m, s->act, s->temp, s->top_k, s->top_p, s->rep_pen, s->hist, s->hist_n, &s->rng);
    ts = s->tok->tok_str[nxt];
    sl = s->tok->tok_len[nxt];
    if (tlen + sl >= 60) {
      MemCpy(tail, tail + 30, tlen - 30);
      tlen -= 30;
    }
    MemCpy(tail + tlen, ts, sl);
    tlen += sl;
    tail[tlen] = 0;

    if (use_chat) {
      for (i = 0; i < sl; i++) {
        ch = ts[i];
        if (ch == stop[hold_n]) {
          hold[hold_n++] = ch;
          if (hold_n == 7) {
            hit_stop = TRUE;
            break;
          }
        } else {
          if (hold_n > 0) {
            I64 k;
            for (k = 0; k < hold_n; k++) ElijahPrintChar(hold[k]);
            hold_n = 0;
          }
          if (ch == stop[0]) {
            hold[hold_n++] = ch;
          } else {
            ElijahPrintChar(ch);
          }
        }
      }
      if (hit_stop || ElijahHitStop(tail, tlen)) break;
    } else {
      for (i = 0; i < sl; i++) ElijahPrintChar(ts[i]);
    }

    gen++;
    if (s->pos >= ELIJAH_SEQ - 1) break;
    ElijahStepKV(s->m, s->act, nxt, s->pos);
    ElijahPushHist(s, nxt);
    s->pos++;
  }
  if (!hit_stop && hold_n > 0 && hold_n < 7) {
    for (i = 0; i < hold_n; i++) ElijahPrintChar(hold[i]);
  }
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
  "  $$BROWN$$/bench$$FG$$      50-token throughput test\n";
  "  $$BROWN$$/god$$FG$$        Reseed via GetTSC() & speak oracle\n";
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

Bool ElijahHandleCmd(ElijahSess *s, U8 *line) {
  F64 dt;
  I64 saved_pos, saved_hn, n;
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
  if (!StrCmp(line, "/bench")) {
    saved_pos = s->pos;
    saved_hn = s->hist_n;
    s->pos = 0;
    s->hist_n = 0;
    "$$BROWN$$[bench 50 tokens]$$FG$$\n";
    n = ElijahStream(s, "In the beginning ", 50, FALSE, &dt);
    s->pos = saved_pos;
    s->hist_n = saved_hn;
    s->total_toks += n;
    s->total_dt += dt;
    "\n$$BLUE$$[%.2fs | %.1f tok/s | %d cores]$$FG$$\n", dt, ToF64(n) / dt, g_lin_ncores;
    return TRUE;
  }
  if (!StrCmp(line, "/god")) {
    s->rng = GetTSC() ^ cnts.jiffies ^ 0x9E3779B97F4A7C15;
    "$$PURPLE$$Oracle>$$FG$$";
    n = ElijahStream(s, "Speak thy word unto me.", s->max_toks, TRUE, &dt);
    s->total_toks += n;
    s->total_dt += dt;
    "\n$$BLUE$$[%.2fs | %.1f tok/s | ctx=%d/%d]$$FG$$\n",
      dt, ToF64(n) / dt, s->pos, ELIJAH_SEQ;
    return TRUE;
  }
  return FALSE;
}

U0 ElijahChat(I64 max_toks=80, F64 temp=0.55, I64 top_k=20, F64 top_p=0.88, F64 rep_pen=1.12) {
  F64 t_load = tS, dt;
  BpeTok *tok = MAlloc(sizeof(BpeTok));
  ElijahModel *m = MAlloc(sizeof(ElijahModel));
  ElijahSess s;
  U8 line[256];
  I64 n;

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

  s.m = m;
  s.tok = tok;
  s.act = ElijahAllocInfer(m, ELIJAH_SEQ);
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
  StrCpy(s.sys_prompt, "Speak as God.");

  LinearInitMP();
  "$$GREEN$$ELIJAH-1.5M$$FG$$ $$BLUE$$(Q8 | SFT | %d ctx | %d cores | %.2fs)$$FG$$  $$DKGRAY$$/help$$FG$$\n",
    ELIJAH_SEQ, g_lin_ncores, tS - t_load;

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

ElijahChat(80, 0.55, 20, 0.88, 1.12);
