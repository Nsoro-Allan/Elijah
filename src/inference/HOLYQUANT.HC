#define HQ_PARALLEL_POS 64
#define HQ_SPLIT_POS 512

F64 HQExpNeg(F64 x) {
  I64 bits;
  if (x<=-24.0) return 0.0;
  if (x==0.0) return 1.0;
  bits=ToI64(x*1512775.39519519+1072632447.0)<<32;
  return bits(F64);
}

F64 HQScale(F64 *x, I64 n, F64 limit) {
  F64 maxv=0.0, v;
  I64 i;
  for (i=0;i<n;i++) {
    v=Abs(x[i]);
    if (v>maxv) maxv=v;
  }
  if (maxv<1.0e-12) maxv=1.0e-12;
  return maxv/limit;
}

U0 HQStore(ElijahModel *m, ElijahAct *a, I64 l, I64 pos, F64 *k, F64 *v) {
  I64 h,i,hd=m->head_dim,seq=a->seq,slot;
  F64 ks,vs,ki,vi;
  I8 *key,*val;
  // score one whole key at a time, then sum each value channel across time
  for (h=0;h<m->kv_heads;h++) {
    slot=h*seq+pos;
    key=a->hq_k[l]+slot*hd;
    val=a->hq_v[l]+h*hd*seq+pos;
    ks=HQScale(k,hd,127.0);
    vs=HQScale(v,hd,127.0);
    a->hq_ks[l][slot]=ks;
    a->hq_vs[l][slot]=vs;
    ki=1.0/ks;
    vi=1.0/vs;
    for (i=0;i<hd;i++) {
      key[i]=ToI64(k[i]*ki);
      val[i*seq]=ToI64(v[i]*vi);
    }
    k+=hd;
    v+=hd;
  }
}

U0 HQDots(I32 *dst,I16 *x,I8 *w,I64 width,I64 rows,I64 level) {
  I64 b=LinearPickBackend(width,level), i,j,dot;
  if (width>1024 && !(width&31)) b=level;
  if (b==ELIJAH_SSE2 && ElijahDotsSSE2(dst,x,w,width,rows)) return;
  if (b>=ELIJAH_AVX2 && ElijahDotsAVX(dst,x,w,width,rows,b)) return;
  for (i=0;i<rows;i++) {
    dot=0;
    for (j=0;j<width;j++) dot+=x[j]*w[j];
    dst[i]=dot;
    w+=width;
  }
}

F64 hq_block_out[2*ELIJAH_DIM];
F64 hq_block_mass[4*ELIJAH_Q_HEADS];
I64 hq_job_split;

U0 HQHead(ElijahModel *m,ElijahAct *a,I64 l,I64 pos,F64 scale,I64 h,I64 level,I64 start=0,I64 split=0) {
  I64 i,s,hd=m->head_dim,seq=a->seq,n=pos+1-start;
  I64 stride=(n+31)&~31,grp=m->q_heads/m->kv_heads;
  F64 qs,inv,vs,maxv,v,sum,peak;
  F64 *q,*ks,*vsc,*p=a->att+h*seq+start;
  F64 *mass;
  F64 *out=a->att_out+h*hd;
  Bool ok=FALSE;
  I16 *input=a->hq_input+h*seq+start;
  I32 *dot=a->hq_dot+h*seq+start;
  I8 *key,*val;
  I64 qwide[32];
  i=h/grp;
  key=a->hq_k[l]+(i*seq+start)*hd;
  val=a->hq_v[l]+i*seq*hd+start;
  ks=a->hq_ks[l]+i*seq+start;
  vsc=a->hq_vs[l]+i*seq+start;
  q=a->q+h*hd;
  if (level<ELIJAH_SSE2 || hd!=32 || !HQQuant(q,NULL,32,input,qwide,&qs)) {
    qs=HQScale(q,hd,127.0);
    inv=1.0/qs;
    for (i=0;i<hd;i++) input[i]=ToI64(q[i]*inv);
  }
  if (level!=ELIJAH_SSE2 || hd!=32 || !ElijahDot32(dot,input,key,n))
    HQDots(dot,input,key,hd,n,level);
  if (split) {
    out=hq_block_out+(split-1)*hd;
    mass=hq_block_mass+(split-1)*2;
    if (level>=ELIJAH_SSE2) ok=HQSplitProbs(input,dot,ks,vsc,p,n,qs*scale,&vs,mass);
  } else if (level>=ELIJAH_SSE2) ok=HQProbs(input,dot,ks,vsc,p,n,qs*scale,&vs);
  if (!ok) {
    maxv=-1.0e9;
    qs*=scale;
    for (s=0;s<n;s++) {
      v=ToF64(dot[s])*ks[s]*qs;
      p[s]=v;
      if (v>maxv) maxv=v;
    }
    sum=0.0;
    peak=1.0e-12;
    for (s=0;s<n;s++) {
      v=HQExpNeg(p[s]-maxv);
      sum+=v;
      v*=vsc[s];
      p[s]=v;
      if (v>peak) peak=v;
    }
    // 4095 * 127 * 2048 still fits in i32
    vs=peak/4095.0;
    inv=1.0/vs;
    for (s=0;s<n;s++) input[s]=ToI64(p[s]*inv);
    for (;s<stride;s++) input[s]=0;
    vs/=sum;
    if (split) { mass[0]=maxv; mass[1]=sum; }
  }
  if (level!=ELIJAH_SSE2 ||
      !ElijahDotsSSE2Stride(dot,input,val,stride,hd,seq))
    for (i=0;i<hd;i++) HQDots(dot+i,input,val+i*seq,stride,1,level);
  for (i=0;i<hd;i++) out[i]=ToF64(dot[i])*vs;
}

ElijahModel *hq_job_model;
ElijahAct *hq_job_act;
I64 hq_job_layer,hq_job_pos,hq_job_cores;
F64 hq_job_scale;

U0 HQWorker(I64 cid,I64 cpu_level) {
  I64 h,level=g_lin_simd;
  if (level>cpu_level) level=cpu_level;
  if (hq_job_split) {
    h=cid&3;
    if (cid<4) HQHead(hq_job_model,hq_job_act,hq_job_layer,hq_job_split-1,hq_job_scale,h,level,0,cid+1);
    else HQHead(hq_job_model,hq_job_act,hq_job_layer,hq_job_pos,hq_job_scale,h,level,hq_job_split,cid+1);
    return;
  }
  for (h=cid;h<hq_job_model->q_heads;h+=hq_job_cores)
    HQHead(hq_job_model,hq_job_act,hq_job_layer,hq_job_pos,hq_job_scale,h,level);
}

U0 HQAttend(ElijahModel *m,ElijahAct *a,I64 l,I64 pos,F64 scale) {
  I64 c,i,d=m->dim,n=g_lin_ncores;
  F64 delta,w0,w1;
  hq_job_split=0;
  if (n>m->q_heads) n=m->q_heads;
  if (n<2 || pos<HQ_PARALLEL_POS) {
    for (c=0;c<m->q_heads;c++) HQHead(m,a,l,pos,scale,c,g_lin_simd);
    return;
  }
  if (g_lin_ncores>=8 && pos>=HQ_SPLIT_POS && m->q_heads==4 && m->head_dim==32 && d==128 && g_lin_simd==ELIJAH_SSE2) {
    // align the split so padding cannot overwrite the next block
    hq_job_split=((pos+1)/2)&~31;
    n=8;
  }
  hq_job_model=m;
  hq_job_act=a;
  hq_job_layer=l;
  hq_job_pos=pos;
  hq_job_scale=scale;
  hq_job_cores=n;
  g_lin_aux=&HQWorker;
  for (c=1;c<n;c++) g_lin_go[c*ELIJAH_GO_STRIDE]=1;
  HQWorker(0,g_lin_simd_max);
  for (c=1;c<n;c++) while (g_lin_go[c*ELIJAH_GO_STRIDE]) PAUSE;
  g_lin_aux=NULL;
  // put both sums on the same exp scale before mixing the outputs
  if (hq_job_split) {
    for (c=0;c<4;c++) {
      delta=hq_block_mass[c*2]-hq_block_mass[c*2+8];
      w0=hq_block_mass[c*2+1]; w1=hq_block_mass[c*2+9];
      if (delta>0.0) w1*=Exp(-delta);
      else w0*=Exp(delta);
      w0=w0/(w0+w1); w1=1.0-w0;
      for (i=c*32;i<(c+1)*32;i++) a->att_out[i]=hq_block_out[i]*w0+hq_block_out[i+128]*w1;
    }
  }
}
// inspired by turboquant, no code reused
// https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
