//+------------------------------------------------------------------+
//|                                                 AlphaGen_Pool.cl |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/25939 |
//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
//| AGPoolEvaluate - Evaluate one formula across the market          |
//+------------------------------------------------------------------+
inline void AGPoolEvaluate(__global const float*market,
                           __global const float *tokens,const int length,
                           __global const float *cfg,__global float*stack,
                           __global float       *validity,__global float*result,
                           __global float       *status)
  {
//--- one work item owns the complete causal recurrence, including rolling
//--- nodes. Parallel work items must not read nodes still being produced.
   int          w=(int)cfg[AG_CFG_W];
   int          depth=0;
   int          capacity=(int)cfg[AG_CFG_MAX_TOKENS]+1;
   __global int *types=(__global int*)validity;
   __global int *lookback=types+capacity;
   __global int *dependent=lookback+capacity;
   int          syntax=length>=2&&length<capacity;

   for(int k=0;k<length&&syntax;k++)
     {
      float raw_token=tokens[k];

      if(!isfinite(raw_token)||raw_token<0.0f||raw_token>=(float)AG_VOCABULARY||
         raw_token!=floor(raw_token))
        {
         syntax=0;
         break;
        }
      int token=AGSemantic((int)raw_token);

      if(k==length-1)
         syntax=token==AG_STOP&&depth==1&&types[0]==0&&dependent[0];
      else
        {
         depth=AGApplyToken(token,cfg,types,lookback,dependent,depth);

         if(depth<0)
            syntax=0;
        }
     }

   if(!syntax)
     {
      for(int i=0;i<w;i++)
        {
         result[i]=0.0f;
         status[i]=AG_TECHNICAL;
        }
      return;
     }
   depth=0;

   for(int k=0;k<length;k++)
     {
      int token=AGSemantic((int)tokens[k]);

      if(token==AG_STOP)
         break;

      if((token>=AG_OPEN&&token<AG_ABS)||AGSeries(token)||token>=37)
        {
         for(int i=0;i<w;i++)
           {
            float x=token>=37?(float)(token-36):AGSeries(token)?market[AGChannel(token)*w+i]:
                    token<AG_INTERVAL_FIRST?cfg[AG_CFG_CONSTANTS+token-AG_CONSTANT_FIRST]:
                    cfg[AG_CFG_INTERVALS+token-AG_INTERVAL_FIRST];
            stack[depth*w+i]=x;
            validity[depth*w+i]=isfinite(x)?AG_OK:AG_INVALID;
           }
         depth++;
         continue;
        }

      if(AGUnary(token))
        {
         for(int i=0;i<w;i++)
           {
            int   p=(depth-1)*w+i;
            float x=stack[p];

            if(validity[p]!=AG_OK)
               continue;

            if(token==AG_LOG&&!(x>0.0f))
               validity[p]=AG_INVALID;
            else
               stack[p]=token==AG_ABS?fabs(x):token==AG_SIGN?sign(x):token==35?x*x:log(x);

            if(!isfinite(stack[p]))
               validity[p]=AG_INVALID;
           }
         continue;
        }

      if(token>=AG_ADD&&token<=AG_DIV)
        {
         for(int i=0;i<w;i++)
           {
            int   l=(depth-2)*w+i;
            int   r=(depth-1)*w+i;
            int   s=max((int)validity[l],(int)validity[r]);
            float a=stack[l];
            float b=stack[r];
            float x=0.0f;

            if(s==AG_OK)
              {
               if(token==AG_DIV&&b==0.0f)
                  s=AG_INVALID;
               else
                  x=token==AG_ADD?a+b:token==AG_SUB?a-b:token==AG_MUL?a*b:a/b;

               if(!isfinite(x))
                  s=AG_INVALID;
              }
            stack[l]=x;
            validity[l]=(float)s;
           }
         depth--;
         continue;
        }
      int pair=(token==AG_CORR||token==AG_COV);
      int slot=depth-(pair?3:2);
      int n=(int)stack[(depth-1)*w];

      //--- descending evaluation preserves the original operand rows.
      for(int i=w-1;i>=0;i--)
        {
         int   begin=i-n+((token==AG_REF||token==AG_DELTA)?0:1);
         int   p=slot*w+i;
         int   s=AG_OK;
         float x=0.0f;

         if(begin<0)
           {
            validity[p]=AG_SKIP;
            stack[p]=x;
            continue;
           }

         if(token==AG_REF||token==AG_DELTA)
           {
            s=(int)validity[slot*w+begin];

            if(token==AG_DELTA)
               s=max(s,(int)validity[p]);
            x=token==AG_REF?stack[slot*w+begin]:stack[p]-stack[slot*w+begin];
           }
         else
           {
            float a=0.0f;
            float b=0.0f;
            float mx=0.0f;
            float my=0.0f;
            float xx=0.0f;
            float yy=0.0f;
            float xy=0.0f;
            float lo=stack[slot*w+begin];
            float hi=lo;

            for(int j=begin;j<=i;j++)
              {
               s=max(s,(int)validity[slot*w+j]);
               a=fmax(a,fabs(stack[slot*w+j]));

               if(pair)
                 {
                  s=max(s,(int)validity[(slot+1)*w+j]);
                  b=fmax(b,fabs(stack[(slot+1)*w+j]));
                 }
               lo=fmin(lo,stack[slot*w+j]);
               hi=fmax(hi,stack[slot*w+j]);
              }

            if(token==AG_MIN)
               x=lo;
            else
               if(token==AG_MAX)
                  x=hi;
               else
                 {
                  if(a==0.0f)
                     a=1.0f;

                  if(b==0.0f)
                     b=1.0f;

                  for(int j=begin;j<=i;j++)
                    {
                     mx+=stack[slot*w+j]/a/(float)n;

                     if(pair)
                        my+=stack[(slot+1)*w+j]/b/(float)n;
                    }

                  for(int j=begin;j<=i;j++)
                    {
                     float dx=stack[slot*w+j]/a-mx;
                     float dy=pair?stack[(slot+1)*w+j]/b-my:0.0f;
                     xx+=dx*dx/(float)n;
                     yy+=dy*dy/(float)n;
                     xy+=dx*dy/(float)n;
                    }

                  if(token==AG_MEAN)
                     x=mx*a;
                  else
                     if(token==AG_STD)
                        x=sqrt(xx)*a;
                     else
                        if(token==AG_COV)
                           x=(xy*a)*b;
                        else
                           if(xx>0.0f&&yy>0.0f)
                              x=xy/sqrt(xx)/sqrt(yy);
                           else
                              s=max(s,AG_SKIP);
                 }
           }

         if(s==AG_OK&&!isfinite(x))
            s=AG_INVALID;
         stack[p]=x;
         validity[p]=(float)s;
        }
      depth-=pair?2:1;
     }

   for(int i=0;i<w;i++)
     {
      result[i]=stack[i];
      status[i]=validity[i];
     }
  }
//+------------------------------------------------------------------+
//| AGPoolEvaluateBatch - One independent formula per workgroup;...  |
//+------------------------------------------------------------------+
__kernel void AGPoolEvaluateBatch(__global const float*market,
                                  __global const float *candidates,const int batch,
                                  __global const float *cfg,__global float*workspace,
                                  __global float       *evaluated)
  {
   int candidate=(int)get_group_id(0);

   if(candidate>=batch)
      return; // Uniform for the whole group, before barriers.
   int                  w=(int)cfg[AG_CFG_W];
   int                  t=(int)cfg[AG_CFG_MAX_TOKENS];
   int                  stride=4+AG_VOCABULARY;
   size_t               work_stride=(size_t)w*t+max(w*t,3*(t+1));
   __global const float *packed=candidates+(size_t)candidate*(1+(size_t)t*stride);
   __global float       *stack=workspace+(size_t)candidate*work_stride;
   __global float       *result=evaluated+(size_t)candidate*2*w;
   __local int          syntax;
   AGFormulaEvaluate(market,packed+1,(int)packed[0],cfg,stack,stack+w*t,
                     result,result+w,stride,&syntax);
  }
//+------------------------------------------------------------------+
//| AGPoolStandardize - Stable affine FP32 fit. Small raw...         |
//+------------------------------------------------------------------+
inline void AGPoolStandardize(__global const float*input,
                              __global const float *validity,
                              const int            offset,const int count,
                              __global const float *cfg,
                              __global float       *normalized,
                              __global float       *statistics,const int stats_offset)
  {

   __global float *s=statistics+stats_offset;
   s[AG_STAT_STATUS]=AG_SKIP;
   s[AG_STAT_VALID]=0.0f;

   if(count<1)
      return;

   float a=0.0f;

   for(int i=0;i<count;i++)
     {
      if(validity[offset+i]!=AG_OK)
        {
         s[AG_STAT_STATUS]=validity[offset+i];
         return;
        }

      if(!isfinite(input[offset+i]))
        {
         s[AG_STAT_STATUS]=AG_INVALID;
         return;
        }
      a=fmax(a,fabs(input[offset+i]));
     }

   if(!(a>0.0f))
      return;

   float origin=input[offset]/a;
   float b=0.0f;

   for(int i=0;i<count;i++)
      b=fmax(b,fabs(input[offset+i]/a-origin));

   if(!(b>0.0f))
      return;

   float mean=0.0f;

   for(int i=0;i<count;i++)
      mean+=(input[offset+i]/a-origin)/b/(float)count;
   float variance=0.0f;

   for(int i=0;i<count;i++)
     {
      float d=(input[offset+i]/a-origin)/b-mean;
      variance+=d*d/(float)count;
     }

   if(!isfinite(variance)||variance<=cfg[AG_CFG_EPS_VAR])
      return;

   float sd=sqrt(variance);

   for(int i=0;i<count;i++)
      normalized[i]=((input[offset+i]/a-origin)/b-mean)/sd;
   s[AG_STAT_SCALE]=a;
   s[AG_STAT_ORIGIN]=origin;
   s[AG_STAT_DIFF_SCALE]=b;
   s[AG_STAT_MEAN]=mean;
   s[AG_STAT_STD]=sd;
   s[AG_STAT_STATUS]=AG_OK;
   s[AG_STAT_VALID]=(float)count;
  }
//+------------------------------------------------------------------+
//| AGPoolRidge - Ridge fit on standardized columns/target using...  |
//+------------------------------------------------------------------+
inline void AGPoolRidge(__global const float*z,__global const float*target,
                        const int            count,const int columns,
                        __global const float *cfg,__global float*scratch,
                        __global float       *weights,__global float*metrics)
  {

   metrics[0]=AG_TECHNICAL;
   metrics[1]=0.0f;
   metrics[2]=0.0f;

   if(count<1||columns<1)
      return;

   __global float *rhs=scratch+columns*columns;

   for(int i=0;i<columns;i++)
     {
      float c=0.0f;

      for(int t=0;t<count;t++)
         c+=z[i*count+t]*target[t]/(float)count;
      rhs[i]=c;

      for(int j=0;j<=i;j++)
        {
         float r=0.0f;

         for(int t=0;t<count;t++)
            r+=z[i*count+t]*z[j*count+t]/(float)count;

         if(i==j)
            r+=cfg[AG_CFG_RIDGE];

         for(int k=0;k<j;k++)
            r-=scratch[i*columns+k]*scratch[j*columns+k];

         if(i==j)
           {
            if(!(r>0.0f)||!isfinite(r))
               return;

            scratch[i*columns+j]=sqrt(r);
           }
         else
            scratch[i*columns+j]=r/scratch[j*columns+j];
        }
     }

   for(int i=0;i<columns;i++)
     {
      float x=rhs[i];

      for(int j=0;j<i;j++)
         x-=scratch[i*columns+j]*weights[j];
      weights[i]=x/scratch[i*columns+i];
     }

   for(int i=columns-1;i>=0;i--)
     {
      float x=weights[i];

      for(int j=i+1;j<columns;j++)
         x-=scratch[j*columns+i]*weights[j];
      weights[i]=x/scratch[i*columns+i];

      if(!isfinite(weights[i]))
         return;
     }
   float mean=0.0f;

   for(int t=0;t<count;t++)
     {
      float a=0.0f;

      for(int j=0;j<columns;j++)
         a+=weights[j]*z[j*count+t];
      mean+=a/(float)count;
     }
   float covariance=0.0f;
   float variance=0.0f;

   for(int t=0;t<count;t++)
     {
      float a=0.0f;

      for(int j=0;j<columns;j++)
         a+=weights[j]*z[j*count+t];
      a-=mean;
      covariance+=a*target[t]/(float)count;
      variance+=a*a/(float)count;
     }
   float ic=variance>cfg[AG_CFG_EPS_VAR]?covariance/sqrt(variance):0.0f;

   if(!isfinite(ic))
      return;

   metrics[0]=AG_OK;
   metrics[1]=ic;
   metrics[2]=variance>cfg[AG_CFG_EPS_VAR]?1.0f:0.0f;
  }
//+------------------------------------------------------------------+
//| Duration-aware GAE, with immutable value targets across passes.  |
//| Banks: header [count,next_id limbs(4),version limbs(4),ready],   |
//| then records [length,id limbs(4),tokens[max],                    |
//| affine statistics[7],weight].                                    |
//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
//| AGPoolStride - Return the formula record width                   |
//+------------------------------------------------------------------+
inline int AGPoolStride(__global const float*cfg)
  {
   return(13+(int)cfg[AG_CFG_MAX_TOKENS]);
  }
//+------------------------------------------------------------------+
//| AGPoolBankSize - Return the size of a pool bank                  |
//+------------------------------------------------------------------+
inline int AGPoolBankSize(__global const float*cfg)
  {
   return(10+((int)cfg[AG_CFG_POOL]+1)*AGPoolStride(cfg));
  }
//+------------------------------------------------------------------+
//| AGPoolRingSize - Return the size of a factor ring                |
//+------------------------------------------------------------------+
inline int AGPoolRingSize(__global const float*cfg)
  {
   return(11+(int)cfg[AG_CFG_NORM_WINDOW]+(int)cfg[AG_CFG_CONTEXT]);
  }
//+------------------------------------------------------------------+
//| AGPoolIncrement - Implement AGPoolIncrement                      |
//+------------------------------------------------------------------+
inline int AGPoolIncrement(__global float*id)
  {
   for(int i=0;i<4;i++)
     {
      if(id[i]<65535.0f)
        {
         id[i]+=1.0f;

         return(1);
        }
      id[i]=0.0f;
     }

   return(0);
  }
//+------------------------------------------------------------------+
//| AGPoolIDGreater - Implement AGPoolIDGreater                      |
//+------------------------------------------------------------------+
inline int AGPoolIDGreater(__global const float *a,__global const float *b)
  {
   for(int i=3; i>=0; i--)
     {
      if(a[i]!=b[i])
         return(a[i]>b[i]);
     }
   return(0);
  }
//+------------------------------------------------------------------+
//| AGPoolCopyValues - Implement AGPoolCopyValues                    |
//+------------------------------------------------------------------+
inline void AGPoolCopyValues(__global const float *a,__global float *b,int n)
  {
   for(int i=0; i<n; i++)
      b[i]=a[i];
  }
//+------------------------------------------------------------------+
//| AGPoolAffine - Implement AGPoolAffine                            |
//+------------------------------------------------------------------+
inline float AGPoolAffine(float x,__global const float *s)
  {
   return((x / s[0]-s[1]) / s[2]-s[3]) / s[4];
  }

//--- scratch layout: stack W*T, validity max(W*T,3*(T+1)), result W,
//--- status W, target W, target-valid W, standardized-target N, target-stat 7,
//--- standardized columns (K+1)*N, solve (K+1)*(K+2), weights K+1, metrics 3.
//+------------------------------------------------------------------+
//| AGPoolFitCached - Implement AGPoolFitCached                      |
//+------------------------------------------------------------------+
inline int AGPoolFitCached(__global const float*market,__global const float*cfg,
                           __global float       *bank,__global float*work,
                           __global const float *candidates,const int batch,__global const float*evaluated)
  {
   int            w=(int)cfg[AG_CFG_W];
   int            t=(int)cfg[AG_CFG_MAX_TOKENS];
   int            n=(int)cfg[AG_CFG_IC_WINDOW];
   int            h=(int)cfg[AG_CFG_HORIZON];
   int            cap=(int)cfg[AG_CFG_POOL]+1;
   int            stride=AGPoolStride(cfg);
   int            offset=w-h-n;
   __global float *stack=work;
   __global float *valid=stack+w*t;
   __global float *raw=valid+max(w*t,3*(t+1));
   __global float *status=raw+w;
   __global float *target=status+w;
   __global float *tv=target+w;
   __global float *y=tv+w;
   __global float *yst=y+n;
   __global float *z=yst+7;
   __global float *solve=z+cap*n;
   __global float *weights=solve+cap*(cap+1);
   __global float *metric=weights+cap;
   int            count=(int)bank[0];
   metric[0]=AG_SKIP;
   metric[1]=0.0f;
   metric[2]=0.0f;

   for(int i=0;i<w;i++)
     {
      target[i]=0.0f;
      tv[i]=AG_SKIP;
     }

   for(int i=offset;i<w-h;i++)
     {
      float p=market[3*w+i];
      float q=market[3*w+i+h];

#ifdef AE_NORMALIZED
      if(!isfinite(p)||!isfinite(q))
         return(AG_TECHNICAL);
      target[i]=q-p;
#else
      if(!(p>0.0f)||!(q>0.0f)||!isfinite(p)||!isfinite(q))
         return(AG_TECHNICAL);
      target[i]=q/p-1.0f;
#endif
      tv[i]=isfinite(target[i])?AG_OK:AG_TECHNICAL;
     }
   AGPoolStandardize(target,tv,offset,n,cfg,y,yst,0);

   if(yst[5]!=AG_OK)
      return(AG_SKIP);

   if(count==0)
     {
      metric[0]=AG_OK;

      return(AG_OK);
     }

   for(int j=0;j<count;j++)
     {
      __global float *record=bank+10+j*stride;

      //--- match by tokens, never pool position: earlier commits can evict/reorder records.
      int cached=-1;
      int token_stride=4+AG_VOCABULARY;

      for(int c=0;c<batch&&cached<0;c++)
        {
         __global const float *packed=candidates+(size_t)c*(1+(size_t)t*token_stride);
         int                  same=record[0]==packed[0];

         for(int k=0;k<(int)record[0]&&same;k++)
            same=record[5+k]==packed[1+k*token_stride];

         if(same)
            cached=c;
        }

      if(cached>=0)
        {
         __global const float *values=evaluated+(size_t)cached*2*w;

         for(int i=0;i<w;i++)
           {
            raw[i]=values[i];
            status[i]=values[w+i];
           }
        }
      else
         AGPoolEvaluate(market,record+5,(int)record[0],cfg,stack,valid,raw,status);
      AGPoolStandardize(raw,status,offset,n,cfg,z+j*n,record+5+t,0);

      if(record[10+t]!=AG_OK)
         return(int)record[10+t];
     }
   AGPoolRidge(z,y,n,count,cfg,solve,weights,metric);

   if(metric[0]!=AG_OK)
      return(AG_TECHNICAL);

//--- re-standardize the aggregate before deciding degeneracy. Tiny signed
//--- ridge weights must not make a distinguishable aggregate untradable.
   for(int i=0;i<n;i++)
     {
      float a=0.0f;

      for(int j=0;j<count;j++)
         a+=weights[j]*z[j*n+i];
      raw[i]=a;
      status[i]=AG_OK;
     }
   AGPoolStandardize(raw,status,0,n,cfg,target,yst,0);
   metric[1]=0.0f;
   metric[2]=yst[5]==AG_OK?1.0f:0.0f;

   if(metric[2]>0.0f)
      for(int i=0;i<n;i++)
         metric[1]+=target[i]*y[i]/(float)n;

   if(!isfinite(metric[1]))
      return(AG_TECHNICAL);

   for(int j=0;j<count;j++)
      bank[10+j*stride+12+t]=weights[j];
   bank[9]=1.0f;

   return(AG_OK);
  }
//+------------------------------------------------------------------+
//| AGPoolFit - Implement AGPoolFit                                  |
//+------------------------------------------------------------------+
inline int AGPoolFit(__global const float *market,__global const float *cfg,
                     __global float *bank,__global float *work)
  {
   return(AGPoolFitCached(market,cfg,bank,work,work,0,work));
  }
//+------------------------------------------------------------------+
//| AGPoolCandidateCached - Implement AGPoolCandidateCached          |
//+------------------------------------------------------------------+
void AGPoolCandidateCached(__global const float*market,__global const float*tokens,
                           const int            length,const int token_stride,__global const float*cfg,
                           __global float       *banks,__global float*work,__global float*control,
                           __global const float *candidates,const int batch,__global const float*evaluated)
  {
   int            size=AGPoolBankSize(cfg);
   int            stride=AGPoolStride(cfg);
   int            t=(int)cfg[AG_CFG_MAX_TOKENS];
   int            cap=(int)cfg[AG_CFG_POOL]+1;
   int            w=(int)cfg[AG_CFG_W];
   int            n=(int)cfg[AG_CFG_IC_WINDOW];
   int            mi=w*t+max(w*t,3*(t+1))+4*w+n+7+cap*n+cap*(cap+1)+cap;
   __global float *prepared=banks;
   __global float *scratch=banks+2*size;
   control[AG_POOL_PREPARED_COUNT]=prepared[0];
   control[AG_POOL_ACTIVE_COUNT]=banks[size];
   control[AG_POOL_STATUS]=AG_SKIP;
   control[AG_POOL_REWARD_READY]=0.0f;
   control[AG_POOL_PUBLISHED]=0.0f;
   control[AG_POOL_SIGNAL_READY]=0.0f;

   if(length<2||length>t)
     {
      control[0]=AG_TECHNICAL;
      return;
     }

//--- scratch is persisted and validated alongside Prepared/Active. Every
//--- rejected transaction must restore a complete valid snapshot, including
//--- count, ready flag and records partially updated by AGPoolFit.
   AGPoolCopyValues(prepared,scratch,size);
   int baseline=AGPoolFitCached(market,cfg,scratch,work,candidates,batch,evaluated);

   if(baseline!=AG_OK)
     {
      AGPoolCopyValues(prepared,scratch,size);
      control[0]=baseline==AG_INVALID?AG_TECHNICAL:baseline;
      return;
     }
   float baseline_ic=work[mi+1];
   int   count=(int)scratch[0];
   int   duplicate=0;

   for(int j=0;j<count;j++)
     {
      __global float *r=scratch+10+j*stride;
      int            same=(int)r[0]==length;

      for(int k=0;k<length&&same;k++)
         same=r[5+k]==tokens[k*token_stride];

      if(same)
         duplicate=1;
     }

   if(duplicate)
     {
      AGPoolCopyValues(scratch,prepared,size);
      control[0]=AG_OK;
      control[1]=baseline_ic;
      control[2]=1.0f;
      return;
     }
   __global float *candidate=scratch+10+count*stride;
   candidate[0]=(float)length;
   AGPoolCopyValues(scratch+1,candidate+1,4);

   for(int k=0;k<t;k++)
      candidate[5+k]=k<length?tokens[k*token_stride]:AG_PAD;
   scratch[0]=(float)(count+1);
   int result=AGPoolFitCached(market,cfg,scratch,work,candidates,batch,evaluated);

   if(result!=AG_OK)
     {
      AGPoolCopyValues(prepared,scratch,size);
      control[0]=result;

      if(result==AG_INVALID)
        {
         control[1]=cfg[AG_CFG_INVALID_TOKEN_REWARD];
         control[2]=1.0f;
        }
      return;
     }

   if(count+1>cap-1)
     {
      int remove=count;

      for(int j=0;j<count;j++)
        {
         float a=fabs(scratch[10+j*stride+12+t]);
         float b=fabs(scratch[10+remove*stride+12+t]);

         if(a<b||(a==b&&remove!=count&&AGPoolIDGreater(scratch+11+j*stride,scratch+11+remove*stride)))
            remove=j;
        }

      if(remove==count)
        {
         AGPoolCopyValues(prepared,scratch,size);
         control[0]=AG_OK;
         control[1]=baseline_ic;
         control[2]=1.0f;
         return;
        }

      for(int j=remove;j<count;j++)
         AGPoolCopyValues(scratch+10+(j+1)*stride,scratch+10+j*stride,stride);
      scratch[0]=(float)count;
      result=AGPoolFitCached(market,cfg,scratch,work,candidates,batch,evaluated);

      if(result!=AG_OK)
        {
         AGPoolCopyValues(prepared,scratch,size);
         control[0]=AG_TECHNICAL;
         return;
        }
     }

   if(!AGPoolIncrement(scratch+1))
     {
      AGPoolCopyValues(prepared,scratch,size);
      control[0]=AG_TECHNICAL;
      return;
     }
   AGPoolCopyValues(scratch,prepared,size);
   control[6]=prepared[0];
   control[0]=AG_OK;
   control[1]=work[mi+1];
   control[2]=1.0f;
  }
//+------------------------------------------------------------------+
//| AGPoolCandidate - Implement AGPoolCandidate                      |
//+------------------------------------------------------------------+
void AGPoolCandidate(__global const float*market,__global const float*tokens,
                     const int      length,const int token_stride,__global const float*cfg,
                     __global float *banks,__global float*work,__global float*control)
  {AGPoolCandidateCached(market,tokens,length,token_stride,cfg,banks,work,control,work,0,work);}

//--- cooperative commit helpers. Every caller participates with the complete group.
//--- reductions use local memory only; local size is a power of two, at most 64.
//+------------------------------------------------------------------+
//| AGPoolReduce - Reduce group values in local memory without...    |
//+------------------------------------------------------------------+
inline float AGPoolReduce(float value,__local float*scratch,const int operation)
  {
   int lane=get_local_id(0);
   int lanes=get_local_size(0);
   scratch[lane]=value;
   barrier(CLK_LOCAL_MEM_FENCE);

   for(int step=lanes/2;step>0;step/=2)
     {
      if(lane<step)
         scratch[lane]=operation==0?scratch[lane]+scratch[lane+step]:
                       operation==1?fmax(scratch[lane],scratch[lane+step]):
                       fmin(scratch[lane],scratch[lane+step]);
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   float result=scratch[0];
   barrier(CLK_LOCAL_MEM_FENCE);

//--- no lane may overwrite scratch before all read.
   return(result);
  }
//+------------------------------------------------------------------+
//| AGPoolCopyGroup - Copy independent values cooperatively and...   |
//+------------------------------------------------------------------+
inline void AGPoolCopyGroup(__global const float*source,__global float*destination,const int count)
  {
   for(int i=get_local_id(0);i<count;i+=get_local_size(0))
      destination[i]=source[i];
   barrier(CLK_GLOBAL_MEM_FENCE);
  }
//+------------------------------------------------------------------+
//| AGPoolStandardizeGroup - Normalize rows with parallel terms...   |
//+------------------------------------------------------------------+
inline void AGPoolStandardizeGroup(__global const float*input,__global const float*validity,
                                   const int      offset,const int count,__global const float*cfg,
                                   __global float *normalized,__global float*statistics,
                                   __local float  *reduce)
  {
   int lane=get_local_id(0);
   int lanes=get_local_size(0);

   if(lane==0)
     {
      statistics[AG_STAT_STATUS]=AG_SKIP;
      statistics[AG_STAT_VALID]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(count<1)
      return;

   float a=0.0f;
   float bad=(float)count;

   for(int i=lane;i<count;i+=lanes)
     {
      if(validity[offset+i]!=AG_OK||!isfinite(input[offset+i]))
         bad=fmin(bad,(float)i);
      a=fmax(a,fabs(input[offset+i]));
     }
   int first_bad=(int)AGPoolReduce(bad,reduce,2);

   if(first_bad<count)
     {
      if(lane==0)
         statistics[AG_STAT_STATUS]=validity[offset+first_bad]!=AG_OK?validity[offset+first_bad]:AG_INVALID;
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   a=AGPoolReduce(a,reduce,1);

   if(!(a>0.0f))
      return;

   float origin=input[offset]/a;
   float b=0.0f;

   for(int i=lane;i<count;i+=lanes)
      b=fmax(b,fabs(input[offset+i]/a-origin));
   b=AGPoolReduce(b,reduce,1);

   if(!(b>0.0f))
      return;

//--- compute terms in parallel, then preserve the scalar FP32 addition order.
//--- ill-conditioned ridge columns amplify changes in mean/variance rounding.
   float mean=0.0f;

   for(int base=0;base<count;base+=lanes)
     {
      int i=base+lane;
      reduce[lane]=i<count?(input[offset+i]/a-origin)/b/(float)count:0.0f;
      barrier(CLK_LOCAL_MEM_FENCE);

      if(lane==0)
         for(int j=0;j<min(lanes,count-base);j++)
            mean+=reduce[j];
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   mean=AGPoolReduce(mean,reduce,0);
   float variance=0.0f;

   for(int base=0;base<count;base+=lanes)
     {
      int   i=base+lane;
      float d=i<count?(input[offset+i]/a-origin)/b-mean:0.0f;
      reduce[lane]=d*d/(float)count;
      barrier(CLK_LOCAL_MEM_FENCE);

      if(lane==0)
         for(int j=0;j<min(lanes,count-base);j++)
            variance+=reduce[j];
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   variance=AGPoolReduce(variance,reduce,0);

   if(!isfinite(variance)||variance<=cfg[AG_CFG_EPS_VAR])
      return;

   float sd=sqrt(variance);

   for(int i=lane;i<count;i+=lanes)
      normalized[i]=((input[offset+i]/a-origin)/b-mean)/sd;

   if(lane==0)
     {
      statistics[AG_STAT_SCALE]=a;
      statistics[AG_STAT_ORIGIN]=origin;
      statistics[AG_STAT_DIFF_SCALE]=b;
      statistics[AG_STAT_MEAN]=mean;
      statistics[AG_STAT_STD]=sd;
      statistics[AG_STAT_STATUS]=AG_OK;
      statistics[AG_STAT_VALID]=(float)count;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
  }

//--- ring-only parallel sum variant; ridge normalization retains its addition order.
//+------------------------------------------------------------------+
//| AGPoolStandardizeRingGroup - Implement AGPoolStandardizeRingGroup|
//+------------------------------------------------------------------+
inline void AGPoolStandardizeRingGroup(__global const float*input,
                                       const int      offset,const int count,__global const float*cfg,
                                       __global float *statistics,
                                       __local float  *reduce)
  {
   int lane=get_local_id(0);
   int lanes=get_local_size(0);

   if(lane==0)
     {
      statistics[AG_STAT_STATUS]=AG_SKIP;
      statistics[AG_STAT_VALID]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(count<1)
      return;

   float a=0.0f;
   float bad=(float)count;

   for(int i=lane;i<count;i+=lanes)
     {
      if(!isfinite(input[offset+i]))
         bad=fmin(bad,(float)i);
      a=fmax(a,fabs(input[offset+i]));
     }
   int first_bad=(int)AGPoolReduce(bad,reduce,2);

   if(first_bad<count)
     {
      if(lane==0)
         statistics[AG_STAT_STATUS]=AG_INVALID;
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   a=AGPoolReduce(a,reduce,1);

   if(!(a>0.0f))
      return;

   float origin=input[offset]/a;
   float b=0.0f;

   for(int i=lane;i<count;i+=lanes)
      b=fmax(b,fabs(input[offset+i]/a-origin));
   b=AGPoolReduce(b,reduce,1);

   if(!(b>0.0f))
      return;

//--- ring normalization has no ridge-system sensitivity: reduce sums locally.
   float mean=0.0f;

   for(int i=lane;i<count;i+=lanes)
      mean+=(input[offset+i]/a-origin)/b/(float)count;
   mean=AGPoolReduce(mean,reduce,0);
   float variance=0.0f;

   for(int i=lane;i<count;i+=lanes)
     {
      float d=(input[offset+i]/a-origin)/b-mean;
      variance+=d*d/(float)count;
     }
   variance=AGPoolReduce(variance,reduce,0);

   if(!isfinite(variance)||variance<=cfg[AG_CFG_EPS_VAR])
      return;

   float sd=sqrt(variance);


   if(lane==0)
     {
      statistics[AG_STAT_SCALE]=a;
      statistics[AG_STAT_ORIGIN]=origin;
      statistics[AG_STAT_DIFF_SCALE]=b;
      statistics[AG_STAT_MEAN]=mean;
      statistics[AG_STAT_STD]=sd;
      statistics[AG_STAT_STATUS]=AG_OK;
      statistics[AG_STAT_VALID]=(float)count;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
  }

//--- the small triangular dependencies stay on the leader after parallel Gram/RHS construction.
//+------------------------------------------------------------------+
//| AGPoolSolveGroupLeader - Resolve the small Cholesky...           |
//+------------------------------------------------------------------+
inline int AGPoolSolveGroupLeader(__global float*matrix,__global float*rhs,
                                  __global float *weights,const int columns)
  {
   for(int i=0;i<columns;i++)
     {
      for(int j=0;j<=i;j++)
        {
         float r=matrix[i*columns+j];

         for(int k=0;k<j;k++)
            r-=matrix[i*columns+k]*matrix[j*columns+k];

         if(i==j)
           {
            if(!(r>0.0f)||!isfinite(r))
               return(AG_TECHNICAL);
            matrix[i*columns+j]=sqrt(r);
           }
         else
            matrix[i*columns+j]=r/matrix[j*columns+j];
        }
     }

   for(int i=0;i<columns;i++)
     {
      float x=rhs[i];

      for(int j=0;j<i;j++)
         x-=matrix[i*columns+j]*weights[j];
      weights[i]=x/matrix[i*columns+i];
     }

   for(int i=columns-1;i>=0;i--)
     {
      float x=weights[i];

      for(int j=i+1;j<columns;j++)
         x-=matrix[j*columns+i]*weights[j];
      weights[i]=x/matrix[i*columns+i];

      if(!isfinite(weights[i]))
         return(AG_TECHNICAL);
     }

   return(AG_OK);
  }
//+------------------------------------------------------------------+
//| AGPoolRidgeGroup - Build Gram/RHS in parallel and reduce...      |
//+------------------------------------------------------------------+
inline void AGPoolRidgeGroup(__global const float*z,__global const float*target,
                             const int      count,const int columns,__global const float*cfg,
                             __global float *scratch,__global float*weights,__global float*metrics,
                             __local float  *reduce,__local int*shared)
  {
   int lane=get_local_id(0);
   int lanes=get_local_size(0);

   if(lane==0)
     {
      metrics[0]=AG_TECHNICAL;
      metrics[1]=0.0f;
      metrics[2]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(count<1||columns<1)
      return;

   __global float *rhs=scratch+columns*columns;

//--- independent matrix cells and RHS entries run across the group.
   for(int cell=lane;cell<columns*columns+columns;cell+=lanes)
     {
      if(cell>=columns*columns)
        {
         int   i=cell-columns*columns;
         float c=0.0f;

         for(int t=0;t<count;t++)
            c+=z[i*count+t]*target[t]/(float)count;
         rhs[i]=c;
        }
      else
        {
         int i=cell/columns;
         int j=cell%columns;

         if(j>i)
            continue;
         float r=0.0f;

         for(int t=0;t<count;t++)
            r+=z[i*count+t]*z[j*count+t]/(float)count;
         scratch[cell]=r+(i==j?cfg[AG_CFG_RIDGE]:0.0f);
        }
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(lane==0)
      shared[0]=AGPoolSolveGroupLeader(scratch,rhs,weights,columns);
   barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);

   if(shared[0]!=AG_OK)
      return;

   float mean=0.0f;

   for(int t=lane;t<count;t+=lanes)
     {
      float a=0.0f;

      for(int j=0;j<columns;j++)
         a+=weights[j]*z[j*count+t];
      mean+=a/(float)count;
     }
   mean=AGPoolReduce(mean,reduce,0);
   float covariance=0.0f;
   float variance=0.0f;

   for(int t=lane;t<count;t+=lanes)
     {
      float a=0.0f;

      for(int j=0;j<columns;j++)
         a+=weights[j]*z[j*count+t];
      a-=mean;
      covariance+=a*target[t]/(float)count;
      variance+=a*a/(float)count;
     }
   covariance=AGPoolReduce(covariance,reduce,0);
   variance=AGPoolReduce(variance,reduce,0);
   float ic=variance>cfg[AG_CFG_EPS_VAR]?covariance/sqrt(variance):0.0f;

   if(lane==0&&isfinite(ic))
     {
      metrics[0]=AG_OK;
      metrics[1]=ic;
      metrics[2]=variance>cfg[AG_CFG_EPS_VAR]?1.0f:0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
  }
//+------------------------------------------------------------------+
//| AGPoolFitGroup - Fit the pool cooperatively, reusing cached...   |
//+------------------------------------------------------------------+
inline int AGPoolFitGroup(__global const float*market,__global const float*cfg,
                          __global float       *bank,__global float*work,
                          __global const float *candidates,const int batch,__global const float*evaluated,
                          __local float        *reduce,__local int*shared)
  {
   int            lane=get_local_id(0);
   int            lanes=get_local_size(0);
   int            w=(int)cfg[AG_CFG_W];
   int            t=(int)cfg[AG_CFG_MAX_TOKENS];
   int            n=(int)cfg[AG_CFG_IC_WINDOW];
   int            h=(int)cfg[AG_CFG_HORIZON];
   int            cap=(int)cfg[AG_CFG_POOL]+1;
   int            stride=AGPoolStride(cfg);
   int            offset=w-h-n;
   __global float *stack=work;
   __global float *valid=stack+w*t;
   __global float *raw=valid+max(w*t,3*(t+1));
   __global float *status=raw+w;
   __global float *target=status+w;
   __global float *tv=target+w;
   __global float *y=tv+w;
   __global float *yst=y+n;
   __global float *z=yst+7;
   __global float *solve=z+cap*n;
   __global float *weights=solve+cap*(cap+1);
   __global float *metric=weights+cap;
   int            count=(int)bank[0];

   if(lane==0)
     {
      metric[0]=AG_SKIP;
      metric[1]=0.0f;
      metric[2]=0.0f;
     }

   for(int i=lane;i<w;i+=lanes)
     {
      target[i]=0.0f;
      tv[i]=AG_SKIP;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
   float invalid=0.0f;

   for(int i=offset+lane;i<w-h;i+=lanes)
     {
      float p=market[3*w+i];
      float q=market[3*w+i+h];

#ifdef AE_NORMALIZED
      if(!isfinite(p)||!isfinite(q))
         invalid=1.0f;
      target[i]=q-p;
#else
      if(!(p>0.0f)||!(q>0.0f)||!isfinite(p)||!isfinite(q))
         invalid=1.0f;
      target[i]=q/p-1.0f;
#endif
      tv[i]=isfinite(target[i])?AG_OK:AG_TECHNICAL;
     }
   invalid=AGPoolReduce(invalid,reduce,1);
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(invalid>0.0f)
      return(AG_TECHNICAL);
   AGPoolStandardizeGroup(target,tv,offset,n,cfg,y,yst,reduce);

   if(yst[5]!=AG_OK)
      return(AG_SKIP);

   if(count==0)
     {
      if(lane==0)
         metric[0]=AG_OK;
      barrier(CLK_GLOBAL_MEM_FENCE);

      return(AG_OK);
     }

   for(int j=0;j<count;j++)
     {
      __global float *record=bank+10+j*stride;

      if(lane==0)
        {
         shared[1]=-1;
         int token_stride=4+AG_VOCABULARY;

         for(int c=0;c<batch&&shared[1]<0;c++)
           {
            __global const float *packed=candidates+(size_t)c*(1+(size_t)t*token_stride);
            int                  same=record[0]==packed[0];

            for(int k=0;k<(int)record[0]&&same;k++)
               same=record[5+k]==packed[1+k*token_stride];

            if(same)
               shared[1]=c;
           }
        }
      barrier(CLK_LOCAL_MEM_FENCE);
      int cached=shared[1];

      if(cached>=0)
        {
         __global const float *values=evaluated+(size_t)cached*2*w;

         for(int i=lane;i<w;i+=lanes)
           {
            raw[i]=values[i];
            status[i]=values[w+i];
           }
         barrier(CLK_GLOBAL_MEM_FENCE);
        }
      else
        {
         AGFormulaEvaluate(market,record+5,(int)record[0],cfg,stack,valid,raw,status,1,shared);
         barrier(CLK_GLOBAL_MEM_FENCE);
        }
      AGPoolStandardizeGroup(raw,status,offset,n,cfg,z+j*n,record+5+t,reduce);

      //--- snapshot the branch result before a rejected transaction restores bank records.
      int column_status=(int)record[10+t];
      barrier(CLK_GLOBAL_MEM_FENCE);

      if(column_status!=AG_OK)
         return(column_status);
     }
   AGPoolRidgeGroup(z,y,n,count,cfg,solve,weights,metric,reduce,shared);

   if(metric[0]!=AG_OK)
      return(AG_TECHNICAL);

   for(int i=lane;i<n;i+=lanes)
     {
      float a=0.0f;

      for(int j=0;j<count;j++)
         a+=weights[j]*z[j*n+i];
      raw[i]=a;
      status[i]=AG_OK;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
   AGPoolStandardizeGroup(raw,status,0,n,cfg,target,yst,reduce);
   float ic=0.0f;

   if(yst[5]==AG_OK)
      for(int i=lane;i<n;i+=lanes)
         ic+=target[i]*y[i]/(float)n;
   ic=AGPoolReduce(ic,reduce,0);

   if(lane==0)
     {
      metric[1]=ic;
      metric[2]=yst[5]==AG_OK?1.0f:0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(!isfinite(ic))
      return(AG_TECHNICAL);

   for(int j=lane;j<count;j+=lanes)
      bank[10+j*stride+12+t]=weights[j];

   if(lane==0)
      bank[9]=1.0f;
   barrier(CLK_GLOBAL_MEM_FENCE);

   return(AG_OK);
  }
//+------------------------------------------------------------------+
//| AGPoolCandidateGroup - Apply one ordered candidate transaction...|
//+------------------------------------------------------------------+
inline void AGPoolCandidateGroup(__global const float*market,__global const float*tokens,
                                 const int            length,const int token_stride,__global const float*cfg,
                                 __global float       *banks,__global float*work,__global float*control,
                                 __global const float *candidates,const int batch,__global const float*evaluated,
                                 __local float        *reduce,__local int*shared)
  {
   int            lane=get_local_id(0);
   int            lanes=get_local_size(0);
   int            size=AGPoolBankSize(cfg);
   int            stride=AGPoolStride(cfg);
   int            t=(int)cfg[AG_CFG_MAX_TOKENS];
   int            cap=(int)cfg[AG_CFG_POOL]+1;
   int            w=(int)cfg[AG_CFG_W];
   int            n=(int)cfg[AG_CFG_IC_WINDOW];
   int            mi=w*t+max(w*t,3*(t+1))+4*w+n+7+cap*n+cap*(cap+1)+cap;
   __global float *prepared=banks;
   __global float *scratch=banks+2*size;

   if(lane==0)
     {
      control[AG_POOL_PREPARED_COUNT]=prepared[0];
      control[AG_POOL_ACTIVE_COUNT]=banks[size];
      control[AG_POOL_STATUS]=AG_SKIP;
      control[AG_POOL_REWARD_READY]=0.0f;
      control[AG_POOL_PUBLISHED]=0.0f;
      control[AG_POOL_SIGNAL_READY]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(length<2||length>t)
     {
      if(lane==0)
         control[0]=AG_TECHNICAL;
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   AGPoolCopyGroup(prepared,scratch,size);
   int baseline=AGPoolFitGroup(market,cfg,scratch,work,candidates,batch,evaluated,reduce,shared);

   if(baseline!=AG_OK)
     {
      AGPoolCopyGroup(prepared,scratch,size);

      if(lane==0)
         control[0]=baseline==AG_INVALID?AG_TECHNICAL:baseline;
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   float baseline_ic=work[mi+1];
   int   count=(int)scratch[0];

   if(lane==0)
     {
      shared[1]=0;

      for(int j=0;j<count;j++)
        {
         __global float *r=scratch+10+j*stride;
         int            same=(int)r[0]==length;

         for(int k=0;k<length&&same;k++)
            same=r[5+k]==tokens[k*token_stride];

         if(same)
            shared[1]=1;
        }
     }
   barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);

   if(shared[1])
     {
      AGPoolCopyGroup(scratch,prepared,size);

      if(lane==0)
        {
         control[0]=AG_OK;
         control[1]=baseline_ic;
         control[2]=1.0f;
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   __global float *candidate=scratch+10+count*stride;

   if(lane==0)
     {
      candidate[0]=(float)length;
      AGPoolCopyValues(scratch+1,candidate+1,4);
      scratch[0]=(float)(count+1);
     }

   for(int k=lane;k<t;k+=lanes)
      candidate[5+k]=k<length?tokens[k*token_stride]:AG_PAD;
   barrier(CLK_GLOBAL_MEM_FENCE);
   int result=AGPoolFitGroup(market,cfg,scratch,work,candidates,batch,evaluated,reduce,shared);

   if(result!=AG_OK)
     {
      AGPoolCopyGroup(prepared,scratch,size);

      if(lane==0)
        {
         control[0]=result;

         if(result==AG_INVALID)
           {
            control[1]=cfg[AG_CFG_INVALID_TOKEN_REWARD];
            control[2]=1.0f;
           }
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }

   if(count+1>cap-1)
     {
      if(lane==0)
        {
         int remove=count;

         for(int j=0;j<count;j++)
           {
            float a=fabs(scratch[10+j*stride+12+t]);
            float b=fabs(scratch[10+remove*stride+12+t]);

            if(a<b||(a==b&&remove!=count&&AGPoolIDGreater(scratch+11+j*stride,scratch+11+remove*stride)))
               remove=j;
           }
         shared[2]=remove;
        }
      barrier(CLK_LOCAL_MEM_FENCE);
      int remove=shared[2];

      if(remove==count)
        {
         AGPoolCopyGroup(prepared,scratch,size);

         if(lane==0)
           {
            control[0]=AG_OK;
            control[1]=baseline_ic;
            control[2]=1.0f;
           }
         barrier(CLK_GLOBAL_MEM_FENCE);
         return;
        }

      //--- overlapping records must move in order, with a barrier between records.
      for(int j=remove;j<count;j++)
         AGPoolCopyGroup(scratch+10+(j+1)*stride,scratch+10+j*stride,stride);

      if(lane==0)
         scratch[0]=(float)count;
      barrier(CLK_GLOBAL_MEM_FENCE);
      result=AGPoolFitGroup(market,cfg,scratch,work,candidates,batch,evaluated,reduce,shared);

      if(result!=AG_OK)
        {
         AGPoolCopyGroup(prepared,scratch,size);

         if(lane==0)
            control[0]=AG_TECHNICAL;
         barrier(CLK_GLOBAL_MEM_FENCE);
         return;
        }
     }

   if(lane==0)
      shared[0]=AGPoolIncrement(scratch+1);
   barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);

   if(!shared[0])
     {
      AGPoolCopyGroup(prepared,scratch,size);

      if(lane==0)
         control[0]=AG_TECHNICAL;
      barrier(CLK_GLOBAL_MEM_FENCE);
      return;
     }
   AGPoolCopyGroup(scratch,prepared,size);

   if(lane==0)
     {
      control[6]=prepared[0];
      control[0]=AG_OK;
      control[1]=work[mi+1];
      control[2]=1.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);
  }

//--- commit in candidate order because a candidate is rewarded against the pool
//--- resulting from all previous candidates. Unconsumed candidates never enter PPO.
//+------------------------------------------------------------------+
//| AGPoolCommitBatch - Implement AGPoolCommitBatch                  |
//+------------------------------------------------------------------+
__kernel void AGPoolCommitBatch(__global const float*market,__global const float*candidates,
                                const int      batch,__global const float*cfg,
                                __global float *banks,__global float*work,
                                __global float *rings,__global float*control,
                                const int      first_row,const int capacity,
                                __global float *prefixes,__global float*masks,
                                __global float *samples,__global float*metadata,
                                __global float *gae,__global float*summary,__global const float*evaluated)
  {
   int           lane=get_local_id(0);
   int           i=(int)(get_global_offset(0)/get_local_size(0));
   __local float reduce[64];
   __local int   shared[4];
   int           maximum=(int)cfg[AG_CFG_MAX_TOKENS];
   int           token_stride=4+AG_VOCABULARY;
   int           target=(int)cfg[AG_CFG_TOKEN_ROLLOUT];
   int           row=i==0?first_row:(int)summary[2];
   int           processed=i==0?0:(int)summary[1];
   int           rejected=i==0?0:(int)summary[3];
   int           status=i==0?AG_OK:(int)summary[0];

//--- each dispatch applies one candidate against the preceding pool state.
//--- keep PPO rows and counters on the device between dispatches.
   do
     {
      if(i>=batch||row>=target||status!=AG_OK)
         break;
      __global const float *candidate=candidates+(size_t)i*(1+(size_t)maximum*token_stride);
      int                  length=(int)candidate[0];
      __global const float *tokens=candidate+1;

      if(length<2||length>maximum||tokens[(length-1)*token_stride]!=AG_STOP||
         length>capacity-row)
        {
         status=AG_TECHNICAL;
         break;
        }

      AGPoolCandidateGroup(market,tokens,length,token_stride,cfg,banks,work,control,candidates,batch,evaluated,reduce,shared);

      //--- no further barriers: the leader serializes PPO metadata and summary.
      if(lane!=0)
         return;

      processed++;

      if(control[AG_POOL_STATUS]==AG_TECHNICAL)
         rejected++;

      if(control[AG_POOL_REWARD_READY]!=1.0f)
         continue;

      for(int k=0;k<length;k++,row++)
        {
         __global const float *token=tokens+k*token_stride;
         __global float       *prefix=prefixes+(size_t)row*(maximum+1);
         __global float       *meta=metadata+(size_t)row*7;
         __global float       *transition=gae+(size_t)row*AG_GAE_FIELDS;
         int                  terminal=k==length-1;
         prefix[0]=AG_BOS;

         for(int j=0;j<k;j++)
            prefix[j+1]=tokens[j*token_stride];

         for(int j=0;j<AG_VOCABULARY;j++)
            masks[(size_t)row*AG_VOCABULARY+j]=token[4+j];
         samples[row]=token[0];
         meta[0]=token[1];
         meta[1]=token[2];
         meta[2]=token[3];
         meta[3]=token[1];
         meta[4]=0.0f;
         meta[5]=0.0f;
         meta[6]=0.0f;
         transition[AG_GAE_REWARD]=terminal?control[AG_POOL_REWARD]:0.0f;
         transition[AG_GAE_DELTA]=1.0f;
         transition[AG_GAE_VALUE]=token[3];
         transition[AG_GAE_NEXT]=terminal?0.0f:token[token_stride+3];
         transition[AG_GAE_BOOTSTRAP]=terminal?0.0f:1.0f;
         transition[AG_GAE_CONTINUE]=terminal?0.0f:1.0f;
         transition[AG_GAE_READY]=1.0f;
         summary[4+AG_POOL_CONTROL_SIZE+row-first_row]=(float)(k+1);
        }
     }
   while(false);
   if(lane!=0)
      return;

   summary[0]=(float)status;
   summary[1]=(float)processed;
   summary[2]=(float)row;
   summary[3]=(float)rejected;

   for(int j=0;j<AG_POOL_CONTROL_SIZE;j++)
      summary[4+j]=control[j];
  }

//--- modes: 0 candidate transaction; 1 pin Prepared for publication;
//--- 2 commit pinned pool/ring after external LSTM preparation; 3 abort pin.
//--- control: status,reward,reward_ready,published,signal_ready,active_ready,
//--- prepared_count,active_count.
//+------------------------------------------------------------------+
//| AGPoolTransaction - Implement AGPoolTransaction                  |
//+------------------------------------------------------------------+
__kernel void AGPoolTransaction(__global const float*market,__global const float*tokens,
                                const int      length,__global const float*cfg,
                                __global float *banks,__global float*work,
                                __global float *rings,__global float*control,const int mode,
                                __global float *signal,__global float*context)
  {
   if(get_group_id(0)!=0)
      return;

   int           lane=get_local_id(0);
   __local float reduce[64];
   __local int   shared[4];

   if(mode==0)
     {
      AGPoolCandidateGroup(market,tokens,length,1,cfg,banks,work,control,work,0,work,reduce,shared);
      return;
     }
   int size=AGPoolBankSize(cfg);
   int rs=AGPoolRingSize(cfg);

   if(mode==1)
     {
      __global float *prepared=banks;
      __global float *scratch=banks+2*size;
      __global float *pinned=banks+3*size;

      if(lane==0)
        {
         control[6]=prepared[0];
         control[7]=banks[size];
         control[0]=AG_SKIP;
         control[2]=0.0f;
         control[3]=0.0f;
         control[4]=0.0f;
         pinned[9]=0.0f;
        }
      barrier(CLK_GLOBAL_MEM_FENCE);

      if(prepared[0]<1.0f||prepared[9]!=1.0f)
         return;

      AGPoolCopyGroup(prepared,scratch,size);
      int refresh=AGPoolFitGroup(market,cfg,scratch,work,work,0,work,reduce,shared);

      if(refresh!=AG_OK)
        {
         AGPoolCopyGroup(prepared,scratch,size);

         if(lane==0)
            control[0]=refresh==AG_INVALID?AG_TECHNICAL:refresh;
         return;
        }
      AGPoolCopyGroup(scratch,pinned,size);
      AGPoolCopyGroup(scratch,prepared,size);

      for(int i=lane;i<rs;i+=get_local_size(0))
         rings[rs+i]=0.0f;
      if(lane==0)
         control[0]=AG_OK;
      return;
     }
   __global float *prepared=banks;
   __global float *active=banks+size;
   __global float *pinned=banks+3*size;

   if(lane==0)
     {
      control[6]=prepared[0];
      control[7]=active[0];
      control[0]=AG_SKIP;
      control[2]=0.0f;
      control[3]=0.0f;
      control[4]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(mode==2)
     {
      if(pinned[9]!=1.0f||rings[rs+2]<(float)((int)cfg[AG_CFG_CONTEXT])||rings[rs+10]!=AG_OK)
         return;

      if(lane==0)
        {
         AGPoolCopyValues(active+5,pinned+5,4);
         shared[0]=AGPoolIncrement(pinned+5);

         if(!shared[0])
            control[0]=AG_TECHNICAL;
        }
      barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);

      if(!shared[0])
         return;

      AGPoolCopyGroup(pinned,active,size);
      AGPoolCopyGroup(rings+rs,rings,rs);
      int nw=(int)cfg[AG_CFG_NORM_WINDOW];
      int nc=(int)cfg[AG_CFG_CONTEXT];
      AGPoolCopyGroup(rings+11+nw,context,nc);

      if(lane==0)
        {
         signal[0]=context[nc-1];
         control[7]=active[0];
         pinned[9]=0.0f;
         control[0]=AG_PUBLISHED;
         control[3]=1.0f;
         control[5]=1.0f;
        }
      return;
     }

   if(mode==AG_POOL_RESTART)
     {
      if(pinned[9]!=1.0f)
         return;

      for(int i=lane;i<rs;i+=get_local_size(0))
         rings[rs+i]=0.0f;

      if(lane==0)
         control[0]=AG_OK;
      return;
     }

   if(lane!=0)
      return;

   if(mode==3)
     {
      pinned[9]=0.0f;
      control[0]=AG_OK;
      return;
     }

   if(mode==4)
     {
      rings[2]=0.0f;
      control[0]=AG_OK;
      return;
     }
   control[0]=AG_TECHNICAL;
  }

//--- mode 0: advance active ring; 1: use frozen active statistics (warmup);
//--- 2: append publication score and one causal g when its window is full.
//+------------------------------------------------------------------+
//| AGPoolSignal - Implement AGPoolSignal                            |
//+------------------------------------------------------------------+
//+------------------------------------------------------------------+
//| AGPoolEvaluateHistory - One formula per group, bars per lane     |
//+------------------------------------------------------------------+
__kernel void AGPoolEvaluateHistory(__global const float*market,__global const float*cfg,
                                    __global const float*banks,__global float*evaluated,
                                    const int mode,const int count,const int start,
                                    const int tile,__local float*scratch)
  {
   const int formula=get_group_id(0);
   const int size=AGPoolBankSize(cfg);
   __global const float*bank=banks+(mode==2?3:1)*size;
   if(formula>=(int)bank[0]||bank[9]!=1.0f)
      return;
   const int tokens=(int)cfg[AG_CFG_MAX_TOKENS];
   const int halo=(int)cfg[AG_CFG_LOOKBACK];
   const int step=tile-halo;
   __local int syntax;
   __local float*valid=scratch+tokens*tile;
   __global const float*record=bank+10+formula*AGPoolStride(cfg);
   __global float*raw=evaluated+(size_t)formula*count*2;
   __global float*status=raw+count;
   for(int first=start;first<count;first+=step)
     {
      const int offset=max(0,first-halo);
      const int end=min(count,first+step);
      AGFormulaEvaluateLocal(market,record+5,(int)record[0],cfg,scratch,valid,
                             raw+offset,status+offset,1,&syntax,count,offset,end-offset,first-offset);
      barrier(CLK_LOCAL_MEM_FENCE);
     }
  }

//+------------------------------------------------------------------+
//|                                                                  |
//+------------------------------------------------------------------+
__kernel void AGPoolSignal(__global const float*market,__global const float*cfg,
                           __global float *banks,__global float*work,
                           __global float *rings,__global float*control,
                           __global float *signal,__global float*context,const int mode,const int start,
                           __global const float*evaluated,const int count)
  {
   if(get_group_id(0)!=0)
      return;

   int            lane=get_local_id(0);
   int            lanes=get_local_size(0);
   __local int    syntax;
   __local float  reduce[64];
   __local float  shifted[64];
   int            size=AGPoolBankSize(cfg);
   int            rs=AGPoolRingSize(cfg);
   int            stride=AGPoolStride(cfg);
   int            nw=(int)cfg[AG_CFG_NORM_WINDOW];
   int            nc=(int)cfg[AG_CFG_CONTEXT];
   int            w=count;
   int            t=(int)cfg[AG_CFG_MAX_TOKENS];
   __global float *bank=banks+(mode==2?3:1)*size;
   __global float *ring=rings+(mode==2?rs:0);
   if(lane==0)
     {
      control[6]=banks[0];
      control[7]=banks[size];
      control[0]=AG_SKIP;
      control[4]=0.0f;
     }
   barrier(CLK_GLOBAL_MEM_FENCE);

   if(bank[0]<1.0f||bank[9]!=1.0f)
      return;

//--- validate all formula rows before publishing any ring changes.
   for(int j=0;j<(int)bank[0];j++)
     {
      __global const float*row_status=evaluated+(size_t)j*w*2+w;
      float first_bad=(float)w;
      for(int row=start+lane;row<w;row+=lanes)
         if(row_status[row]!=AG_OK)
            first_bad=fmin(first_bad,(float)row);
      int invalid=(int)AGPoolReduce(first_bad,reduce,2);
      if(invalid<w)
        {
         if(lane==0)
           {
            control[0]=row_status[invalid];
            if(mode==2)
               bank[9]=0.0f;
           }
         return;
        }
     }

//--- rows remain chronological; all lanes cooperate within each row.
   for(int row=start;row<w;row++)
     {
      if(lane==0)
        {
         float sum=0.0f;
         for(int j=0;j<(int)bank[0];j++)
           {
            __global float*record=bank+10+j*stride;
            sum+=record[12+t]*AGPoolAffine(evaluated[(size_t)j*w*2+row],record+5+t);
           }
         shifted[0]=sum;
        }
      barrier(CLK_LOCAL_MEM_FENCE);
      float score=shifted[0];
      barrier(CLK_LOCAL_MEM_FENCE);

      if(!isfinite(score))
        {
         if(lane==0)
           {
            control[0]=AG_SKIP;

            if(mode==2)
               bank[9]=0.0f;
           }
         return;
        }

      if(mode!=1)
        {
         if(lane==0)
           {
            int pos=(int)ring[1];
            ring[11+pos]=score;
            ring[1]=(float)((pos+1)%nw);
            ring[0]=fmin((float)nw,ring[0]+1.0f);
           }
         barrier(CLK_GLOBAL_MEM_FENCE);
         int full=ring[0]>=(float)nw;

         //--- snapshot before any lane advances to the next row's write.
         barrier(CLK_GLOBAL_MEM_FENCE);

         if(!full)
            continue;


         barrier(CLK_GLOBAL_MEM_FENCE);
         AGPoolStandardizeRingGroup(ring+11,0,nw,cfg,ring+3,reduce);

         if(lane==0)
            ring[10]=ring[8];
         barrier(CLK_GLOBAL_MEM_FENCE);
        }
      int ready=ring[0]>=(float)nw&&ring[10]==AG_OK;
      barrier(CLK_GLOBAL_MEM_FENCE);

      if(!ready)
        {
         if(lane==0)
           {
            control[6]=banks[0];
            control[7]=banks[size];
            control[0]=AG_SKIP;
            control[4]=0.0f;

            if(mode==2)
               ring[2]=0.0f;
           }
         barrier(CLK_GLOBAL_MEM_FENCE);
         continue;
        }
      float g=AGPoolAffine(score,ring+3);
      float clip=cfg[AG_CFG_SIGNAL_CLIP];

      if(!isfinite(g)||!(clip>0.0f))
         return;

      g=clamp(g,-clip,clip)/clip;
      int count=(int)ring[2];
      barrier(CLK_GLOBAL_MEM_FENCE);

      if(count>=nc)
        {
         //--- read each source tile completely before overlapping destination writes.
         //--- tiling avoids any assumption that context length fits W or local memory.
         for(int base=0;base<nc-1;base+=lanes)
           {
            int i=base+lane;

            if(i<nc-1)
               shifted[lane]=ring[11+nw+i+1];
            barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);

            if(i<nc-1)
               ring[11+nw+i]=shifted[lane];
            barrier(CLK_GLOBAL_MEM_FENCE|CLK_LOCAL_MEM_FENCE);
           }
         count=nc-1;
        }

      if(lane==0)
        {
         signal[0]=g;
         ring[11+nw+count]=g;
         ring[2]=(float)(count+1);
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
      AGPoolCopyGroup(ring+11+nw,context,count+1);

      if(lane==0)
        {
         control[0]=AG_OK;
         control[4]=(mode==2&&count+1<nc)?0.0f:1.0f;
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
     }
  }

//--- export exact selected tokens without host numerical processing.
//+------------------------------------------------------------------+
//| AGPoolCopy - Implement AGPoolCopy                                |
//+------------------------------------------------------------------+
__kernel void AGPoolCopy(__global const float *source,__global float *destination,const int count)
  {
   int i=get_global_id(0);
   if(i<count)
      destination[i]=source[i];
  }
//+------------------------------------------------------------------+

#ifdef AE_NORMALIZED
#pragma OPENCL FP_CONTRACT OFF

//+------------------------------------------------------------------+
//| AEAccumulate - Compensate sequential FP32 dot products           |
//+------------------------------------------------------------------+
inline void AEAccumulate(float x,float *sum,float *carry)
  {
   float v=x-*carry;
   float next=*sum+v;
   *carry=(next-*sum)-v;
   *sum=next;
  }
//+------------------------------------------------------------------+
//| AESum - Reduce a work group of 64 lanes                          |
//+------------------------------------------------------------------+
inline float AESum(float value,__local float *tree)
  {
   int lane=get_local_id(0);
   tree[lane]=value;
   barrier(CLK_LOCAL_MEM_FENCE);
   for(int step=32;step;step/=2)
     {
      if(lane<step)
         tree[lane]+=tree[lane+step];
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   float result=tree[0];
   barrier(CLK_LOCAL_MEM_FENCE);
   return(result);
  }
//+------------------------------------------------------------------+
//| AECompare - Exact lexicographic comparison of token sequences    |
//+------------------------------------------------------------------+
inline int AECompare(__global const float *a,__global const float *b)
  {
   for(int i=0;i<min((int)a[0],(int)b[0]);i++)
      if(a[5+i]!=b[5+i])
         return(a[5+i]<b[5+i]?-1:1);
   return((int)a[0]-(int)b[0]);
  }
//+------------------------------------------------------------------+
//| AEIssue - Classify only evaluated rows after grammar warmup      |
//+------------------------------------------------------------------+
inline int AEIssue(float status,int row)
  {
//--- At a complete FIT/SCORE row, AG_SKIP can only come from zero-variance CORR.
//--- Pool-level AG_SKIP without a terminal episode never enters this path.
   if(status==AG_OK)
      return(0);
   return(status==AG_INVALID||(status==AG_SKIP&&row>=AE_FIRST)?1:AE_EVAL+1);
  }
//+------------------------------------------------------------------+
//| AEColumns - Canonical factor order and frozen FIT scaling        |
//+------------------------------------------------------------------+
__kernel void AEColumns(__global const float *market,__global const float *cfg,
                        __global const float *before,__global const float *after,
                        __global float *scratch,__global float *x,__global float *meta,int first)
  {
   int lane=get_local_id(0);
   int column=first+get_group_id(0);
   int w=(int)cfg[AG_CFG_W];
   int t=(int)cfg[AG_CFG_MAX_TOKENS];
   int stride=AGPoolStride(cfg);
   int k0=(int)before[0];
   int k1=(int)after[0];
   int is_new=column>=k0;
   int target=column==k0+k1;
   int index=column-is_new*k0;
   int count=is_new?k1:k0;
   __global const float *bank=is_new?after:before;
   __global const float *record=bank+10+index*stride;
   __global float *stack=scratch+column*2*w*(t+1);
   __global float *raw=stack+2*w*t;
   __global float *status=raw+w;
   __local int syntax;
   __local float tree[64];
   int rank=0;
   if(!target)
     {
      int less=0;
      for(int i=lane;i<count;i+=64)
         less+=AECompare(bank+10+i*stride,record)<0;
      rank=(int)AESum(less,tree);
      if(is_new)
        {
//--- The previous dispatch completed P0 on this same immutable window.
//--- Count canonical predecessors in P0 to locate a shared formula.
         int matches=0;
         int prior=0;
         for(int i=lane;i<k0;i+=64)
           {
            int cmp=AECompare(before+10+i*stride,record);
            matches+=cmp==0;
            prior+=cmp<0;
           }
         int same=(int)AESum(matches,tree);
         int src=(int)AESum(prior,tree);
         if(!lane)
            meta[2*AE_K+rank]=same?0:index+1;
         if(same==1)
           {
            if(!lane)
               meta[AE_K+rank]=meta[src];
            for(int i=AE_FIRST+lane;i<=AE_LAST;i+=64)
               x[(AE_K+rank)*w+i]=x[src*w+i];
            return;
           }
        }
      AGFormulaEvaluate(market,record+5,(int)record[0],cfg,stack,stack+w*t,raw,status,1,&syntax);
     }
   else
      for(int i=lane;i<w-1;i+=64)
        {
         raw[i]=market[3*w+i+1]-market[3*w+i];
         status[i]=isfinite(raw[i])?AG_OK:AG_TECHNICAL;
        }
   barrier(CLK_GLOBAL_MEM_FENCE);
   int slot=target?2*AE_K:is_new*AE_K+rank;
   int bad=0;
   float scale=0;
   for(int i=AE_FIRST+lane;i<=AE_LAST;i+=64)
     {
      if(i==AE_GAP)
         continue;
      bad+=AEIssue(status[i],i);
      if(i<AE_GAP)
         scale=fmax(scale,fabs(raw[i]));
     }
   float issues=AESum(bad,tree);
   tree[lane]=scale;
   barrier(CLK_LOCAL_MEM_FENCE);
   for(int s=32;s;s/=2)
     {
      if(lane<s)
         tree[lane]=fmax(tree[lane],tree[lane+s]);
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   scale=tree[0]>0?tree[0]:1.0f;
   barrier(CLK_LOCAL_MEM_FENCE);
   float origin=raw[AE_FIRST]/scale;
   float total=0;
   for(int i=AE_FIRST+lane;i<AE_GAP;i+=64)
      total+=raw[i]/scale-origin;
   float mean=AESum(total,tree)/AE_FIT;
   total=0;
   for(int i=AE_FIRST+lane;i<AE_GAP;i+=64)
     {
      float v=(raw[i]/scale-origin)-mean;
      total+=v*v;
     }
   float sd=sqrt(AESum(total,tree)/AE_FIT);
   if(lane==0)
      meta[slot==2*AE_K?3*AE_K:slot]=issues>AE_EVAL?-2:issues>0?-1:sd>1e-7f;
   for(int i=AE_FIRST+lane;i<=AE_LAST;i+=64)
      x[slot*w+i]=target&&i>AE_GAP?raw[i]:(sd>1e-7f&&issues==0?((raw[i]/scale-origin)-mean)/sd:0);
  }
//+------------------------------------------------------------------+
//| AECorrelation - Signed Pearson or exact midrank correlation      |
//+------------------------------------------------------------------+
inline float AECorrelation(__local float *a,__local float *b,int ranks,__local float *tree)
  {
   int lane=get_local_id(0);
   float sx=0;
   float sy=0;
   float vx[4];
   float vy[4];
   for(int row=lane;row<AE_BLOCK;row+=64)
     {
      float x=0;
      float y=0;
      if(ranks)
         for(int i=0;i<AE_BLOCK;i++)
           {
            x+=a[i]<a[row]?1.0f:(a[i]==a[row]?0.5f:0.0f);
            y+=b[i]<b[row]?1.0f:(b[i]==b[row]?0.5f:0.0f);
           }
      else
        {
         x=a[row]-a[0];
         y=b[row]-b[0];
        }
      vx[row/64]=x;
      vy[row/64]=y;
      sx+=x;
      sy+=y;
     }
   float mx=AESum(sx,tree)/AE_BLOCK;
   float my=AESum(sy,tree)/AE_BLOCK;
   float xx=0;
   float yy=0;
   float xy=0;
   for(int row=lane;row<AE_BLOCK;row+=64)
     {
      float x=vx[row/64]-mx;
      float y=vy[row/64]-my;
      xx+=x*x;
      yy+=y*y;
      xy+=x*y;
     }
   xx=AESum(xx,tree);
   yy=AESum(yy,tree);
   xy=AESum(xy,tree);
   float corr=xx>0&&yy>0?(xy/sqrt(xx))/sqrt(yy):0;
   return(isfinite(corr)&&fabs(corr)<=1.00001f?clamp(corr,-1.0f,1.0f):NAN);
  }
//+------------------------------------------------------------------+
//| AEHeld - Locate the newly retained formula in canonical order    |
//+------------------------------------------------------------------+
inline int AEHeld(__global const float *meta,int count)
  {
   int found=-1;
   for(int i=0;i<count;i++)
      if(meta[2*AE_K+i]>0)
        {
         if(found>=0)
            return(-2);
         found=i;
        }
   return(found);
  }
//+------------------------------------------------------------------+
//| AEGram - Form the FIT Gram matrix and right hand side            |
//+------------------------------------------------------------------+
__kernel void AEGram(__global const float *x,__global float *gram,int k0,int k1)
  {
   int id=get_group_id(0);
   int side=id>=k0*(k0+1);
   id-=side*k0*(k0+1);
   int k=side?k1:k0;
   int i=id/(k+1);
   int j=id%(k+1);
   if(j<i)
      return;
   __local float tree[64];
   int a=(side*AE_K+i)*AE_EVAL;
   int b=(j==k?2*AE_K:side*AE_K+j)*AE_EVAL;
   float sum=0;
   for(int t=AE_FIRST+get_local_id(0);t<AE_GAP;t+=64)
      sum+=x[a+t]*x[b+t];
   float dot=AESum(sum,tree)/AE_FIT+(i==j?0.001f:0.0f);
   if(!get_local_id(0))
     {
      int base=side*AE_K*(AE_K+1);
      gram[base+i*(AE_K+1)+j]=dot;
      if(j<k)
         gram[base+j*(AE_K+1)+i]=dot;
     }
  }
//+------------------------------------------------------------------+
//| AEFit - Cholesky solve on FIT and frozen three-block scoring     |
//+------------------------------------------------------------------+
__kernel void AEFit(__global const float *x,__global const float *meta,__global const float *gram,
                    __global float *workspace,__global float *score,int k0,int k1,int mode)
  {
   int role=get_group_id(0);
   int lane=get_local_id(0);
   int held=AEHeld(meta,k1);
   if(role==2&&held<0)
      return;
   int skip=role==2?held:-1;
   int side=role!=0;
   int k=side?k1:k0;
   int n=k-(skip>=0);
   __local float tree[64];
   __local float weights[AE_K];
   __local float delta[AE_K];
   __local float a[AE_BLOCK];
   __local float b[AE_BLOCK];
   __global float *mat=workspace+role*AE_K*AE_K;
   __global const float *g=gram+side*AE_K*(AE_K+1);
   int bad=0;
   for(int i=lane;i<n;i+=64)
     {
      float flag=meta[side*AE_K+i+(skip>=0&&i>=skip)];
      if(flag<0)
         bad+=flag< -1?1024:1;
     }
   int invalid=(int)AESum(bad,tree);
   if(invalid||!n||held== -2)
     {
      if(!lane)
         score[role]=held== -2||invalid>=1024?NAN:invalid?-1:0;
      return;
     }
   for(int id=lane;id<n*n;id+=64)
     {
      int i=id/n;
      int j=id%n;
      int row=i+(skip>=0&&i>=skip);
      int col=j+(skip>=0&&j>=skip);
      mat[id]=g[row*(AE_K+1)+col];
      if(!j)
        {
         weights[i]=0;
         delta[i]=g[row*(AE_K+1)+k];
        }
     }
   barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
   for(int p=0;p<n;p++)
     {
      float diag=sqrt(mat[p*n+p]);
      barrier(CLK_GLOBAL_MEM_FENCE);
      for(int i=p+lane;i<n;i+=64)
         mat[i*n+p]=i==p?diag:mat[i*n+p]/diag;
      barrier(CLK_GLOBAL_MEM_FENCE);
      int rem=n-p-1;
      for(int id=lane;id<rem*rem;id+=64)
        {
         int i=p+1+id/rem;
         int j=p+1+id%rem;
         if(i>=j)
            mat[i*n+j]-=mat[i*n+p]*mat[j*n+p];
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
     }
//--- Refine against the original Gram matrix, reusing the Cholesky factor.
   float rr=0;
   float bb=0;
   for(int iteration=0;iteration<4;iteration++)
     {
      for(int pass=0;pass<2;pass++)
         for(int p=0;p<n;p++)
           {
            int i=pass?n-1-p:p;
            if(!lane)
               delta[i]/=mat[i*n+i];
            barrier(CLK_LOCAL_MEM_FENCE);
            for(int j=p+1+lane;j<n;j+=64)
              {
               int r=pass?n-1-j:j;
               delta[r]-=delta[i]*(pass?mat[i*n+r]:mat[r*n+i]);
              }
            barrier(CLK_LOCAL_MEM_FENCE);
           }
      for(int i=lane;i<n;i+=64)
         weights[i]+=delta[i];
      barrier(CLK_LOCAL_MEM_FENCE);
      float residual=0;
      float norm=0;
      for(int i=lane;i<n;i+=64)
        {
         int row=(i+(skip>=0&&i>=skip))*(AE_K+1);
         float dot=-g[row+k];
         float carry=0;
         for(int j=0;j<n;j++)
           {
            float aij=g[row+j+(skip>=0&&j>=skip)];
            float product=aij*weights[j];
            AEAccumulate(product,&dot,&carry);
            AEAccumulate(fma(aij,weights[j],-product),&dot,&carry);
           }
         float error=dot-carry;
         delta[i]=-error;
         residual+=error*error;
         norm+=g[row+k]*g[row+k];
        }
      rr=AESum(residual,tree);
      bb=AESum(norm,tree);
      if(rr<=1e-8f*bb||!isfinite(rr+bb))
         break;
     }
   float q[3];
   for(int block=0;block<3;block++)
     {
      for(int row=lane;row<AE_BLOCK;row+=64)
        {
         int t=AE_SCORE+block*AE_BLOCK+row;
         float sum=0;
         float carry=0;
         for(int j=0;j<n;j++)
            AEAccumulate(weights[j]*x[(side*AE_K+j+(skip>=0&&j>=skip))*AE_EVAL+t],&sum,&carry);
         a[row]=sum;
         b[row]=x[2*AE_K*AE_EVAL+t];
        }
      barrier(CLK_LOCAL_MEM_FENCE);
      float ic=AECorrelation(a,b,0,tree);
      q[block]=mode<=2?ic:0.5f*(ic+AECorrelation(a,b,1,tree));
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   if(!lane)
      score[20+role]=bb>0?sqrt(rr/bb):rr;
   if(!lane)
      score[role]=isfinite(rr+bb)&&rr<=1e-8f*bb&&isfinite(q[0]+q[1]+q[2])?
                  max(min(q[0],q[1]),min(max(q[0],q[1]),q[2])):NAN;
  }
//+------------------------------------------------------------------+
//| AEUniform - FNV continuation followed by one SplitMix64 step     |
//+------------------------------------------------------------------+
inline ulong AEWord(ulong h,ulong v)
  {
   for(int i=0;i<8;i++,v>>=8)
      h=(h^(v&255UL))*1099511628211UL;
   return(h);
  }
inline float AEUniform(ulong h,int draw)
  {
   ulong z=AEWord(h,draw)+0x9e3779b97f4a7c15UL;
   z=(z^(z>>30))*0xbf58476d1ce4e5b9UL;
   z=(z^(z>>27))*0x94d049bb133111ebUL;
   z^=z>>31;
   return(((float)(z>>41)+0.5f)*0x1p-23f);
  }
//+------------------------------------------------------------------+
//| AEShift - Common raw-price noise for all factors on an anchor    |
//+------------------------------------------------------------------+
inline void AEShift(__global const float *history,__global const float *time,
                    __global float *scenarios,int head,ulong key,float sigma,int i,int rep)
  {
   ulong h=key;
   for(int j=0;j<2;j++)
     {
      ulong stamp=0;
      int offset=AG_CTX_SIZE+(j?i:AE_EVAL-1)*5;
      for(int k=0;k<4;k++)
         stamp|=(ulong)time[offset+k]<<(16*k);
      h=AEWord(h,stamp);
     }
   h=AEWord(AEWord(AEWord(AEWord(h,0),rep/8),rep%8),0);
   float delta=NAN;
   for(int trial=0;trial<9;trial++)
     {
      float r=sqrt(-2.0f*log(AEUniform(h,4*trial)));
      float angle=6.283185307179586f*AEUniform(h,4*trial+1);
      float top=sigma*(r*cos(angle));
      if(rep<8)
        {
         delta=top;
         break;
        }
      float z1=r*sin(angle);
      float radius=sqrt(-2.0f*log(AEUniform(h,4*trial+2)));
      float theta=6.283185307179586f*AEUniform(h,4*trial+3);
      float z2=radius*cos(theta);
      float z3=radius*sin(theta);
      float den=sqrt((z1*z1+z2*z2)+z3*z3);
      if(den!=0)
        {
         delta=top/den;
         break;
        }
     }
   for(int c=0;c<AE_CHANNELS;c++)
     {
      int slot=c*AE_CAPACITY+(head+i)%AE_CAPACITY;
      int span=AE_CHANNELS*AE_CAPACITY;
      float raw=history[3*span+slot]+delta;
      if(c==5||c==6)
        {
         int pos=(head+i)%AE_CAPACITY;
         int left=c==5?3:1;
         int right=c==5?0:2;
         raw=(history[3*span+left*AE_CAPACITY+pos]+delta)-(history[3*span+right*AE_CAPACITY+pos]+delta);
        }
      float value=c==4?history[slot]:(raw>0||c>=5)?(raw-history[span+slot])/sqrt(history[2*span+slot]):NAN;
      scenarios[(rep*AE_CHANNELS+c)*AE_EVAL+i]=value;
     }
  }
//+------------------------------------------------------------------+
//| AEStability - Re-evaluate the retained formula under SHIFT       |
//+------------------------------------------------------------------+
__kernel void AEStability(__global float *noise,__global const float *cfg,
                          __global const float *after,__global float *scratch,
                          __global const float *meta,__global float *score,int k0,int k1,
                          __global const float *history,__global const float *time,int head,ulong key,float sigma)
  {
   int rep=get_group_id(0);
   int lane=get_local_id(0);
   int held=AEHeld(meta,k1);
   if(held<0||score[1]<=max(score[0],score[2])||meta[AE_K+held]<0)
      return;
//--- Each group owns one replicate. Publish it once per admitted anchor.
   int cached=score[30+rep]!=0;
   barrier(CLK_GLOBAL_MEM_FENCE);
   if(!cached)
     {
      for(int i=lane;i<AE_EVAL;i+=64)
         AEShift(history,time,noise,head,key,sigma,i,rep);
      barrier(CLK_GLOBAL_MEM_FENCE);
      if(!lane)
         score[30+rep]=1;
     }
   int index=(int)meta[2*AE_K+held]-1;
   int t=(int)cfg[AG_CFG_MAX_TOKENS];
   int step=2*AE_EVAL*(t+1);
   __global const float *record=after+10+index*AGPoolStride(cfg);
   __global float *clean=scratch+(k0+index)*step+2*AE_EVAL*t;
   __global float *stack=scratch+(2*AE_K+1+rep)*step;
   __global float *raw=stack+2*AE_EVAL*t;
   __global float *status=raw+AE_EVAL;
   __local float a[AE_BLOCK];
   __local float b[AE_BLOCK];
   __local float tree[64];
   __local int syntax;
   __global const float *market=noise+rep*AE_EVAL*AE_CHANNELS;
   AGFormulaEvaluate(market,record+5,(int)record[0],cfg,stack,stack+AE_EVAL*t,raw,status,1,&syntax);
   barrier(CLK_GLOBAL_MEM_FENCE);
   int bad=0;
   for(int i=lane;i<AE_CHANNELS*AE_EVAL;i+=64)
      bad+=!isfinite(market[i]);
   float sum=AESum(bad,tree)>0?NAN:0;
   for(int j=0;j<3;j++)
     {
      int issues=0;
      for(int i=lane;i<AE_BLOCK;i+=64)
        {
         int row=AE_SCORE+j*AE_BLOCK+i;
         a[i]=clean[row];
         b[i]=raw[row];
         issues+=AEIssue(status[row],row);
        }
      float issue=AESum(issues,tree);
      if(issue>AE_EVAL)
         sum=NAN;
      else if(issue==0)
         sum+=AECorrelation(a,b,1,tree);
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   if(!lane)
      score[3+rep]=sum/3;
  }
//+------------------------------------------------------------------+
//| AEDot - Compensated dot over the standardized FIT segment        |
//+------------------------------------------------------------------+
inline float AEDot(__global const float *a,__global const float *b)
  {
   float value=0;
   float carry=0;
   for(int i=0;i<AE_FIT;i++)
      AEAccumulate(a[i]*b[i],&value,&carry);
   return(value);
  }
//+------------------------------------------------------------------+
//| AEReward - Pivoted MGS novelty and terminal reward publication   |
//+------------------------------------------------------------------+
__kernel void AEReward(__global const float *x,__global const float *meta,__global float *qr,
                       __global float *score,__global float *sink,int offset,int k1,int mode)
  {
   int lane=get_local_id(0);
   int held=AEHeld(meta,k1);
   float gp=score[1]-score[0];
   float ga=held>=0?score[1]-score[2]:0;
   float pos=held>=0?max(0.0f,min(gp,ga)):0;
   float u=1;
   float s=1;
   __local float norms[AE_K];
   __local float tree[64];
   __local int pivot;
   __local int basis[AE_K];
   __global const float *z=x+AE_K*AE_EVAL+AE_FIRST;
   if(pos>0&&(mode==5||mode==7))
     {
      for(int i=lane;i<k1*AE_FIT;i+=64)
         qr[i]=z[(i/AE_FIT)*AE_EVAL+i%AE_FIT]/sqrt((float)AE_FIT);
      barrier(CLK_GLOBAL_MEM_FENCE);
      int rank=0;
      for(int p=0;p<k1-1;p++)
        {
         for(int i=lane;i<k1;i+=64)
           {
            int used=i==held;
            for(int j=0;j<rank;j++)
               used|=basis[j]==i;
            norms[i]=used?0:AEDot(qr+i*AE_FIT,qr+i*AE_FIT);
           }
         barrier(CLK_LOCAL_MEM_FENCE);
         if(!lane)
           {
            pivot=-1;
            float best=1e-10f;
            for(int i=0;i<k1;i++)
               if(norms[i]>best)
                 {
                  pivot=i;
                  best=norms[i];
                 }

           }
         barrier(CLK_LOCAL_MEM_FENCE);
         if(pivot<0)
            break;
         int col=pivot;
         __global float *q=qr+col*AE_FIT;
         // Reorthogonalize against the entire basis before normalizing a small pivot.
         for(int j=0;j<rank;j++)
           {
            __global float *previous=qr+basis[j]*AE_FIT;
            float value=0;
            for(int i=lane;i<AE_FIT;i+=64)
               value+=q[i]*previous[i];
            float proj=AESum(value,tree);
            for(int i=lane;i<AE_FIT;i+=64)
               q[i]-=proj*previous[i];
            barrier(CLK_GLOBAL_MEM_FENCE);
           }
         float length2=0;
         for(int i=lane;i<AE_FIT;i+=64)
            length2+=q[i]*q[i];
         float length=sqrt(AESum(length2,tree));
         if(length<=1e-5f)
           {
            for(int i=lane;i<AE_FIT;i+=64)
               q[i]=0;
            barrier(CLK_GLOBAL_MEM_FENCE);
            continue;
           }
         if(!lane)
            basis[rank]=col;
         rank++;
         for(int i=lane;i<AE_FIT;i+=64)
            q[i]/=length;
         barrier(CLK_GLOBAL_MEM_FENCE|CLK_LOCAL_MEM_FENCE);
         for(int j=lane;j<k1;j+=64)
           {
            int used=0;
            for(int r=0;r<rank;r++)
               used|=basis[r]==j;
            if(used)
               continue;
            __global float *v=qr+j*AE_FIT;
            float dot=AEDot(v,q);
            for(int i=0;i<AE_FIT;i++)
               v[i]-=dot*q[i];
           }
         barrier(CLK_GLOBAL_MEM_FENCE|CLK_LOCAL_MEM_FENCE);
        }
      float error=0;
      for(int i=lane;i<rank*rank;i+=64)
        {
         float dot=AEDot(qr+basis[i/rank]*AE_FIT,qr+basis[i%rank]*AE_FIT);
         error+=fabs(dot-(i/rank==i%rank))>1e-4f;
        }
      float residual=0;
      float count=0;
      for(int j=lane;j<k1;j+=64)
        {
         if(j==held||meta[AE_K+j]<=0)
            continue;
         count++;
         __global float *v=qr+(AE_K+j)*AE_FIT;
         for(int i=0;i<AE_FIT;i++)
            v[i]=z[j*AE_EVAL+i]/sqrt((float)AE_FIT);
         for(int r=0;r<rank;r++)
           {
            __global float *q=qr+basis[r]*AE_FIT;
            float dot=AEDot(z+j*AE_EVAL,q)/sqrt((float)AE_FIT);
            for(int i=0;i<AE_FIT;i++)
               v[i]-=dot*q[i];
           }
         residual+=AEDot(v,v);
        }
      float bad=AESum(error,tree);
      float rr=AESum(residual,tree);
      float size=AESum(count,tree);
      __global float *factor=qr+held*AE_FIT;
      for(int j=lane;j<AE_FIT;j+=64)
         factor[j]=z[held*AE_EVAL+j]/sqrt((float)AE_FIT);
      barrier(CLK_GLOBAL_MEM_FENCE);
      for(int j=0;j<rank;j++)
        {
         __global float *q=qr+basis[j]*AE_FIT;
         float value=0;
         for(int i=lane;i<AE_FIT;i+=64)
            value+=z[held*AE_EVAL+i]*q[i]/sqrt((float)AE_FIT);
         float proj=AESum(value,tree);
         for(int i=lane;i<AE_FIT;i+=64)
            factor[i]-=proj*q[i];
        }
      barrier(CLK_GLOBAL_MEM_FENCE);
      u=AEDot(factor,factor);
      if(!lane)
        {
         score[23]=bad;
         score[24]=size>0?sqrt(rr/size):0;
         score[25]=u;
        }
      if(bad>0||rr>size*1e-8f||u>1.0001f)
         u=NAN;
      else
         u=clamp(u,0.0f,1.0f);
     }
   if(pos>0&&(mode==6||mode==7))
     {
      float gaussian=AESum(lane<8?score[3+lane]:0,tree)/8;
      float student=AESum(lane<8?score[11+lane]:0,tree)/8;
      s=isfinite(gaussian+student)?clamp(min(gaussian,student),0.0f,1.0f):NAN;
     }
   if(!lane)
     {
      float reward=0.5f*(mode==1?score[1]:mode<=3?gp:min(gp,0.0f)+pos*u*s);
      if(held>=0&&meta[AE_K+held]==-1)
         reward=-1;
      int valid=meta[3*AE_K]==1&&isfinite(gp+ga+reward)&&fabs(reward)<=1.00001f;
      if(valid)
         sink[offset]=clamp(reward,-1.0f,1.0f);
      score[19]=valid;
      score[26]=u;
      score[27]=s;
      score[28]=held;
      score[29]=meta[3*AE_K];
     }
  }
//+------------------------------------------------------------------+
//| AEAdmit - Validate FIT and SCORE target before any mutation      |
//+------------------------------------------------------------------+
__kernel void AEAdmit(__global const float *market,__global float *result)
  {
   __local float tree[64];
   int lane=get_local_id(0);
   int group=get_group_id(0);
   if(group==0&&lane<16)
      result[30+lane]=0;
   int begin=group?AE_SCORE+AE_BLOCK*(group-1):AE_FIRST;
   int n=group?AE_BLOCK:AE_FIT;
   float peak=0;
   float sum=0;
   int bad=0;
   for(int i=lane;i<n;i+=64)
     {
      int pos=3*AE_EVAL+begin+i;
      float y=market[pos+1]-market[pos];
      peak=max(peak,fabs(y));
      sum+=y;
      bad+=!isfinite(y);
     }
   float invalid=AESum(bad,tree);
   float mean=AESum(sum,tree)/n;
   tree[lane]=peak;
   barrier(CLK_LOCAL_MEM_FENCE);
   for(int step=32;step;step/=2)
     {
      if(lane<step)
         tree[lane]=max(tree[lane],tree[lane+step]);
      barrier(CLK_LOCAL_MEM_FENCE);
     }
   peak=tree[0];
   barrier(CLK_LOCAL_MEM_FENCE);
   sum=0;
   for(int i=lane;i<n;i+=64)
     {
      int pos=3*AE_EVAL+begin+i;
      float d=(market[pos+1]-market[pos])-mean;
      sum+=d*d;
     }
   float sd=sqrt(AESum(sum,tree)/n);
   if(!lane)
      result[group]=invalid>0?-1:sd>1e-7f*peak;
  }
#endif
