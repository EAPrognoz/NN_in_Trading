//+------------------------------------------------------------------+
//|                                        NeuroNet_AlphaGenPool.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/25939 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAGENPOOL_MQH
#define NEURONET_ALPHAGENPOOL_MQH
//+------------------------------------------------------------------+
//| Configure - Allocate geometry from the single application...     |
//+------------------------------------------------------------------+
#ifdef NN_ALPHAEVAL
//+------------------------------------------------------------------+
//| Admit - Validate the causal target and prepare SHIFT             |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Admit(CBufferFloat *market,CBufferFloat *service,bool &ready)
  {
   ready=false;
   if(!market||!service||!AEHistory||m_iWindow!=AE_WIDTH||m_iCapacity!=AE_K+1||m_iLookback>134)
     {
      ReturnFalseEx("Unsupported AlphaEval geometry")
     }
   if(AEAvailable<EvaluationWindow)
      return(true);
   if(m_score.Total()==0)
     {
      float settings[];
      if(ArrayResize(settings,AG_CFG_SIZE)!=AG_CFG_SIZE)
        {
         ReturnFalse
        }
      for(int i=0;i<AG_CFG_SIZE;i++)
         settings[i]=m_cConfig.At(i);
      settings[AG_CFG_W]=(float)EvaluationWindow;
      int planes=(RewardMode==D_S||RewardMode==D_full)?4:1;
      if(!m_eval_config.AssignArray(settings)||!m_eval_config.BufferCreate(OpenCL)||
         !Allocate(m_eval_market,planes*EvaluationWindow*AE_CHANNELS)||!Allocate(m_eval_time,ArraySize(AEClock))||
         !Allocate(m_score,46)||!Allocate(m_before,m_iBankSize)||
         !Allocate(m_scratch,(2*AE_K+17)*2*EvaluationWindow*(m_iTokens+1))||
         !Allocate(m_columns,(2*AE_K+1)*EvaluationWindow)||!Allocate(m_flags,3*AE_K+1)||
         !Allocate(m_gram,2*AE_K*(AE_K+1))||!Allocate(m_solve,AE_K*(EvaluationWindow/2))||
         !Allocate(m_noise,16*AE_CHANNELS*EvaluationWindow))
        {
         ReturnFalseEx("RESOURCE_UNSUPPORTED: AlphaEval workspace")
        }
     }
   uint offset[]={0,0};
   uint global[]={64,4};
   uint local[]={64,1};
   int head=(AEHead+AE_WIDTH+AE_CAPACITY-EvaluationWindow)%AE_CAPACITY;
   int kernel=def_k_AEWindowRead;
//--- Pin the normalized market, means, variances and raw observations in
//--- one chronological read. Lazy SHIFT never reads the moving history.
   uint origin[]={0,0,0};
   uint shape_market[]={(uint)EvaluationWindow,(uint)AE_CHANNELS,(uint)(m_eval_market.Total()/(EvaluationWindow*AE_CHANNELS))};
   setBuffer(kernel,0,AEHistory.GetIndex())
   setBuffer(kernel,1,m_eval_market.GetIndex())
   setArgument(kernel,2,(int)EvaluationWindow)
   setArgument(kernel,3,head)
   setArgument(kernel,4,(int)AE_CAPACITY)
   kernelExecute(kernel,origin,shape_market)
   kernel=def_k_AEAdmit;
   setBuffer(kernel,0,m_eval_market.GetIndex())
   setBuffer(kernel,1,m_score.GetIndex())
   kernelExecuteLoc(kernel,offset,global,local)
   float status[4];
   if(!OpenCL.BufferRead(m_score.GetIndex(),status,0,0,4))
     {
      ReturnFalse
     }
   for(int i=0;i<4;i++)
     {
      if(status[i]<0)
        {
         ReturnFalseEx("Non-finite normalized target")
        }
      if(!status[i])
         return(true);
     }
   if(RewardMode==D_S||RewardMode==D_full)
     {
      if(!OpenCL.BufferWrite(m_eval_time.GetIndex(),AEClock,0,0,ArraySize(AEClock)))
        {
         ReturnFalse
        }
     }
   ready=true;
   return(true);
  }

//+------------------------------------------------------------------+
//| Snapshot - Pin the pre-commit Prepared bank                      |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Snapshot(void)
  {
   if(RewardMode==A0)
      return(true);
   if(m_before.Total()!=m_iBankSize)
     {
      ReturnFalseEx("Missing admitted AlphaEval window")
     }
   float count[1];
   if(!OpenCL.BufferRead(m_cBanks.GetIndex(),count,0,0,1)||count[0]<0||count[0]>AE_K||count[0]!=(int)count[0])
     {
      ReturnFalse
     }
   m_before_count=(int)count[0];
   int kernel=def_k_AGCopySlice;
   uint offset[]={0};
   uint global[]={(uint)m_iBankSize};
   setBuffer(kernel,def_ag_AGCopySlice_source,m_cBanks.GetIndex())
   setArgument(kernel,def_ag_AGCopySlice_source_offset,(int)0)
   setBuffer(kernel,def_ag_AGCopySlice_destination,m_before.GetIndex())
   setArgument(kernel,def_ag_AGCopySlice_destination_offset,(int)0)
   setArgument(kernel,def_ag_AGCopySlice_count,m_iBankSize)
   kernelExecute(kernel,offset,global)
   return(true);
  }

//+------------------------------------------------------------------+
//| Reward - Score the committed composition on device               |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Reward(CBufferFloat *market,CBufferFloat *sink,int address)
  {
   if(!market||market.Total()<m_iWindow*AE_CHANNELS)
     {
      ReturnFalseEx("Invalid donor market geometry")
     }
   if(RewardMode==A0||m_cControl.At(AG_POOL_STATUS)==AG_INVALID)
      return(true);
   if(!sink||address<0||address>=sink.Total()||m_cControl.At(AG_POOL_STATUS)!=AG_OK||
      m_cControl.At(AG_POOL_REWARD_READY)!=1)
     {
      ReturnFalseEx("Unconfirmed AlphaEval terminal sink")
     }
   float count[1];
   if(!OpenCL.BufferRead(m_cBanks.GetIndex(),count,0,0,1)||count[0]<0||count[0]>AE_K||count[0]!=(int)count[0])
     {
      ReturnFalse
     }
   int k0=m_before_count;
   int k1=(int)count[0];
   uint offset[]={0,0};
   uint global[]={64,(uint)k0};
   uint local[]={64,1};
   uint origin[]={0,0,0};
   uint group[]={64,1,1};
   int kernel=def_k_AEColumns;
   setBuffer(kernel,0,m_eval_market.GetIndex())
   setBuffer(kernel,1,m_eval_config.GetIndex())
   setBuffer(kernel,2,m_before.GetIndex())
   setBuffer(kernel,3,m_cBanks.GetIndex())
   setBuffer(kernel,4,m_scratch.GetIndex())
   setBuffer(kernel,5,m_columns.GetIndex())
   setBuffer(kernel,6,m_flags.GetIndex())
   if(k0>0)
     {
      setArgument(kernel,7,(int)0)
      kernelExecuteLoc(kernel,offset,global,local)
     }
   setArgument(kernel,7,k0)
   global[1]=k1+1;
   kernelExecuteLoc(kernel,offset,global,local)
   if(k0+k1>0)
     {
      kernel=def_k_AEGram;
      uint gram[]={64,(uint)(k0+k1),(uint)(MathMax(k0,k1)+1)};
      setBuffer(kernel,0,m_columns.GetIndex())
      setBuffer(kernel,1,m_gram.GetIndex())
      setArgument(kernel,2,k0)
      setArgument(kernel,3,k1)
      kernelExecuteLoc(kernel,origin,gram,group)
     }
   kernel=def_k_AEFit;
   global[1]=3;
   setBuffer(kernel,0,m_columns.GetIndex())
   setBuffer(kernel,1,m_flags.GetIndex())
   setBuffer(kernel,2,m_gram.GetIndex())
   setBuffer(kernel,3,m_score.GetIndex())
   setArgument(kernel,4,k0)
   setArgument(kernel,5,k1)
   setArgument(kernel,6,(int)RewardMode)
   kernelExecuteLoc(kernel,offset,global,local)
   if(RewardMode==D_S||RewardMode==D_full)
     {
      kernel=def_k_AEStability;
      uint scenarios[]={64,8,2};
      setBuffer(kernel,0,m_noise.GetIndex())
      setBuffer(kernel,1,m_eval_config.GetIndex())
      setBuffer(kernel,2,m_cBanks.GetIndex())
      setBuffer(kernel,3,m_scratch.GetIndex())
      setBuffer(kernel,4,m_flags.GetIndex())
      setBuffer(kernel,5,m_score.GetIndex())
      setArgument(kernel,6,k0)
      setArgument(kernel,7,k1)
      setBuffer(kernel,8,m_eval_market.GetIndex())
      setBuffer(kernel,9,m_eval_time.GetIndex())
      setArgument(kernel,10,AEKey)
      setArgument(kernel,11,(float)(5*_Point))
      kernelExecuteLoc(kernel,origin,scenarios,group)
     }
   kernel=def_k_AEReward;
   global[1]=1;
   setBuffer(kernel,0,m_columns.GetIndex())
   setBuffer(kernel,1,m_flags.GetIndex())
   setBuffer(kernel,2,m_solve.GetIndex())
   setBuffer(kernel,3,m_score.GetIndex())
   setBuffer(kernel,4,sink.GetIndex())
   setArgument(kernel,5,address)
   setArgument(kernel,6,k1)
   setArgument(kernel,7,(int)RewardMode)
   kernelExecuteLoc(kernel,offset,global,local)
   float valid[1];
   if(!OpenCL.BufferRead(m_score.GetIndex(),valid,19*sizeof(float),0,1)||valid[0]!=1)
     {
      if(m_score.BufferRead())
         PrintFormat("AlphaEval q=%g/%g/%g residual=%g/%g/%g orth=%g projection=%g rawU=%g U=%g S=%g held=%g target=%g",
                     m_score.At(0),m_score.At(1),m_score.At(2),m_score.At(20),m_score.At(21),m_score.At(22),
                     m_score.At(23),m_score.At(24),m_score.At(25),m_score.At(26),m_score.At(27),m_score.At(28),m_score.At(29));
      ReturnFalseEx(StringFormat("AlphaEval numerical failure P0=%d P1=%d",k0,k1))
     }
   return(true);
  }
#endif
//+------------------------------------------------------------------+
//| Configure - Allocate pool geometry                               |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Configure(COpenCLMy*context,const float&config[])
  {
   if(!context||ArraySize(config)!=AG_CFG_SIZE)
     {
      ReturnFalse
     }

   for(int i=0;i<AG_CFG_SIZE;i++)
      if(!MathIsValidNumber(config[i]))
        {
         ReturnFalse
        }

//--- reconfiguration must not retain indices belonging to an earlier context.
   m_cEvaluationWork.Clear();
   m_cEvaluated.Clear();
   m_cHistory.Clear();
   m_cHistoryValues.Clear();
   m_iHistoryCount=0;

   if(!m_cEvaluationWork.BufferCreate(context)||!m_cEvaluated.BufferCreate(context))
     {
      ReturnFalse
     }

   OpenCL=context;

   for(int i=AG_CFG_W;i<=AG_CFG_CONTEXT;i++)
      if(config[i]!=(float)(int)config[i])
        {
         ReturnFalse
        }

   m_iLookback=(int)config[AG_CFG_LOOKBACK];
   m_iWindow=(int)config[AG_CFG_W];m_iTokens=(int)config[AG_CFG_MAX_TOKENS];
   m_iCapacity=(int)config[AG_CFG_POOL]+1;m_iIC=(int)config[AG_CFG_IC_WINDOW];
   m_iNorm=(int)config[AG_CFG_NORM_WINDOW];m_iContext=(int)config[AG_CFG_CONTEXT];
   long bank=10+(long)m_iCapacity*(13+m_iTokens);
   long ring=11+(long)m_iNorm+m_iContext;
   long stack=(long)m_iWindow*m_iTokens;
   long work=stack+MathMax(stack,3*(m_iTokens+1))+4*(long)m_iWindow+m_iIC+7+
             (long)m_iCapacity*m_iIC+(long)m_iCapacity*(m_iCapacity+1)+m_iCapacity+3+m_iWindow;

   if(m_iLookback<0||m_iWindow<1||m_iTokens<2||m_iCapacity<2||m_iIC<2||m_iNorm<2||
      m_iContext<1||config[AG_CFG_HORIZON]<1||config[AG_CFG_RIDGE]<=0||
      config[AG_CFG_SIGNAL_CLIP]<=0||config[AG_CFG_EPS_VAR]<=0||
      m_iWindow<config[AG_CFG_LOOKBACK]+MathMax(m_iIC+config[AG_CFG_HORIZON],m_iNorm)||
      bank*4>INT_MAX||ring*2>INT_MAX||work>INT_MAX)
     {
      ReturnFalse
     }

   m_iBankSize=(int)bank;m_iRingSize=(int)ring;m_iWorkSize=(int)work;

   if(!m_cConfig.AssignArray(config)||!m_cConfig.BufferCreate(OpenCL)||
      !Allocate(m_cBanks,4*m_iBankSize)||!Allocate(m_cRings,2*m_iRingSize)||
      !Allocate(m_cWork,m_iWorkSize)||!Allocate(m_cControl,AG_POOL_CONTROL_SIZE)||
      !Allocate(m_cSignal,1)||!Allocate(m_cContext,m_iContext)||
      !Allocate(m_cPreparedSignal,1)||!Allocate(m_cPreparedContext,m_iContext)||!Allocate(m_cDummy,1))
     {
      ReturnFalse
     }

//--- the first accepted formula receives ID one; zero remains unassigned.
   if(!m_cBanks.Update(1,1)||!m_cBanks.BufferWrite())
     {
      ReturnFalse
     }

   return(true);
  }
//+------------------------------------------------------------------+
//| Transaction - Dispatch a transaction; only the final result...   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Transaction(CBufferFloat*market,CBufferFloat*tokens,const int length,const int mode)
  {
   if(!OpenCL||!market||!tokens||m_iWindow<1||
      ((mode==0||mode==1)&&market.Total()<AE_CHANNELS*m_iWindow)||
      (mode==0&&(length<2||length>m_iTokens||tokens.Total()<length)))
     {
      PrintFormat("AlphaGen pool input rejected: mode=%d length=%d max_tokens=%d window=%d context=%d market=%d tokens=%d",
                  mode,length,m_iTokens,m_iWindow,(int)CheckPointer(OpenCL),
                  CheckPointer(market)!=POINTER_INVALID?market.Total():-1,
                  CheckPointer(tokens)!=POINTER_INVALID?tokens.Total():-1);
      ReturnFalse
     }

   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_market,market.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_tokens,tokens.GetIndex())
   setArgument(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_length,length)
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_cfg,m_cConfig.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_banks,m_cBanks.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_work,m_cWork.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_rings,m_cRings.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_control,m_cControl.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_signal,m_cSignal.GetIndex())
   setBuffer(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_context,m_cContext.GetIndex())
   setArgument(def_k_AGPoolTransaction,def_ag_AGPoolTransaction_mode,mode)

   long lane_limit=MathMin(OpenCL.GetMaxWorkGroupSize(),OpenCL.GetMaxLocalSize(0));
   lane_limit=MathMin(lane_limit,OpenCL.GetKernelInfoInteger(def_k_AGPoolTransaction,CL_KERNEL_WORK_GROUP_SIZE));

   if(lane_limit<1)
     {
      ReturnFalse
     }

   uint lanes=1;
   while(lanes<64&&2*(long)lanes<=lane_limit)
      lanes*=2;
   uint global_work_offset[]={0};
   uint global_work_size[]={lanes};
   uint local_work_size[]={lanes};

   kernelExecuteLoc(def_k_AGPoolTransaction,global_work_offset,global_work_size,local_work_size)

   return(true);
  }
//+------------------------------------------------------------------+
//| CommitSearchBatch - Evaluate formulas in parallel and apply...   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::CommitSearchBatch(CBufferFloat*market,CBufferFloat*candidates,const int count,
                                      const int    first_row,CBufferFloat*prefixes,CBufferFloat*masks,
                                      CBufferFloat *samples,CBufferFloat*metadata,CBufferFloat*gae,
                                      CBufferFloat *summary)
  {
   if(CheckPointer(OpenCL)==POINTER_INVALID||CheckPointer(market)==POINTER_INVALID||
      CheckPointer(candidates)==POINTER_INVALID||CheckPointer(samples)==POINTER_INVALID||
      CheckPointer(summary)==POINTER_INVALID||CheckPointer(prefixes)==POINTER_INVALID||
      CheckPointer(masks)==POINTER_INVALID||CheckPointer(metadata)==POINTER_INVALID||
      CheckPointer(gae)==POINTER_INVALID||count<1||first_row<0||m_iWindow<1||m_iTokens<2)
     {
      ReturnFalse
     }

   long capacity_check=samples.Total();

   if(first_row>=capacity_check||
      (long)market.Total()<AE_CHANNELS*(long)m_iWindow||
      (long)candidates.Total()<(long)count*(1+(long)m_iTokens*(4+AG_VOCABULARY))||
      (long)prefixes.Total()<capacity_check*(m_iTokens+1)||
      (long)masks.Total()<capacity_check*AG_VOCABULARY||
      (long)metadata.Total()<capacity_check*7||
      (long)gae.Total()<capacity_check*AG_GAE_FIELDS||
      (long)summary.Total()<4+AG_POOL_CONTROL_SIZE+(long)count*m_iTokens)
     {
      ReturnFalse
     }

   long stride=(long)m_iWindow*m_iTokens+MathMax((long)m_iWindow*m_iTokens,3*(long)(m_iTokens+1));
   long work_count=stride*count;
   long cache_count=2*(long)m_iWindow*count;

   if(work_count>INT_MAX||cache_count>INT_MAX||
      (m_cEvaluationWork.Total()<work_count&&!Allocate(m_cEvaluationWork,(int)work_count))||
      (m_cEvaluated.Total()<cache_count&&!Allocate(m_cEvaluated,(int)cache_count)))
     {
      ReturnFalse
     }

//--- Evaluate candidate formulas in parallel using separate work groups.
   setBuffer(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_market,market.GetIndex())
   setBuffer(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_candidates,candidates.GetIndex())
   setArgument(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_batch,count)
   setBuffer(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_cfg,m_cConfig.GetIndex())
   setBuffer(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_workspace,m_cEvaluationWork.GetIndex())
   setBuffer(def_k_AGPoolEvaluateBatch,def_ag_AGPoolEvaluateBatch_evaluated,m_cEvaluated.GetIndex())
   long kernel_limit=OpenCL.GetKernelInfoInteger(def_k_AGPoolEvaluateBatch,CL_KERNEL_WORK_GROUP_SIZE);
   long commit_limit=OpenCL.GetKernelInfoInteger(def_k_AGPoolCommitBatch,CL_KERNEL_WORK_GROUP_SIZE);
   long lane_limit=MathMin(OpenCL.GetMaxWorkGroupSize(),OpenCL.GetMaxLocalSize(0));
   lane_limit=MathMin(lane_limit,MathMin(kernel_limit,commit_limit));

   if(lane_limit<1)
     {
      ReturnFalse
     }

//--- Tree reductions in commit use a power-of-two group of at most 64 lanes.
   uint lanes=1;
   while(lanes<64&&2*(long)lanes<=lane_limit)
      lanes*=2;

   if((long)count*lanes>UINT_MAX)
     {
      ReturnFalse
     }

   uint eval_offset[]={0};
   uint eval_global[]={(uint)count*lanes};
   uint eval_local[]={lanes};
#ifdef ALPHAGEN_STUDY
   Comment(StringFormat("\n\nAlphaGen Study | GPU formula evaluation | %d parallel groups x %d lanes",count,lanes));
   ChartRedraw();
#endif
   ulong eval_started=GetMicrosecondCount();

   if(!OpenCL.Execute(def_k_AGPoolEvaluateBatch,1,eval_offset,eval_global,eval_local)||
      !OpenCL.WaitAlphaGenKernel(def_k_AGPoolEvaluateBatch))
     {
      ReturnFalse
     }

   if(first_row==0)
      PrintFormat("AlphaGen parallel formula evaluation: groups=%d lanes=%d us=%I64u",count,lanes,GetMicrosecondCount()-eval_started);

//--- Commit each candidate in order to the same pool state.
   int capacity=samples.Total();
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_market,market.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_candidates,candidates.GetIndex())
   setArgument(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_batch,count)
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_cfg,m_cConfig.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_banks,m_cBanks.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_work,m_cWork.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_rings,m_cRings.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_control,m_cControl.GetIndex())
   setArgument(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_first_row,first_row)
   setArgument(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_capacity,capacity)
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_prefixes,prefixes.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_masks,masks.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_samples,samples.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_metadata,metadata.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_gae,gae.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_summary,summary.GetIndex())
   setBuffer(def_k_AGPoolCommitBatch,def_ag_AGPoolCommitBatch_evaluated,m_cEvaluated.GetIndex())
   uint offset[]={0};
   uint global[]={lanes};
   uint local[]={lanes};

   for(int candidate=0;candidate<count;candidate++)
     {
#ifdef NN_ALPHAEVAL
      if(!Snapshot())
        {
         ReturnFalse
        }
#endif
      offset[0]=(uint)candidate*lanes;

      if(first_row==0)
         PrintFormat("AlphaGen pool commit BEGIN candidate=%d/%d first_row=%d parallel_lanes=%d",candidate+1,count,first_row,lanes);
#ifdef ALPHAGEN_STUDY
      Comment(StringFormat("\n\nAlphaGen Study | GPU pool commit | candidate %d/%d | %d parallel lanes | PPO first row %d",candidate+1,count,lanes,first_row));
      ChartRedraw();
#endif
      ResetLastError();
      ulong started=GetMicrosecondCount();
      bool  queued=OpenCL.Execute(def_k_AGPoolCommitBatch,1,offset,global,local);
      int   enqueue_error=GetLastError();
      ulong enqueue_us=GetMicrosecondCount()-started;
      bool  complete=queued&&OpenCL.WaitAlphaGenKernel(def_k_AGPoolCommitBatch);

      if(first_row==0||!complete)
         PrintFormat("AlphaGen pool commit END candidate=%d/%d queued=%d enqueue_error=%d enqueue_us=%I64u complete=%d total_us=%I64u",
                     candidate+1,count,(int)queued,enqueue_error,enqueue_us,(int)complete,GetMicrosecondCount()-started);

      if(!complete)
        {
         ReturnFalse
        }
#ifdef NN_ALPHAEVAL
      float result[4];
      if(!OpenCL.BufferRead(summary.GetIndex(),result,0,0,4)||!m_cControl.BufferRead())
        {
         ReturnFalse
        }
      if(result[1]==candidate+1&&m_cControl.At(AG_POOL_REWARD_READY)==1)
        {
         int terminal=(int)result[2]-1;
         if(terminal<first_row||!Reward(market,gae,terminal*AG_GAE_FIELDS+AG_GAE_REWARD))
           {
            ReturnFalse
           }
        }
#endif
     }

   if(!summary.BufferRead()||summary.At(0)!=AG_OK)
     {
      ReturnFalse
     }

   for(int i=0;i<AG_POOL_CONTROL_SIZE;i++)
      if(!m_cControl.Update(i,summary.At(4+i)))
        {
         ReturnFalse
        }

   return(true);
  }
//+------------------------------------------------------------------+
//| SetWarmupHistory - Upload the pinned history once.               |
//+------------------------------------------------------------------+
bool CAlphaGenPool::SetWarmupHistory(const float&history[],const int count)
  {
   if(!OpenCL||count<m_iWindow||(long)count*AE_CHANNELS!=ArraySize(history))
     {
      ReturnFalse
     }
   if(!m_cHistory.AssignArray(history)||!m_cHistory.BufferCreate(OpenCL))
     {
      ReturnFalse
     }
   m_iHistoryCount=count;

   return(true);
  }
//+------------------------------------------------------------------+
//| SignalStep - Evaluate history in groups and advance the ring     |
//+------------------------------------------------------------------+
bool CAlphaGenPool::SignalStep(CBufferFloat*market,const int mode,const bool first,const int count)
  {
   int span=count>0?count:m_iWindow;
   if(!OpenCL||!market||span<m_iWindow||(long)market.Total()<AE_CHANNELS*(long)span)
     {
      ReturnFalse
     }
   int  start=first?(mode==2?m_iLookback:MathMax(m_iLookback,span-m_iContext)):span-1;
   long required=2*(long)m_iCapacity*span;
   long available=0;
   if(required>INT_MAX||!OpenCL.GetLocalMemorySize(available))
     {
      ReturnFalse
     }
   int  tile=(int)MathMin(span,(available-512)/(8*(long)m_iTokens));
   long local_bytes=0;
   long kernel_local_bytes=0;

//--- the driver may pad local allocations beyond the requested byte count.
   while(tile>m_iLookback)
     {
      long slots=(long)m_iTokens*tile;
      local_bytes=4*(slots+MathMax(slots,3*(long)(m_iTokens+1)));
      if(local_bytes>INT_MAX||!OpenCL.SetArgumentLocalMemory(def_k_AGPoolEvaluateHistory,8,(int)local_bytes))
        {
         ReturnFalse
        }
      kernel_local_bytes=OpenCL.GetKernelInfoInteger(def_k_AGPoolEvaluateHistory,CL_KERNEL_LOCAL_MEM_SIZE);
      if(kernel_local_bytes<0)
        {
         ReturnFalse
        }
      if(kernel_local_bytes<=available)
         break;
      long bytes_per_bar=8*(long)m_iTokens;
      tile-=(int)MathMax(1,(kernel_local_bytes-available+bytes_per_bar-1)/bytes_per_bar);
     }

   if(tile<=m_iLookback)
     {
      PrintFormat("AlphaGen history local memory insufficient: device=%I64d kernel=%I64d lookback=%d tokens=%d",
                  available,kernel_local_bytes,m_iLookback,m_iTokens);
      ReturnFalse
     }
   if(m_cHistoryValues.Total()!=required&&!Allocate(m_cHistoryValues,(int)required))
     {
      ReturnFalse
     }
   setBuffer(def_k_AGPoolEvaluateHistory,0,market.GetIndex())
   setBuffer(def_k_AGPoolEvaluateHistory,1,m_cConfig.GetIndex())
   setBuffer(def_k_AGPoolEvaluateHistory,2,m_cBanks.GetIndex())
   setBuffer(def_k_AGPoolEvaluateHistory,3,m_cHistoryValues.GetIndex())
   setArgument(def_k_AGPoolEvaluateHistory,4,mode)
   setArgument(def_k_AGPoolEvaluateHistory,5,span)
   setArgument(def_k_AGPoolEvaluateHistory,6,start)
   setArgument(def_k_AGPoolEvaluateHistory,7,tile)
   uint evaluation_lanes=OpenCL.AlphaGenGroupSize(def_k_AGPoolEvaluateHistory,64,1);

   if(evaluation_lanes==0)
     {
      ReturnFalse
     }
   uint evaluation_offset[]={0};
   uint evaluation_global[]={evaluation_lanes*(uint)m_iCapacity};
   uint evaluation_local[]={evaluation_lanes};
   if(!OpenCL.Execute(def_k_AGPoolEvaluateHistory,1,evaluation_offset,evaluation_global,evaluation_local))
     {
      int error=GetLastError();
      PrintFormat("AlphaGen history launch failed: error=%d span=%d tile=%d lanes=%u local_requested=%I64d local_kernel=%I64d local_device=%I64d",
                  error,span,tile,evaluation_lanes,local_bytes,kernel_local_bytes,available);
      ReturnFalse
     }

   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_market,market.GetIndex())
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_cfg,m_cConfig.GetIndex())
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_banks,m_cBanks.GetIndex())
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_work,m_cWork.GetIndex())
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_rings,m_cRings.GetIndex())
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_control,m_cControl.GetIndex())
   int signal_index=mode==2?m_cPreparedSignal.GetIndex():m_cSignal.GetIndex();
   int context_index=mode==2?m_cPreparedContext.GetIndex():m_cContext.GetIndex();
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_signal,signal_index)
   setBuffer(def_k_AGPoolSignal,def_ag_AGPoolSignal_context,context_index)
   setArgument(def_k_AGPoolSignal,def_ag_AGPoolSignal_mode,mode)
   setArgument(def_k_AGPoolSignal,def_ag_AGPoolSignal_start,start)
   setBuffer(def_k_AGPoolSignal,10,m_cHistoryValues.GetIndex())
   setArgument(def_k_AGPoolSignal,11,span)
   long lane_limit=MathMin(OpenCL.GetMaxWorkGroupSize(),OpenCL.GetMaxLocalSize(0));
   lane_limit=MathMin(lane_limit,OpenCL.GetKernelInfoInteger(def_k_AGPoolSignal,CL_KERNEL_WORK_GROUP_SIZE));

   if(lane_limit<1)
     {
      ReturnFalse
     }

   uint lanes=1;
   while(lanes<64&&2*(long)lanes<=lane_limit)
      lanes*=2;
   uint global_work_offset[]={0};
   uint global_work_size[]={lanes};
   uint local_work_size[]={lanes};

   kernelExecuteLoc(def_k_AGPoolSignal,global_work_offset,global_work_size,local_work_size)
#ifdef ALPHAGEN_TEST_DIAGNOSTICS
   if(!OpenCL.WaitAlphaGenKernel(def_k_AGPoolSignal))
     {
      PrintFormat("AlphaGen pool signal failed: mode=%d first=%d start=%d window=%d",mode,(int)first,start,m_iWindow);
      ReturnFalse
     }
#endif
   return(true);
  }
//+------------------------------------------------------------------+
//| Save - Serialization is the only full device-state readback.     |
//+------------------------------------------------------------------+
bool CAlphaGenPool::Save(const int file_handle)
  {
   if(!OpenCL||file_handle==INVALID_HANDLE)
     {
      ReturnFalse
     }

   dFileWriteUInt(file_handle,m_iBankSize)
   dFileWriteUInt(file_handle,m_iRingSize)

   if(!m_cBanks.BufferRead()||!m_cBanks.Save(file_handle))
     {
      ReturnFalse
     }

   if(!m_cRings.BufferRead()||!m_cRings.Save(file_handle))
     {
      ReturnFalse
     }

   if(!m_cControl.BufferRead()||!m_cControl.Save(file_handle))
     {
      ReturnFalse
     }

   if(!m_cSignal.BufferRead()||!m_cSignal.Save(file_handle))
     {
      ReturnFalse
     }

   if(!m_cContext.BufferRead()||!m_cContext.Save(file_handle))
     {
      ReturnFalse
     }

   if(!m_cPreparedSignal.BufferRead()||!m_cPreparedSignal.Save(file_handle)||
      !m_cPreparedContext.BufferRead()||!m_cPreparedContext.Save(file_handle))
     {
      ReturnFalse
     }

   return(true);
  }
//+------------------------------------------------------------------+
//| Load - Load into temporary host buffers; validate shape before...|
//+------------------------------------------------------------------+
bool CAlphaGenPool::Load(const int file_handle)
  {
   if(!OpenCL||file_handle==INVALID_HANDLE)
     {
      ReturnFalse
     }

   uint bank=0;
   uint ring=0;
   dFileReadUInt(file_handle,bank)
   dFileReadUInt(file_handle,ring)

   if(bank!=(uint)m_iBankSize||ring!=(uint)m_iRingSize)
     {
      ReturnFalse
     }

   CBufferFloat banks;
   CBufferFloat rings;
   CBufferFloat control;
   CBufferFloat signal;
   CBufferFloat context;
   CBufferFloat prepared_signal;
   CBufferFloat prepared_context;

   if(!banks.Load(file_handle)||banks.Total()!=4*m_iBankSize||
      !rings.Load(file_handle)||rings.Total()!=2*m_iRingSize||
      !control.Load(file_handle)||control.Total()!=AG_POOL_CONTROL_SIZE||
      !signal.Load(file_handle)||signal.Total()!=1||
      !context.Load(file_handle)||context.Total()!=m_iContext||
      !prepared_signal.Load(file_handle)||prepared_signal.Total()!=1||
      !prepared_context.Load(file_handle)||prepared_context.Total()!=m_iContext)
     {
      ReturnFalse
     }

//--- Validate the persisted scalars before changing any working state.
   for(int i=0;i<banks.Total();i++)
     {
      if(!MathIsValidNumber(banks.At(i)))
        {
         ReturnFalse
        }
     }
   for(int i=0;i<rings.Total();i++)
     {
      if(!MathIsValidNumber(rings.At(i)))
        {
         ReturnFalse
        }
     }

   for(int i=0;i<control.Total();i++)
     {
      if(!MathIsValidNumber(control.At(i)))
        {
         ReturnFalse
        }
     }
   for(int i=0;i<context.Total();i++)
     {
      if(!MathIsValidNumber(context.At(i))||MathAbs(context.At(i))>1)
        {
         ReturnFalse
        }
     }
   for(int i=0;i<prepared_context.Total();i++)
     {
      if(!MathIsValidNumber(prepared_context.At(i))||MathAbs(prepared_context.At(i))>1)
        {
         ReturnFalse
        }
     }
   if(!MathIsValidNumber(signal.At(0))||!MathIsValidNumber(prepared_signal.At(0)))
     {
      ReturnFalse
     }

//--- Validate each bank header and the formulas stored in that bank.
   for(int b=0;b<4;b++)
     {
      int offset=b*m_iBankSize;
      int count=(int)banks.At(offset);

      if(count<0||count>(b==2?m_iCapacity:m_iCapacity-1)||banks.At(offset)!=(float)count)
        {
         ReturnFalse
        }

      for(int k=1;k<9;k++)
        {
         float limb=banks.At(offset+k);

         if(limb<0||limb>65535||limb!=(float)(int)limb)
           {
            ReturnFalse
           }
        }

      if(banks.At(offset+9)!=0&&banks.At(offset+9)!=1)
        {
         ReturnFalse
        }

      for(int j=0;j<count;j++)
        {
         int record=offset+10+j*(13+m_iTokens);
         int length=(int)banks.At(record);

         if(length<2||length>m_iTokens||banks.At(record)!=(float)length)
           {
            ReturnFalse
           }

         for(int k=1;k<5;k++)
           {
            float limb=banks.At(record+k);

            if(limb<0||limb>65535||limb!=(float)(int)limb)
              {
               ReturnFalse
              }
           }
         bool zero_id=true;

         for(int k=1;k<5;k++)if(banks.At(record+k)!=0)zero_id=false;
         if(zero_id)
           {
            ReturnFalse
           }

         if(b!=2)
           {
            bool greater=false;

            for(int k=3;k>=0;k--)
              {
               float next=banks.At(offset+1+k);
               float id=banks.At(record+1+k);

               if(next!=id)
                 {
                  greater=next>id;
                  break;
                 }
              }

            if(!greater)
              {
               ReturnFalse
              }
           }

         for(int previous=0;previous<j;previous++)
           {
            int  other=offset+10+previous*(13+m_iTokens);
            bool same_id=true;
            bool same_formula=banks.At(other)==(float)length;

            for(int k=1;k<5;k++)if(banks.At(record+k)!=banks.At(other+k))same_id=false;
            for(int k=0;k<length&&same_formula;k++)
               if(banks.At(record+5+k)!=banks.At(other+5+k))same_formula=false;
            if(same_id||same_formula)
              {
               ReturnFalse
              }
           }

         if(banks.At(record+5+length-1)!=AG_STOP)
           {
            ReturnFalse
           }

         if(banks.At(offset+9)==1&&(banks.At(record+5+m_iTokens)<=0||
            banks.At(record+7+m_iTokens)<=0||banks.At(record+9+m_iTokens)<=0||
            banks.At(record+10+m_iTokens)!=AG_OK))
           {
            ReturnFalse
           }

         for(int k=0;k<length;k++)
           {
            float token=banks.At(record+5+k);

            if(token<0||token>=AG_VOCABULARY||token!=(float)(int)token)
              {
               ReturnFalse
              }
           }
        }
     }

   for(int b=0;b<2;b++)
     {
      int   offset=b*m_iRingSize;
      float count=rings.At(offset);
      float position=rings.At(offset+1);
      float used=rings.At(offset+2);

      if(count<0||count>m_iNorm||count!=(float)(int)count||
         position<0||position>=m_iNorm||position!=(float)(int)position||
         used<0||used>m_iContext||used!=(float)(int)used)
        {
         ReturnFalse
        }

      if(count==m_iNorm&&rings.At(offset+10)==AG_OK&&
         (rings.At(offset+3)<=0||rings.At(offset+5)<=0||rings.At(offset+7)<=0))
        {
         ReturnFalse
        }
     }

   if(!m_cBanks.AssignArray(GetPointer(banks))||!m_cBanks.BufferWrite())
     {
      ReturnFalse
     }

   if(!m_cRings.AssignArray(GetPointer(rings))||!m_cRings.BufferWrite())
     {
      ReturnFalse
     }

   if(!m_cControl.AssignArray(GetPointer(control))||!m_cControl.BufferWrite())
     {
      ReturnFalse
     }

   if(!m_cSignal.AssignArray(GetPointer(signal))||!m_cSignal.BufferWrite())
     {
      ReturnFalse
     }

   if(!m_cContext.AssignArray(GetPointer(context))||!m_cContext.BufferWrite()||
      !m_cPreparedSignal.AssignArray(GetPointer(prepared_signal))||!m_cPreparedSignal.BufferWrite()||
      !m_cPreparedContext.AssignArray(GetPointer(prepared_context))||!m_cPreparedContext.BufferWrite())
     {
      ReturnFalse
     }

   return(true);
  }
#endif
