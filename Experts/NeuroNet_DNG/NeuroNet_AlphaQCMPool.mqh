//+------------------------------------------------------------------+
//|                                        NeuroNet_AlphaQCMPool.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26115 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAQCMPOOL_MQH
#define NEURONET_ALPHAQCMPOOL_MQH

//+------------------------------------------------------------------+
//| QCMStatus - Return the failure of the last AlphaQCM pool call    |
//+------------------------------------------------------------------+
int CAlphaGenPool::QCMStatus(void) const
  {
   return(m_bQCMUncertain?AQCM_UPDATE_INCONSISTENT:m_iQCMStatus);
  }

//+------------------------------------------------------------------+
//| QCMValidLoadedActive - Check restored Active metadata on host    |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMValidLoadedActive(void) const
  {
   const float active=m_cBanks.At(m_iBankSize);
   const float fit=m_cBanks.At(m_iBankSize+9);
   const float ready=m_cControl.At(AG_POOL_ACTIVE_READY);
   if(active!=m_cControl.At(AG_POOL_ACTIVE_COUNT)||(ready!=0.0f&&ready!=1.0f)||
      (active==0.0f&&(fit!=0.0f||ready!=0.0f))||(active>0.0f&&fit!=1.0f))
     {
      ReturnFalseEx("Invalid saved AlphaQCM Active count, fit or ready flag")
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMValidateWorkspace - Check the pool and minimum scratch floor  |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMValidateWorkspace(const int candidates)
  {
   if(!OpenCL||m_iWindow<1||m_iContext<1||m_iCapacity<2||m_iTokens<2||candidates<0)
     {
      ReturnFalse
     }
   const long span=(long)m_iWindow+m_iContext-1;
   const long stack=(long)m_iWindow*m_iTokens;
   const long stack_elements=stack+MathMax(stack,3L*(m_iTokens+1));
   const long formula=candidates>0?stack_elements:0;
   const long history_formula=stack_elements+7L*m_iWindow;
   const long history=2L*m_iCapacity*span;
   const long evaluated=2L*m_iWindow*candidates;
   const long persistent=(long)m_cConfig.Total()+m_cBanks.Total()+m_cRings.Total()+
                         m_cWork.Total()+m_cControl.Total()+m_cSignal.Total()+m_cContext.Total()+
                         m_cPreparedSignal.Total()+m_cPreparedContext.Total()+m_cDummy.Total();
   const long elements=persistent+formula+history+evaluated+5L*span+2L*span+1+(candidates>0?3:0);
   const long largest=MathMax(MathMax((long)m_cBanks.Total(),(long)m_cWork.Total()),
                              MathMax(MathMax(formula,history),MathMax(evaluated,5L*span)));
   const long memory=OpenCL.GetDeviceInfoInteger(CL_DEVICE_GLOBAL_MEM_SIZE);
   const long allocation=OpenCL.GetDeviceInfo(0x1010); // CL_DEVICE_MAX_MEM_ALLOC_SIZE
   if(memory<elements*(long)sizeof(float)||allocation<largest*(long)sizeof(float))
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx(StringFormat("RESOURCE_UNSUPPORTED: pool needs %I64d bytes and a %I64d-byte buffer",
                                 elements*(long)sizeof(float),largest*(long)sizeof(float)))
     }
   PrintFormat("AlphaQCM pool workspace floor: bytes=%I64d largest_buffer=%I64d history_bars=%I64d "
               "candidates=%d, global-history fallback adds %I64d bytes at formula chunk=1",
               elements*(long)sizeof(float),largest*(long)sizeof(float),span,candidates,
               (history_formula-formula)*(long)sizeof(float));
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMEnsure - Allocate scratch within the supported buffer range   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMEnsure(CBufferFloat &buffer,const long count)
  {
   if(count<1||count>INT_MAX/(int)sizeof(float))
     {
      ReturnFalse
     }
   if(buffer.Total()>=count&&buffer.GetIndex()>=0)
      return(true);
   return(Allocate(buffer,(int)count));
  }

//+------------------------------------------------------------------+
//| QCMRun - Enqueue a pool kernel                                   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMRun(const int kernel,const int groups)
  {
   if(m_bQCMUncertain||groups<1||!OpenCL)
     {
      m_iQCMStatus=AG_TECHNICAL;
      ReturnFalse
     }
   const uint minimum=kernel==AQCMPoolOrderedKernel?4:2;
   const uint lanes=OpenCL.AlphaGenGroupSize(kernel,64,minimum);
   if(!lanes||(long)groups*lanes>UINT_MAX)
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx(StringFormat("RESOURCE_UNSUPPORTED: pool kernel %s needs at least %u parallel lanes (%d groups)",
                                 OpenCL.GetKernelName(kernel),minimum,groups))
     }
   uint offset[]={0},global[]={(uint)groups*lanes},local[]={lanes};
   m_iQCMStatus=AQCM_OPENCL_ERROR;
   kernelExecuteLoc(kernel,offset,global,local)
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMBindAdvance - Bind one chronological slice of the ring        |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMBindAdvance(const int begin,const int end)
  {
   setArgument(AQCMPoolAdvanceKernel,10,begin)
   setArgument(AQCMPoolAdvanceKernel,11,end)
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMReadStatus - Check completed pool control and numeric status  |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMReadStatus(const int changes,const uint offset)
  {
   if(!m_cControl.BufferRead())
     {
      m_iQCMStatus=AQCM_OPENCL_ERROR;
      m_bQCMUncertain=true;
      ReturnFalse
     }
   const float status=m_cControl.At(AG_POOL_STATUS);
//--- Matches the private numeric status in AlphaQCM_Pool.cl.
   if(status!=-1.0f&&status!=AG_TECHNICAL)
      return(true);
   if(changes>=0)
     {
      float changed[1];
      if(!OpenCL.BufferRead(changes,changed,offset,0,1)||changed[0]<0.0f)
         m_bQCMUncertain=true;
     }
   m_iQCMStatus=status==-1.0f?AQCM_NUMERIC_ERROR:AG_TECHNICAL;
   ReturnFalseEx(m_iQCMStatus==AQCM_NUMERIC_ERROR?"NUMERIC_ERROR: AlphaQCM pool":"AlphaQCM pool technical failure")
  }

//+------------------------------------------------------------------+
//| QCMCache - Evaluate independent formulas in bounded GPU chunks   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMCache(CBufferFloat *market,CBufferFloat *source,CBufferFloat *result,
                             const int count,const bool packed)
  {
   long stride=(long)m_iWindow*m_iTokens;
   stride+=MathMax(stride,3*(m_iTokens+1));
   if(!QCMEnsure(result,MathMax(1,2*(long)m_iWindow*count)))
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx("RESOURCE_UNSUPPORTED: AlphaQCM formula outputs")
     }
   if(count==0)
      return(true);
   int chunk=MathMin(8,count);
   while(chunk>0&&!QCMEnsure(m_cEvaluationWork,stride*chunk))
      chunk/=2;
   if(chunk==0)
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx("RESOURCE_UNSUPPORTED: scratch for one AlphaQCM formula")
     }

   m_iQCMStatus=AQCM_OPENCL_ERROR;
   if(packed&&chunk==count)
     {
      setBuffer(def_k_AGPoolEvaluateBatch,0,market.GetIndex())
      setBuffer(def_k_AGPoolEvaluateBatch,1,source.GetIndex())
      setArgument(def_k_AGPoolEvaluateBatch,2,count)
      setBuffer(def_k_AGPoolEvaluateBatch,3,m_cConfig.GetIndex())
      setBuffer(def_k_AGPoolEvaluateBatch,4,m_cEvaluationWork.GetIndex())
      setBuffer(def_k_AGPoolEvaluateBatch,5,result.GetIndex())
      return(QCMRun(def_k_AGPoolEvaluateBatch,count));
     }

   int layout=packed?1:0;
   setBuffer(AQCMPoolEvaluatePreparedKernel,0,market.GetIndex())
   setBuffer(AQCMPoolEvaluatePreparedKernel,1,m_cConfig.GetIndex())
   setBuffer(AQCMPoolEvaluatePreparedKernel,2,source.GetIndex())
   setBuffer(AQCMPoolEvaluatePreparedKernel,3,m_cEvaluationWork.GetIndex())
   setBuffer(AQCMPoolEvaluatePreparedKernel,4,result.GetIndex())
   setArgument(AQCMPoolEvaluatePreparedKernel,6,layout)
   for(int first=0;first<count;first+=chunk)
     {
      setArgument(AQCMPoolEvaluatePreparedKernel,5,first)
      if(!QCMRun(AQCMPoolEvaluatePreparedKernel,MathMin(chunk,count-first)))
        {
         ReturnFalse
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMOrdered - Complete one ordered fit transaction                |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMOrdered(CBufferFloat *market,CBufferFloat *packed,CBufferFloat *values,
                               const int index,const int mode)
  {
   if(!QCMEnsure(m_cQCMFit,3))
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx("RESOURCE_UNSUPPORTED: AlphaQCM fit status buffer")
     }
   m_iQCMStatus=AQCM_OPENCL_ERROR;
   setBuffer(AQCMPoolOrderedKernel,0,market.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,1,m_cConfig.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,2,m_cBanks.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,3,m_cWork.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,4,m_cRings.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,5,m_cControl.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,6,m_cQCMFit.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,7,packed.GetIndex())
   setBuffer(AQCMPoolOrderedKernel,8,values.GetIndex())
   setArgument(AQCMPoolOrderedKernel,9,index)
   setArgument(AQCMPoolOrderedKernel,10,mode)
   if(!QCMRun(AQCMPoolOrderedKernel,1))
     {
      ReturnFalse
     }

   const bool success=QCMReadStatus(-1);
   bool trace_skip=false;
#ifdef NN_ALPHAEVAL
   trace_skip=AlphaEvalTrace&&success&&(mode==0||mode==2)&&m_cControl.At(AG_POOL_STATUS)==AG_SKIP;
#endif
   if(!success||trace_skip)
     {
      if(trace_skip||((mode==0||mode==2)&&(m_iQCMStatus==AG_TECHNICAL||m_iQCMStatus==AQCM_NUMERIC_ERROR)))
        {
         float diagnostic[4];
         if(OpenCL.BufferRead(m_cWork.GetIndex(),diagnostic,0,0,4))
           {
            const int stage=(int)diagnostic[0];
            const int raw_status=(int)diagnostic[1];
            const int column=(int)diagnostic[2];
            const int bar=(int)diagnostic[3];
            string factor="n/a";
            string tokens="";
            if(column>=0&&column<m_iCapacity)
              {
               float record[];
               const int stride=13+m_iTokens;
               const uint offset=(uint)((10+column*stride)*sizeof(float));
               if(ArrayResize(record,5+m_iTokens)==5+m_iTokens&&
                  OpenCL.BufferRead(m_cBanks.GetIndex(),record,offset,0,ArraySize(record)))
                 {
                  ulong identifier=0;

                  for(int i=0;i<4;i++)
                     identifier|=(ulong)record[1+i]<<(16*i);
                  factor=IntegerToString((long)identifier);
                  const int length=(int)record[0];
                  if(record[0]==length&&length>=2&&length<=m_iTokens)
                     for(int i=0;i<length;i++)
                        tokens+=(i==0?"":",")+IntegerToString((int)record[5+i]);
                 }
               else
                  factor="readback_failed";
              }
            const string stage_name=stage==1?"target_return":stage==2?"prepared_factor":stage==3?"ridge":"unknown";
            PrintFormat("AlphaQCM refresh %s stage=%s bar_index=%d factor_id=%s column=%d raw_status=%d window=%d tokens=%s",
                        trace_skip?"AG_SKIP":"failure",stage_name,bar,factor,column,raw_status,m_iWindow,tokens);

            if(!success&&bar>=0)
              {
               float snapshot[];
               const int count=AE_CHANNELS*m_iWindow;
               if(ArrayResize(snapshot,count)==count&&
                  OpenCL.BufferRead(market.GetIndex(),snapshot,0,0,count))
                 {
                  const string path=StringFormat("AlphaQCM\\QCMRefresh-%I64d-%I64u.bin",(long)TimeCurrent(),GetTickCount64());
                  const int file=FileOpen(path,FILE_WRITE|FILE_BIN|FILE_COMMON);
                  if(file!=INVALID_HANDLE)
                    {
                     const uint written=FileWriteArray(file,snapshot,0,count);
                     FileClose(file);
                     if(written==(uint)count)
                        PrintFormat("AlphaQCM refresh market snapshot %s (%d float32)",path,count);
                    }
                 }
              }
           }
        }

      if(!success)
        {
         ReturnFalse
        }
     }
   if(mode!=AQ_POOL_REFIT_ACTIVE&&!m_cQCMFit.BufferRead())
     {
      m_bQCMUncertain=true;
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMRefresh - Refresh the pool's pinned market baseline           |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMRefresh(CBufferFloat *market,const bool pin,const ulong window)
  {
   m_iQCMStatus=AG_TECHNICAL;
   if(m_bQCMUncertain||!OpenCL||!market||(long)market.Total()<AE_CHANNELS*(long)m_iWindow)
     {
      ReturnFalse
     }
   m_iQCMBatch=0;
   if(window!=0&&m_bQCMBaseline&&window==m_uQCMWindow&&market.GetIndex()==m_iQCMMarket)
      return(QCMOrdered(market,GetPointer(m_cDummy),GetPointer(m_cDummy),0,pin?3:4));
   m_bQCMBaseline=false;
   if(!m_cControl.BufferRead())
     {
      m_iQCMStatus=AQCM_OPENCL_ERROR;
      ReturnFalse
     }
   int count=(int)m_cControl.At(AG_POOL_PREPARED_COUNT);
   if(count<0||count>=m_iCapacity||
      !QCMCache(market,GetPointer(m_cBanks),GetPointer(m_cHistoryValues),count,false))
     {
      ReturnFalse
     }

   if(!QCMOrdered(market,GetPointer(m_cDummy),GetPointer(m_cHistoryValues),0,pin?2:0))
     {
      ReturnFalseEx("AlphaQCM refresh boundary "+TimeToString((datetime)window,TIME_DATE|TIME_SECONDS))
     }
   m_bQCMBaseline=m_cControl.At(AG_POOL_STATUS)==AG_OK;
   const int removed=count-(int)m_cControl.At(AG_POOL_PREPARED_COUNT);
   if(m_bQCMBaseline&&removed>0)
     {
      float diagnostic[8];
      const string boundary=TimeToString((datetime)window,TIME_DATE|TIME_SECONDS);
      if(OpenCL.BufferRead(m_cWork.GetIndex(),diagnostic,0,0,8))
        {
         ulong identifier=0;
         for(int i=0;i<4;i++)
            identifier|=(ulong)diagnostic[4+i]<<(16*i);
         PrintFormat("AlphaQCM refresh removed %d invalid prepared factor(s) boundary=%s first_factor_id=%I64u bar_index=%d raw_status=%d",
                     removed,boundary,identifier,(int)diagnostic[3],(int)diagnostic[1]);
        }
      else
         PrintFormat("AlphaQCM refresh removed %d invalid prepared factor(s) boundary=%s",removed,boundary);
     }
   m_uQCMWindow=window;m_iQCMMarket=market.GetIndex();
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMEvaluateBatch - Evaluate the packed candidate batch           |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMEvaluateBatch(CBufferFloat *market,CBufferFloat *packed,const int count)
  {
   m_iQCMStatus=AG_TECHNICAL;
   m_iQCMBatch=0;
   if(m_bQCMUncertain||!m_bQCMBaseline||!market||!packed||count<1||
      m_iQCMMarket!=market.GetIndex()||(long)market.Total()<AE_CHANNELS*(long)m_iWindow||
      packed.Total()<(long)count*(1+(long)m_iTokens*(4+AG_VOCABULARY))||
      !QCMCache(market,packed,GetPointer(m_cEvaluated),count,true))
     {
      ReturnFalse
     }
   m_iQCMBatch=count;m_iQCMNext=0;m_iQCMPacked=packed.GetIndex();
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMCommitCandidate - Commit the next ordered candidate           |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMCommitCandidate(CBufferFloat *market,CBufferFloat *packed,const int count,const int index)
  {
   m_iQCMStatus=AG_TECHNICAL;
   if(m_bQCMUncertain||!m_bQCMBaseline||!market||!packed||
      market.GetIndex()!=m_iQCMMarket||packed.GetIndex()!=m_iQCMPacked||
      count!=m_iQCMBatch||index!=m_iQCMNext||index<0||index>=count||
      !QCMOrdered(market,packed,GetPointer(m_cEvaluated),index,1))
     {
      ReturnFalse
     }
   if(m_cControl.At(AG_POOL_STATUS)!=AG_TECHNICAL)
      m_iQCMNext++;
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMSignalStep - Dispatch one pool signal step                    |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMSignalStep(CBufferFloat *market,const int mode,const bool first,const int count,
                                 const bool recover_invalid)
  {
   m_iQCMStatus=AG_TECHNICAL;
   int span=count>0?count:m_iWindow;
   if(m_bQCMUncertain||!OpenCL||!market||span<m_iWindow||(long)market.Total()<AE_CHANNELS*(long)span)
     {
      ReturnFalse
     }
   int start=first?(mode>=2?m_iLookback:MathMax(m_iLookback,span-m_iContext)):span-1;
   long available=0;
   m_iQCMStatus=AQCM_OPENCL_ERROR;
   if(!OpenCL.GetLocalMemorySize(available))
     {
      ReturnFalse
     }

   if(!QCMEnsure(m_cHistoryValues,2*(long)m_iCapacity*span)||
      !QCMEnsure(m_cQCMScores,2*(long)span+1))
     {
      m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx("RESOURCE_UNSUPPORTED: AlphaQCM signal values and scores")
     }
   long tile_budget=available>512?available-512:0;
   int tile=(int)MathMin(span,tile_budget/(8*(long)m_iTokens));
   while(tile>m_iLookback)
     {
      long slots=(long)m_iTokens*tile;
      long bytes=4*(slots+MathMax(slots,3*(m_iTokens+1)));
      if(bytes>INT_MAX||!OpenCL.SetArgumentLocalMemory(def_k_AGPoolEvaluateHistory,8,(int)bytes))
        {
         tile/=2;
         continue;
        }

      long actual=OpenCL.GetKernelInfoInteger(def_k_AGPoolEvaluateHistory,CL_KERNEL_LOCAL_MEM_SIZE);
      if(actual<0)
        {
         ReturnFalse
        }
      if(actual<=available)
         break;
      tile-=(int)MathMax(1,(actual-available+8*m_iTokens-1)/(8*m_iTokens));
     }

   if(tile>m_iLookback)
     {
      setBuffer(def_k_AGPoolEvaluateHistory,0,market.GetIndex())
      setBuffer(def_k_AGPoolEvaluateHistory,1,m_cConfig.GetIndex())
      setBuffer(def_k_AGPoolEvaluateHistory,2,m_cBanks.GetIndex())
      setBuffer(def_k_AGPoolEvaluateHistory,3,m_cHistoryValues.GetIndex())
      setArgument(def_k_AGPoolEvaluateHistory,4,mode)
      setArgument(def_k_AGPoolEvaluateHistory,5,span)
      setArgument(def_k_AGPoolEvaluateHistory,6,start)
      setArgument(def_k_AGPoolEvaluateHistory,7,tile)
      if(!QCMRun(def_k_AGPoolEvaluateHistory,m_iCapacity))
        {
         ReturnFalse
        }
     }
   else
     {
      long stack=(long)m_iWindow*m_iTokens;
      long stride=stack+MathMax(stack,3*(m_iTokens+1))+(AE_CHANNELS+2)*(long)m_iWindow;
      int chunk=MathMin(8,m_iCapacity);
      while(chunk>0&&!QCMEnsure(m_cEvaluationWork,stride*chunk))
         chunk/=2;

      if(!chunk)
        {
         m_iQCMStatus=AQCM_RESOURCE_UNSUPPORTED;
         ReturnFalseEx("RESOURCE_UNSUPPORTED: global scratch for one AlphaQCM history formula")
        }
      setBuffer(AQCMPoolHistoryGlobalKernel,0,market.GetIndex())
      setBuffer(AQCMPoolHistoryGlobalKernel,1,m_cConfig.GetIndex())
      setBuffer(AQCMPoolHistoryGlobalKernel,2,m_cBanks.GetIndex())
      setBuffer(AQCMPoolHistoryGlobalKernel,3,m_cHistoryValues.GetIndex())
      setBuffer(AQCMPoolHistoryGlobalKernel,4,m_cEvaluationWork.GetIndex())
      setArgument(AQCMPoolHistoryGlobalKernel,6,mode)
      setArgument(AQCMPoolHistoryGlobalKernel,7,start)
      setArgument(AQCMPoolHistoryGlobalKernel,8,span)
      for(int base=0;base<m_iCapacity;base+=chunk)
        {
         setArgument(AQCMPoolHistoryGlobalKernel,5,base)
         if(!QCMRun(AQCMPoolHistoryGlobalKernel,MathMin(chunk,m_iCapacity-base)))
           {
            ReturnFalse
           }
        }
     }

   setBuffer(AQCMPoolScoreKernel,0,m_cConfig.GetIndex())
   setBuffer(AQCMPoolScoreKernel,1,m_cBanks.GetIndex())
   setBuffer(AQCMPoolScoreKernel,2,m_cHistoryValues.GetIndex())
   setBuffer(AQCMPoolScoreKernel,3,m_cQCMScores.GetIndex())
   setArgument(AQCMPoolScoreKernel,4,start)
   setArgument(AQCMPoolScoreKernel,5,span)
   setArgument(AQCMPoolScoreKernel,6,mode)
   setArgument(AQCMPoolScoreKernel,7,(int)recover_invalid)
   if(!QCMRun(AQCMPoolScoreKernel,span-start))
     {
      ReturnFalse
     }

   int signal_index=mode==2?m_cPreparedSignal.GetIndex():m_cSignal.GetIndex();
   int context_index=mode==2?m_cPreparedContext.GetIndex():m_cContext.GetIndex();
   setBuffer(AQCMPoolAdvanceKernel,0,m_cConfig.GetIndex())
   setBuffer(AQCMPoolAdvanceKernel,1,m_cBanks.GetIndex())
   setBuffer(AQCMPoolAdvanceKernel,2,m_cRings.GetIndex())
   setBuffer(AQCMPoolAdvanceKernel,3,m_cControl.GetIndex())
   setBuffer(AQCMPoolAdvanceKernel,4,signal_index)
   setBuffer(AQCMPoolAdvanceKernel,5,context_index)
   setBuffer(AQCMPoolAdvanceKernel,6,m_cQCMScores.GetIndex())
   setArgument(AQCMPoolAdvanceKernel,7,start)
   setArgument(AQCMPoolAdvanceKernel,8,span)
   setArgument(AQCMPoolAdvanceKernel,9,mode)
   setArgument(AQCMPoolAdvanceKernel,12,(int)recover_invalid)
   for(int begin=start;begin<span;)
     {
      int end=begin+MathMin(32,span-begin);
      if(!QCMBindAdvance(begin,end)||!QCMRun(AQCMPoolAdvanceKernel,1))
        {
         if(begin!=start)
            m_bQCMUncertain=true;
         ReturnFalse
        }
      begin=end;
     }
//--- A numerical failure after a chronological ring update cannot be retried.
   return(QCMReadStatus(m_cQCMScores.GetIndex(),(uint)(2*(long)span*sizeof(float))));
  }

//+------------------------------------------------------------------+
//| QCMPrepareAppend - Prepare the signal history for appending      |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMPrepareAppend(CBufferFloat *market,const bool first)
  {
   if(first&&m_iHistoryCount>0)
     {
      if(!QCMSignalStep(GetPointer(m_cHistory),2,true,m_iHistoryCount))
        {
         ReturnFalse
        }
      m_iHistoryCount=0;
      return(true);
     }
   return(QCMSignalStep(market,2,first,0));
  }

//+------------------------------------------------------------------+
//| QCMRewarmActive - Rebuild active signal state for a new stream   |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMRewarmActive(CBufferFloat *market,const bool allow_refit,bool &staged)
  {
   staged=false;
   m_bQCMBaseline=false;
   m_iQCMBatch=0;
   m_uQCMWindow=0;
   int span=m_iHistoryCount>0?m_iHistoryCount:m_iWindow;
   CBufferFloat *history=m_iHistoryCount>0?GetPointer(m_cHistory):market;
   m_iHistoryCount=0;
   if(!QCMSignalStep(history,3,true,span,true))
     {
      ReturnFalse
     }
//--- Prefer the original weights when a contiguous valid suffix suffices.
   if(!allow_refit||m_cControl.At(AG_POOL_STATUS)!=AG_INVALID||
      span-m_iLookback<m_iNorm+m_iContext-1)
      return(true);

   if(!QCMOrdered(history,GetPointer(m_cDummy),GetPointer(m_cHistoryValues),span,AQ_POOL_REFIT_ACTIVE))
     {
      ReturnFalse
     }
   if(m_cControl.At(AG_POOL_STATUS)!=AG_OK)
      return(true);
   if(!QCMSignalStep(history,2,true,span,true))
     {
      ReturnFalse
     }
   staged=m_cControl.At(AG_POOL_SIGNAL_READY)==1;
   if(!staged&&!AbortPrepare())
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| QCMRewarmFailure - Read the rejected Active row and factor       |
//+------------------------------------------------------------------+
bool CAlphaGenPool::QCMRewarmFailure(const int span,int &row,int &raw_status,string &factor,string &tokens)
  {
   row=span-1;
   raw_status=(int)m_cControl.At(AG_POOL_STATUS);
   factor="n/a";
   tokens="";

//--- The score kernel writes row status only after the lookback.
   const int start=m_iLookback;
   const int rows=span-start;
   float scores[];
   if(!OpenCL||rows<=0||ArrayResize(scores,rows)!=rows||
      !OpenCL.BufferRead(m_cQCMScores.GetIndex(),scores,(uint)((span+start)*sizeof(float)),0,rows))
     {
      ReturnFalse
     }

   int rejected=0;
   while(rejected<rows&&scores[rejected]==AG_OK)
      rejected++;
   if(rejected==rows)
      return(true);

   row=start+rejected;
   raw_status=(int)scores[rejected];
   const int active=(int)m_cControl.At(AG_POOL_ACTIVE_COUNT);
   if(active<=0||raw_status==-1)
      return(true);

//--- Match the score kernel's first failing factor in Active bank order.
   const int values_count=2*span*active;
   float values[];
   if(active>=m_iCapacity||ArrayResize(values,values_count)!=values_count||
      !OpenCL.BufferRead(m_cHistoryValues.GetIndex(),values,0,0,values_count))
     {
      ReturnFalse
     }

   for(int column=0;column<active;column++)
     {
      const int status=(int)values[(2*column+1)*span+row];
      if(status==AG_OK)
         continue;
      if(status!=raw_status)
        {
         ReturnFalseEx("Active factor status differs from the rejected score")
        }

      const int stride=13+m_iTokens;
      const uint offset=(uint)((m_iBankSize+10+column*stride)*sizeof(float));
      float record[];
      if(ArrayResize(record,5+m_iTokens)!=5+m_iTokens||
         !OpenCL.BufferRead(m_cBanks.GetIndex(),record,offset,0,ArraySize(record)))
        {
         ReturnFalse
        }

      ulong identifier=0;
      for(int i=0;i<4;i++)
         identifier|=(ulong)record[1+i]<<(16*i);
      factor=StringFormat("%I64u",identifier);
      const int length=(int)record[0];
      for(int i=0;i<length&&i<m_iTokens;i++)
         tokens+=(i==0?"":",")+IntegerToString((int)record[5+i]);
      break;
     }
   return(true);
  }

#endif
