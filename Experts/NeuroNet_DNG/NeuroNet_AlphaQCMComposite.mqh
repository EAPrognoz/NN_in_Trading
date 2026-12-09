//+------------------------------------------------------------------+
//|                                   NeuroNet_AlphaQCMComposite.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26115 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAQCM_COMPOSITE_MQH
#define NEURONET_ALPHAQCM_COMPOSITE_MQH

#define AQCM_FILE_VERSION 1
#define AQCM_NETWORK_COUNT 4

//+------------------------------------------------------------------+
//| CNeuronAlphaQCMOCL - Own the search and trading lifecycles.      |
//+------------------------------------------------------------------+
class CNeuronAlphaQCMOCL : public CNeuronAlphaGenOCL
  {
protected:
   CNet                    m_qOnline;
   CNet                    m_qTarget;
   CNet                    m_zOnline;
   CNet                    m_zTarget;
   CAlphaQCMReplay         m_replay;
   CAlphaQCMGenerator      m_generator;
   CAlphaQCMObjective      m_objective;
   AQCReplayBatch          m_batch;
   CBufferFloat            m_reward;
   CBufferFloat            m_preflight;
   float                   m_qcmConfig[];
   int                     m_loadMode;
   ulong                   m_updates;
   ulong                   m_syncs;
   ulong                   m_candidate;
   ulong                   m_lastEvent;
   ulong                   m_lastDecision;
   ulong                   m_preparedRevision;
   ulong                   m_activeGeneration;
   ulong                   m_preparedWindow;
   float                   m_preparedIC;
   bool                    m_preparedUsable;
   ulong                   m_observationWatermark;
   string                  m_historySymbol;
   string                  m_historyServer;
   ENUM_TIMEFRAMES         m_historyTimeframe;
   bool                    m_qReady;
   bool                    m_updateInProgress;
   bool                    m_boundedLearner;
   bool                    m_bootstrap;
   bool                    m_recoverable;
   ulong                   m_searchAttempts;
   ulong                   m_searchEpisodes;

public:
   CNeuronAlphaQCMOCL(void);
   virtual bool      Init(uint outputs,uint index,COpenCLMy *context,uint count,ENUM_OPTIMIZATION method,uint batch) override;
//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int       Type(void) const override { return(defNeuronAlphaQCMOCL); }
   virtual bool      Save(const int handle) override;
   virtual bool      Load(const int handle) override;
   bool              Configure(const float &config[],const ulong seed);
   bool              AfterBuild(const bool created);
   bool              FinishSearch(const bool drain=true);
//+------------------------------------------------------------------+
//| BootstrapPending - Check whether bootstrap is pending            |
//+------------------------------------------------------------------+
   bool              BootstrapPending(void) const { return(m_bootstrap&&m_bSearchBudgetPending); }
   bool              ContinueBootstrap(void);
//+------------------------------------------------------------------+
//| SetBoundedLearner - Set bounded learner                          |
//+------------------------------------------------------------------+
   void              SetBoundedLearner(const bool bounded) { m_boundedLearner=bounded; }
   bool              HasSearchDebt(void);
   bool              DrainSearchStep(void);
   bool              CanRecover(void) const;
   bool              ResumeRecovery(void);
//+------------------------------------------------------------------+
//| SearchAttempts - Return the search attempts                      |
//+------------------------------------------------------------------+
   ulong             SearchAttempts(void) const { return(m_searchAttempts); }
//+------------------------------------------------------------------+
//| SearchEpisodes - Return the search episodes                      |
//+------------------------------------------------------------------+
   ulong             SearchEpisodes(void) const { return(m_searchEpisodes); }
   bool              SafeToSave(void) const;
   bool              CausalIdentity(const string symbol,const ENUM_TIMEFRAMES timeframe);
//+------------------------------------------------------------------+
//| LastServiceEvent - Return the last service event                 |
//+------------------------------------------------------------------+
   ulong             LastServiceEvent(void) const { return(m_lastEvent); }
//+------------------------------------------------------------------+
//| LastServiceDecision - Return the last service decision           |
//+------------------------------------------------------------------+
   ulong             LastServiceDecision(void) const { return(m_lastDecision); }
   bool              IssueEvent(ulong &id);
   bool              IssueDecision(ulong &id);
//+------------------------------------------------------------------+
//| SearchV - Return the search v                                    |
//+------------------------------------------------------------------+
   ulong             SearchV(void) { return(m_replay.Verified()); }
//+------------------------------------------------------------------+
//| SearchU - Return the search u                                    |
//+------------------------------------------------------------------+
   ulong             SearchU(void) const { return(m_updates); }
//+------------------------------------------------------------------+
//| TargetSyncs - Return the target syncs                            |
//+------------------------------------------------------------------+
   ulong             TargetSyncs(void) const { return(m_syncs); }
//+------------------------------------------------------------------+
//| ActiveGeneration - Return the active generation                  |
//+------------------------------------------------------------------+
   ulong             ActiveGeneration(void) const { return(m_activeGeneration); }
//+------------------------------------------------------------------+
//| PreparedRevision - Return the prepared revision                  |
//+------------------------------------------------------------------+
   ulong             PreparedRevision(void) const { return(m_preparedRevision); }
//+------------------------------------------------------------------+
//| CausalWatermark - Return the causal watermark                    |
//+------------------------------------------------------------------+
   ulong             CausalWatermark(void) const { return(m_observationWatermark); }
//+------------------------------------------------------------------+
//| SetPoolWarmupHistory - Set pool warmup history                   |
//+------------------------------------------------------------------+
   bool              SetPoolWarmupHistory(const float &history[],const int count)
     {
      return(m_cPool.SetWarmupHistory(history,count));
     }

protected:
   bool     TradeWorkspace(void);
   bool     SearchWorkspace(const bool create);
   bool     BuildNetwork(CNet *net,const bool iqn,const bool configure=true);
   bool     NetworkLoad(CNet *net,const int handle,const bool restore,const bool iqn);
   bool     Search(CBufferFloat *market,const ulong boundary,const bool defer_publication=false);
   bool     PreparePublication(CBufferFloat *market,const ulong boundary);
   bool     TradingAction(CNeuronBaseOCL *source,const ulong boundary);
   bool     CheckTradingAction(void);
   bool     PublishPool(CNeuronBaseOCL *source,const int flags,const ulong boundary);
   bool     ObservePool(CNeuronBaseOCL *source,const int flags,const ulong boundary);
   bool     Learn(void);
   bool     LearnBatch(AQCReplayBatch &batch);
   bool     Broken(const int status,const bool recoverable=false);
   int      ReplayFailure(void) const;
   virtual bool feedForward(CNeuronBaseOCL *source) override;
   virtual bool feedForward(CNeuronBaseOCL *source,CBufferFloat *context) override;
  };

//+------------------------------------------------------------------+
//| IssueEvent - Issue an exact event identifier                     |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::IssueEvent(ulong &id)
  {
   if(m_lastEvent==ULONG_MAX)
     {
      ReturnFalse
     }
   id=++m_lastEvent;
   return(true);
  }

//+------------------------------------------------------------------+
//| IssueDecision - Issue an exact decision identifier               |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::IssueDecision(ulong &id)
  {
   if(m_lastDecision==ULONG_MAX)
     {
      ReturnFalse
     }
   id=++m_lastDecision;
   return(true);
  }

//+------------------------------------------------------------------+
//| CNeuronAlphaQCMOCL - Initialize the object state                 |
//+------------------------------------------------------------------+
//--- Initialize without allocating the legacy token PPO.
CNeuronAlphaQCMOCL::CNeuronAlphaQCMOCL(void)
   : m_loadMode(AlphaQCMLoadMode),m_updates(0),m_syncs(0),m_candidate(0),m_lastEvent(0),m_lastDecision(0),
     m_preparedRevision(0),m_activeGeneration(0),m_preparedWindow(0),m_preparedIC(0),m_preparedUsable(false),
     m_observationWatermark(0),m_historyTimeframe(PERIOD_CURRENT),
     m_qReady(false),m_updateInProgress(false),m_boundedLearner(false),m_bootstrap(false),m_recoverable(false),
     m_searchAttempts(0),m_searchEpisodes(0)
  {
  }

//+------------------------------------------------------------------+
//| Init - Initialize the trainable AlphaQCM layer                   |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::Init(uint outputs,uint index,COpenCLMy *context,uint count,
                              ENUM_OPTIMIZATION method,uint batch)
  {
   if(!context||method!=ADAM||m_loadMode!=AQCM_TRAIN)
     {
      ReturnFalse
     }

   return(CNeuronAlphaGenOCL::Init(outputs,index,context,count,method,batch));
  }

//+------------------------------------------------------------------+
//| TradeWorkspace - Check trade workspace                           |
//+------------------------------------------------------------------+
//--- Retain only the working and training buffers used by trading.
bool CNeuronAlphaQCMOCL::TradeWorkspace(void)
  {
   int capacity=(int)m_fConfig[AG_CFG_TRADE_ROLLOUT];
   int context=(int)m_fConfig[AG_CFG_CONTEXT];
   int hidden=(int)m_fConfig[AG_CFG_TRADE_HIDDEN];

   if(context<1||hidden<1||
      !Allocate(m_cAccount,AG_ACCOUNT)||!Allocate(m_cWorkMetadata,(long)context*8)||
      !Allocate(m_cWorkAnchor,hidden*2)||!Allocate(m_cStageAnchor,hidden*2)||!Allocate(m_cEvicted,1))
     {
      ReturnFalse
     }

   if(m_loadMode!=AQCM_TRAIN)
      return(true);

   if(capacity<1||
      !Allocate(m_cTradeContextMetadata,(long)capacity*context*8)||
      !Allocate(m_cTradeIdentifiers,(long)capacity*8)||
      !Allocate(m_cTradeContexts,(long)capacity*context)||
      !Allocate(m_cTradeAnchors,(long)capacity*hidden*2)||
      !Allocate(m_cTradeAccounts,(long)capacity*AG_ACCOUNT)||
      !Allocate(m_cTradeSamples,(long)capacity*AG_ACTIONS)||
      !Allocate(m_cTradeActions,(long)capacity*AG_ACTIONS)||
      !Allocate(m_cTradeMetadata,(long)capacity*7)||
      !Allocate(m_cTradeGAE,(long)capacity*AG_GAE_FIELDS)||
      !Allocate(m_cReplayContext,context)||!Allocate(m_cReplayAnchor,hidden*2)||
      !Allocate(m_cReplayAccount,AG_ACCOUNT)||
      ArrayResize(m_uTradeDecisions,capacity)!=capacity||
      ArrayResize(m_fTradeRewards,capacity)!=capacity)
     {
      ReturnFalse
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| Configure - the shared pool, trading objects and search networks |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::Configure(const float &config[],const ulong seed)
  {
   if(m_bConfigured||m_loadMode!=AQCM_TRAIN||ArraySize(config)!=AQCM_CFG_SIZE||
      ArrayCopy(m_fConfig,config,0,0,AG_CFG_SIZE)!=AG_CFG_SIZE||
      ArrayCopy(m_qcmConfig,config,0,AG_CFG_SIZE,AQCM_CFG_SIZE-AG_CFG_SIZE)!=AQCM_CFG_SIZE-AG_CFG_SIZE)
     {
      ReturnFalse
     }

   m_uSeed=seed;
   uint mixed=(uint)(seed^(seed>>32));
   m_iFinanceRandom=mixed^0xc2b2ae35;
   if(m_iFinanceRandom==0)
      m_iFinanceRandom=1;

   if(!m_cEvaluator.Configure(OpenCL,m_fConfig)||!m_cPool.Configure(OpenCL,m_fConfig)||
      !m_cTrading.Configure(OpenCL,m_fConfig,mixed+0x85ebca6b)||
      !TradeWorkspace()||!SearchWorkspace(true))
     {
      ReturnFalse
     }

   m_bConfigured=true;

   return(true);
  }

//+------------------------------------------------------------------+
//| BuildNetwork - Build a search encoder and head                   |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::BuildNetwork(CNet *net,const bool iqn,const bool configure)
  {
   return(AQCBuildEncoderGraph(net,OpenCL,(int)m_fConfig[AG_CFG_MAX_TOKENS],AG_VOCABULARY,
                               (int)m_fConfig[AG_CFG_EMBEDDING],(int)m_fConfig[AG_CFG_SEARCH_HIDDEN],
                               (int)m_qcmConfig[AQCM_CFG_FREQUENCIES-AG_CFG_SIZE],iqn,configure));
  }

//+------------------------------------------------------------------+
//| SearchWorkspace - Reserve search training storage                |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::SearchWorkspace(const bool create)
  {
   if(m_loadMode!=AQCM_TRAIN)
      return(true);

   if(!m_replay.Configure(OpenCL,(int)m_qcmConfig[AQCM_CFG_REPLAY-AG_CFG_SIZE],
                          (int)m_fConfig[AG_CFG_MAX_TOKENS],AG_VOCABULARY,
                          (int)m_qcmConfig[AQCM_CFG_BATCH-AG_CFG_SIZE],
                          (int)m_qcmConfig[AQCM_CFG_QUANTILES-AG_CFG_SIZE],
                          (int)m_qcmConfig[AQCM_CFG_TARGET_QUANTILES-AG_CFG_SIZE],
                          m_qcmConfig[AQCM_CFG_PER_EPSILON-AG_CFG_SIZE],
                          m_qcmConfig[AQCM_CFG_PER_BETA-AG_CFG_SIZE],
                          (ulong)m_qcmConfig[AQCM_CFG_PER_BETA_UPDATES-AG_CFG_SIZE],
                          m_qcmConfig[AQCM_CFG_PER_ALPHA-AG_CFG_SIZE])||
      !Allocate(m_preflight,3)||!Allocate(m_reward,1)||
      !Allocate(m_cSearchMarket,(long)m_fConfig[AG_CFG_W]*5+AG_ACCOUNT))
     {
      ReturnFalse
     }

   if(create&&(!BuildNetwork(GetPointer(m_qOnline),false)||!BuildNetwork(GetPointer(m_qTarget),false)||
               !BuildNetwork(GetPointer(m_zOnline),true)||!BuildNetwork(GetPointer(m_zTarget),true)))
     {
      ReturnFalse
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| AfterBuild - Build after                                         |
//+------------------------------------------------------------------+
//--- Initialize device-only state once after selective Build.
bool CNeuronAlphaQCMOCL::AfterBuild(const bool created)
  {
   if(!m_bConfigured||m_qReady||m_loadMode==AQCM_VERIFY)
     {
      ReturnFalse
     }

   CAlphaQCMOpenCL *runtime=(CAlphaQCMOpenCL *)OpenCL;
   if(!runtime.ValidateTradingLocalMemory((int)m_fConfig[AG_CFG_TRADE_HIDDEN]))
      return(Broken(AQCM_RESOURCE_UNSUPPORTED));
   int candidates=m_loadMode==AQCM_TRAIN?(int)m_qcmConfig[AQCM_CFG_CANDIDATES-AG_CFG_SIZE]:0;
   if(!m_cPool.QCMValidateWorkspace(candidates))
      return(Broken(m_cPool.QCMStatus()));
   if(m_loadMode==AQCM_TRAIN)
     {
      if(!m_generator.Configure(OpenCL,(int)m_qcmConfig[AQCM_CFG_CANDIDATES-AG_CFG_SIZE],
                                (int)m_fConfig[AG_CFG_MAX_TOKENS],(int)m_fConfig[AG_CFG_EMBEDDING],
                                (int)m_fConfig[AG_CFG_SEARCH_HIDDEN],(int)m_qcmConfig[AQCM_CFG_POINTS-AG_CFG_SIZE],
                                m_qcmConfig[AQCM_CFG_EPSILON-AG_CFG_SIZE],m_qcmConfig[AQCM_CFG_BONUS-AG_CFG_SIZE],
                                (int)m_qcmConfig[AQCM_CFG_FREQUENCIES-AG_CFG_SIZE]))
        {
         ReturnFalse
        }

      if(created)
        {
         CNeuronAlphaQCMEncoderOCL *q=(CNeuronAlphaQCMEncoderOCL *)m_qOnline.Layer(1);
         CNeuronAlphaQCMEncoderOCL *z=(CNeuronAlphaQCMEncoderOCL *)m_zOnline.Layer(1);
         if(!q||!z||!m_replay.Initialize()||!q.InitializeWeights(m_uSeed,0)||!z.InitializeWeights(m_uSeed,1)||
            !m_qTarget.WeightsUpdate(GetPointer(m_qOnline),1.0f)||!m_zTarget.WeightsUpdate(GetPointer(m_zOnline),1.0f))
           {
            ReturnFalse
           }
        }
      else
         if(!m_replay.Restore())
           {
            ReturnFalse
           }
      if(!m_qTarget.TrainMode(false)||!m_zTarget.TrainMode(false)||
         !m_qOnline.TrainMode(true)||!m_zOnline.TrainMode(true))
        {
         ReturnFalse
        }
     }

   m_qReady=true;

   return(true);
  }

//+------------------------------------------------------------------+
//| Broken - Record a failed AlphaQCM operation                      |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::Broken(const int status,const bool recoverable)
  {
   m_iStatus=status;
   m_recoverable=recoverable&&!m_updateInProgress&&m_bConfigured;
   m_bCorrupted=true;

   ReturnFalseEx(StringFormat("AlphaQCM status=%d, V=%I64u, U=%I64u",status,SearchV(),SearchU()))
  }

//+------------------------------------------------------------------+
//| ReplayFailure - Map replay errors to AlphaQCM status             |
//+------------------------------------------------------------------+
int CNeuronAlphaQCMOCL::ReplayFailure(void) const
  {
   switch(m_replay.LastStatus())
     {
      case AQC_REPLAY_RESOURCE:
         return(AQCM_RESOURCE_UNSUPPORTED);
      case AQC_REPLAY_NUMERIC:
         return(AQCM_NUMERIC_ERROR);
      case AQC_REPLAY_INCONSISTENT:
         return(AQCM_UPDATE_INCONSISTENT);
      case AQC_REPLAY_OPENCL_ERROR:
         return(AQCM_OPENCL_ERROR);
     }
   return(AG_TECHNICAL);
  }

//+------------------------------------------------------------------+
//| SafeToSave - Check for a stable checkpoint boundary              |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::SafeToSave(void) const
  {
   return(m_loadMode==AQCM_TRAIN&&m_qReady&&CNeuronAlphaGenOCL::SafeToSave()&&
          !m_updateInProgress&&m_iPendingTrade<0&&m_replay.Consistent());
  }

//+------------------------------------------------------------------+
//| CausalIdentity - Bind the symbol, timeframe and server           |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::CausalIdentity(const string symbol,const ENUM_TIMEFRAMES timeframe)
  {
   if(symbol==""||timeframe==PERIOD_CURRENT)
     {
      ReturnFalse
     }

   string server=AccountInfoString(ACCOUNT_SERVER);
   if(m_historySymbol!=symbol||m_historyTimeframe!=timeframe||m_historyServer!=server)
      m_observationWatermark=0;

   m_uObserved=m_observationWatermark;
   m_historyServer=server;

   m_historySymbol=symbol;
   m_historyTimeframe=timeframe;
   return(true);
  }

//+------------------------------------------------------------------+
//| feedForward - Drive the search and trading forward paths         |
//+------------------------------------------------------------------+
//--- Keep inherited PPO calls on the trading-only branch.
bool CNeuronAlphaQCMOCL::feedForward(CNeuronBaseOCL *source,CBufferFloat *context)
  {
   if(context)
      m_cService=context;

   return(feedForward(source));
  }

//+------------------------------------------------------------------+
//| feedForward - Drive the search and trading forward paths         |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::feedForward(CNeuronBaseOCL *source)
  {
   if(!m_qReady||!source||!m_cService||m_cService.Total()<AG_CTX_SIZE||
      source.Neurons()!=(uint)(5*m_fConfig[AG_CFG_W]+AG_ACCOUNT)||m_bFrame||m_bCorrupted)
     {
      ReturnFalse
     }

   m_iPhase=(int)m_cService.At(AG_CTX_PHASE);
   int flags=(int)m_cService.At(AG_CTX_FLAGS);
   ulong boundary=Identifier(m_cService,AG_CTX_BOUNDARY);
   if(m_iPhase==AG_BACKWARD)
      return(m_loadMode==AQCM_TRAIN&&m_iTrainingKind==2&&Replay());

   m_iStatus=AG_OK;
   if(!ZeroOutput())
     {
      ReturnFalse
     }

   switch(m_iPhase)
     {
      case AG_OBSERVE:
         return(ObservePool(source,flags,boundary));
      case AG_ACT:
      case AG_INFER:
         return(TradingAction(source,boundary));
      case AG_EXIT_PENDING:
      case AG_FLUSH:
         return(Flush());
      case AG_PREPARE:
         if(m_loadMode!=AQCM_TRAIN||!bTrain)
           {
            m_iStatus=AG_WAIT;
            return(true);
           }
         if(m_bPoolWarmup&&(flags&AG_FLAG_WARMUP)!=0)
            return(PublishPool(source,flags,boundary));
         if((flags&AQCM_FLAG_PUBLICATION_ONLY)!=0)
            return(PreparePublication(source.getOutput(),boundary));
         return(Search(source.getOutput(),boundary));
      case AG_FINALIZED:
         m_iStatus=AG_FINALIZED;
         return(true);
     }

   ReturnFalse
  }

//+------------------------------------------------------------------+
//| ObservePool - Observe pool                                       |
//+------------------------------------------------------------------+
//--- Observe the same working context used by donor Act and feedback.
bool CNeuronAlphaQCMOCL::ObservePool(CNeuronBaseOCL *source,const int flags,const ulong boundary)
  {
   m_bNextReady=false;
   CBufferFloat *market=source.getOutput();

   if(!Slice(market,(int)m_fConfig[AG_CFG_W]*5,GetPointer(m_cAccount),0,AG_ACCOUNT)||!PoolControl())
     {
      ReturnFalse
     }

   bool first=((flags&AG_FLAG_RESET_WORK)!=0&&(flags&AG_FLAG_WARMUP)!=0);
   if(m_cPool.Control().At(AG_POOL_ACTIVE_READY)!=1&&!(first&&ActiveCount()>0))
     {
      m_iStatus=AG_WAIT;
      m_bWorkReady=false;
      return(true);
     }

   bool warmup=((flags&AG_FLAG_WARMUP)!=0);
   if(warmup)
     {
      if(first&&(!m_cPool.ResetContext()||!m_cWorkAnchor.BufferInit(m_cWorkAnchor.Total(),0)||
                 !m_cWorkAnchor.BufferWrite()))
        {
         ReturnFalse
        }
      if(!(first?m_cPool.QCMRewarmActive(market):m_cPool.QCMWarmup(market,false)))
         return(Broken(m_cPool.QCMStatus()));
     }
   else
      if(boundary!=m_uObserved)
        {
         if(m_bWorkReady&&(!Slice(m_cPool.Context(),0,GetPointer(m_cEvicted),0,1)||
            !m_cTrading.Encode(GetPointer(m_cEvicted),1,GetPointer(m_cWorkAnchor))||
            !m_cTrading.CommitAnchor()||
            !Slice(m_cTrading.Anchor(),0,GetPointer(m_cWorkAnchor),0,m_cWorkAnchor.Total())))
           {
            ReturnFalse
           }
         if(!m_cPool.QCMObserve(market))
            return(Broken(m_cPool.QCMStatus()));
        }

   if(!PoolControl())
     {
      ReturnFalse
     }
   if(m_cPool.Control().At(AG_POOL_SIGNAL_READY)!=1)
     {
      m_bWorkReady=false;
      m_iStatus=m_cPool.Control().At(AG_POOL_STATUS)==AG_WAIT?AG_WAIT:AG_INVALID;
      return(true);
     }

   if(!Metadata(warmup)||!m_cTrading.Encode(m_cPool.Context(),(int)m_fConfig[AG_CFG_CONTEXT],
                                           GetPointer(m_cWorkAnchor)))
     {
      ReturnFalse
     }

   m_bWorkReady=true;
   m_uObserved=boundary;
   m_observationWatermark=boundary;
   if(m_iPendingTrade>=0&&(flags&AG_FLAG_VALUE)!=0)
     {
      if(!m_cTrading.Heads(GetPointer(m_cAccount),1))
        {
         ReturnFalse
        }
      m_bNextReady=true;
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| PublishPool - Publish pool                                       |
//+------------------------------------------------------------------+
//--- Warm the pinned pool before making a new revision active.
bool CNeuronAlphaQCMOCL::PublishPool(CNeuronBaseOCL *source,const int flags,const ulong boundary)
  {
   if(m_iPendingTrade>=0||HasTraining()||!m_bPublicationPermit)
     {
      ReturnFalse
     }
   bool finish=((flags&AG_FLAG_END)!=0);
   if(!finish)
     {
      if(!m_cPool.QCMPrepareAppend(source.getOutput(),(flags&AG_FLAG_RESET_WORK)!=0))
         return(Broken(m_cPool.QCMStatus()));
      if(!PoolControl())
         return(Broken(AQCM_OPENCL_ERROR));
     }

   if(m_cPool.Control().At(AG_POOL_SIGNAL_READY)!=1)
     {
      if(!m_cPool.AbortPrepare())
         return(Broken(AQCM_OPENCL_ERROR));
      m_bPoolWarmup=false;
      m_iStatus=AG_WAIT;
      return(true);
     }

   if(!finish)
     {
      if(m_activeGeneration==ULONG_MAX||!m_cStageAnchor.BufferInit(m_cStageAnchor.Total(),0)||
         !m_cStageAnchor.BufferWrite()||
         !m_cTrading.Encode(m_cPool.StagedContext(),(int)m_fConfig[AG_CFG_CONTEXT],GetPointer(m_cStageAnchor)))
         return(Broken(AQCM_OPENCL_ERROR));
      m_iStatus=AG_PREPARING_POOL;
      return(true);
     }

   if(!m_cPool.Commit()||!PoolControl())
      return(Broken(AQCM_UPDATE_INCONSISTENT));

   m_bPoolWarmup=false;
   if(m_cPool.Control().At(AG_POOL_PUBLISHED)!=1)
     {
      m_iStatus=AG_WAIT;
      return(true);
     }
   if(!Slice(GetPointer(m_cStageAnchor),0,GetPointer(m_cWorkAnchor),0,m_cWorkAnchor.Total())||!Metadata(true))
      return(Broken(AQCM_UPDATE_INCONSISTENT));

   m_activeGeneration++;
   m_bPublicationPermit=false;
   m_bWorkReady=true;
   m_uObserved=boundary;
   m_uActionBoundary=boundary;
   m_observationWatermark=boundary;
   m_iStatus=AG_PUBLISHED;

   return(true);
  }

//+------------------------------------------------------------------+
//| CheckTradingAction - Distinguish dispatch and numeric failure.   |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::CheckTradingAction(void)
  {
   CBufferFloat *result=m_cEvaluator.NumericResult();
   if(!result||!m_cEvaluator.NumericBatch(m_cTrading.Action(),m_cTrading.Metadata(),NULL,NULL,true))
      return(Broken(AQCM_OPENCL_ERROR));
   setBuffer(def_k_AGNumericFinish,0,result.GetIndex())
   uint offset[]={0};
   uint global[]={1};
   kernelExecute(def_k_AGNumericFinish,offset,global)
   float status[1];
   if(!OpenCL.BufferRead(result.GetIndex(),status,0,0,1))
      return(Broken(AQCM_OPENCL_ERROR));
   if(status[0]!=AG_OK)
      return(Broken(AQCM_NUMERIC_ERROR,true));

   return(true);
  }

//+------------------------------------------------------------------+
//| TradingAction - Use donor policy and retain a typed result.      |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::TradingAction(CNeuronBaseOCL *source,const ulong boundary)
  {
   if(!m_bWorkReady||boundary!=m_uObserved||m_bSearchBudgetPending||m_bPoolWarmup||
      HasTraining()||m_iPendingTrade>=0||boundary==m_uActionBoundary)
     {
      m_iStatus=AG_WAIT;

      return(true);
     }

   if(!Slice(source.getOutput(),(int)m_fConfig[AG_CFG_W]*5,GetPointer(m_cAccount),0,AG_ACCOUNT))
      return(Broken(AQCM_OPENCL_ERROR));

   if(!m_cTrading.Forward(m_cPool.Context(),(int)m_fConfig[AG_CFG_CONTEXT],GetPointer(m_cWorkAnchor),
                          GetPointer(m_cAccount),bTrain&&m_iPhase==AG_ACT?0:1))
      return(Broken(AQCM_OPENCL_ERROR));

   if(!CheckTradingAction())
     {
      if(m_iStatus==AG_OK)
         return(Broken(AQCM_OPENCL_ERROR));
      ReturnFalse
     }

   if(!Slice(m_cTrading.Action(),0,Output,0,AG_ACTIONS))
      return(Broken(AQCM_OPENCL_ERROR));

   m_uActionBoundary=boundary;

   if(bTrain&&m_iPhase==AG_ACT)
     {
      int row=m_iTradeCount;
      int context=(int)m_fConfig[AG_CFG_CONTEXT];
      int hidden=(int)m_fConfig[AG_CFG_TRADE_HIDDEN];

      if(row>=(int)m_fConfig[AG_CFG_TRADE_ROLLOUT])
        {
         ReturnFalse
        }

      int version_offset=10+((int)m_fConfig[AG_CFG_POOL]+1)*(13+(int)m_fConfig[AG_CFG_MAX_TOKENS])+5;

      if(!Slice(GetPointer(m_cWorkMetadata),0,GetPointer(m_cTradeContextMetadata),row*context*8,context*8)||
         !Slice(m_cService,AG_CTX_DECISION,GetPointer(m_cTradeIdentifiers),row*8,4)||
         !Slice(m_cPool.Banks(),version_offset,GetPointer(m_cTradeIdentifiers),row*8+4,4)||
         !Slice(m_cPool.Context(),0,GetPointer(m_cTradeContexts),row*context,context)||
         !Slice(GetPointer(m_cWorkAnchor),0,GetPointer(m_cTradeAnchors),row*hidden*2,hidden*2)||
         !Slice(GetPointer(m_cAccount),0,GetPointer(m_cTradeAccounts),row*AG_ACCOUNT,AG_ACCOUNT)||
         !Slice(m_cTrading.Sample(),0,GetPointer(m_cTradeSamples),row*AG_ACTIONS,AG_ACTIONS)||
         !Slice(m_cTrading.Action(),0,GetPointer(m_cTradeActions),row*AG_ACTIONS,AG_ACTIONS)||
         !Slice(m_cTrading.Metadata(),0,GetPointer(m_cTradeMetadata),row*7,7)||
         !Slice(m_cTrading.Metadata(),0,GetPointer(m_cTradeMetadata),row*7+3,1)||
         !Slice(m_cTrading.Metadata(),2,GetPointer(m_cTradeGAE),row*AG_GAE_FIELDS+AG_GAE_VALUE,1)||
         !Scalar(GetPointer(m_cTradeGAE),row*AG_GAE_FIELDS+AG_GAE_READY,0))
         return(Broken(AQCM_UPDATE_INCONSISTENT));

      m_bNextReady=false;
      m_iPendingTrade=row;
      m_uDecision=Identifier(m_cService,AG_CTX_DECISION);
      m_uTradeDecisions[row]=m_uDecision;
      m_bPublicationPermit=false;
     }
   m_iStatus=AG_ACTION_READY;

   return(true);
  }
//+------------------------------------------------------------------+
//| Search - Check search                                            |
//+------------------------------------------------------------------+
//--- Generate and commit one bounded transaction per driver step.
bool CNeuronAlphaQCMOCL::Search(CBufferFloat *market,const ulong boundary,const bool defer_publication)
  {
   if(m_iPendingTrade>=0||HasTraining()||m_bPoolWarmup)
     {
      m_iStatus=AG_WAIT;
      return(true);
     }
   if(m_boundedLearner&&HasSearchDebt())
     {
      if(!DrainSearchStep())
        {
         ReturnFalse
        }
      m_iStatus=AG_WORKING;
      return(true);
     }
   if(!m_boundedLearner&&!Learn())
     {
      ReturnFalse
     }

   if(!m_bSearchBudgetPending)
     {
      if(boundary==m_uBoundary)
         return(true);
      m_uBoundary=boundary;
      m_iTrials=0;
      m_iBatchGenerated=0;
      m_iBatchProcessed=0;
      bool active=m_cPool.Control().At(AG_POOL_ACTIVE_READY)==1;
      m_bootstrap=!active&&!m_bWarmBudget;
      m_iBudget=(int)m_fConfig[m_bootstrap?AG_CFG_WARMUP_TRIALS:AG_CFG_SEARCH_TRIALS];

      CBufferFloat *search_market=market;
      if(m_bootstrap)
        {
         search_market=GetPointer(m_cSearchMarket);
         if(!Slice(market,0,search_market,0,search_market.Total()))
            return(Broken(AQCM_OPENCL_ERROR));
        }
      if(!m_cPool.QCMRefresh(search_market,false,boundary))
         return(Broken(m_cPool.QCMStatus()));
      int status=(int)m_cPool.Control().At(AG_POOL_STATUS);
      if(status==AG_SKIP||status==AG_WAIT)
        {
         m_iStatus=AG_OK;
         return(true);
        }
      if(status!=AG_OK)
         return(Broken(AG_TECHNICAL));
      if(m_cPool.QCMChanged()||m_preparedWindow!=boundary)
        {
         if(m_preparedRevision==ULONG_MAX)
            return(Broken(AG_TECHNICAL));
         m_preparedRevision++;
         m_preparedWindow=boundary;
        }
      m_preparedIC=m_cPool.QCMFitIC();
      m_preparedUsable=m_cPool.QCMAggregateUsable();
      m_bSearchBudgetPending=true;
     }

   if(m_iTrials==m_iBudget)
     {
      m_bSearchBudgetPending=false;
      m_bootstrap=false;
      return(defer_publication?true:PreparePublication(market,boundary));
     }
   if(m_bootstrap)
      market=GetPointer(m_cSearchMarket);

   int count=MathMin(m_iBudget-m_iTrials,(int)m_qcmConfig[AQCM_CFG_CANDIDATES-AG_CFG_SIZE]);
   if(count<1||m_candidate>ULONG_MAX-(ulong)count||m_preparedRevision>ULONG_MAX-(ulong)count)
      return(Broken(AG_TECHNICAL));

   SAQCInferenceView qWeights;
   SAQCInferenceView zWeights;
   CNeuronAlphaQCMEncoderOCL *q=(CNeuronAlphaQCMEncoderOCL *)m_qOnline.Layer(1);
   CNeuronAlphaQCMEncoderOCL *z=(CNeuronAlphaQCMEncoderOCL *)m_zOnline.Layer(1);
   if(!q||!z||!q.ExportInferenceViews(qWeights)||!z.ExportInferenceViews(zWeights))
      return(Broken(AG_TECHNICAL));

   // The first newly issued ID also uniquely identifies this transaction.
   ulong first=m_candidate;
   m_candidate+=(ulong)count;
   m_searchAttempts+=(ulong)count;
   m_iTrials+=count;
   m_bWarmBudget=true;
   m_iBatchGenerated=count;
   m_iBatchProcessed=0;
   bool warmup=SearchV()<(ulong)m_qcmConfig[AQCM_CFG_WARMUP-AG_CFG_SIZE];
   if(!m_generator.Generate(m_cEvaluator.Config().GetIndex(),qWeights,zWeights,m_uSeed,first,count,warmup))
      return(Broken(m_generator.Status()));

   CBufferFloat *packed=m_generator.Results();
   if(!packed||!m_cPool.QCMEvaluateBatch(market,packed,count))
      return(Broken(m_cPool.QCMStatus()));
   int stride=1+(int)m_fConfig[AG_CFG_MAX_TOKENS]*(4+AG_VOCABULARY);
   float size[1];
   for(int row=0;row<count;row++)
     {
      ulong before=m_preparedRevision;
      if(!m_cPool.QCMCommitCandidate(market,packed,count,row))
         return(Broken(m_cPool.QCMStatus()));
      int outcome=(int)m_cPool.Control().At(AG_POOL_STATUS);
      if(outcome==AG_TECHNICAL)
         return(Broken(AG_TECHNICAL));
      if(m_cPool.QCMChanged())
        {
         m_preparedRevision++;
         m_preparedIC=m_cPool.QCMFitIC();
         m_preparedUsable=m_cPool.QCMAggregateUsable();
        }
      m_iBatchProcessed++;

      if(m_cPool.Control().At(AG_POOL_REWARD_READY)==1)
        {
         if(!OpenCL.BufferRead(packed.GetIndex(),size,(uint)(row*stride*sizeof(float)),0,1)||
            !MathIsValidNumber(size[0])||size[0]!=(float)(int)size[0]||
            !Slice(m_cPool.Control(),AG_POOL_REWARD,GetPointer(m_reward),0,1)||
            !m_replay.PublishEpisode(packed.GetIndex(),row,(int)size[0],m_reward.GetIndex(),0,first+(ulong)row,
                                     boundary,before,m_preparedRevision,m_activeGeneration))
            return(Broken(AQCM_UPDATE_INCONSISTENT));
         m_searchEpisodes++;
        }
     }

   if(!m_boundedLearner&&!Learn())
     {
      ReturnFalse
     }
   if(m_boundedLearner||m_iTrials<m_iBudget||HasSearchDebt())
     {
      m_iStatus=AG_WORKING;
      return(true);
     }
   m_bSearchBudgetPending=false;
   m_bootstrap=false;

   return(defer_publication?true:PreparePublication(market,boundary));
  }

//+------------------------------------------------------------------+
//| ContinueBootstrap - Finish work on the pinned market window.     |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::ContinueBootstrap(void)
  {
   if(!BootstrapPending()||m_bCorrupted)
     {
      ReturnFalse
     }
   return(Search(GetPointer(m_cSearchMarket),m_uBoundary,true));
  }

//+------------------------------------------------------------------+
//| PreparePublication - Refresh the pool on the current window.     |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::PreparePublication(CBufferFloat *market,const ulong boundary)
  {
   if(m_bPublicationPermit&&m_iTradeCount==0&&PreparedCount()>0)
     {
      if(!m_cPool.QCMRefresh(market,true,boundary))
         return(Broken(m_cPool.QCMStatus()));
      int status=(int)m_cPool.Control().At(AG_POOL_STATUS);
      if(status==AG_TECHNICAL)
         return(Broken(AG_TECHNICAL));
      if(status==AG_OK)
        {
         if(m_cPool.QCMChanged()||m_preparedWindow!=boundary)
           {
            if(m_preparedRevision==ULONG_MAX)
               return(Broken(AQCM_UPDATE_INCONSISTENT));
            m_preparedRevision++;
            m_preparedWindow=boundary;
           }
         m_preparedIC=m_cPool.QCMFitIC();
         m_preparedUsable=m_cPool.QCMAggregateUsable();
        }
      if(status==AG_OK&&m_preparedUsable)
        {
         m_bPoolWarmup=true;
         m_iStatus=AG_PREPARING_POOL;
         return(true);
        }
     }
   m_iStatus=AG_OK;

   return(true);
  }

//+------------------------------------------------------------------+
//| FinishSearch - End search and optionally drain learning          |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::FinishSearch(const bool drain)
  {
   if(!m_qReady||m_bCorrupted||m_updateInProgress)
     {
      ReturnFalse
     }
   m_bSearchBudgetPending=false;
   m_bootstrap=false;

   if(m_loadMode==AQCM_TRAIN&&drain)
      return(Learn());
   return(true);
  }

//+------------------------------------------------------------------+
//| Learn - Check learn                                              |
//+------------------------------------------------------------------+
//--- Drain confirmed transition credit without changing logical B.
bool CNeuronAlphaQCMOCL::Learn(void)
  {
   while(HasSearchDebt())
     {
      if(!DrainSearchStep())
        {
         ReturnFalse
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| HasSearchDebt - Check confirmed transition credit.               |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::HasSearchDebt(void)
  {
   ulong warmup=(ulong)m_qcmConfig[AQCM_CFG_WARMUP-AG_CFG_SIZE];
   ulong credit=(ulong)m_qcmConfig[AQCM_CFG_CREDIT-AG_CFG_SIZE];
   ulong verified=SearchV();
   return(credit>0&&verified>warmup&&m_updates<(verified-warmup)/credit);
  }

//+------------------------------------------------------------------+
//| DrainSearchStep - Begin at most one complete learner update.     |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::DrainSearchStep(void)
  {
   if(!m_qReady||m_bCorrupted||m_updateInProgress||IsStopped()||
      m_qcmConfig[AQCM_CFG_CREDIT-AG_CFG_SIZE]<1)
     {
      ReturnFalse
     }
   return(!HasSearchDebt()||LearnBatch(m_batch));
  }

//+------------------------------------------------------------------+
//| CanRecover - Gate recovery on a proven clean failure.            |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::CanRecover(void) const
  {
   return(m_loadMode==AQCM_TRAIN&&m_boundedLearner&&m_qReady&&m_bCorrupted&&m_recoverable&&
          !m_updateInProgress&&!m_bFrame&&m_replay.Consistent());
  }

//+------------------------------------------------------------------+
//| ResumeRecovery - Permit the operator's finalization path.        |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::ResumeRecovery(void)
  {
   if(!CanRecover()||!m_replay.ReleaseBatch())
     {
      ReturnFalse
     }
   m_bSearchBudgetPending=false;
   m_bootstrap=false;
   m_bCorrupted=false;
   m_recoverable=false;
   m_iStatus=AG_OK;
   return(true);
  }

//+------------------------------------------------------------------+
//| LearnBatch - Commit one update after common preflight.           |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::LearnBatch(AQCReplayBatch &batch)
  {
   int rows=(int)m_qcmConfig[AQCM_CFG_BATCH-AG_CFG_SIZE];
   int current=(int)m_qcmConfig[AQCM_CFG_QUANTILES-AG_CFG_SIZE];
   int target=(int)m_qcmConfig[AQCM_CFG_TARGET_QUANTILES-AG_CFG_SIZE];
   int period=(int)m_qcmConfig[AQCM_CFG_SYNC-AG_CFG_SIZE];
   CNeuronAlphaQCMEncoderOCL *q=(CNeuronAlphaQCMEncoderOCL *)m_qOnline.Layer(1);
   CNeuronAlphaQCMEncoderOCL *z=(CNeuronAlphaQCMEncoderOCL *)m_zOnline.Layer(1);
   CNeuronAlphaQCMEncoderOCL *qt=(CNeuronAlphaQCMEncoderOCL *)m_qTarget.Layer(1);
   CNeuronAlphaQCMEncoderOCL *zt=(CNeuronAlphaQCMEncoderOCL *)m_zTarget.Layer(1);
   if(period<1||!q||!z||!qt||!zt)
      return(Broken(AG_TECHNICAL));

   if(!m_replay.Sample(m_uSeed,m_updates,m_updates,batch))
      return(Broken(ReplayFailure()));
   if(!m_objective.Accumulate(OpenCL,batch,GetPointer(m_qOnline),GetPointer(m_zOnline),
                              GetPointer(m_qTarget),GetPointer(m_zTarget),rows,AG_VOCABULARY,current,target,
                              m_qcmConfig[AQCM_CFG_GAMMA-AG_CFG_SIZE],m_qcmConfig[AQCM_CFG_KAPPA-AG_CFG_SIZE],
                              m_fConfig[AG_CFG_POSITION_SCALE],m_preflight.GetIndex()))
      return(Broken(m_objective.Status()));
   if(!m_preflight.BufferRead())
      return(Broken(AG_TECHNICAL));
   if(m_preflight.At(0)!=0)
      return(Broken(AQCM_NUMERIC_ERROR,true));
   if(!m_replay.PreparePriorities(m_objective.PriorityLoss()))
      return(Broken(ReplayFailure()));

   m_updateInProgress=true;
   if(!q.Apply()||!z.Apply()||!m_replay.CommitPriorities())
      return(Broken(AQCM_UPDATE_INCONSISTENT));
   if((m_updates+1)%(ulong)period==0)
     {
      if(!m_qTarget.WeightsUpdate(GetPointer(m_qOnline),1.0f)||
         !m_zTarget.WeightsUpdate(GetPointer(m_zOnline),1.0f))
         return(Broken(AQCM_UPDATE_INCONSISTENT));
      m_syncs++;
     }
   m_updates++;
   m_updateInProgress=false;

   return(true);
  }

//+------------------------------------------------------------------+
//| NetworkLoad - Read a framed internal network                     |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::NetworkLoad(CNet *net,const int handle,const bool restore,const bool iqn)
  {
   ulong start;
   ulong end;
   if(!AQCReadEncoderFrame(handle,iqn,(int)m_fConfig[AG_CFG_MAX_TOKENS],AG_VOCABULARY,
                           (int)m_fConfig[AG_CFG_EMBEDDING],(int)m_fConfig[AG_CFG_SEARCH_HIDDEN],
                           (int)m_qcmConfig[AQCM_CFG_FREQUENCIES-AG_CFG_SIZE],start,end))
     {
      ReturnFalse
     }

   if(restore&&(!FileSeek(handle,(long)(start+INT_VALUE),SEEK_SET)||
      !BuildNetwork(net,iqn,false)||!net.Layer(1).Load(handle)||FileTell(handle)!=end))
     {
      ReturnFalse
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| Save - the donor components and the framed training state        |
//+------------------------------------------------------------------+
bool CNeuronAlphaQCMOCL::Save(const int handle)
  {
   if(!SafeToSave()||!Output.BufferRead()||!PrevOutput.BufferRead()||!Gradient.BufferRead()||
      !CNeuronBaseOCL::Save(handle))
     {
      ReturnFalse
     }

   dFileWriteUInt(handle,AQCM_FILE_VERSION)
   dFileWriteUInt(handle,AQCM_CFG_SIZE)
   for(int i=0;i<AG_CFG_SIZE;i++)
     {
      dFileWriteFloat(handle,m_fConfig[i])
     }
   for(int i=0;i<AQCM_CFG_SIZE-AG_CFG_SIZE;i++)
     {
      dFileWriteFloat(handle,m_qcmConfig[i])
     }
   uint vocabulary[]=AG_VOCABULARY_ORDER;
   dFileWriteUInt(handle,AG_VOCABULARY)
   for(int i=0;i<AG_VOCABULARY;i++)
     {
      dFileWriteUInt(handle,vocabulary[i])
     }
   dFileWriteUInt(handle,m_iFinanceRandom)
   dFileWriteUInt(handle,m_bWarmBudget)
   dFileWriteUInt(handle,m_historyTimeframe)
   dFileWriteUInt(handle,m_preparedUsable)
   dFileWriteFloat(handle,m_preparedIC)
   ulong state[]={m_uSeed,m_uTradeUpdates,m_updates,m_syncs,m_candidate,m_preparedRevision,
                  m_activeGeneration,m_preparedWindow,m_observationWatermark,m_lastEvent,m_lastDecision};
   for(int i=0;i<ArraySize(state);i++)
      if(FileWriteLong(handle,(long)state[i])!=sizeof(long))
        {
         ReturnFalse
        }

   string identity[]={m_historySymbol,m_historyServer};
   for(int i=0;i<ArraySize(identity);i++)
     {
      int length=StringLen(identity[i]);
      if(length>256)
        {
         ReturnFalse
        }
      dFileWriteUInt(handle,length)
      for(int j=0;j<length;j++)
         if(FileWriteInteger(handle,StringGetCharacter(identity[i],j),SHORT_VALUE)!=SHORT_VALUE)
           {
            ReturnFalse
           }
     }
   if(!m_cPool.Save(handle)||!m_cTrading.Save(handle)||
      !AQCWriteEncoderFrame(m_qOnline.Layer(1),handle)||!AQCWriteEncoderFrame(m_qTarget.Layer(1),handle)||
      !AQCWriteEncoderFrame(m_zOnline.Layer(1),handle)||!AQCWriteEncoderFrame(m_zTarget.Layer(1),handle)||
      !m_replay.Save(handle))
     {
      ReturnFalse
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Check load                                                |
//+------------------------------------------------------------------+
//--- Restore owners in TRAIN and validate bounded sections otherwise.
bool CNeuronAlphaQCMOCL::Load(const int handle)
  {
   if(!OpenCL||!CNeuronBaseOCL::Load(handle)||Neurons()!=AG_ACTIONS||Optimization()!=ADAM)
     {
      ReturnFalse
     }
   // The native weightless branch returns before registering the layer.
   if(OpenCL.IsCollectingSelectiveKernels()&&!OpenCL.RegisterSelectiveLayer(Type(),ADAM))
     {
      ReturnFalse
     }

   uint version=0,length=0;
   dFileReadUInt(handle,version)
   dFileReadUInt(handle,length)
   if(version!=AQCM_FILE_VERSION||length!=AQCM_CFG_SIZE||ArraySize(AlphaQCMExpectedConfig)!=AQCM_CFG_SIZE||
      ArrayResize(m_fConfig,AG_CFG_SIZE)!=AG_CFG_SIZE||
      ArrayResize(m_qcmConfig,AQCM_CFG_SIZE-AG_CFG_SIZE)!=AQCM_CFG_SIZE-AG_CFG_SIZE)
     {
      ReturnFalse
     }
   for(int i=0;i<AG_CFG_SIZE;i++)
     {
      dFileReadUFloat(handle,m_fConfig[i])
      if(!MathIsValidNumber(m_fConfig[i])||m_fConfig[i]!=AlphaQCMExpectedConfig[i])
        {
         ReturnFalse
        }
     }
   for(int i=0;i<AQCM_CFG_SIZE-AG_CFG_SIZE;i++)
     {
      dFileReadUFloat(handle,m_qcmConfig[i])
      if(!MathIsValidNumber(m_qcmConfig[i])||m_qcmConfig[i]!=AlphaQCMExpectedConfig[i+AG_CFG_SIZE])
        {
         ReturnFalse
        }
     }
   uint vocabulary[]=AG_VOCABULARY_ORDER;
   uint token=0;
   dFileReadUInt(handle,length)
   if(length!=AG_VOCABULARY)
     {
      ReturnFalse
     }
   for(int i=0;i<AG_VOCABULARY;i++)
     {
      dFileReadUInt(handle,token)
      if(token!=vocabulary[i])
        {
         ReturnFalse
        }
     }

   uint warm=0,tf=0,aggregate=0;
   dFileReadUInt(handle,m_iFinanceRandom)
   dFileReadUInt(handle,warm)
   dFileReadUInt(handle,tf)
   dFileReadUInt(handle,aggregate)
   dFileReadUFloat(handle,m_preparedIC)
   if(warm>1||aggregate>1||!MathIsValidNumber(m_preparedIC)||m_iFinanceRandom==0)
     {
      ReturnFalse
     }
   m_bWarmBudget=(warm==1);
   m_preparedUsable=(aggregate==1);
   m_historyTimeframe=(ENUM_TIMEFRAMES)tf;
   ulong state[11];
   for(int i=0;i<ArraySize(state);i++)
     {
      if(FileSize(handle)-FileTell(handle)<sizeof(long))
        {
         ReturnFalse
        }
      state[i]=(ulong)FileReadLong(handle);
     }
   m_uSeed=state[0];
   m_uTradeUpdates=state[1];
   m_updates=state[2];
   m_syncs=state[3];
   m_candidate=state[4];
   m_preparedRevision=state[5];
   m_activeGeneration=state[6];
   m_preparedWindow=state[7];
   m_observationWatermark=state[8];
   m_lastEvent=state[9];
   m_lastDecision=state[10];
   string identity[2];
   for(int i=0;i<ArraySize(identity);i++)
     {
      dFileReadUInt(handle,length)
      if(length>256||(ulong)length*SHORT_VALUE>FileSize(handle)-FileTell(handle))
        {
         ReturnFalse
        }
      for(uint j=0;j<length;j++)
         identity[i]+=ShortToString((ushort)FileReadInteger(handle,SHORT_VALUE));
     }
   m_historySymbol=identity[0];
   m_historyServer=identity[1];

   bool restore=m_loadMode==AQCM_TRAIN;
   if(!m_cEvaluator.Configure(OpenCL,m_fConfig)||!m_cPool.Configure(OpenCL,m_fConfig)||
      !m_cPool.Load(handle)||!m_cTrading.Load(handle,OpenCL)||!TradeWorkspace()||!SearchWorkspace(false)||
      !NetworkLoad(GetPointer(m_qOnline),handle,restore,false)||!NetworkLoad(GetPointer(m_qTarget),handle,restore,false)||
      !NetworkLoad(GetPointer(m_zOnline),handle,restore,true)||!NetworkLoad(GetPointer(m_zTarget),handle,restore,true)||
      !m_replay.Load(handle,(int)m_qcmConfig[AQCM_CFG_REPLAY-AG_CFG_SIZE],
                     (int)m_fConfig[AG_CFG_MAX_TOKENS],AG_VOCABULARY,m_candidate,restore))
     {
      ReturnFalse
     }

   ulong warmup=(ulong)m_qcmConfig[AQCM_CFG_WARMUP-AG_CFG_SIZE];
   ulong credit=(ulong)m_qcmConfig[AQCM_CFG_CREDIT-AG_CFG_SIZE];
   ulong period=(ulong)m_qcmConfig[AQCM_CFG_SYNC-AG_CFG_SIZE];
   ulong verified=m_replay.Verified();
   if(credit==0||period==0||m_syncs!=m_updates/period||
      m_updates>(verified>warmup?(verified-warmup)/credit:0)||!m_cPool.QCMValidLoadedActive())
     {
      ReturnFalse
     }

   m_bPublicationPermit=m_cPool.Control().At(AG_POOL_ACTIVE_READY)!=1;
   m_bConfigured=true;

   return(true);
  }

#ifdef AQCM_ANALYTIC_PROFILE

//+------------------------------------------------------------------+
//| SAQCMProfileLearning - Configure distributional search           |
//+------------------------------------------------------------------+
struct SAQCMProfileLearning
  {
   int   candidates;
   int   capacity;
   int   batch;
   int   quantiles;
   int   target_quantiles;
   int   embedding;
   int   hidden;
   int   frequencies;
   int   points;
   int   sync;
   float epsilon;
   float bonus;
   float gamma;
   float kappa;
   float position_scale;
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileLearner - Train the native search networks       |
//+------------------------------------------------------------------+
class CAlphaQCMProfileLearner : public CAlphaQCMProfileEpisodes
  {
private:
   CAlphaQCMOpenCL           m_runtime;
   CNet                      m_q;
   CNet                      m_q_target;
   CNet                      m_z;
   CNet                      m_z_target;
   CAlphaQCMReplay           m_replay;
   CAlphaQCMObjective        m_objective;
   CAlphaQCMProfileGenerator m_generator;
   CBufferFloat              m_preflight;
   CBufferFloat              m_reward;
   SAQCMProfileLearning      m_config;
   int                       m_arity[];
   int                       m_lookback[];
   float                     m_payload[];
   int                       m_length;
   int                       m_window;
   int                       m_budget;
   int                       m_actions;
   int                       m_channels;
   int                       m_wave;
   int                       m_pending;
   int                       m_steps;
   ulong                     m_seed;
   ulong                     m_next;
   ulong                     m_updates;
   ulong                     m_syncs;
   ulong                     m_boundary;
   bool                      m_consistent;

public:
                             CAlphaQCMProfileLearner(void);
   bool                      Configure(const SAQCMProfileLearning &config,const int length,const int window,
                                       const int budget,const int channels,const int &arity[],
                                       const int &lookback[],const ulong seed);
   bool                      Start(const datetime boundary);
   virtual bool              Next(const int attempt,float &episode[]) override;
   virtual bool              Commit(const float reward) override;
   bool                      Save(const int handle);
   bool                      Load(const int handle,const bool restore);
   ulong                     Verified(void) const { return(m_replay.Verified()); }
   ulong                     Updates(void) const { return(m_updates); }
   ulong                     Syncs(void) const { return(m_syncs); }
   ulong                     Boundary(void) const { return(m_boundary); }

private:
   CNeuronAlphaQCMEncoderOCL *Layer(CNet &net) { return((CNeuronAlphaQCMEncoderOCL *)net.Layer(1)); }
   bool                      Graph(CNet &net,const bool iqn,const bool configure);
   bool                      Begin(const bool create);
   bool                      TrainMode(void);
   bool                      Generate(const int count);
   bool                      Learn(void);
   bool                      LoadGraph(CNet &net,const int handle,const bool iqn,const bool restore);
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileLearner - Initialize the search lifecycle        |
//+------------------------------------------------------------------+
CAlphaQCMProfileLearner::CAlphaQCMProfileLearner(void):
   m_length(0),m_window(0),m_budget(0),m_actions(0),m_channels(0),m_wave(0),
   m_pending(0),m_steps(0),m_seed(0),m_next(0),m_updates(0),m_syncs(0),
   m_boundary(0),m_consistent(false)
  {
  }

//+------------------------------------------------------------------+
//| Configure - Validate the profile and copy its grammar            |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Configure(const SAQCMProfileLearning &config,const int length,const int window,
                                       const int budget,const int channels,const int &arity[],
                                       const int &lookback[],const ulong seed)
  {
   const int actions=ArraySize(arity);
   if(m_actions!=0||actions<AG_OPEN+channels||actions>64||ArraySize(lookback)!=actions||
      channels<1||length<2||length>64||window<1||budget<1||
      config.candidates<1||config.candidates>256||config.capacity<length||
      config.batch<2||config.batch>config.capacity||config.quantiles<1||config.target_quantiles<1||
      config.embedding<2||config.hidden<1||config.frequencies<1||config.points<1||config.sync<1||
      !MathIsValidNumber(config.epsilon)||config.epsilon<0||config.epsilon>1||
      !MathIsValidNumber(config.bonus)||config.bonus<0||
      !MathIsValidNumber(config.gamma)||config.gamma<0||config.gamma>1||
      !MathIsValidNumber(config.kappa)||config.kappa<=0||
      !MathIsValidNumber(config.position_scale)||config.position_scale<=0||
      ArrayCopy(m_arity,arity)!=actions||ArrayCopy(m_lookback,lookback)!=actions)
     {
      ReturnFalseEx("Invalid profile GPU geometry or learning parameters")
     }
   m_config=config;
   m_length=length;
   m_window=window;
   m_budget=budget;
   m_actions=actions;
   m_channels=channels;
   m_seed=seed;
   return(true);
  }

//+------------------------------------------------------------------+
//| Graph - Create an online or target search network                |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Graph(CNet &net,const bool iqn,const bool configure)
  {
   return(AQCBuildEncoderGraph(GetPointer(net),GetPointer(m_runtime),m_length,m_actions,
                               m_config.embedding,m_config.hidden,m_config.frequencies,iqn,configure));
  }

//+------------------------------------------------------------------+
//| Begin - Prepare the context and four network owners              |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Begin(const bool create)
  {
   const string kernels[]={"AQReplayTreeLeaves","AQReplayTreeLevel","AQReplayStageEpisode",
                           "AQReplayPublishEpisode","AQReplaySample","AQReplayGather","AQReplayTau",
                           "AQReplayStagePriorities","AQReplayCommitPriorities","AQReplayMirrorTree",
                           "AQReplayCheckIntervals","AQReplayStatus"};
   if(!m_runtime.Begin()||!m_generator.Register(GetPointer(m_runtime))||
      !m_runtime.Require(def_k_AGCopySlice,"AGCopySlice")||
      !m_runtime.Require(def_k_LSTM_UpdateWeightsAdam,"LSTM_UpdateWeightsAdam"))
     {
      ReturnFalse
     }
   for(int i=0;i<ArraySize(kernels);++i)
      if(!m_runtime.Require(def_k_AQReplayTreeLeaves+i,kernels[i]))
        {
         ReturnFalse
        }
   if(!Graph(m_q,false,create)||!Graph(m_q_target,false,create)||!Graph(m_z,true,create)||
      !Graph(m_z_target,true,create)||
      !m_replay.Configure(GetPointer(m_runtime),m_config.capacity,m_length,m_actions,m_config.batch,
                          m_config.quantiles,m_config.target_quantiles,1.0e-6f,0.4f,200000,0.5f)||
      !AQCNetStorage(GetPointer(m_runtime),m_preflight,3)||!AQCNetStorage(GetPointer(m_runtime),m_reward,1))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| TrainMode - Set the modes for online and target networks         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::TrainMode(void)
  {
   return(m_q.TrainMode(true)&&m_z.TrainMode(true)&&
          m_q_target.TrainMode(false)&&m_z_target.TrainMode(false));
  }

//+------------------------------------------------------------------+
//| Start - Initialize search on the pinned causal window            |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Start(const datetime boundary)
  {
   if(m_actions<AG_OPEN+1||boundary<=0||m_boundary!=0||!Begin(true)||!m_runtime.Build()||
      !m_generator.Configure(GetPointer(m_runtime),(int)MathMin(m_config.candidates,m_budget),
                             m_length,m_window,m_arity,m_lookback,m_config.embedding,m_config.hidden,
                             m_config.points,m_config.epsilon,m_config.bonus,m_config.frequencies,
                             m_config.position_scale)||!m_replay.Initialize()||
      !Layer(m_q).InitializeWeights(m_seed,0)||!Layer(m_z).InitializeWeights(m_seed,1)||
      !m_q_target.WeightsUpdate(GetPointer(m_q),1.0f)||!m_z_target.WeightsUpdate(GetPointer(m_z),1.0f)||
      !TrainMode())
     {
      ReturnFalseEx("Failed to initialise profile GPU Replay and Q/IQN")
     }
   m_boundary=(ulong)boundary;
   m_consistent=true;
   return(true);
  }

//+------------------------------------------------------------------+
//| Generate - Use the current online Q and IQN parameter views      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Generate(const int count)
  {
   SAQCInferenceView q;
   SAQCInferenceView z;
   const int elements=(1+m_length*(4+m_actions))*count;
   if(!Layer(m_q).ExportInferenceViews(q)||!Layer(m_z).ExportInferenceViews(z)||
      !m_generator.Generate(q,z,m_seed,m_next,count,m_next<(ulong)m_channels)||
      ArrayResize(m_payload,elements)!=elements||
      !m_runtime.BufferRead(m_generator.Results().GetIndex(),m_payload,0,0,elements))
     {
      ReturnFalse
     }
   m_wave=count;
   m_pending=0;
   return(true);
  }

//+------------------------------------------------------------------+
//| Next - Read one packed candidate for the causal scorer           |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Next(const int attempt,float &episode[])
  {
   const int stride=1+m_length*(4+m_actions);
   if(!m_consistent||m_steps!=0||attempt<0||(ulong)attempt!=m_next||attempt>=m_budget||
      (m_pending==m_wave&&!Generate((int)MathMin(m_config.candidates,m_budget-attempt)))||
      ArrayResize(episode,stride)!=stride||ArrayCopy(episode,m_payload,0,m_pending*stride,stride)!=stride||
      !MathIsValidNumber(episode[0])||episode[0]<2||episode[0]>m_length||episode[0]!=MathFloor(episode[0]))
     {
      ReturnFalseEx("Invalid generated AlphaQCM episode")
     }
   m_steps=(int)episode[0];
   return(true);
  }

//+------------------------------------------------------------------+
//| Learn - Commit both native gradients and Replay priorities       |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Learn(void)
  {
   AQCReplayBatch batch;
   if(!m_replay.Sample(m_seed,m_updates,m_updates,batch)||
      !m_objective.Accumulate(GetPointer(m_runtime),batch,GetPointer(m_q),GetPointer(m_z),
                              GetPointer(m_q_target),GetPointer(m_z_target),m_config.batch,m_actions,
                              m_config.quantiles,m_config.target_quantiles,m_config.gamma,m_config.kappa,
                              m_config.position_scale,m_preflight.GetIndex())||
      !m_preflight.BufferRead()||m_preflight.At(0)!=0||
      !m_replay.PreparePriorities(m_objective.PriorityLoss())||
      !Layer(m_q).Apply()||!Layer(m_z).Apply()||!m_replay.CommitPriorities())
     {
      ReturnFalseEx("Failed to commit profile Q/IQN Replay update")
     }
   ++m_updates;
   if(m_updates%(ulong)m_config.sync==0)
     {
      if(!m_q_target.WeightsUpdate(GetPointer(m_q),1.0f)||!m_z_target.WeightsUpdate(GetPointer(m_z),1.0f))
        {
         ReturnFalse
        }
      ++m_syncs;
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Commit - Publish the scored episode and update after its wave    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Commit(const float reward)
  {
   if(!m_consistent||m_steps<2||!MathIsValidNumber(reward))
     {
      ReturnFalse
     }
   m_consistent=false;
   const float values[]={reward};
   if(!m_reward.AssignArray(values)||!m_reward.BufferWrite()||
      !m_replay.PublishEpisode(m_generator.Results().GetIndex(),m_pending,m_steps,m_reward.GetIndex(),0,
                               m_next,m_boundary,0,0,0))
     {
      ReturnFalseEx("Failed to publish the profile Replay episode")
     }
   ++m_next;
   ++m_pending;
   m_steps=0;
   if(m_pending==m_wave&&!Learn())
     {
      ReturnFalse
     }
   m_consistent=true;
   return(true);
  }

//+------------------------------------------------------------------+
//| LoadGraph - Validate or restore a framed native network          |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::LoadGraph(CNet &net,const int handle,const bool iqn,const bool restore)
  {
   ulong start;
   ulong end;
   if(!AQCReadEncoderFrame(handle,iqn,m_length,m_actions,m_config.embedding,m_config.hidden,
                           m_config.frequencies,start,end))
     {
      ReturnFalse
     }
   if(restore&&(!FileSeek(handle,(long)(start+INT_VALUE),SEEK_SET)||
      !Layer(net).Load(handle)||FileTell(handle)!=end))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Save - Preserve the confirmed search and deterministic counters  |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Save(const int handle)
  {
   if(!m_consistent||m_steps!=0||m_next!=(ulong)m_budget||m_updates==0||
      FileWriteLong(handle,(long)m_boundary)!=sizeof(long)||
      FileWriteLong(handle,(long)m_next)!=sizeof(long)||
      FileWriteLong(handle,(long)m_updates)!=sizeof(long)||
      FileWriteLong(handle,(long)m_syncs)!=sizeof(long)||
      !AQCWriteEncoderFrame(m_q.Layer(1),handle)||!AQCWriteEncoderFrame(m_q_target.Layer(1),handle)||
      !AQCWriteEncoderFrame(m_z.Layer(1),handle)||!AQCWriteEncoderFrame(m_z_target.Layer(1),handle)||
      !m_replay.Save(handle))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Verify search state and restore the GPU only for Study    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileLearner::Load(const int handle,const bool restore)
  {
   if(m_actions==0||FileSize(handle)-FileTell(handle)<4*sizeof(long))
     {
      ReturnFalse
     }
   m_boundary=(ulong)FileReadLong(handle);
   m_next=(ulong)FileReadLong(handle);
   m_updates=(ulong)FileReadLong(handle);
   m_syncs=(ulong)FileReadLong(handle);
   const ulong expected=(ulong)(1+(m_budget-1)/m_config.candidates);
   if(m_boundary==0||m_next!=(ulong)m_budget||m_updates!=expected||
      m_syncs!=m_updates/(ulong)m_config.sync||(restore&&!Begin(false))||
      !LoadGraph(m_q,handle,false,restore)||!LoadGraph(m_q_target,handle,false,restore)||
      !LoadGraph(m_z,handle,true,restore)||!LoadGraph(m_z_target,handle,true,restore)||
      !m_replay.Load(handle,m_config.capacity,m_length,m_actions,m_next,restore)||
      m_replay.Verified()<m_next*2||m_replay.Verified()>m_next*(ulong)m_length||
      (restore&&(!m_runtime.Build()||!m_replay.Restore()||!TrainMode())))
     {
      ReturnFalseEx("Invalid profile search checkpoint")
     }
   m_consistent=restore;
   return(true);
  }

#include "NeuroNet_SelectiveOpenCL.mqh"

#define AQCM_PROFILE_HEADS_MAGIC   0x41515048
#define AQCM_PROFILE_HEADS_VERSION 1

//+------------------------------------------------------------------+
//| ENUM_AQCM_PROFILE_LOSS - Define the output objective             |
//+------------------------------------------------------------------+
enum ENUM_AQCM_PROFILE_LOSS
  {
   AQCM_PROFILE_MSE=0,
   AQCM_PROFILE_BCE=1
  };

//+------------------------------------------------------------------+
//| SAQCMProfileHead - Describe an output slice and its loss         |
//+------------------------------------------------------------------+
struct SAQCMProfileHead
  {
   string                 name;
   ENUM_AQCM_PROFILE_LOSS loss;
   float                  weight;
   int                    size;
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileHeads - Train a configurable dense output model  |
//+------------------------------------------------------------------+
class CAlphaQCMProfileHeads
  {
private:
   CSelectiveOpenCL  *m_context;
   CNet              *m_net;
   SAQCMProfileHead   m_heads[];
   int                m_widths[];
   int                m_updates;
   bool               m_failed;
   string             m_error;

public:
//+------------------------------------------------------------------+
//| CAlphaQCMProfileHeads - Initialize an empty output model         |
//+------------------------------------------------------------------+
   CAlphaQCMProfileHeads(void):m_context(NULL),m_net(NULL),m_updates(0),m_failed(false) {}
//+------------------------------------------------------------------+
//| ~CAlphaQCMProfileHeads - Release the model and OpenCL context    |
//+------------------------------------------------------------------+
   ~CAlphaQCMProfileHeads(void)
     {
      DeleteObj(m_net)
      DeleteObj(m_context)
     }

   bool   Configure(const SAQCMProfileHead &heads[],const int &hidden[],const int inputs,const ulong seed);
   bool   Predict(const float &features[],float &output[]);
   bool   Train(const float &features[],const float &target[],const bool &valid[],double &loss);
   bool   Save(const int file);
   bool   Save(const string path);
   bool   Load(const int file);
   bool   Load(const string path);

//+------------------------------------------------------------------+
//| Error - Report the latest operation error                        |
//+------------------------------------------------------------------+
   string Error(void) const { return(m_error); }
//+------------------------------------------------------------------+
//| Updates - Report the number of applied training examples         |
//+------------------------------------------------------------------+
   int    Updates(void) const { return(m_updates); }

private:
   bool   Fail(const string message);
   bool   CreateNetwork(CNet *network,CSelectiveOpenCL *context,const int &widths[]);
   bool   InitializeWeights(CNet *network,const int &widths[],const ulong seed);
   bool   Forward(const float &features[],float &logits[]);
   double Probability(const double logit) const;
   bool   LoadState(const int file,const bool exact);
   bool   MatchHeader(const int file,uint &updates);
  };

//+------------------------------------------------------------------+
//| Fail - Record and report a diagnostic                            |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Fail(const string message)
  {
   m_error=message;
   ReturnFalseEx(message)
  }

//+------------------------------------------------------------------+
//| CreateNetwork - Describe and build a dense CNet                  |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::CreateNetwork(CNet *network,CSelectiveOpenCL *context,const int &widths[])
  {
   if(!network||!context||!network.UseOpenCLRuntime(context))
     {
      ReturnFalse
     }

   CArrayObj descriptions;
   descriptions.FreeMode(true);
   const int layers=ArraySize(widths);
   for(int i=0;i<layers;i++)
     {
      CLayerDescription *desc=new CLayerDescription();
      if(!desc)
        {
         ReturnFalse
        }
      desc.type=defNeuronBaseOCL;
      desc.count=(uint)widths[i];
      desc.activation=(i==0||i==layers-1?None:TANH);
      desc.optimization=ADAM;
      desc.batch=1;
      if(!descriptions.Add(desc))
        {
         DeleteObj(desc)
         ReturnFalse
        }
     }

   if(!network.Create(GetPointer(descriptions))||network.GetOpenCL()!=context||!network.Layer(-1))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| InitializeWeights - Apply seed-specific Xavier initialization    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::InitializeWeights(CNet *network,const int &widths[],const ulong seed)
  {
   ulong state=(seed==0?ulong(0x9E3779B97F4A7C15):seed);
   float values[];
   for(int i=0;i<ArraySize(widths)-1;i++)
     {
      CNeuronBaseOCL *layer=network.Layer(i);
      CBufferFloat *weights=(layer?layer.getWeights():NULL);
      const int count=(widths[i]+1)*widths[i+1];
      const double scale=MathSqrt(6.0/((double)widths[i]+widths[i+1]));
      if(!weights||weights.Total()!=count||ArrayResize(values,count)!=count)
        {
         ReturnFalse
        }
      for(int j=0;j<count;j++)
        {
         state^=state<<13;
         state^=state>>7;
         state^=state<<17;
         const double unit=(double)(state>>40)/16777216.0;
         values[j]=(float)((2.0*unit-1.0)*scale);
        }
      if(!weights.AssignArray(values)||!weights.BufferWrite())
        {
         ReturnFalse
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Configure - Validate the output schema and create the model      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Configure(const SAQCMProfileHead &heads[],const int &hidden[],const int inputs,const ulong seed)
  {
   const int count=ArraySize(heads);
   const int layers=ArraySize(hidden)+2;
   if(count<1||inputs<1)
      return(Fail("The output model requires a positive input width and at least one head"));

   int widths[];
   SAQCMProfileHead settings[];
   if(ArrayResize(widths,layers)!=layers||ArrayResize(settings,count)!=count)
      return(Fail("Cannot allocate the output model configuration"));

   widths[0]=inputs;
   for(int i=1;i<layers-1;i++)
      widths[i]=hidden[i-1];

   int outputs=0;
   for(int i=0;i<count;i++)
     {
      if(heads[i].name==""||heads[i].size<1||heads[i].size>INT_MAX-outputs||
         !MathIsValidNumber(heads[i].weight)||heads[i].weight<0||
         (heads[i].loss!=AQCM_PROFILE_MSE&&heads[i].loss!=AQCM_PROFILE_BCE))
         return(Fail("Invalid output head configuration"));
      for(int earlier=0;earlier<i;earlier++)
         if(heads[earlier].name==heads[i].name)
            return(Fail("Duplicate output head name "+heads[i].name));
      outputs+=heads[i].size;
      settings[i]=heads[i];
     }
   widths[layers-1]=outputs;

   for(int i=0;i<layers-1;i++)
      if(widths[i]<1||widths[i+1]<1||((long)widths[i]+1)*widths[i+1]>INT_MAX)
         return(Fail("Invalid dense layer dimensions"));

   const bool new_context=(m_context==NULL);
   CSelectiveOpenCL *context=(new_context?new CSelectiveOpenCL():m_context);
   CNet *network=new CNet();
   if(!context||(new_context&&!context.Begin())||!CreateNetwork(network,context,widths)||
      (new_context&&!context.Build())||!InitializeWeights(network,widths,seed))
     {
      DeleteObj(network)
      if(new_context)
         DeleteObj(context)
      return(Fail("Cannot initialize the dense output model"));
     }

   ArraySwap(m_heads,settings);
   ArraySwap(m_widths,widths);
   DeleteObj(m_net)
   m_net=network;
   m_context=context;
   m_updates=0;
   m_failed=false;
   m_error="";
   return(true);
  }

//+------------------------------------------------------------------+
//| Forward - Run CNet and read the linear outputs                   |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Forward(const float &features[],float &logits[])
  {
   if(!m_net||m_failed)
      return(Fail("The output model is unavailable"));
   if(ArraySize(features)!=m_widths[0])
      return(Fail("Output model input width does not match its configuration"));
   for(int i=0;i<ArraySize(features);i++)
      if(!MathIsValidNumber(features[i]))
         return(Fail("The output model requires finite inputs"));

   CNeuronBaseOCL *first=m_net.Layer(0);
   CBufferFloat *source=(first?first.getOutput():NULL);
   CNeuronBaseOCL *last=m_net.Layer(-1);
   if(!source||!last||!source.AssignArray(features)||!source.BufferWrite()||
      !m_net.FeedForwardLayer(first)||last.getOutputVal(logits)!=last.Neurons())
      return(Fail("The output model forward pass failed"));
   for(int i=0;i<ArraySize(logits);i++)
      if(!MathIsValidNumber(logits[i]))
         return(Fail("The output model produced a nonfinite output"));
   return(true);
  }

//+------------------------------------------------------------------+
//| Probability - Convert a linear logit to a stable probability     |
//+------------------------------------------------------------------+
double CAlphaQCMProfileHeads::Probability(const double logit) const
  {
   const double exponent=MathExp(-MathAbs(logit));
   return((logit>=0?1.0:exponent)/(1.0+exponent));
  }

//+------------------------------------------------------------------+
//| Predict - Return raw regression values and BCE probabilities     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Predict(const float &features[],float &output[])
  {
   float logits[];
   if(!Forward(features,logits))
     {
      ReturnFalse
     }
   if(ArrayResize(output,ArraySize(logits))!=ArraySize(logits))
      return(Fail("Cannot allocate the output model predictions"));

   int offset=0;
   for(int i=0;i<ArraySize(m_heads);i++)
     {
      const int end=offset+m_heads[i].size;
      for(int j=offset;j<end;j++)
         output[j]=(m_heads[i].loss==AQCM_PROFILE_BCE?(float)Probability(logits[j]):logits[j]);
      offset=end;
     }
   m_error="";
   return(true);
  }

//+------------------------------------------------------------------+
//| Train - Apply the weighted gradient for one training example     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Train(const float &features[],const float &target[],const bool &valid[],double &loss)
  {
   loss=0;
   if(!m_net||m_failed||m_updates==INT_MAX)
      return(Fail("The output model cannot apply another update"));
   const int outputs=m_widths[ArraySize(m_widths)-1];
   if(ArraySize(features)!=m_widths[0]||ArraySize(target)!=outputs||ArraySize(valid)!=outputs)
      return(Fail("Output model training data does not match the configured dimensions"));

   float gradient[];
   if(ArrayResize(gradient,outputs)!=outputs)
      return(Fail("Cannot allocate the output model gradient"));
   ArrayInitialize(gradient,0);
   float logits[];
   int offset=0;
   double objective=0;
   for(int i=0;i<ArraySize(m_heads);i++)
     {
      const int first=offset;
      offset+=m_heads[i].size;
      if(m_heads[i].weight==0)
         continue;

      int observed=0;
      for(int j=first;j<offset;j++)
         if(valid[j])
            observed++;
      if(observed==0)
         continue;
      if(ArraySize(logits)==0&&!Forward(features,logits))
        {
         ReturnFalse
        }

      const bool binary=(m_heads[i].loss==AQCM_PROFILE_BCE);
      const double scale=(double)m_heads[i].weight/observed;
      for(int j=first;j<offset;j++)
        {
         if(!valid[j])
            continue;
         const double y=target[j];
         const double x=logits[j];
         if(!MathIsValidNumber(y)||(binary&&(y<0||y>1)))
            return(Fail("Invalid target for output head "+m_heads[i].name));

         //--- The native optimizer adds the gradient to the weights.
         if(binary)
           {
            gradient[j]=(float)(scale*(y-Probability(x)));
            objective+=scale*((x>=0?x*(1.0-y):-x*y)+MathLog(1.0+MathExp(-MathAbs(x))));
           }
         else
           {
            const double residual=y-x;
            gradient[j]=(float)(2.0*scale*residual);
            objective+=scale*residual*residual;
           }
         if(!MathIsValidNumber(gradient[j]))
            return(Fail("Nonfinite gradient for output head "+m_heads[i].name));
        }
     }

   if(ArraySize(logits)>0)
     {
      if(!MathIsValidNumber(objective))
         return(Fail("The output model loss is nonfinite"));
      CBufferFloat *destination=m_net.Layer(-1).getGradient();
      if(!destination||!destination.AssignArray(gradient)||!destination.BufferWrite())
         return(Fail("Cannot upload the output model gradient"));
      if(IsStopped()||!m_net.backPropGradient((CBufferFloat *)NULL,(CBufferFloat *)NULL,-1,true)||IsStopped())
        {
         m_failed=true;
         return(Fail("The output model backward pass failed"));
        }
      m_updates++;
      loss=objective;
     }
   m_error="";
   return(true);
  }

//+------------------------------------------------------------------+
//| Save - Write the head schema, Adam state and fingerprint         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Save(const int file)
  {
   if(file==INVALID_HANDLE||!m_net||m_failed)
      return(Fail("Cannot save an unavailable output model"));

   dFileWriteUInt(file,AQCM_PROFILE_HEADS_MAGIC)
   dFileWriteUInt(file,AQCM_PROFILE_HEADS_VERSION)
   dFileWriteUInt(file,m_updates)
   dFileWriteUInt(file,ArraySize(m_heads))
   dFileWriteUInt(file,ArraySize(m_widths))
   for(int i=0;i<ArraySize(m_heads);i++)
     {
      const int length=StringLen(m_heads[i].name);
      dFileWriteUInt(file,length)
      for(int j=0;j<length;j++)
         if(FileWriteInteger(file,StringGetCharacter(m_heads[i].name,j),SHORT_VALUE)!=SHORT_VALUE)
            return(Fail("Cannot write the output head name"));
      dFileWriteUInt(file,m_heads[i].loss)
      dFileWriteFloat(file,m_heads[i].weight)
      dFileWriteUInt(file,m_heads[i].size)
     }

   ulong fingerprint=ulong(14695981039346656037);
   for(int i=0;i<ArraySize(m_widths);i++)
     {
      CNeuronBaseOCL *layer=m_net.Layer(i);
      if(!layer||!layer.SaveDPCCPolicyTrainingStateOnly(file)||!layer.AppendDPCCPolicyTrainingFingerprint(fingerprint))
         return(Fail("Cannot save the dense output layer state"));
     }
   if(FileWriteLong(file,(long)fingerprint)!=sizeof(long))
      return(Fail("Cannot write the output model fingerprint"));
   m_error="";
   return(true);
  }

//+------------------------------------------------------------------+
//| MatchHeader - Check the checkpoint against the configured heads  |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::MatchHeader(const int file,uint &updates)
  {
   uint magic;
   uint version;
   uint heads;
   uint layers;
   dFileReadUInt(file,magic)
   dFileReadUInt(file,version)
   dFileReadUInt(file,updates)
   dFileReadUInt(file,heads)
   dFileReadUInt(file,layers)
   if(magic!=AQCM_PROFILE_HEADS_MAGIC||version!=AQCM_PROFILE_HEADS_VERSION||updates>INT_MAX||
      heads!=(uint)ArraySize(m_heads)||layers!=(uint)ArraySize(m_widths))
     {
      ReturnFalse
     }

   for(int i=0;i<(int)heads;i++)
     {
      uint length;
      dFileReadUInt(file,length)
      if(length!=(uint)StringLen(m_heads[i].name))
        {
         ReturnFalse
        }
      for(int j=0;j<(int)length;j++)
         if(FileIsEnding(file)||(ushort)FileReadInteger(file,SHORT_VALUE)!=StringGetCharacter(m_heads[i].name,j))
           {
            ReturnFalse
           }
      uint loss_type;
      float weight;
      uint size;
      dFileReadUInt(file,loss_type)
      dFileReadUFloat(file,weight)
      dFileReadUInt(file,size)
      if(loss_type!=(uint)m_heads[i].loss||weight!=m_heads[i].weight||size!=(uint)m_heads[i].size)
        {
         ReturnFalse
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| LoadState - Stage and verify the full model before activation    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::LoadState(const int file,const bool exact)
  {
   uint updates;
   if(file==INVALID_HANDLE||!m_net||!MatchHeader(file,updates))
      return(Fail("Output model checkpoint is incompatible with the configured heads"));

   CNet *network=new CNet();
   bool loaded=CreateNetwork(network,m_context,m_widths);
   ulong fingerprint=ulong(14695981039346656037);
   for(int i=0;loaded&&i<ArraySize(m_widths);i++)
     {
      CNeuronBaseOCL *layer=network.Layer(i);
      const uint step=(i==0?1:updates+1);
      loaded=(layer&&layer.LoadDPCCPolicyTrainingStateOnly(file,true)&&layer.NativeOptimizerStep()==step&&
              layer.AppendDPCCPolicyTrainingFingerprint(fingerprint));
     }

   if(!loaded||FileSize(file)-FileTell(file)<sizeof(long)||
      (ulong)FileReadLong(file)!=fingerprint||(exact&&FileTell(file)!=FileSize(file)))
     {
      DeleteObj(network)
      return(Fail("Output model checkpoint is incomplete or corrupt"));
     }

   DeleteObj(m_net)
   m_net=network;
   m_updates=(int)updates;
   m_failed=false;
   m_error="";
   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Restore an output model embedded in a checkpoint          |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Load(const int file)
  {
   return(LoadState(file,false));
  }

//+------------------------------------------------------------------+
//| Save - Replace a standalone checkpoint after a complete write    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Save(const string path)
  {
   if(path=="")
      return(Fail("The output model checkpoint path is empty"));

   const string temp=path+"."+IntegerToString((long)GetMicrosecondCount())+".tmp";
   const int file=FileOpen(temp,FILE_BIN|FILE_COMMON|FILE_WRITE);
   if(file==INVALID_HANDLE)
      return(Fail("Cannot open the temporary output model checkpoint"));
   const bool saved=Save(file);
   FileFlush(file);
   FileClose(file);
   if(!saved||!FileMove(temp,FILE_COMMON,path,FILE_COMMON|FILE_REWRITE))
     {
      FileDelete(temp,FILE_COMMON);
      return(Fail("Cannot publish the output model checkpoint"));
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Restore a standalone checkpoint from common files         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileHeads::Load(const string path)
  {
   const int file=FileOpen(path,FILE_BIN|FILE_COMMON|FILE_READ|FILE_SHARE_READ);
   if(file==INVALID_HANDLE)
      return(Fail("Cannot open the output model checkpoint"));
   const bool loaded=LoadState(file,true);
   FileClose(file);
   return(loaded);
  }

#endif

#endif // NEURONET_ALPHAQCM_COMPOSITE_MQH
