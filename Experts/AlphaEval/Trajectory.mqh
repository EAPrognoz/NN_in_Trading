//+------------------------------------------------------------------+
//|                                                   Trajectory.mqh |
//|                                                        AlphaEval |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26450 |
//+------------------------------------------------------------------+
#ifndef ALPHAEVAL_TRAJECTORY_MQH
#define ALPHAEVAL_TRAJECTORY_MQH
#property tester_indicator "Examples\\ATR.ex5"
#define NN_ALPHAEVAL
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
enum ENUM_AE_FACTOR_LIMIT
  {
   AE_UNBOUNDED=0,
   AE_LIMIT_3=3,
   AE_LIMIT_5=5,
   AE_LIMIT_10=10
  };
input ENUM_AE_FACTOR_LIMIT FactorLimit=AE_UNBOUNDED; // Factor z-score limit and excess penalty
input bool                 PolicyP1=false;           // One PPO pass, He initialization, log age and temporal LSTM normalization
input bool                 AlphaEvalTrace=false;     // Log search gates and policy outputs
#define NN_ALPHAQCM
#define AQCM_ADVISOR
#include "../NeuroNet_DNG/NeuroNet.mqh"

//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
enum ENUM_AE_FRAMEWORK
  {
   AlphaQCM,
   AlphaGen
  };
enum ENUM_AE_DEVICE
  {
   AUTO=NN_SEARCH_AUTO,
   GPU_ONLY=CL_USE_GPU_ONLY,
   CPU_ONLY=CL_USE_CPU_ONLY
  };
input ENUM_AE_FRAMEWORK SearchFramework=AlphaQCM;
input string            ProfileFile="";           // Optional UTF-8 TSV profile in Common/Files
input ENUM_AE_DEVICE    OpenCLDevice=AUTO;
#define NN_OPENCL_DEVICE OpenCLDevice

//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
bool ae_account=false;

//+------------------------------------------------------------------+
//| AlphaEvalInsertNorm - Insert the full input window               |
//+------------------------------------------------------------------+
bool AlphaEvalInsertNorm(CArrayObj &description,const uint count)
  {
   CLayerDescription *norm=new CLayerDescription();
   if(!norm||!description.Insert(norm,1))
     {
      DeleteObj(norm)
      ReturnFalse
     }
   norm.type=defNeuronAlphaEvalNormOCL;
   norm.count=count;
   norm.batch=10000;
   norm.activation=None;
   norm.optimization=ADAM;
   return(true);
  }
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
//--- Token 36 uses one external channel on the trading clock.
input ENUM_AQCM_FEATURE_SOURCE ExternalSource=AQCM_FEATURE_INDICATOR;
input string                   ExternalSymbol="";
input ENUM_TIMEFRAMES          ExternalPeriod=PERIOD_CURRENT;
input string                   ExternalCsv="";                        // Common/Files: observation,availability,value
input int                      ExternalMaxAge=0;                      // Age in seconds (H4 on H1: 10800, exact close: 0)

//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
CAlphaQCMProfileData AEProvider;
ENUM_TIMEFRAMES      AEPeriod;
float                AEValues[];
uchar                AEValidity[];

//+------------------------------------------------------------------+
//| AEIndicatorWindow - Align observations without compressing gaps  |
//+------------------------------------------------------------------+
bool AEIndicatorWindow(float &data[],const MqlRates &bars[],int end,int width,bool stage=false)
  {
   if(AEPhysical!=8)
      return(true);
   if(width<1||end<width||end>ArraySize(bars))
     {
      ReturnFalse
     }
   if(stage)
     {
      int prior=ArraySize(AESlots);
      int offset=0;
      while(offset<prior&&AESlots[offset]<bars[end-width].time)
         offset++;
      if(prior!=width)
        {
         if(ArrayResize(AESlots,width)!=width||ArrayResize(AEValues,width)!=width||ArrayResize(AEValidity,width)!=width)
           {
            ReturnFalse
           }
         prior=0;
        }
      AEReady=true;
      for(int i=0;i<width;i++)
        {
         datetime stamp=bars[end-width+i].time;
         if(i+offset<prior&&AESlots[i+offset]==stamp)
           {
            AEValidity[i]=AEValidity[i+offset];
            AEValues[i]=AEValues[i+offset];
           }
         else
           {
            datetime cutoff=CAlphaQCMProfileData::BarClose(stamp,AEPeriod);
            int state=AEProvider.Value(0,cutoff,AEValues[i]);
            if(state<0)
              {
               ReturnFalseEx(AEProvider.Error())
              }
            AEValidity[i]=(uchar)state;
           }
         AESlots[i]=stamp;
         data[8*width+i]=(float)AEValidity[i];
         if(!AEValidity[i])
            AEReady=false;
        }
     }
//--- A catch-up pass may request an earlier slice of the same staged window.
//--- A missing observation invalidates the window during warmup.
   int first=ArrayBsearch(AESlots,bars[end-width].time);
   if(first<0||first+width>ArraySize(AESlots)||AESlots[first]!=bars[end-width].time)
      return(false);
   for(int i=0;i<width;i++)
     {
      if(AESlots[first+i]!=bars[end-width+i].time)
         return(false);
      if(AEValidity[first+i])
         data[7*width+i]=AEValues[first+i];
      else if(!stage)
         return(false);
     }
   return(true);
  }
//+------------------------------------------------------------------+
//| AEPrime - Seed all market rows needed by the first publication   |
//+------------------------------------------------------------------+
bool AEPrime(CNet &model,CAlphaMarket &source,const MqlRates &bars[],int end,int count,bool training)
  {
   CNeuronAlphaEvalNormOCL *norm=model.Layer(1);
   if(!norm||end<AE_WIDTH||end>ArraySize(bars))
     {
      ReturnFalse
     }
   if(AEPhysical==8?AEStaged==bars[end-1].time:!norm.NewSession(bars[end-1].time))
      return(true);
   count=MathMin(end,count);
   float values[];
   int rows=AE_CHANNELS+(AEPhysical==8?1:0);
   if(!source.Prime(end,count)||count>INT_MAX/rows)
     {
      ReturnFalse
     }
   int size=rows*count;
   if(ArrayResize(values,size)!=size||!source.Slice(values,end,count))
     {
      ReturnFalse
     }
   if(rows>5)
      ArrayFill(values,5*count,size-5*count,0.0f);
   CBufferFloat history;
   if(!AEIndicatorWindow(values,bars,end,count,true)||!history.AssignArray(values)||!history.BufferCreate(model.GetOpenCL()))
     {
      ReturnFalse
     }
   if(!norm.Stage(GetPointer(history),bars,end,count,training))
     {
      ReturnFalse
     }
   AEStaged=bars[end-1].time;
   return(true);
  }
#include "../AlphaGen/Trajectory.mqh"

//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
CAlphaQCMOpenCL      *AlphaQCMRuntime=NULL;
CAlphaQCMApplication *Qcm=NULL;
CAlphaGenApplication *Gen=NULL;
#include "../NeuroNet_DNG/NeuroNet_AlphaQCMApplication.mqh"

//+------------------------------------------------------------------+
//| AEProfileTokens - Read a typed Common/Files vocabulary           |
//+------------------------------------------------------------------+
bool AEProfileTokens(string &tokens)
  {
   tokens=TokenIDs;
   if(ProfileFile=="")
      return(true);
   if(tokens!="")
     {
      ReturnFalseEx("Select either TokenIDs or ProfileFile")
     }
   int file=FileOpen(ProfileFile,FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON|FILE_SHARE_READ,0,CP_UTF8);
   if(file==INVALID_HANDLE)
     {
      ReturnFalseEx("Cannot open AlphaEval UTF-8 profile")
     }
   bool model=false;
   bool reward=false;
   bool valid=true;
   bool sources[64];
   ArrayInitialize(sources,false);
   int line=0;
   while(valid&&!FileIsEnding(file))
     {
      line++;
      string row=FileReadString(file);
      string fields[];
      int size=StringSplit(row,'\t',fields);
      if(size<3||fields[0]!="AE1")
        {
         valid=false;
         break;
        }
      for(int i=0;i<size;i++)
         for(int j=0;j<StringLen(fields[i]);j++)
            if(StringGetCharacter(fields[i],j)<32)
               valid=false;
      if(fields[1]=="MODEL")
        {
         valid=valid&&!model&&size==3&&fields[2]==EnumToString(SearchFramework);
         model=true;
         continue;
        }
      if(fields[1]=="REWARD")
        {
         valid=valid&&!reward&&size==4&&fields[2]==EnumToString(RewardMode)&&fields[3]==IntegerToString(EvaluationWindow);
         reward=true;
         continue;
        }
      int id=(int)StringToInteger(fields[2]);
      if(id<3||id>63||IntegerToString(id)!=fields[2])
        {
         valid=false;
         break;
        }
      bool series=id<=7||id==33||id==34||id==36;
      if(fields[1]=="SOURCE")
        {
         string provider=id<=7?"OHLCV":id==36?(ExternalSource==AQCM_FEATURE_CSV?"CSV":ExternalSource==AQCM_FEATURE_INDICATOR?"iCustom":"Rates"):"OHLC";
         valid=valid&&series&&!sources[id]&&size==4&&fields[3]==provider;
         sources[id]=true;
         continue;
        }
      valid=valid&&fields[1]=="TOKEN"&&size==3&&(!series||sources[id]);
      tokens+=(tokens==""?"":",")+fields[2];
     }
   FileClose(file);
   if(!valid||!model||!reward||tokens=="")
     {
      ReturnFalseEx(StringFormat("Invalid or incomplete AlphaEval profile at line %d",line))
     }
   return(true);
  }
//+------------------------------------------------------------------+
//| AEConfigure - Validate and bind the dense runtime vocabulary     |
//+------------------------------------------------------------------+
bool AEConfigure(void)
  {
   if(EvaluationWindow!=512&&EvaluationWindow!=1024&&EvaluationWindow!=2048)
     {
      ReturnFalseEx("Unsupported AlphaEval window")
     }
   if(ArrayResize(AEClock,AG_CTX_SIZE+5*EvaluationWindow)!=AG_CTX_SIZE+5*EvaluationWindow)
     {
      ReturnFalse
     }
   ArrayInitialize(AEClock,0.0f);
   string ids[];
   string tokens;
   if(!AEProfileTokens(tokens))
     {
      ReturnFalse
     }
   int n=tokens==""?30:StringSplit(tokens,',',ids);
   if(n<1||n>61)
     {
      ReturnFalseEx("Expected 1 to 61 operand and operator IDs")
     }
   bool used[64];
   ArrayInitialize(used,false);
   AECount=n+3;
   bool source=false;
   bool binary=false;
   bool roll=false;
   bool pair=false;
   string table="";
   for(int i=0;i<AECount;i++)
     {
      int id=i;
      if(i>=3&&tokens!="")
        {
         id=(int)StringToInteger(ids[i-3]);
         if(id<3||id>=64||IntegerToString(id)!=ids[i-3])
           {
            ReturnFalseEx("Invalid token ID")
           }
        }
      if(used[id])
        {
         ReturnFalseEx("Duplicate token ID")
        }
      used[id]=true;
      AEDictionary[i]=(uint)id;
      table+=(i==0?"":",")+IntegerToString(id);
      source=source||(id>=3&&id<=7)||id==33||id==34||id==36;
      binary=binary||(id>=21&&id<=24);
      roll=roll||(id>=25&&id<=30);
      pair=pair||id==31||id==32;
     }
   if(!source)
     {
      ReturnFalseEx("A market operand is required")
     }
   AEPhysical=used[36]?8:used[34]?7:used[33]?6:5;
   if(used[36])
     {
      if(ExternalMaxAge<0||RewardMode==D_S||RewardMode==D_full)
        {
         ReturnFalseEx("Token 36 requires a valid age and a reward without SHIFT")
        }
      AEPeriod=TimeFrame==PERIOD_CURRENT?_Period:TimeFrame;
      SAQCMProfileFeature features[1];
      features[0].name="External";
      features[0].source=ExternalSource;
      features[0].symbol=ExternalSymbol==""?_Symbol:ExternalSymbol;
      features[0].timeframe=ExternalPeriod==PERIOD_CURRENT?AEPeriod:ExternalPeriod;
      features[0].location=ExternalSource==AQCM_FEATURE_CSV?ExternalCsv:IndicatorName;
      features[0].buffer=IndicatorBuffer;
      features[0].max_age_seconds=ExternalMaxAge;
      int span=PeriodSeconds(features[0].timeframe)-PeriodSeconds(AEPeriod);
      if(ExternalSource!=AQCM_FEATURE_CSV&&span>ExternalMaxAge)
         PrintFormat("AlphaEval: %s on %s, ExternalMaxAge=%d s. Full aligned coverage requires at least %d s between source closes.",
                     EnumToString(features[0].timeframe),EnumToString(AEPeriod),ExternalMaxAge,span);
      features[0].units="raw";
      if(!AEProvider.Configure(features,_Symbol,AEPeriod,EvaluationWindow))
        {
         ReturnFalseEx(AEProvider.Error())
        }
      if(ExternalSource!=AQCM_FEATURE_INDICATOR||ExternalMaxAge!=0||
         features[0].symbol!=_Symbol||features[0].timeframe!=AEPeriod)
         AESourceIdentity=AEProvider.Identity();
     }
   AEProgram=StringFormat("#define AE_NORMALIZED 1\n#define AG_VOCABULARY %d\n#define AE_CHANNELS %d\n",AECount,AEPhysical);
   AEProgram+=StringFormat("#define AE_FACTOR_LIMIT %d\n",(int)FactorLimit);
   if(PolicyP1)
      AEProgram+="#define AE_LSTM_TIME 1\n";
   AEProgram+=StringFormat("#define AE_HAS_BINARY %d\n#define AE_HAS_ROLL %d\n#define AE_HAS_PAIR %d\n",
                           (int)binary,(int)roll,(int)pair);
   int fit=EvaluationWindow/2;
   int block=EvaluationWindow==512?40:(EvaluationWindow==1024?120:256);
   int score=EvaluationWindow-1-3*block;
   AEProgram+=StringFormat("#define AE_EVAL %d\n#define AE_FIT %d\n#define AE_BLOCK %d\n",EvaluationWindow,fit,block);
   AEProgram+=StringFormat("#define AE_FIRST %d\n#define AE_GAP %d\n#define AE_SCORE %d\n#define AE_LAST %d\n",
                           score-fit-1,score-1,score,EvaluationWindow-2);
   AEProgram+="__constant int ae_ids[]={"+table+"};\n";
   PrintFormat("AlphaEval V=%d F=%d reward=%s tokens=%s",AECount,AEPhysical,EnumToString(RewardMode),table);
   return(true);
  }
//+------------------------------------------------------------------+
//| StartModel - Allocate only the selected application              |
//+------------------------------------------------------------------+
bool StartModel(const bool train,const bool offline)
  {
   if(PolicyP1&&(SearchFramework!=AlphaQCM||FactorLimit!=AE_LIMIT_5))
     {
      ReturnFalseEx("P1 requires AlphaQCM and FactorLimit=5")
     }
   uchar bytes[];
   int version=StringToCharArray("AE_GPU_NOISE_1",bytes,0,WHOLE_ARRAY,CP_UTF8)-1;
   AEKey=14695981039346656037;
   for(int field=0;field<4;field++)
     {
      if(field==2)
         version=StringToCharArray(_Symbol,bytes,0,WHOLE_ARRAY,CP_UTF8)-1;
      ulong value=field==1?NoiseSeed:(field==3?(ulong)(TimeFrame==PERIOD_CURRENT?_Period:TimeFrame):(ulong)version);
      for(int j=0;j<(field%2!=0?8:4);j++)
         AEKey=(AEKey^((value>>(8*j))&255))*1099511628211;
      if(field%2==0)
         for(int j=0;j<version;j++)
            AEKey=(AEKey^bytes[j])*1099511628211;
     }
   ModelFile=Checkpoint==""?"AlphaEval\\"+EnumToString(SearchFramework)+".nn":Checkpoint;
   if(!AEConfigure()||!AEProfileIdentity(SearchFramework==AlphaGen?AE_GEN_TYPE:AE_QCM_TYPE,
                                         (int)(TimeFrame==PERIOD_CURRENT?_Period:TimeFrame)))
     {
      ReturnFalse
     }
   for(int attempt=0;attempt<2;attempt++)
     {
      AEReady=true;
      AEStaged=0;
      ArrayFree(AESlots);
      AELoadFailed=false;
      ArrayInitialize(AEParent,0);
      AEFirstBar=0;
      AELastBar=0;
      if(SearchFramework==AlphaQCM)
        {
         AlphaQCMRuntime=new CAlphaQCMOpenCL();
         Qcm=new CAlphaQCMApplication();
         if(!!AlphaQCMRuntime&&!!Qcm&&Qcm.Init(train,offline))
            return(true);
        }
      else if(SearchFramework==AlphaGen)
        {
         Gen=new CAlphaGenApplication();
         if(!!Gen&&Gen.Init(train,offline))
            return(true);
        }
      if(!train||!AELoadFailed||attempt>0)
        {
         ReturnFalse
        }
      DeleteObj(Qcm)
      DeleteObj(Gen)
      DeleteObj(AlphaQCMRuntime)
      Qcm=NULL;
      Gen=NULL;
      AlphaQCMRuntime=NULL;
      AEHistory=NULL;
      string path=ModelFile;
      int index=1;
      do
        {
         ModelFile=path+".fresh-"+IntegerToString(index++);
        }
      while(FileIsExist(ModelFile,FILE_COMMON));
      Print("FRESH_AFTER_LOAD_FAILURE preserved ",path," creating ",ModelFile);
     }
   ReturnFalseEx("Unknown search framework")
  }
//+------------------------------------------------------------------+
//| OnDeinit - Release models before their borrowed context          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
#ifdef ALPHAGEN_STUDY
   ObjectDelete(0,"AlphaEvalStop");
   Comment("");
#endif
   DeleteObj(Qcm)
   DeleteObj(Gen)
   DeleteObj(AlphaQCMRuntime)
  }
#endif
