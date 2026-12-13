//+------------------------------------------------------------------+
//|                                                   Trajectory.mqh |
//|                                                        AlphaEval |
//+------------------------------------------------------------------+
#ifndef ALPHAEVAL_TRAJECTORY_MQH
#define ALPHAEVAL_TRAJECTORY_MQH
#property tester_indicator "Examples\\ATR.ex5"
#define NN_ALPHAEVAL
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
input string ProfileFile=""; // Optional UTF-8 TSV profile in Common/Files
input ENUM_AE_DEVICE    OpenCLDevice=AUTO;
#define NN_OPENCL_DEVICE OpenCLDevice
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
//| AEIndicatorWindow - Synchronize a closed indicator buffer        |
//+------------------------------------------------------------------+
bool AEIndicatorWindow(float &data[],const MqlRates &bars[],int end,int width)
  {
   if(AEIndicator==INVALID_HANDLE)
      return(true);
   double values[];
   datetime first=bars[end-width].time;
   datetime last=bars[end-1].time;
   if(CopyBuffer(AEIndicator,IndicatorBuffer,first,last,values)!=width)
      return(false);
   for(int i=0;i<width;i++)
     {
      if(values[i]==EMPTY_VALUE||!MathIsValidNumber((float)values[i]))
         return(false);
      data[7*width+i]=(float)values[i];
     }
   return(true);
  }
//+------------------------------------------------------------------+
//| AEPrime - Seed all market rows needed by the first publication   |
//+------------------------------------------------------------------+
bool AEPrime(CNet &model,const MqlRates &bars[],int end,int count,bool training)
  {
   CNeuronAlphaEvalNormOCL *norm=model.Layer(1);
   if(!norm||end<AE_WIDTH||end>ArraySize(bars))
     {
      ReturnFalse
     }
   if(!norm.NewSession(bars[end-1].time))
      return(true);
   count=MathMin(end,count);
   float values[];
   if(ArrayResize(values,AE_CHANNELS*count)!=AE_CHANNELS*count)
     {
      ReturnFalse
     }
   ArrayInitialize(values,0.0f);
   for(int i=0;i<count;i++)
     {
      MqlRates bar=bars[end-count+i];
      if(bar.time<=0||(i>0&&bar.time<=bars[end-count+i-1].time)||bar.open<=0||bar.close<=0||
         bar.high<bar.low||bar.tick_volume<0||!MathIsValidNumber((float)(bar.open+bar.high+bar.low+bar.close)))
         return(false);
      values[i]=(float)bar.open;
      values[count+i]=(float)bar.high;
      values[2*count+i]=(float)bar.low;
      values[3*count+i]=(float)bar.close;
      values[4*count+i]=(float)bar.tick_volume;
     }
   CBufferFloat history;
   if(!AEIndicatorWindow(values,bars,end,count)||!history.AssignArray(values)||!history.BufferCreate(model.GetOpenCL()))
     {
      ReturnFalse
     }
   return(norm.Stage(GetPointer(history),bars,end,count,training));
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
         string provider=id<=7?"OHLCV":id==36?"iCustom":"OHLC";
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
      if(IndicatorName==""||IndicatorBuffer<0||RewardMode==D_S||RewardMode==D_full)
        {
         ReturnFalseEx("Token 36 requires a registered indicator and a reward without SHIFT")
        }
      AEIndicator=iCustom(_Symbol,TimeFrame,IndicatorName);
      if(AEIndicator==INVALID_HANDLE)
        {
         ReturnFalseEx("iCustom initialization failed")
        }
     }
   AEProgram=StringFormat("#define AE_NORMALIZED 1\n#define AG_VOCABULARY %d\n#define AE_CHANNELS %d\n",AECount,AEPhysical);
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
   if(AEIndicator!=INVALID_HANDLE)
      IndicatorRelease(AEIndicator);
#ifdef ALPHAGEN_STUDY
   ObjectDelete(0,"AlphaEvalStop");
   Comment("");
#endif
   DeleteObj(Qcm)
   DeleteObj(Gen)
   DeleteObj(AlphaQCMRuntime)
  }
#endif
