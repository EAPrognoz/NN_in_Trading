//+------------------------------------------------------------------+
//|                                                   Trajectory.mqh |
//|                                                        AlphaEval |
//+------------------------------------------------------------------+
#ifndef ALPHAEVAL_TRAJECTORY_MQH
#define ALPHAEVAL_TRAJECTORY_MQH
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
#include "../AlphaGen/Trajectory.mqh"

//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
CAlphaQCMOpenCL      *AlphaQCMRuntime=NULL;
CAlphaQCMApplication *Qcm=NULL;
CAlphaGenApplication *Gen=NULL;
#include "../NeuroNet_DNG/NeuroNet_AlphaQCMApplication.mqh"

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
   ModelFile=Checkpoint==""?"AlphaEval\\\\"+EnumToString(SearchFramework)+".nn":Checkpoint;
   if(SearchFramework==AlphaQCM)
     {
      AlphaQCMRuntime=new CAlphaQCMOpenCL();
      Qcm=new CAlphaQCMApplication();
      return(!!AlphaQCMRuntime&&!!Qcm&&Qcm.Init(train,offline));
     }
   if(SearchFramework==AlphaGen)
     {
      Gen=new CAlphaGenApplication();
      return(!!Gen&&Gen.Init(train,offline));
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
