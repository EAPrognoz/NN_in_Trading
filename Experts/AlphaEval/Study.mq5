//+------------------------------------------------------------------+
//|                                                        Study.mq5 |
//|                                                        AlphaEval |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26450 |
//+------------------------------------------------------------------+
#define ALPHAGEN_STUDY
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input bool PPOProfile=false;
input uint SessionBars=0;          // QCM virtual session length before flush and save (0 = full period)
#define ALPHAGEN_PPO_PROFILE PPOProfile
input int  TradeBackwardBars=64;   // Trading LSTM backpropagation bars (0 = full context)
#define ALPHAGEN_TRADE_BACKWARD_BARS TradeBackwardBars
input int  TradeMiniBatch=8;       // Valid examples per trading Adam step (1 to 128)
#define ALPHAGEN_TRADE_MINI_BATCH TradeMiniBatch
input bool ClipTradeExample=false; // Limit the L2 norm before mini-batch averaging
#define ALPHAGEN_CLIP_TRADE_EXAMPLE ClipTradeExample
input bool CutReversalGAE=true;    // Stop GAE carry on a direct position reversal
#define ALPHAGEN_CUT_REVERSAL CutReversalGAE
input bool WideActor=false;        // Use 128 shared units in the final hidden layer of new models
#define ALPHAEVAL_WIDE_ACTOR WideActor
#include "Trajectory.mqh"
//+------------------------------------------------------------------+
//| OnInit - Start historical training                               |
//+------------------------------------------------------------------+
int OnInit()
  {
   if(TradeMiniBatch<1||TradeMiniBatch>AG_TRADING_ROLLOUT)
      return(INIT_PARAMETERS_INCORRECT);
   if(MQLInfoInteger(MQL_TESTER))
     {
      Print("Attach AlphaEval Study to a terminal chart. Use StudyOnline or Test in the tester.");
      return(INIT_FAILED);
     }
   if(TradeBackwardBars<0||Start<=0||End<=Start||Epochs<1||
      (EvaluationWindow!=512&&EvaluationWindow!=1024&&EvaluationWindow!=2048))
      return(INIT_PARAMETERS_INCORRECT);
   PrintFormat("AlphaEval Study | %s %s [%s, %s) | waiting for history",
               _Symbol,EnumToString(TimeFrame),TimeToString(Start),TimeToString(End));
   Comment("AlphaEval Study | loading history");
   ChartRedraw();
   return(EventSetMillisecondTimer(AG_TIMER_MS)?INIT_SUCCEEDED:INIT_FAILED);
  }

//+------------------------------------------------------------------+
//| StartStudy - Wait for history before allocating OpenCL           |
//+------------------------------------------------------------------+
void StartStudy()
  {
   static ulong started=GetTickCount64();
   static ulong retry=0;
   ulong now=GetTickCount64();
   if(now<retry)
      return;
   retry=now+1000;
   datetime times[];
   int need=MathMax(EvaluationWindow,AG_WINDOW+AG_CONTEXT_BARS-1);
   ResetLastError();
   int copied=CopyTime(_Symbol,TimeFrame,Start-1,need,times);
   if(copied!=need||!SeriesInfoInteger(_Symbol,TimeFrame,SERIES_SYNCHRONIZED)||
      iBarShift(_Symbol,TimeFrame,Start,false)<0||iBarShift(_Symbol,TimeFrame,End-1,false)<0)
     {
      int error=GetLastError();
      Comment(StringFormat("AlphaEval Study | waiting for history %s | %d/%d, error %d",TimeToString(Start),copied,need,error));
      if(now-started>=120000)
        {
         PrintFormat("AlphaEval Study | history unavailable, copied %d of %d, error %d",copied,need,error);
         ExpertRemove();
        }
      return;
     }
   if(!StartModel(true,true))
     {
      EventKillTimer();
      ExpertRemove();
      return;
     }
   ObjectCreate(0,"AlphaEvalStop",OBJ_BUTTON,0,0,0);
   ObjectSetString(0,"AlphaEvalStop",OBJPROP_TEXT,"Stop and save");
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_XSIZE,220);
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_YSIZE,30);
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_CORNER,CORNER_RIGHT_UPPER);
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_XDISTANCE,230);
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_YDISTANCE,50);
   ChartRedraw();
  }

//+------------------------------------------------------------------+
//| OnTimer - Run bounded steps without waiting between kernels      |
//+------------------------------------------------------------------+
void OnTimer()
  {
   if(!Gen&&!Qcm)
     {
      StartStudy();
      return;
     }
   ulong begin=GetTickCount64();
   do
     {
      if(!!Gen?Gen.Finalized:(Qcm.Finalized||Qcm.save_retry_pending))
         return;
      ResetLastError();
      if(!!Gen?Gen.StudyStep():Qcm.StudyStep())
         continue;
      PrintFormat("AlphaEval Study step failed, error %d",GetLastError());
      if(!!Gen)
         Gen.Fault("Study step failed");
      else
        {
         Qcm.Fault("Study step failed");
         if(Qcm.WaitForRecovery())
           {
            ObjectSetString(0,"AlphaEvalStop",OBJPROP_TEXT,"Stop and save recovery");
            return;
           }
        }
      EventKillTimer();
      ExpertRemove();
      return;
     }
   while(!IsStopped()&&GetTickCount64()-begin<400);
  }

//+------------------------------------------------------------------+
//| OnChartEvent - Request a consistent save                         |
//+------------------------------------------------------------------+
void OnChartEvent(const int id,const long &l,const double &v,const string &name)
  {
   if(id!=CHARTEVENT_OBJECT_CLICK||name!="AlphaEvalStop")
      return;
   ObjectSetInteger(0,name,OBJPROP_STATE,false);
   ObjectSetString(0,name,OBJPROP_TEXT,"Stopping and saving...");
   ChartRedraw();
   if(!!Gen)
      Gen.stop_requested=true;
   else
      if(Qcm.save_retry_pending)
         Qcm.save_retry_pending=false;
      else
         Qcm.stop_requested=true;
  }
//+------------------------------------------------------------------+
