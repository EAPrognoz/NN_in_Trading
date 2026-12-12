//+------------------------------------------------------------------+
//|                                                        Study.mq5 |
//|                                                        AlphaEval |
//+------------------------------------------------------------------+
#define ALPHAGEN_STUDY
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input bool PPOProfile=false;
#define ALPHAGEN_PPO_PROFILE PPOProfile
input int TradeBackwardBars=64;   // Trading LSTM backpropagation bars (0 = full context)
#define ALPHAGEN_TRADE_BACKWARD_BARS TradeBackwardBars
#include "Trajectory.mqh"
//+------------------------------------------------------------------+
//| OnInit - Start historical training                               |
//+------------------------------------------------------------------+
int OnInit()
  {
   if(TradeBackwardBars<0||!StartModel(true,true))
      return(INIT_FAILED);
   ObjectCreate(0,"AlphaEvalStop",OBJ_BUTTON,0,0,0);
   ObjectSetString(0,"AlphaEvalStop",OBJPROP_TEXT,"Stop and save");
   ObjectSetInteger(0,"AlphaEvalStop",OBJPROP_XSIZE,180);
   return(EventSetMillisecondTimer(AG_TIMER_MS)?INIT_SUCCEEDED:INIT_FAILED);
  }
//+------------------------------------------------------------------+
//| OnTimer - Advance the native training cycle                      |
//+------------------------------------------------------------------+
void OnTimer()
  {
   if(!!Qcm&&Qcm.save_retry_pending)
      return;
   if(!!Gen?Gen.StudyStep():Qcm.StudyStep())
      return;
   if(!!Gen)
      Gen.Fault("Study step failed");
   else
     {
      Qcm.Fault("Study step failed");
      if(Qcm.WaitForRecovery())
         return;
     }
   EventKillTimer();
   ExpertRemove();
  }
//+------------------------------------------------------------------+
//| OnChartEvent - Request a consistent save                         |
//+------------------------------------------------------------------+
void OnChartEvent(const int id,const long &l,const double &v,const string &name)
  {
   if(id!=CHARTEVENT_OBJECT_CLICK||name!="AlphaEvalStop")
      return;
   if(!!Gen)
      Gen.stop_requested=true;
   else
     {
      Qcm.save_retry_pending=false;
      Qcm.stop_requested=true;
     }
  }
//+------------------------------------------------------------------+
