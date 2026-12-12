//+------------------------------------------------------------------+
//|                                                  StudyOnline.mq5 |
//|                                                        AlphaEval |
//+------------------------------------------------------------------+
#define ALPHAGEN_TEST_DIAGNOSTICS
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input bool OpenCLWriteTrace=false;
#define ALPHAGEN_TRACE_WRITES OpenCLWriteTrace
input bool PPOProfile=false;
#define ALPHAGEN_PPO_PROFILE PPOProfile
input int TradeBackwardBars=64;   // Trading LSTM backpropagation bars (0 = full context)
#define ALPHAGEN_TRADE_BACKWARD_BARS TradeBackwardBars
#include "Trajectory.mqh"
//+------------------------------------------------------------------+
//| OnInit - Start the selected application                          |
//+------------------------------------------------------------------+
int OnInit()
  {
   return(TradeBackwardBars>=0&&StartModel(true,false)&&EventSetTimer(1)?INIT_SUCCEEDED:INIT_FAILED);
  }
//+------------------------------------------------------------------+
//| OnTick - Process the native market event                         |
//+------------------------------------------------------------------+
void OnTick()
  {
   if(!!Gen)
      Gen.Tick();
   else if(!!Qcm)
      Qcm.Tick();
  }
//+------------------------------------------------------------------+
//| OnTimer - Continue pending training                              |
//+------------------------------------------------------------------+
void OnTimer()
  {
   OnTick();
  }
//+------------------------------------------------------------------+
//| OnTradeTransaction - Forward execution details                   |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,const MqlTradeRequest &request,const MqlTradeResult &result)
  {
   if(!!Gen)
      Gen.Transaction(trans,request,result);
   else if(!!Qcm)
      Qcm.Transaction(trans,request,result);
  }
//+------------------------------------------------------------------+
//| OnTester - Finalize confirmed trading results                    |
//+------------------------------------------------------------------+
double OnTester()
  {
   if(!!Gen&&!Gen.Finalized&&!Gen.failed&&!Gen.Finish(Gen.money.stopout,true,true))
      Print("AlphaEval Gen finalization incomplete");
   if(!!Qcm&&!Qcm.Finalized&&!Qcm.failed&&!Qcm.Finish(Qcm.money.stopout,true,true))
      Print("AlphaEval Qcm finalization incomplete");
   return(TesterStatistics(STAT_PROFIT));
  }
//+------------------------------------------------------------------+
