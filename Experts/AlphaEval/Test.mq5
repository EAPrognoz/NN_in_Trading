//+------------------------------------------------------------------+
//|                                                         Test.mq5 |
//|                                                        AlphaEval |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26450 |
//+------------------------------------------------------------------+
#define ALPHAGEN_TEST_DIAGNOSTICS
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input bool OpenCLWriteTrace=false;
#define ALPHAGEN_TRACE_WRITES OpenCLWriteTrace
#include "Trajectory.mqh"
//+------------------------------------------------------------------+
//| OnInit - Start the selected application                          |
//+------------------------------------------------------------------+
int OnInit()
  {
   return(StartModel(false,false)?INIT_SUCCEEDED:INIT_FAILED);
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
   if(!!Gen&&!Gen.Finalized&&!Gen.failed&&!Gen.Finish(false,false))
      Print("AlphaEval Gen finalization incomplete");
   if(!!Qcm&&!Qcm.Finalized&&!Qcm.failed&&!Qcm.FinishTestReport())
      Print("AlphaEval Qcm finalization incomplete");
   return(TesterStatistics(STAT_PROFIT));
  }
//+------------------------------------------------------------------+
