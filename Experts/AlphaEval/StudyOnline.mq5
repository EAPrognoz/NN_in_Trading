//+------------------------------------------------------------------+
//|                                                  StudyOnline.mq5 |
//|                                                        AlphaEval |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26450 |
//+------------------------------------------------------------------+
#define ALPHAGEN_TEST_DIAGNOSTICS
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input bool     OpenCLWriteTrace=false;
#define ALPHAGEN_TRACE_WRITES OpenCLWriteTrace
input bool     PPOProfile=false;
#define ALPHAGEN_PPO_PROFILE PPOProfile
input int      TradeBackwardBars=64;   // Trading LSTM backpropagation bars (0 = full context)
#define ALPHAGEN_TRADE_BACKWARD_BARS TradeBackwardBars
input int      TradeMiniBatch=8;       // Valid examples per trading Adam step (1 to 128)
#define ALPHAGEN_TRADE_MINI_BATCH TradeMiniBatch
input bool     ClipTradeExample=false; // Limit the L2 norm before mini-batch averaging
#define ALPHAGEN_CLIP_TRADE_EXAMPLE ClipTradeExample
input bool     CutReversalGAE=true;    // Stop GAE carry on a direct position reversal
#define ALPHAGEN_CUT_REVERSAL CutReversalGAE
input bool     WideActor=false;        // Use 128 shared units in the final hidden layer of new models
#define ALPHAEVAL_WIDE_ACTOR WideActor
input datetime FirstBar=0;             // Earliest H1 bar eligible in the tester
#include "Trajectory.mqh"
//+------------------------------------------------------------------+
//| OnInit - Start the selected application                          |
//+------------------------------------------------------------------+
int OnInit()
  {
   if(TradeMiniBatch<1||TradeMiniBatch>AG_TRADING_ROLLOUT)
      return(INIT_PARAMETERS_INCORRECT);
   return(TradeBackwardBars>=0&&StartModel(true,false)&&EventSetTimer(1)?INIT_SUCCEEDED:INIT_FAILED);
  }
//+------------------------------------------------------------------+
//| OnTick - Process the native market event                         |
//+------------------------------------------------------------------+
void OnTick()
  {
//--- A timer event can precede the first quote of the requested interval.
   if(FirstBar>0&&MQLInfoInteger(MQL_TESTER)&&iTime(_Symbol,TimeFrame,0)<FirstBar)
      return;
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
