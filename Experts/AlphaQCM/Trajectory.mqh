//+------------------------------------------------------------------+
//|                                                   Trajectory.mqh |
//|                                                         AlphaQCM |
//|                           https://www.mql5.com/ru/articles/26115 |
//+------------------------------------------------------------------+
#ifndef ALPHAQCM_TRAJECTORY_MQH
#define ALPHAQCM_TRAJECTORY_MQH

// Uncomment to build the multi-instrument analysis example.
//#define AQCM_ANALYTIC_PROFILE

#define NN_ALPHAQCM
#define AQCM_ADVISOR
#include "../NeuroNet_DNG/NeuroNet.mqh"

#ifdef AQCM_ANALYTIC_PROFILE
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input string   ModelFile="AlphaQCM\\MultiInstrument-GPU.nn";
input string   ProfileOutput="AlphaQCM\\MultiInstrument.csv";
input datetime ProfileStudyFrom=D'2026.02.02 00:00:00';
input datetime ProfileStudyUntil=D'2026.02.13 00:00:00';
input bool     ProfileContinue=false;
input datetime ProfileTestFrom=0;
input datetime ProfileTestUntil=0;

//+------------------------------------------------------------------+
//| Analytical profile                                               |
//+------------------------------------------------------------------+
const string          AQCMProfileName="multi-instrument-returns";
const string          AQCMProfileDataVersion="demo-v1";
const string          AQCMProfileClock="EURUSD";
const ENUM_TIMEFRAMES AQCMProfilePeriod=PERIOD_H1;
const int             AQCMProfileWindow=32;
const int             AQCMProfileMaxTokens=9;
const int             AQCMProfileBudget=64;
const int             AQCMProfilePool=4;
const int             AQCMProfileSearchFeature=0;
const int             AQCMProfileSearchHorizon=4;
const int             AQCMProfileScore=AQCM_PROFILE_PEARSON;
const ulong           AQCMProfileSeed=20261209;
// Candidate wave, replay capacity and batch, IQN samples, encoder and optimizer settings.
const SAQCMProfileLearning AQCMProfileLearning=
  {4,64,8,4,4,4,8,4,4,4,0.125f,1.0f,0.95f,1.0f,1.0f};

const SAQCMProfileFeature AQCMProfileFeatures[]=
  {
   {"EURUSD.close",AQCM_FEATURE_CLOSE,"EURUSD",PERIOD_H1,"",0,0,"quote price"},
   {"GBPUSD.close",AQCM_FEATURE_CLOSE,"GBPUSD",PERIOD_H1,"",0,3600,"quote price"},
   {"EURUSD.range",AQCM_FEATURE_INDICATOR,"EURUSD",PERIOD_H1,"AlphaQCMRange",0,0,"quote price"},
   {"external.reference",AQCM_FEATURE_CSV,"",PERIOD_H1,"AlphaQCM\\ExternalReference.csv",0,604800,"index"}
  };
const ENUM_AQCM_PROFILE_OPERATOR AQCMProfileOperators[]=
  {AQCM_PROFILE_ADD,AQCM_PROFILE_SUB,AQCM_PROFILE_MUL,AQCM_PROFILE_DELTA};
const int AQCMProfileHidden[]={16,8};
const SAQCMProfileHead AQCMProfileOutputs[]=
  {
   {"forward_return",AQCM_PROFILE_MSE,1.0f,2},
   {"positive_return",AQCM_PROFILE_BCE,0.5f,2}
  };
const SAQCMProfileTarget AQCMProfileTargets[]=
  {
   {"EURUSD.return",0,2,AQCM_TARGET_RETURN},
   {"GBPUSD.return",1,2,AQCM_TARGET_RETURN},
   {"EURUSD.up",0,2,AQCM_TARGET_POSITIVE},
   {"GBPUSD.up",1,2,AQCM_TARGET_POSITIVE}
  };

#property tester_indicator "AlphaQCMRange.ex5"
#else

//+------------------------------------------------------------------+
//| AlphaQCM market and execution settings.                          |
//+------------------------------------------------------------------+
#define AG_WINDOW 512
#define AG_CHANNELS 5
#define AG_ACCOUNT_SIZE 13
#define AG_OUTPUT_SIZE 6
#define AG_LOOKBACK 120
#define AG_HORIZON 1
#define AG_IC_WINDOW 256
#define AG_NORM_WINDOW 256
#define AG_POOL_SIZE 100
#define AG_MAX_TOKENS 20
#define AG_CONTEXT_BARS 256
#define AG_WARMUP_BARS 631
#define AG_WARMUP_TRIALS 256
#define AG_SEARCH_TRIALS 8
#define AG_EMBEDDING 32
#define AG_SEARCH_HIDDEN 64
#define AG_TRADE_HIDDEN 32
#define AG_MLP_HIDDEN 32
#define AG_TRADING_ROLLOUT 128
#define AG_TOKEN_ROLLOUT 2048
#define AG_PPO_PASSES 4
#define AG_CLIP 0.2
#define AG_TRADE_GAMMA 0.99
#define AG_TOKEN_GAMMA 1.0
#define AG_LAMBDA 0.95
#define AG_VALUE_COEF 0.5
#define AG_ENTROPY_COEF 0.01
#define AG_EPSILON_VAR 0.000001
#define AG_ABSOLUTE_TOL 0.00001
#define AG_RELATIVE_TOL 0.0001
#define AG_RIDGE 0.0001
#define AG_SIGNAL_CLIP 10.0
#define AG_SIGMA_FLOOR 0.01
#define AG_VOLUME_CAP 1.0
#define AG_MAX_TP 1000.0
#define AG_MAX_SL 1000.0
#define AG_INVALID_PENALTY 0.0001
#define AG_RUIN_PENALTY 1.0
#define AG_EQUITY_FLOOR 0.10
#define AG_ETALON_BALANCE 10000.0
#define AG_MIN_TRADING_BALANCE 50.0
#define AG_LOT_EPSILON 0.0000000001
#define AG_AGE_SECONDS 36000.0
#define AG_YEAR_SECONDS 31536000.0
#define AG_PI 3.14159265358979323846
#define AG_POSITION_SCALE 10000.0
#define AG_INVALID_TOKEN_REWARD -1.0
#define AG_TIMER_MS 100
#define AG_CONTEXT_METADATA 5
#define AG_LIMB_BITS 16
#define AG_LIMB_MASK 65535
#define AG_TIME_LIMBS 4
#define AG_PROTECTION_MULTIPLIER 2.0
#define AG_CONST_NEGATIVE_ONE -1.0
#define AG_CONST_NEGATIVE_HALF -0.5
#define AG_CONST_HALF 0.5
#define AG_CONST_ONE 1.0
#define AG_CONST_TWO 2.0
#define AG_INTERVAL_ONE 1
#define AG_INTERVAL_FIVE 5
#define AG_INTERVAL_TEN 10
#define AG_INTERVAL_TWENTY 20
#define AG_INTERVAL_SIXTY 60
//+------------------------------------------------------------------+
//| Input parameters                                                 |
//+------------------------------------------------------------------+
input ENUM_TIMEFRAMES TimeFrame=PERIOD_H1;
input string          ModelFile="AlphaQCM.nnw";
input ulong           Seed=0;
input bool            SelectiveOpenCL=true;
#ifdef ALPHAGEN_STUDY
input datetime Start=0;
input datetime End=0;
input int      Epochs=1;
input double   MinBalance=100;
input double   MaxBalance=1500;
#endif

#define AQCM_PROFILE_BATCH 128
#define AQCM_PROFILE_CANDIDATES 8
#define AQCM_PROFILE_QUANTILES 64
#define AQCM_PROFILE_TARGET_QUANTILES 64
#define AQCM_PROFILE_POINTS 64
#define AQCM_PROFILE_REPLAY 100000
#define AQCM_PROFILE_WARMUP 10000
#define AQCM_PROFILE_CREDIT 32
#define AQCM_PROFILE_SYNC 160
#define AQCM_PROFILE_GAMMA 1.0
#define AQCM_PROFILE_KAPPA 1.0
#define AQCM_PROFILE_EPSILON 0.1
#define AQCM_PROFILE_BONUS 1.0
#define AQCM_PROFILE_FREQUENCIES 64
#define AQCM_PROFILE_PER_EPSILON 1.0e-6
#define AQCM_PROFILE_PER_BETA 0.4
#define AQCM_PROFILE_PER_BETA_UPDATES 200000
#define AQCM_PROFILE_PER_ALPHA 0.5

#endif

//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
// The advisor instances need the static state defined by the NeuroNet facade.
#ifdef AQCM_DECLARE_ADVISOR_INSTANCES
AQCM_DECLARE_ADVISOR_INSTANCES
#undef AQCM_DECLARE_ADVISOR_INSTANCES
#endif

#include "../NeuroNet_DNG/NeuroNet_AlphaQCMApplication.mqh"
#endif
