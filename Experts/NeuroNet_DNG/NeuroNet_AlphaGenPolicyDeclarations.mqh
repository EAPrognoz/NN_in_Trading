//+------------------------------------------------------------------+
//|                          NeuroNet_AlphaGenPolicyDeclarations.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/25997 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAGEN_POLICY_DECLARATIONS_MQH
#define NEURONET_ALPHAGEN_POLICY_DECLARATIONS_MQH
//+------------------------------------------------------------------+
//| CAlphaGenBufferView - Define class interface                     |
//+------------------------------------------------------------------+
class CAlphaGenBufferView:public CBufferFloat
  {
public:
   bool Bind(COpenCLMy*context,const int index,const int count);
   ~CAlphaGenBufferView(void);
  };
//+------------------------------------------------------------------+
//| CNeuronAlphaGenDenseOCL - Define class interface                 |
//+------------------------------------------------------------------+
class CNeuronAlphaGenDenseOCL:public CNeuronBaseOCL
  {
protected:
   uint         m_iRandom;
   CBufferFloat m_cWeightGradient;
   CBufferFloat m_cFlags;
   CBufferFloat m_cOnes;
   CBufferFloat m_cScalar;
   int          m_iRows;

public:
   CNeuronAlphaGenDenseOCL(void);
   bool Configure(COpenCLMy*context,const int inputs,const int outputs,const uint seed,
                  const ENUM_ACTIVATION function=None);
   bool         Geometry(const int inputs,const int outputs);
   bool         AllocateChecks(void);
   bool         ForwardDense(CNeuronBaseOCL*source);
   bool         Copy(CBufferFloat*source);
   bool         Outer(CNeuronBaseOCL*next);
#ifdef NN_ALPHAEVAL
   bool         InitializeHe(const uint seed);
#endif
   CBufferFloat *WeightGradient(void);
   bool         Check(CNeuronAlphaGenEvaluatorOCL*evaluator);
   bool         Apply(const bool prepared=false);
   bool         SaveState(const int handle);
   bool         LoadState(const int handle,COpenCLMy*context);

protected:
   virtual float GenerateWeight(void)override;
  };
//+------------------------------------------------------------------+
//| CNeuronAlphaGenPolicyLSTMOCL - Define class interface            |
//+------------------------------------------------------------------+
class CNeuronAlphaGenPolicyLSTMOCL:public CNeuronAlphaGenLSTMOCL
  {
protected:
   uint m_iRandom;

public:
   CNeuronAlphaGenPolicyLSTMOCL(void);
   void Seed(const uint seed);

//+------------------------------------------------------------------+
//| RecurrentWeightsIndex - Return the recurrent weights index       |
//+------------------------------------------------------------------+
   int  RecurrentWeightsIndex(void)
     {
      return(m_cWeightsLSTM.GetIndex());
     }
#ifdef NN_ALPHAEVAL
//+------------------------------------------------------------------+
//| RecurrentGradientIndex - Return the recurrent gradient buffer... |
//+------------------------------------------------------------------+
   int RecurrentGradientIndex(void)
     {
      return(m_iWeightsGradient);
     }
//+------------------------------------------------------------------+
//| RecurrentWeightCount - Count recurrent parameters                |
//+------------------------------------------------------------------+
   int RecurrentWeightCount(void)
     {
      return(m_cWeightsLSTM.Total());
     }
#endif
   bool Geometry(const int inputs,const int hidden,const int capacity);
   bool Check(CNeuronAlphaGenEvaluatorOCL*evaluator);
   bool SaveState(const int handle);
   bool LoadState(const int handle,COpenCLMy*context);

protected:
   virtual float GenerateWeight(void)override;
  };
//+------------------------------------------------------------------+
//| CNeuronAlphaGenPolicyOCL - Define class interface                |
//+------------------------------------------------------------------+
class CNeuronAlphaGenPolicyOCL:public CNeuronBaseOCL
  {
protected:
   CBufferFloat m_cConfig;
   CBufferFloat m_cSample;
   CBufferFloat m_cAction;
   CBufferFloat m_cMetadata;
   CBufferFloat m_cNoise;
   uint         m_iRandom;
   bool         m_bReady;
   int          m_iMode;

public:
   CNeuronAlphaGenPolicyOCL(void);
   CBufferFloat *Sample(void);
   CBufferFloat *Action(void);
   CBufferFloat *Metadata(void);

protected:
   float        Uniform(void);
   int          EmbeddingDim(void);
   int          SearchHidden(void);
   int          TradeHidden(void);
   int          MLP(void);
   bool         Allocate(CBufferFloat&buffer,const int count);
   bool         Setup(COpenCLMy*context,const float&config[],const uint seed);
   bool         SequenceMap(CBufferFloat*source,CBufferFloat*output,const int length,const int hidden,const int mode,
                            CBufferFloat *account);
   bool Distribution(CNeuronBaseOCL*head,CBufferFloat*mask,const bool categorical,const int mode);
   bool NumericSpan(CNeuronAlphaGenEvaluatorOCL*evaluator,CBufferFloat*buffer,const int count);
   bool ReLU(CNeuronBaseOCL*layer,const int mode);
   bool SaveCommon(const int handle);
   bool LoadCommon(const int handle,COpenCLMy*context);
  };
//+------------------------------------------------------------------+
//| CNeuronAlphaGenSearchPolicyOCL - Define class interface          |
//+------------------------------------------------------------------+
class CNeuronAlphaGenSearchPolicyOCL:public CNeuronAlphaGenPolicyOCL
  {
protected:
   CNeuronAlphaGenDenseOCL      m_cEmbedding;
   CNeuronAlphaGenDenseOCL      m_cMean;
   CNeuronAlphaGenDenseOCL      m_cHead;
   CNeuronAlphaGenPolicyLSTMOCL m_cFirst;
   CNeuronAlphaGenPolicyLSTMOCL m_cSecond;
   CBufferFloat                 m_cEmbedded;
   CBufferFloat                 m_cEmbeddedGradient;
   CBufferFloat                 *m_cTokens;
   int                          m_iLength;

public:
   CNeuronAlphaGenSearchPolicyOCL(void);
   bool Configure(COpenCLMy*context,const float&config[],const uint seed);
   int  BatchWorkStride(void);
   bool GenerateBatch(const int count,CBufferFloat*results,CBufferFloat*workspace);
   bool ForwardPrefix(CBufferFloat*tokens,const int length,CBufferFloat*mask,const int mode=0);
   bool Backward(CNeuronAlphaGenEvaluatorOCL*evaluator);
   bool Apply(void);
   bool Save(const int handle);
   bool Load(const int handle,COpenCLMy*context);

protected:
   bool                         Workspace(void);
  };
//+------------------------------------------------------------------+
//| CNeuronAlphaGenTradingPolicyOCL - Define class interface         |
//+------------------------------------------------------------------+
class CNeuronAlphaGenTradingPolicyOCL:public CNeuronAlphaGenPolicyOCL
  {
protected:
   CNeuronAlphaGenPolicyLSTMOCL m_cRecurrent;
   CNeuronAlphaGenDenseOCL      m_cInput;
   CNeuronAlphaGenDenseOCL      m_cHidden1;
   CNeuronAlphaGenDenseOCL      m_cHidden2;
   CNeuronAlphaGenDenseOCL      m_cHead;
   CBufferFloat                 m_cSignalGradient;
   CBufferFloat                 *m_cSignal;
   int                          m_iLength;

#ifdef NN_ALPHAEVAL
   CBufferFloat m_cClipStats;
   CBufferFloat m_cTradeMean;
   int          m_iAccepted;
#endif

public:
   CNeuronAlphaGenTradingPolicyOCL(void);
#ifdef NN_ALPHAEVAL
   bool Accumulate(bool first,bool finish,bool accept,bool &updated);
#endif
   bool Configure(COpenCLMy*context,const float&config[],const uint seed);
   bool Encode(CBufferFloat*signal,const int length,CBufferFloat*anchor=NULL);
   bool Heads(CBufferFloat*account,const int mode=0);
   bool Forward(CBufferFloat*signal,const int length,CBufferFloat*anchor,CBufferFloat*account,
                const int mode=0);
   bool         Backward(CNeuronAlphaGenEvaluatorOCL*evaluator);
   bool         Apply(void);
   CBufferFloat *Anchor(void);
   bool         CommitAnchor(void);
   bool         ResetAnchor(void);
   bool         Save(const int handle);
   bool         Load(const int handle,COpenCLMy*context);
protected:
#ifdef NN_ALPHAEVAL
   bool ClipTradeGradient(bool accept,bool finish);
#endif
   bool ApplyAdam(bool prepared);
  };

#endif
