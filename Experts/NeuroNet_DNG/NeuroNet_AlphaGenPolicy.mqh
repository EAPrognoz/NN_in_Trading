//+------------------------------------------------------------------+
//|                                      NeuroNet_AlphaGenPolicy.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/25997 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAGEN_POLICY_MQH
#define NEURONET_ALPHAGEN_POLICY_MQH
#ifndef ALPHAGEN_TRADE_BACKWARD_BARS
#define ALPHAGEN_TRADE_BACKWARD_BARS 0
#endif
//+------------------------------------------------------------------+
//| Bind - Bind a non-owning view of a device tensor.                |
//+------------------------------------------------------------------+
bool CAlphaGenBufferView::Bind(COpenCLMy*context,const int index,const int count)
  {
   if(!BufferInit(count,0))
     {
      ReturnFalse
     }

   OpenCL=context;
   m_myIndex=index;

   return(true);
  }
//+------------------------------------------------------------------+
//| ~CAlphaGenBufferView - Initialize or release this policy helper. |
//+------------------------------------------------------------------+
CAlphaGenBufferView::~CAlphaGenBufferView(void)
  {
   m_myIndex=-1;
   OpenCL=NULL;
  }
//+------------------------------------------------------------------+
//| GenerateWeight - Draw an initialization weight from this layer...|
//+------------------------------------------------------------------+
float CNeuronAlphaGenDenseOCL::GenerateWeight(void)
  {
   m_iRandom^=m_iRandom<<13;
   m_iRandom^=m_iRandom>>17;
   m_iRandom^=m_iRandom<<5;

   return((float)((double)m_iRandom/4294967296.0));
  }
//+------------------------------------------------------------------+
//| CNeuronAlphaGenDenseOCL - Initialize or release this policy...   |
//+------------------------------------------------------------------+
CNeuronAlphaGenDenseOCL::CNeuronAlphaGenDenseOCL(void):m_iRandom(1),m_iRows(0)
  {
  }
//+------------------------------------------------------------------+
//| Configure - Configure native parameters and policy workspace.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Configure(COpenCLMy*context,const int inputs,const int outputs,const uint seed,
                                        const ENUM_ACTIVATION function)
  {
   m_iRandom=seed==0?1:seed;
   m_iRows=outputs;

   if(!Init(outputs,0,context,inputs,ADAM,1))
     {
      ReturnFalse
     }

   SetActivationFunction(function);

   if(outputs>0&&
      (!m_cWeightGradient.BufferInit((inputs+1)*outputs,0)||!m_cWeightGradient.BufferCreate(OpenCL)))
     {
      ReturnFalse
     }

   return(AllocateChecks());
  }
//+------------------------------------------------------------------+
#ifdef NN_ALPHAEVAL
//| InitializeHe - Set He uniform weights and zero biases            |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::InitializeHe(const uint seed)
  {
   const int stride=(int)Neurons()+1;
   const float bound=(float)sqrt(6.0/(stride-1));
   m_iRandom=seed==0?1:seed;
   for(int row=0;row<m_iRows;row++)
     {
      for(int col=0;col<stride;col++)
        {
         float value=(2*GenerateWeight()-1)*bound;
         if(col==stride-1)
            value=0.0f;
         if(!Weights.Update(row*stride+col,value))
           {
            ReturnFalse
           }
        }
     }
   if(!Weights.BufferWrite())
     {
      ReturnFalse
     }
   return(true);
  }
//+------------------------------------------------------------------+
#endif
//| Geometry - Validate serialized parameter geometry.               |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Geometry(const int inputs,const int outputs)
  {
   if(Neurons()!=inputs||m_iRows!=outputs||activation!=None)
      return(false);

   if(outputs==0)
      return(!Weights);

   return(Weights!=NULL&&FirstMomentum!=NULL&&SecondMomentum!=NULL&&
           Weights.Total()==(inputs+1)*outputs&&FirstMomentum.Total()==Weights.Total()&&
           SecondMomentum.Total()==Weights.Total());
  }
//+------------------------------------------------------------------+
//| AllocateChecks - Allocate dense numeric-check workspace.         |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::AllocateChecks(void)
  {
   return(m_cFlags.BufferInit(Neurons(),0)&&m_cFlags.BufferCreate(OpenCL)&&m_cOnes.BufferInit(Neurons(),1)&&
           m_cOnes.BufferCreate(OpenCL)&&m_cScalar.BufferInit(1,0)&&m_cScalar.BufferCreate(OpenCL));
  }
//+------------------------------------------------------------------+
//| ForwardDense - Run checked native dense feed forward.            |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::ForwardDense(CNeuronBaseOCL*source)
  {
   bool rejected=false;

   if(!feedForwardChecked(source,GetPointer(m_cFlags))||
      !ReduceNumericFlags(GetPointer(m_cFlags),GetPointer(m_cOnes),GetPointer(m_cScalar),Neurons(),rejected))
     {
      ReturnFalse
     }

   return(!rejected);
  }
//+------------------------------------------------------------------+
//| Copy - Copy the current source tensor to the layer output.       |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Copy(CBufferFloat*source)
  {
   return(source!=NULL&&source.Total()>=Neurons()&&CopyBufferRaw(source,Output,Neurons()));
  }
//+------------------------------------------------------------------+
//| Outer - Materialize the complete dense weight gradient.          |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Outer(CNeuronBaseOCL*next)
  {
   if(!next||m_iRows!=next.Neurons())
     {
      ReturnFalse
     }

   setBuffer(def_k_AGDenseGradient,def_ag_AGDenseGradient_input,getOutputIndex())
   setBuffer(def_k_AGDenseGradient,def_ag_AGDenseGradient_gradient,next.getGradientIndex())
   setArgument(def_k_AGDenseGradient,def_ag_AGDenseGradient_inputs,Neurons())
   setArgument(def_k_AGDenseGradient,def_ag_AGDenseGradient_outputs,m_iRows)
   setBuffer(def_k_AGDenseGradient,def_ag_AGDenseGradient_weights_gradient,m_cWeightGradient.GetIndex())
   uint global_work_offset[]={0,0};
   uint global_work_size[]={(uint)(Neurons()+1),(uint)m_iRows};
   kernelExecute(def_k_AGDenseGradient,global_work_offset,global_work_size)

   return(true);
  }
//+------------------------------------------------------------------+
//| WeightGradient - expose the materialized parameter gradient.     |
//+------------------------------------------------------------------+
CBufferFloat*CNeuronAlphaGenDenseOCL::WeightGradient(void)
  {
   return(GetPointer(m_cWeightGradient));
  }
//+------------------------------------------------------------------+
//| Check - Add parameters, moments and gradients to numeric...      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Check(CNeuronAlphaGenEvaluatorOCL*evaluator)
  {
   return(evaluator.NumericBatch(GetPointer(m_cWeightGradient),Weights,FirstMomentum,SecondMomentum,false));
  }
//+------------------------------------------------------------------+
//| Apply - Apply native Adam after successful example preflight.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::Apply(const bool prepared)
  {
   if(m_iRows<1)
     {
      ReturnFalse
     }

   setBuffer(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_weights,Weights.GetIndex())
   setBuffer(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_weights_gradient,m_cWeightGradient.GetIndex())
   setBuffer(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_matrix_m,FirstMomentum.GetIndex())
   setBuffer(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_matrix_v,SecondMomentum.GetIndex())
   setArgument(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_l,lr)
   setArgument(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_correction,AdamScale())
   setArgument(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_b1,b1)
   setArgument(def_k_LSTM_UpdateWeightsAdam,def_k_lstmuw_b2,b2)
   uint global_work_offset[]={0,0};
   uint global_work_size[]={(uint)(Neurons()+1),(uint)m_iRows};
   if(!OpenCL.PrepareAdamGradient(m_cWeightGradient.GetIndex(),m_cWeightGradient.Total(),prepared))
     {
      ReturnFalse
     }
   kernelExecute(def_k_LSTM_UpdateWeightsAdam,global_work_offset,global_work_size)
   t++;

   return(true);
  }
//+------------------------------------------------------------------+
//| SaveState - Synchronize and serialize native parameters and...   |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::SaveState(const int handle)
  {
   if(m_iRows>0&&
      (CheckPointer(Weights)==POINTER_INVALID||CheckPointer(FirstMomentum)==POINTER_INVALID||
       CheckPointer(SecondMomentum)==POINTER_INVALID||!Weights.BufferRead()||
       !FirstMomentum.BufferRead()||!SecondMomentum.BufferRead()))
     {
      ReturnFalse
     }

   if(CheckPointer(Output)==POINTER_INVALID||CheckPointer(PrevOutput)==POINTER_INVALID||
      CheckPointer(Gradient)==POINTER_INVALID||!Output.BufferRead()||!PrevOutput.BufferRead()||
      !Gradient.BufferRead()||!Save(handle))
     {
      ReturnFalse
     }

   dFileWriteUInt(handle,m_iRandom)

   return(true);
  }
//+------------------------------------------------------------------+
//| LoadState - Restore native parameters and allocate transient...  |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenDenseOCL::LoadState(const int handle,COpenCLMy*context)
  {
   OpenCL=context;
   uint type=0;
   dFileReadUInt(handle,type)

   if(!Load(handle))
     {
      ReturnFalse
     }

   dFileReadUInt(handle,m_iRandom)
   m_iRows=getConnections();

   if(m_iRows>0&&(!m_cWeightGradient.BufferInit(Weights.Total(),0)||!m_cWeightGradient.BufferCreate(OpenCL)))
     {
      ReturnFalse
     }

   return(AllocateChecks());
  }
//+------------------------------------------------------------------+
//| GenerateWeight - Draw an initialization weight from this layer...|
//+------------------------------------------------------------------+
float CNeuronAlphaGenPolicyLSTMOCL::GenerateWeight(void)
  {
   m_iRandom^=m_iRandom<<13;
   m_iRandom^=m_iRandom>>17;
   m_iRandom^=m_iRandom<<5;

   return((float)((double)m_iRandom/4294967296.0));
  }
//+------------------------------------------------------------------+
//| CNeuronAlphaGenPolicyLSTMOCL - Initialize or release this...     |
//+------------------------------------------------------------------+
CNeuronAlphaGenPolicyLSTMOCL::CNeuronAlphaGenPolicyLSTMOCL(void):m_iRandom(1)
  {
  }
//+------------------------------------------------------------------+
//| Seed - Initialize this recurrent layer RNG.                      |
//+------------------------------------------------------------------+
void CNeuronAlphaGenPolicyLSTMOCL::Seed(const uint seed)
  {
   m_iRandom=seed==0?1:seed;
  }
//+------------------------------------------------------------------+
//| Geometry - Validate serialized parameter geometry.               |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyLSTMOCL::Geometry(const int inputs,const int hidden,const int capacity)
  {
   return(m_iInputs==inputs&&Neurons()==hidden&&m_iCapacity==capacity&&
           m_cWeightsLSTM.Total()==(inputs+hidden+1)*hidden*4);
  }
//+------------------------------------------------------------------+
//| Check - Add parameters, moments and gradients to numeric...      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyLSTMOCL::Check(CNeuronAlphaGenEvaluatorOCL*evaluator)
  {
   CAlphaGenBufferView view;

   if(!view.Bind(OpenCL,m_iWeightsGradient,m_cWeightsLSTM.Total()))
     {
      ReturnFalse
     }

   return(evaluator.NumericBatch(GetPointer(view),GetPointer(m_cWeightsLSTM),
                                 GetPointer(m_cFirstMomentumLSTM),GetPointer(m_cSecondMomentumLSTM),false));
  }
//+------------------------------------------------------------------+
//| SaveState - Synchronize and serialize native parameters and...   |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyLSTMOCL::SaveState(const int handle)
  {
   if(!Output.BufferRead()||!PrevOutput.BufferRead()||!Gradient.BufferRead()||!Save(handle))
     {
      ReturnFalse
     }

   dFileWriteUInt(handle,m_iRandom)
   dFileWriteUInt(handle,m_iCapacity)

   return(true);
  }
//+------------------------------------------------------------------+
//| LoadState - Restore native parameters and allocate transient...  |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyLSTMOCL::LoadState(const int handle,COpenCLMy*context)
  {
   OpenCL=context;
   uint type=0;
   dFileReadUInt(handle,type)

   if(!Load(handle))
     {
      ReturnFalse
     }

   dFileReadUInt(handle,m_iRandom)
   uint capacity=0;
   dFileReadUInt(handle,capacity)

   if(capacity>INT_MAX)
     {
      ReturnFalse
     }

   return(RestoreWorkspace(context,(int)capacity));
  }
//+------------------------------------------------------------------+
//| Uniform - Draw a uniform sample from the policy RNG.             |
//+------------------------------------------------------------------+
float CNeuronAlphaGenPolicyOCL::Uniform(void)
  {
   m_iRandom^=m_iRandom<<13;
   m_iRandom^=m_iRandom>>17;
   m_iRandom^=m_iRandom<<5;

   return((float)(((double)m_iRandom+0.5)/4294967296.0));
  }
//+------------------------------------------------------------------+
//| EmbeddingDim - Read the configured token embedding dimension.    |
//+------------------------------------------------------------------+
int CNeuronAlphaGenPolicyOCL::EmbeddingDim(void)
  {
   return((int)m_cConfig.At(AG_CFG_EMBEDDING));
  }
//+------------------------------------------------------------------+
//| SearchHidden - Read the configured search recurrent dimension.   |
//+------------------------------------------------------------------+
int CNeuronAlphaGenPolicyOCL::SearchHidden(void)
  {
   return((int)m_cConfig.At(AG_CFG_SEARCH_HIDDEN));
  }
//+------------------------------------------------------------------+
//| TradeHidden - Read the configured trading recurrent dimension.   |
//+------------------------------------------------------------------+
int CNeuronAlphaGenPolicyOCL::TradeHidden(void)
  {
   return((int)m_cConfig.At(AG_CFG_TRADE_HIDDEN));
  }
//+------------------------------------------------------------------+
//| MLP - Read the configured trading projection dimension.          |
//+------------------------------------------------------------------+
int CNeuronAlphaGenPolicyOCL::MLP(void)
  {
   return((int)m_cConfig.At(AG_CFG_MLP));
  }
//+------------------------------------------------------------------+
//| Allocate - Initialize or release this policy helper.             |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::Allocate(CBufferFloat&buffer,const int count)
  {
   return(buffer.BufferInit(count,0)&&buffer.BufferCreate(OpenCL));
  }
//+------------------------------------------------------------------+
//| Setup - Allocate policy distribution buffers and configuration.  |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::Setup(COpenCLMy*context,const float&config[],const uint seed)
  {
   OpenCL=context;
   m_iRandom=seed==0?1:seed;
   m_bReady=false;

   if(!context||ArraySize(config)!=AG_CFG_SIZE)
     {
      ReturnFalse
     }

   for(int j=0;j<AG_CFG_SIZE;j++)
      if(!MathIsValidNumber(config[j]))
        {
         ReturnFalse
        }

   if(config[AG_CFG_EMBEDDING]<1||config[AG_CFG_SEARCH_HIDDEN]<1||config[AG_CFG_TRADE_HIDDEN]<1||
      config[AG_CFG_MLP]<1||config[AG_CFG_MAX_TOKENS]<1||config[AG_CFG_W]<1||
      !m_cConfig.AssignArray(config)||!m_cConfig.BufferCreate(OpenCL)||!Allocate(m_cSample,AG_ACTIONS)||
      !Allocate(m_cAction,AG_ACTIONS)||!Allocate(m_cMetadata,7)||!Allocate(m_cNoise,AG_ACTIONS))
     {
      ReturnFalse
     }

   return(true);
  }
//+------------------------------------------------------------------+
//| SequenceMap - Map recurrent sequences to heads or head gradients.|
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::SequenceMap(CBufferFloat*source,CBufferFloat*output,const int length,const int hidden,
                                           const int mode,CBufferFloat*account)
  {
   setBuffer(def_k_AGSequence,def_ag_AGSequence_input,source.GetIndex())
   setBuffer(def_k_AGSequence,def_ag_AGSequence_output,output.GetIndex())
   setArgument(def_k_AGSequence,def_ag_AGSequence_length,length)
   setArgument(def_k_AGSequence,def_ag_AGSequence_hidden,hidden)
   setArgument(def_k_AGSequence,def_ag_AGSequence_mode,mode)
   setBuffer(def_k_AGSequence,def_ag_AGSequence_account,account.GetIndex())
   uint global_work_offset[]={0};
   uint global_work_size[]={(uint)(mode==0?hidden:mode==2?hidden+AG_ACCOUNT:length*hidden)};
#ifdef NN_ALPHAEVAL
   if(mode==3&&PolicyP1)
      global_work_size[0]=(uint)hidden;
#endif
   kernelExecute(def_k_AGSequence,global_work_offset,global_work_size)

   return(true);
  }
//+------------------------------------------------------------------+
//| Distribution - Sample or replay the categorical/Gaussian...      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::Distribution(CNeuronBaseOCL*head,CBufferFloat*mask,const bool categorical,const int mode)
  {
   m_iMode=mode;
   m_bReady=false;

   if(mode<0||mode>2)
     {
      ReturnFalse
     }

   if(mode==0)
     {
      if(categorical)
         m_cNoise.Update(0,Uniform());
      else
         for(int j=0;j<AG_ACTIONS;j+=2)
           {
            double radius=MathSqrt(-2.0*MathLog((double)Uniform()));
            double angle=2.0*M_PI*(double)Uniform();
            m_cNoise.Update(j,(float)(radius*MathCos(angle)));
            m_cNoise.Update(j+1,(float)(radius*MathSin(angle)));
           }

      if(!m_cNoise.BufferWrite())
        {
         ReturnFalse
        }
     }
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_head,head.getOutputIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_mask,mask.GetIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_noise,m_cNoise.GetIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_cfg,m_cConfig.GetIndex())
   setArgument(def_k_AGDistribution,def_ag_AGDistribution_categorical,(int)categorical)
   setArgument(def_k_AGDistribution,def_ag_AGDistribution_mode,mode)
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_sample,m_cSample.GetIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_action,m_cAction.GetIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_metadata,m_cMetadata.GetIndex())
   setBuffer(def_k_AGDistribution,def_ag_AGDistribution_gradient,head.getGradientIndex())
   uint global_work_offset[]={0};
   uint global_work_size[]={1};
   kernelExecute(def_k_AGDistribution,global_work_offset,global_work_size)

   return(true);
  }
//+------------------------------------------------------------------+
//| NumericSpan - Preflight only the active device tensor span.      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::NumericSpan(CNeuronAlphaGenEvaluatorOCL*evaluator,CBufferFloat*buffer,const int count)
  {
   CAlphaGenBufferView view;

   if(!view.Bind(OpenCL,buffer.GetIndex(),count))
     {
      ReturnFalse
     }

   return(evaluator.Numeric(GetPointer(view),false));
  }
//+------------------------------------------------------------------+
//| ReLU - Apply strict ReLU or its derivative.                      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::ReLU(CNeuronBaseOCL*layer,const int mode)
  {
   setBuffer(def_k_AGReLU,def_ag_AGReLU_input,layer.getOutputIndex())
   setBuffer(def_k_AGReLU,def_ag_AGReLU_gradient,layer.getGradientIndex())
   setArgument(def_k_AGReLU,def_ag_AGReLU_count,layer.Neurons())
   setArgument(def_k_AGReLU,def_ag_AGReLU_mode,mode)
   uint global_work_offset[]={0};
   uint global_work_size[]={(uint)layer.Neurons()};
   kernelExecute(def_k_AGReLU,global_work_offset,global_work_size)

   return(true);
  }
//+------------------------------------------------------------------+
//| SaveCommon - Serialize shared policy configuration and RNG state.|
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::SaveCommon(const int handle)
  {
   dFileWriteUInt(handle,m_iRandom)

   if(!m_cConfig.BufferRead()||!m_cConfig.Save(handle))
     {
      ReturnFalse
     }

   return(true);
  }
//+------------------------------------------------------------------+
//| LoadCommon - Restore policy configuration and RNG state.         |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenPolicyOCL::LoadCommon(const int handle,COpenCLMy*context)
  {
   uint seed;
   dFileReadUInt(handle,seed)
   CBufferFloat config;

   if(!config.Load(handle))
     {
      ReturnFalse
     }

   float values[];
   config.GetData(values);

   return(Setup(context,values,seed));
  }
//+------------------------------------------------------------------+
//| CNeuronAlphaGenPolicyOCL - Initialize or release this policy...  |
//+------------------------------------------------------------------+
CNeuronAlphaGenPolicyOCL::CNeuronAlphaGenPolicyOCL(void):m_iRandom(1),m_bReady(false),m_iMode(0)
  {
  }
//+------------------------------------------------------------------+
//| Sample - expose the immutable policy sample device buffer.       |
//+------------------------------------------------------------------+
CBufferFloat*CNeuronAlphaGenPolicyOCL::Sample(void)
  {
   return(GetPointer(m_cSample));
  }
//+------------------------------------------------------------------+
//| Action - expose the final Action6 device buffer.                 |
//+------------------------------------------------------------------+
CBufferFloat*CNeuronAlphaGenPolicyOCL::Action(void)
  {
   return(GetPointer(m_cAction));
  }
//+------------------------------------------------------------------+
//| Expose likelihood, entropy, value and loss diagnostics.          |
//+------------------------------------------------------------------+
CBufferFloat*CNeuronAlphaGenPolicyOCL::Metadata(void)
  {
   return(GetPointer(m_cMetadata));
  }
//+------------------------------------------------------------------+
//| Workspace - Allocate embedding and sequence gradient workspace.  |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Workspace(void)
  {
   int capacity=(int)m_cConfig.At(AG_CFG_MAX_TOKENS);

   return(Allocate(m_cEmbedded,capacity*EmbeddingDim())&&
           Allocate(m_cEmbeddedGradient,capacity*EmbeddingDim()));
  }
//+------------------------------------------------------------------+
//| CNeuronAlphaGenSearchPolicyOCL - Initialize or release this...   |
//+------------------------------------------------------------------+
CNeuronAlphaGenSearchPolicyOCL::CNeuronAlphaGenSearchPolicyOCL(void):m_cTokens(NULL),m_iLength(0)
  {
  }
//+------------------------------------------------------------------+
//| Configure - Configure native parameters and policy workspace.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Configure(COpenCLMy*context,const float&config[],const uint seed)
  {
   if(!Setup(context,config,seed))
     {
      ReturnFalse
     }

   int capacity=(int)config[AG_CFG_MAX_TOKENS];
   m_cFirst.Seed(seed+3);
   m_cSecond.Seed(seed+4);

   return(m_cEmbedding.Configure(context,EmbeddingDim()-1,AG_VOCABULARY,seed+1)&&
           m_cMean.Configure(context,SearchHidden(),AG_VOCABULARY+1,seed+2)&&
           m_cHead.Configure(context,AG_VOCABULARY+1,0,seed+5)&&
           m_cFirst.Configure(context,EmbeddingDim(),SearchHidden(),capacity)&&
           m_cSecond.Configure(context,SearchHidden(),SearchHidden(),capacity)&&Workspace());
  }
//+------------------------------------------------------------------+
//| BatchWorkStride - Encode a complete prefix and evaluate the...   |
//+------------------------------------------------------------------+
int CNeuronAlphaGenSearchPolicyOCL::BatchWorkStride(void)
  {
   return(EmbeddingDim()+9*SearchHidden()+
          3*((int)m_cConfig.At(AG_CFG_MAX_TOKENS)+1)*AG_VOCABULARY);
  }
//+------------------------------------------------------------------+
//| GenerateBatch - Implement GenerateBatch                          |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::GenerateBatch(const int count,CBufferFloat*results,CBufferFloat*workspace)
  {
   int max_tokens=(int)m_cConfig.At(AG_CFG_MAX_TOKENS);

   if(count<1||!results||!workspace||
      results.Total()<(long)count*(1+max_tokens*(4+AG_VOCABULARY))||
      workspace.Total()<(long)count*BatchWorkStride())
     {
      ReturnFalse
     }

   Uniform();
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_cfg,m_cConfig.GetIndex())
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_embedding,m_cEmbedding.getWeightsIndex())
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_first_lstm,m_cFirst.RecurrentWeightsIndex())
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_second_lstm,m_cSecond.RecurrentWeightsIndex())
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_mean,m_cMean.getWeightsIndex())
   setArgument(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_seed,m_iRandom)
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_results,results.GetIndex())
   setBuffer(def_k_AGSearchGenerate,def_ag_AGSearchGenerate_workspace,workspace.GetIndex())
   long kernel_limit=OpenCL.GetKernelInfoInteger(def_k_AGSearchGenerate,CL_KERNEL_WORK_GROUP_SIZE);
   long lane_limit=MathMin(OpenCL.GetMaxWorkGroupSize(),OpenCL.GetMaxLocalSize(0));
   lane_limit=MathMin(lane_limit,kernel_limit);

   if(lane_limit<1)
     {
      ReturnFalse
     }

   uint lanes=1;
   while(lanes<64&&2*(long)lanes<=lane_limit)
      lanes*=2;

   if((long)count*lanes>UINT_MAX)
     {
      ReturnFalse
     }

   uint offset[]={0};
   uint global[]={(uint)count*lanes};
   uint local[]={lanes};
   kernelExecuteLoc(def_k_AGSearchGenerate,offset,global,local)

   return(true);
  }
//+------------------------------------------------------------------+
//| ForwardPrefix - Implement ForwardPrefix                          |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::ForwardPrefix(CBufferFloat*tokens,const int length,CBufferFloat*mask,const int mode)
  {
   m_bReady=false;

   if(!tokens||!mask||length<1||length>(int)m_cConfig.At(AG_CFG_MAX_TOKENS)||tokens.Total()<length||
      mask.Total()<AG_VOCABULARY)
     {
      ReturnFalse
     }

   m_cTokens=tokens;
   m_iLength=length;
   setBuffer(def_k_AGEmbedding,def_ag_AGEmbedding_tokens,tokens.GetIndex())
   setArgument(def_k_AGEmbedding,def_ag_AGEmbedding_length,length)
   setBuffer(def_k_AGEmbedding,def_ag_AGEmbedding_weights,m_cEmbedding.getWeightsIndex())
   setArgument(def_k_AGEmbedding,def_ag_AGEmbedding_dimension,EmbeddingDim())
   setBuffer(def_k_AGEmbedding,def_ag_AGEmbedding_output,m_cEmbedded.GetIndex())
   setArgument(def_k_AGEmbedding,def_ag_AGEmbedding_position_scale,m_cConfig.At(AG_CFG_POSITION_SCALE))
   uint global_work_offset[]={0,0};
   uint global_work_size[]={(uint)EmbeddingDim(),(uint)length};
   kernelExecute(def_k_AGEmbedding,global_work_offset,global_work_size)

//--- search anchors stay zero after workspace initialization.
   if(!m_cFirst.Sequence(GetPointer(m_cEmbedded),length)||
      !m_cSecond.Sequence(m_cFirst.SequenceOutput(),length)||
      !SequenceMap(m_cSecond.SequenceOutput(),m_cMean.getOutput(),length,SearchHidden(),0,mask)||
      !m_cHead.ForwardDense(GetPointer(m_cMean)))
     {
      ReturnFalse
     }

   return(Distribution(GetPointer(m_cHead),mask,true,mode));
  }
//+------------------------------------------------------------------+
//| Backward - Calculate all example gradients before numeric...     |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Backward(CNeuronAlphaGenEvaluatorOCL*evaluator)
  {
   m_bReady=false;

   if(!evaluator||m_iMode!=2||!m_cMean.CalcHiddenGradients(GetPointer(m_cHead))||
      !m_cMean.Outer(GetPointer(m_cHead))||
      !SequenceMap(m_cMean.getGradient(),m_cSecond.SequenceGradient(),m_iLength,SearchHidden(),1,
                   GetPointer(m_cNoise))||
      !m_cSecond.Backward(m_cFirst.SequenceOutput(),m_cFirst.SequenceGradient())||
      !m_cFirst.Backward(GetPointer(m_cEmbedded),GetPointer(m_cEmbeddedGradient)))
     {
      ReturnFalse
     }

   setBuffer(def_k_AGEmbeddingBackward,def_ag_AGEmbeddingBackward_tokens,m_cTokens.GetIndex())
   setArgument(def_k_AGEmbeddingBackward,def_ag_AGEmbeddingBackward_length,m_iLength)
   setBuffer(def_k_AGEmbeddingBackward,def_ag_AGEmbeddingBackward_gradient,m_cEmbeddedGradient.GetIndex())
   setArgument(def_k_AGEmbeddingBackward,def_ag_AGEmbeddingBackward_dimension,EmbeddingDim())
   setBuffer(def_k_AGEmbeddingBackward,def_ag_AGEmbeddingBackward_weights_gradient,
             m_cEmbedding.WeightGradient().GetIndex())
   uint global_work_offset[]={0,0};
   uint global_work_size[]={(uint)EmbeddingDim(),AG_VOCABULARY};
   kernelExecute(def_k_AGEmbeddingBackward,global_work_offset,global_work_size)

   if(!OpenCL.Profile().Mark(3))
     {
      ReturnFalse
     }

   if(!evaluator.Numeric(GetPointer(m_cMetadata),true)||!evaluator.Numeric(m_cHead.getOutput(),false)||
      !evaluator.Numeric(m_cHead.getGradient(),false)||!evaluator.Numeric(m_cMean.getGradient(),false)||
      !NumericSpan(evaluator,GetPointer(m_cEmbeddedGradient),m_iLength*EmbeddingDim())||
      !NumericSpan(evaluator,m_cFirst.SequenceGradient(),m_iLength*SearchHidden())||!m_cMean.Check(evaluator)||
      !m_cEmbedding.Check(evaluator)||!m_cFirst.Check(evaluator)||!m_cSecond.Check(evaluator))
     {
      ReturnFalse
     }

   m_bReady=evaluator.NumericOK();
   if(!OpenCL.Profile().Mark(4))
     {
      ReturnFalse
     }

   return(m_bReady);
  }
//+------------------------------------------------------------------+
//| Apply - Apply native Adam after successful example preflight.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Apply(void)
  {
   if(!m_bReady)
     {
      ReturnFalse
     }

   m_bReady=false;

   return(m_cEmbedding.Apply()&&m_cFirst.Apply()&&m_cSecond.Apply()&&m_cMean.Apply());
  }
//+------------------------------------------------------------------+
//| Save - Serialize the complete trainable policy state.            |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Save(const int handle)
  {
   return(SaveCommon(handle)&&m_cEmbedding.SaveState(handle)&&m_cMean.SaveState(handle)&&
           m_cHead.SaveState(handle)&&m_cFirst.SaveState(handle)&&m_cSecond.SaveState(handle));
  }
//+------------------------------------------------------------------+
//| Load - Restore and validate the complete trainable policy state. |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenSearchPolicyOCL::Load(const int handle,COpenCLMy*context)
  {
   return(LoadCommon(handle,context)&&m_cEmbedding.LoadState(handle,context)&&
           m_cMean.LoadState(handle,context)&&m_cHead.LoadState(handle,context)&&
           m_cFirst.LoadState(handle,context)&&m_cSecond.LoadState(handle,context)&&
           m_cEmbedding.Geometry(EmbeddingDim()-1,AG_VOCABULARY)&&
           m_cMean.Geometry(SearchHidden(),AG_VOCABULARY+1)&&m_cHead.Geometry(AG_VOCABULARY+1,0)&&
           m_cFirst.Geometry(EmbeddingDim(),SearchHidden(),(int)m_cConfig.At(AG_CFG_MAX_TOKENS))&&
           m_cSecond.Geometry(SearchHidden(),SearchHidden(),(int)m_cConfig.At(AG_CFG_MAX_TOKENS))&&Workspace());
  }
//+------------------------------------------------------------------+
//| CNeuronAlphaGenTradingPolicyOCL - Initialize or release this...  |
//+------------------------------------------------------------------+
CNeuronAlphaGenTradingPolicyOCL::CNeuronAlphaGenTradingPolicyOCL(void):m_cSignal(NULL),m_iLength(0)
  {
#ifdef NN_ALPHAEVAL
   m_iAccepted=0;
#endif
  }
//+------------------------------------------------------------------+
//| Configure - Configure native parameters and policy workspace.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Configure(COpenCLMy*context,const float&config[],const uint seed)
  {
   if(!Setup(context,config,seed))
     {
      ReturnFalse
     }

   m_cRecurrent.Seed(seed+1);
   int width=MLP();
#ifdef ALPHAEVAL_WIDE_ACTOR
   if(PolicyP1||ALPHAEVAL_WIDE_ACTOR)
      width=4*MLP();
#endif

   return(m_cRecurrent.Configure(context,1,TradeHidden(),(int)config[AG_CFG_W])&&
           m_cInput.Configure(context,TradeHidden()+AG_ACCOUNT,MLP(),seed+2)&&
           m_cHidden1.Configure(context,MLP(),width,seed+3,None)&&
           m_cHidden2.Configure(context,width,AG_ACTIONS*2+1,seed+4,None)&&
#ifdef NN_ALPHAEVAL
           (!PolicyP1||(m_cInput.InitializeHe(seed+2)&&m_cHidden1.InitializeHe(seed+3)))&&
#endif
           m_cHead.Configure(context,AG_ACTIONS*2+1,0,seed+5)&&
           Allocate(m_cSignalGradient,(int)config[AG_CFG_W]));
  }
//+------------------------------------------------------------------+
//| Encode - Process closed-bar signals without running account...   |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Encode(CBufferFloat*signal,const int length,CBufferFloat*anchor)
  {
   m_bReady=false;

   if(!signal||length<1)
     {
      ReturnFalse
     }

   m_cSignal=signal;
   m_iLength=length;

   if(anchor!=NULL&&!m_cRecurrent.SetAnchor(anchor))
     {
      ReturnFalse
     }

   return(m_cRecurrent.Sequence(signal,length));
  }
//+------------------------------------------------------------------+
//| Heads - Evaluate heads using the current account snapshot.       |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Heads(CBufferFloat*account,const int mode)
  {
   m_bReady=false;

   if(!account||account.Total()!=AG_ACCOUNT||m_iLength<1)
     {
      ReturnFalse
     }

   if(!SequenceMap(m_cRecurrent.SequenceOutput(),m_cInput.getOutput(),m_iLength,TradeHidden(),2,account)||
      !m_cHidden1.ForwardDense(GetPointer(m_cInput))||!ReLU(GetPointer(m_cHidden1),0)||
      !m_cHidden2.ForwardDense(GetPointer(m_cHidden1))||!ReLU(GetPointer(m_cHidden2),0)||
      !m_cHead.ForwardDense(GetPointer(m_cHidden2)))
     {
      ReturnFalse
     }

#ifdef NN_ALPHAEVAL
   if(AlphaEvalTrace&&mode!=2)
     {
      float head[AG_ACTIONS*2+1];
      float signal[1];
      float state[1];
      float hidden[];
      const int width=(int)m_cHidden2.Neurons();
      if(ArrayResize(hidden,width)==width&&
         OpenCL.BufferRead(m_cHead.getOutput().GetIndex(),head,0,0,ArraySize(head))&&
         OpenCL.BufferRead(m_cSignal.GetIndex(),signal,(m_iLength-1)*sizeof(float),0,1)&&
         OpenCL.BufferRead(m_cInput.getOutput().GetIndex(),state,0,0,1)&&
         OpenCL.BufferRead(m_cHidden2.getOutput().GetIndex(),hidden,0,0,width))
        {
         int active=0;
         for(int i=0;i<width;i++)
            active+=(int)(hidden[i]>0);
         PrintFormat("AlphaEval policy mode=%d signal=%.8g state=%.8g dense=%d buy=%.8g sell=%.8g xi_buy=%.8g xi_sell=%.8g",
                     mode,signal[0],state[0],active,head[0],head[3],head[AG_ACTIONS],head[AG_ACTIONS+3]);
        }
     }
#endif
   return(Distribution(GetPointer(m_cHead),GetPointer(m_cNoise),false,mode));
  }
//+------------------------------------------------------------------+
//| Forward - Encode a sequence and evaluate its trading...          |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Forward(CBufferFloat*signal,const int length,CBufferFloat*anchor,CBufferFloat*account,
                                              const int mode)
  {
   return(Encode(signal,length,anchor)&&Heads(account,mode));
  }
//+------------------------------------------------------------------+
#ifdef NN_ALPHAEVAL
//| ClipTradeGradient - Scale all preflighted gradients before Adam  |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::ClipTradeGradient(bool accept,bool finish)
  {
   const int kernel=def_k_AETradeNorm;
   uint lanes=OpenCL.AlphaGenGroupSize(kernel,256,1);
   int size=m_cRecurrent.RecurrentWeightCount()+m_cInput.WeightGradient().Total()+
            m_cHidden1.WeightGradient().Total()+m_cHidden2.WeightGradient().Total();
   if(!lanes||(!m_cClipStats.Total()&&!Allocate(m_cClipStats,3))||
      (m_cTradeMean.Total()!=size&&!Allocate(m_cTradeMean,size)))
     {
      ReturnFalse
     }
   setBuffer(kernel,0,m_cRecurrent.RecurrentGradientIndex())
   setArgument(kernel,1,m_cRecurrent.RecurrentWeightCount())
   setBuffer(kernel,2,m_cInput.WeightGradient().GetIndex())
   setArgument(kernel,3,m_cInput.WeightGradient().Total())
   setBuffer(kernel,4,m_cHidden1.WeightGradient().GetIndex())
   setArgument(kernel,5,m_cHidden1.WeightGradient().Total())
   setBuffer(kernel,6,m_cHidden2.WeightGradient().GetIndex())
   setArgument(kernel,7,m_cHidden2.WeightGradient().Total())
   setBuffer(kernel,8,m_cClipStats.GetIndex())
   setArgument(kernel,9,(int)AlphaEvalTrace)
   setBuffer(kernel,10,m_cTradeMean.GetIndex())
   setArgument(kernel,11,m_iAccepted)
   setArgument(kernel,12,(int)accept)
   setArgument(kernel,13,(int)finish)
#ifdef ALPHAGEN_CLIP_TRADE_EXAMPLE
   setArgument(kernel,14,(int)ALPHAGEN_CLIP_TRADE_EXAMPLE)
#else
   setArgument(kernel,14,0)
#endif
   uint offset[]={0};
   uint global[]={lanes};
   uint local[]={lanes};
   kernelExecuteLoc(kernel,offset,global,local)
   if(finish&&AlphaEvalTrace&&m_cClipStats.BufferRead())
      PrintFormat("AlphaEval PPO L2 before=%.9g scale=%.9g after=%.9g",
                  m_cClipStats.At(0),m_cClipStats.At(1),m_cClipStats.At(2));
   return(true);
  }
//+------------------------------------------------------------------+
#endif
//| Backward - Calculate all example gradients before numeric...     |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Backward(CNeuronAlphaGenEvaluatorOCL*evaluator)
  {
   m_bReady=false;

   if(!evaluator||m_iMode!=2||!m_cHidden2.CalcHiddenGradients(GetPointer(m_cHead))||
      !ReLU(GetPointer(m_cHidden2),1)||!m_cHidden1.CalcHiddenGradients(GetPointer(m_cHidden2))||
      !ReLU(GetPointer(m_cHidden1),1)||!m_cInput.CalcHiddenGradients(GetPointer(m_cHidden1))||
      !m_cInput.Outer(GetPointer(m_cHidden1))||!m_cHidden1.Outer(GetPointer(m_cHidden2))||
      !m_cHidden2.Outer(GetPointer(m_cHead))||
      !SequenceMap(m_cInput.getGradient(),m_cRecurrent.SequenceGradient(),m_iLength,TradeHidden(),3,
                   m_cRecurrent.SequenceOutput())||
      !m_cRecurrent.Backward(m_cSignal,GetPointer(m_cSignalGradient),ALPHAGEN_TRADE_BACKWARD_BARS))
     {
      ReturnFalse
     }

   if(!OpenCL.Profile().Mark(3))
     {
      ReturnFalse
     }

   if(!evaluator.Numeric(GetPointer(m_cMetadata),true)||!evaluator.Numeric(m_cHead.getOutput(),false)||
      !evaluator.Numeric(m_cHead.getGradient(),false)||!evaluator.Numeric(m_cInput.getGradient(),false)||
      !evaluator.Numeric(m_cHidden1.getGradient(),false)||!evaluator.Numeric(m_cHidden2.getGradient(),false)||
      !NumericSpan(evaluator,GetPointer(m_cSignalGradient),m_iLength)||!m_cInput.Check(evaluator)||
      !m_cHidden1.Check(evaluator)||!m_cHidden2.Check(evaluator)||!m_cRecurrent.Check(evaluator))
     {
      ReturnFalse
     }

   m_bReady=evaluator.NumericOK();
   if(!OpenCL.Profile().Mark(4))
     {
      ReturnFalse
     }

   return(m_bReady);
  }
//+------------------------------------------------------------------+
#ifdef NN_ALPHAEVAL
//| Accumulate - Average valid rows within a trading mini-batch      |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Accumulate(bool first,bool finish,bool accept,bool &updated)
  {
   updated=false;
   if(first)
      m_iAccepted=0;
   if(accept&&!m_bReady)
     {
      ReturnFalse
     }
   m_bReady=false;
   if(accept)
      m_iAccepted++;

//--- Never carry a partial mini-batch into the next PPO pass.
#ifdef ALPHAGEN_TRADE_MINI_BATCH
   finish=finish||m_iAccepted>=ALPHAGEN_TRADE_MINI_BATCH;
#endif
   if(!m_iAccepted||(!accept&&!finish))
      return(true);
   if(!ClipTradeGradient(accept,finish))
     {
      ReturnFalse
     }
   if(!finish)
      return(true);
   if(AlphaEvalTrace)
      PrintFormat("AlphaEval PPO mean rows=%d",m_iAccepted);
   m_iAccepted=0;
   if(!ApplyAdam(true))
     {
      ReturnFalse
     }
   updated=true;
   return(true);
  }
//+------------------------------------------------------------------+
#endif
//| Apply - Preserve the single-example policy entry point           |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Apply(void)
  {
#ifdef NN_ALPHAEVAL
   bool updated=false;
   return(Accumulate(true,true,true,updated));
#else
   if(!m_bReady)
     {
      ReturnFalse
     }
   m_bReady=false;
   return(ApplyAdam(false));
#endif
  }
//+------------------------------------------------------------------+
//| ApplyAdam - Update all four parameter blocks together            |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::ApplyAdam(bool prepared)
  {
   return(m_cRecurrent.Apply(prepared)&&m_cInput.Apply(prepared)&&
          m_cHidden1.Apply(prepared)&&m_cHidden2.Apply(prepared));
  }
//+------------------------------------------------------------------+
//| Anchor - expose the incoming recurrent anchor.                   |
//+------------------------------------------------------------------+
CBufferFloat*CNeuronAlphaGenTradingPolicyOCL::Anchor(void)
  {
   return(m_cRecurrent.Anchor());
  }
//+------------------------------------------------------------------+
//| CommitAnchor - Commit the last encoded sequence anchor.          |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::CommitAnchor(void)
  {
   return(m_cRecurrent.CommitAnchor());
  }
//+------------------------------------------------------------------+
//| ResetAnchor - Reset the recurrent anchor for explicit warmup.    |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::ResetAnchor(void)
  {
   return(m_cRecurrent.ResetAnchor());
  }
//+------------------------------------------------------------------+
//| Save - Serialize the complete trainable policy state.            |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Save(const int handle)
  {
   return(SaveCommon(handle)&&m_cRecurrent.SaveState(handle)&&m_cInput.SaveState(handle)&&
           m_cHidden1.SaveState(handle)&&m_cHidden2.SaveState(handle)&&m_cHead.SaveState(handle));
  }
//+------------------------------------------------------------------+
//| Load - Restore and validate the complete trainable policy state. |
//+------------------------------------------------------------------+
bool CNeuronAlphaGenTradingPolicyOCL::Load(const int handle,COpenCLMy*context)
  {
   return(LoadCommon(handle,context)&&m_cRecurrent.LoadState(handle,context)&&
           m_cInput.LoadState(handle,context)&&m_cHidden1.LoadState(handle,context)&&
           m_cHidden2.LoadState(handle,context)&&m_cHead.LoadState(handle,context)&&
           m_cRecurrent.Geometry(1,TradeHidden(),(int)m_cConfig.At(AG_CFG_W))&&
           m_cInput.Geometry(TradeHidden()+AG_ACCOUNT,MLP())&&
           ((m_cHidden1.Geometry(MLP(),MLP())&&m_cHidden2.Geometry(MLP(),AG_ACTIONS*2+1))
#ifdef NN_ALPHAEVAL
             ||(m_cHidden1.Geometry(MLP(),4*MLP())&&m_cHidden2.Geometry(4*MLP(),AG_ACTIONS*2+1))
#endif
           )&&m_cHead.Geometry(AG_ACTIONS*2+1,0)&&
           Allocate(m_cSignalGradient,(int)m_cConfig.At(AG_CFG_W)));
  }

#endif
