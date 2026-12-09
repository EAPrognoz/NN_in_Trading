//+------------------------------------------------------------------+
//|                                   NeuroNet_AlphaQCMGenerator.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26115 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAQCM_GENERATOR_MQH
#define NEURONET_ALPHAQCM_GENERATOR_MQH

//+------------------------------------------------------------------+
//| CAlphaQCMGenerator - Own transient prefix and QCM workspace.     |
//+------------------------------------------------------------------+
class CAlphaQCMGenerator
  {
private:
   CAlphaQCMOpenCL *OpenCL;
   CBufferFloat m_packed;
   CBufferFloat m_work;
   CBufferFloat m_flags;
   CBufferFloat m_projection;
   CBufferFloat m_basis;
   CBufferFloat m_phi;
   int m_capacity;
   int m_length;
   int m_embed;
   int m_hidden;
   int m_frequencies;
   int m_points;
   int m_chunk;
   int m_steps;
   int m_status;
   uint m_lanes;
   uint m_gridLanes;
   float m_epsilon;
   float m_bonus;
   bool m_unknown;

public:
//+------------------------------------------------------------------+
//| CAlphaQCMGenerator - Initialize the object state                 |
//+------------------------------------------------------------------+
   CAlphaQCMGenerator():OpenCL(NULL),m_capacity(0),m_status(AG_TECHNICAL),m_unknown(false) {}
//+------------------------------------------------------------------+
//| Results - Return the results                                     |
//+------------------------------------------------------------------+
   CBufferFloat      *Results(void) { return(GetPointer(m_packed)); }
//+------------------------------------------------------------------+
//| Status - Return the status                                       |
//+------------------------------------------------------------------+
   int               Status(void) const { return(m_status); }
   bool Configure(COpenCLMy *context,const int candidates,const int length,const int embed,
                  const int hidden,const int points,const float epsilon,const float bonus,const int frequencies=0);
   bool Generate(const int config_buffer,const SAQCInferenceView &q,const SAQCInferenceView &iqn,
                 const ulong seed,const ulong first_candidate,const int count,const bool warmup);

private:
   bool Allocate(CBufferFloat &buffer,const long elements);
   bool Complete(const int kernel);
   bool Grid(const int weight);
  };

//+------------------------------------------------------------------+
//| Allocate - Allocate or reuse an OpenCL buffer                    |
//+------------------------------------------------------------------+
bool CAlphaQCMGenerator::Allocate(CBufferFloat &buffer,const long elements)
  {
   if(elements<=0||elements>INT_MAX||!OpenCL.CanAllocate((ulong)elements,sizeof(float))||
      !buffer.BufferInit((uint)elements,0.0f)||!buffer.BufferCreate(OpenCL))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Complete - Read the generator status                             |
//+------------------------------------------------------------------+
bool CAlphaQCMGenerator::Complete(const int kernel)
  {
   if(OpenCL.WaitAlphaGenKernel(kernel))
      return(true);
   if(OpenCL.ExecutionStatus(kernel)==CL_COMPLETE)
     {
      if(!IsStopped())
         return(true);
      ReturnFalse
     }
   m_unknown=true;
   m_status=AQCM_UPDATE_INCONSISTENT;
   ReturnFalseEx("OpenCL dispatch completion unknown; generator is closed")
  }

//+------------------------------------------------------------------+
//| Grid - Run grid features and cosine kernels                      |
//+------------------------------------------------------------------+
bool CAlphaQCMGenerator::Grid(const int weight)
  {
   const int kernel=def_k_AQCMGridFeatures;
   setBuffer(kernel,0,m_basis.GetIndex())
   setBuffer(kernel,1,weight)
   setBuffer(kernel,2,m_phi.GetIndex())
   setArgument(kernel,3,m_frequencies)
   uint offset[]={0,0};
   uint global[]={(uint)m_hidden*m_gridLanes,(uint)m_points};
   uint local[]={m_gridLanes,1};
   kernelExecuteLoc(kernel,offset,global,local)
   return(Complete(kernel));
  }

//+------------------------------------------------------------------+
//| Configure - Configure the generator and its buffers              |
//+------------------------------------------------------------------+
bool CAlphaQCMGenerator::Configure(COpenCLMy *context,const int candidates,const int length,const int embed,
                                   const int hidden,const int points,const float epsilon,const float bonus,const int frequencies)
  {
   m_status=AG_TECHNICAL;
   if(!context||m_capacity!=0||m_unknown||candidates<1||length<2||embed<1||hidden<1||
      points<4||frequencies<0||epsilon<0||epsilon>1||bonus<0||!MathIsValidNumber(epsilon)||!MathIsValidNumber(bonus))
     {
      ReturnFalse
     }

   OpenCL=(CAlphaQCMOpenCL *)context;
   m_lanes=OpenCL.GroupSize(def_k_AQCMGenerate,64,2);
   m_gridLanes=OpenCL.GroupSize(def_k_AQCMGridFeatures,64,2);
   m_frequencies=(frequencies==0?hidden:frequencies);
   const long basis=(long)points*m_frequencies;
   const long grid=(long)points*hidden;
   const long packed_stride=1+(long)length*(4+AG_VOCABULARY);
   m_status=AQCM_RESOURCE_UNSUPPORTED;
   if(m_lanes<2||m_gridLanes<2||grid>INT_MAX/2||basis>INT_MAX||packed_stride>INT_MAX||
      (long)hidden*m_gridLanes>UINT_MAX||packed_stride*candidates>INT_MAX)
     {
      ReturnFalse
     }
   const long work_stride=(long)15*hidden+embed+1+2*AG_VOCABULARY+
                          2*grid+3*((long)length+1)*AG_VOCABULARY;
   if(work_stride>INT_MAX)
     {
      ReturnFalse
     }
   // In addition to the two shared grids and coefficient row, keep every
   // packed episode until commit, and reuse one candidate chunk of scratch.
   PrintFormat("AlphaQCM generation workspace: FP32 packed=%I64d flags=%d basis=%I64d phi=%I64d projection=%d "
               "scratch_per_candidate=%I64d candidates=%d min_device_bytes=%I64d",
               packed_stride*candidates,candidates,basis,grid,points,work_stride,candidates,
               4*(packed_stride*candidates+candidates+basis+grid+points+work_stride));

   if(!Allocate(m_packed,packed_stride*candidates)||!Allocate(m_flags,candidates)||
      !Allocate(m_basis,basis)||!Allocate(m_phi,grid))
     {
      ReturnFalse
     }
   m_chunk=candidates;
   while(m_chunk>0)
     {
      if((long)m_chunk*m_lanes<=UINT_MAX&&Allocate(m_work,work_stride*m_chunk))
         break;
      m_chunk/=2;
     }
   if(m_chunk==0)
     {
      ReturnFalseEx("Minimum generation candidate scratch could not be allocated")
     }

   m_status=AQCM_NUMERIC_ERROR;
   if(!AlphaQCMProjection(m_projection,OpenCL,points,m_status))
     {
      ReturnFalse
     }

   m_status=AG_TECHNICAL;
   m_embed=embed;
   m_hidden=hidden;
   m_length=length;
   m_points=points;
   m_epsilon=epsilon;
   m_bonus=bonus;
   m_steps=(m_lanes>=32?4:2);

   const int kernel=def_k_AQCMGridCosines;
   setBuffer(kernel,0,m_basis.GetIndex())
   setArgument(kernel,1,points)
   setArgument(kernel,2,m_frequencies)
   uint offset[]={0,0};
   uint global[]={(uint)m_frequencies,(uint)points};
   kernelExecute(kernel,offset,global)
   if(!Complete(kernel))
     {
      ReturnFalse
     }
   m_capacity=candidates;
   m_status=AG_OK;
   PrintFormat("AlphaQCM generation launch: candidate_chunk=%d token_chunk=%d group=%u grid_group=%u "
               "device_bytes=%I64d",m_chunk,m_steps,m_lanes,m_gridLanes,
               4*(packed_stride*candidates+candidates+basis+grid+points+work_stride*m_chunk));
   return(true);
  }

//+------------------------------------------------------------------+
//| Generate - Generate candidate formulas on the device             |
//+------------------------------------------------------------------+
bool CAlphaQCMGenerator::Generate(const int config_buffer,const SAQCInferenceView &q,const SAQCInferenceView &iqn,
                                  const ulong seed,const ulong first_candidate,const int count,const bool warmup)
  {
   if(m_unknown)
     {
      ReturnFalse
     }
   m_status=AG_TECHNICAL;
   if(!OpenCL||m_capacity<1||count<1||count>m_capacity||config_buffer<0||
      (ulong)(count-1)>ULONG_MAX-first_candidate)
     {
      ReturnFalse
     }

   if(q.context!=OpenCL||iqn.context!=OpenCL||q.iqn||!iqn.iqn||
      CheckPointer(q.owner)==POINTER_INVALID||CheckPointer(iqn.owner)==POINTER_INVALID||
      q.length!=m_length||iqn.length!=m_length||
      q.matrices[0].width!=m_embed||iqn.matrices[0].width!=m_embed||
      q.matrices[0].rows!=AG_VOCABULARY||iqn.matrices[0].rows!=AG_VOCABULARY||
      q.matrices[2].width!=2*m_hidden+1||iqn.matrices[2].width!=2*m_hidden+1||
      iqn.matrices[3].width!=m_frequencies+1||
      !q.owner.ValidateInferenceView(q)||!iqn.owner.ValidateInferenceView(iqn))
     {
      ReturnFalseEx("AlphaQCM generator received an incompatible or stale inference view")
     }

   if(!warmup&&!Grid(iqn.matrices[3].buffer))
     {
      ReturnFalse
     }

   const int kernel=def_k_AQCMGenerate,uniform=(warmup?1:0);
   setBuffer(kernel,0,config_buffer)
   for(int i=0;i<5;i++)
     {
      setBuffer(kernel,i+1,q.matrices[i].buffer)
     }
   for(int i=0;i<3;i++)
     {
      setBuffer(kernel,i+6,iqn.matrices[i].buffer)
     }
   setBuffer(kernel,9,iqn.matrices[4].buffer)
   setBuffer(kernel,10,iqn.matrices[5].buffer)
   setBuffer(kernel,11,m_phi.GetIndex())
   setBuffer(kernel,12,m_projection.GetIndex())
   setBuffer(kernel,13,m_packed.GetIndex())
   setBuffer(kernel,14,m_work.GetIndex())
   setBuffer(kernel,15,m_flags.GetIndex())
   setArgument(kernel,16,seed)
   setArgument(kernel,17,first_candidate)
   setArgument(kernel,19,m_length)
   setArgument(kernel,20,m_embed)
   setArgument(kernel,21,m_hidden)
   setArgument(kernel,22,m_points)
   setArgument(kernel,23,uniform)
   setArgument(kernel,24,m_epsilon)
   setArgument(kernel,25,m_bonus)
   uint offset[]={0},local[]={m_lanes},global[]={0};
   for(int base=0;base<count;base+=m_chunk)
     {
      global[0]=(uint)MathMin(m_chunk,count-base)*m_lanes;
      setArgument(kernel,18,base)
      for(int begin=0;begin<m_length;begin+=m_steps)
        {
         const int end=(int)MathMin(m_length,begin+m_steps);
         setArgument(kernel,26,begin)
         setArgument(kernel,27,end)
         kernelExecuteLoc(kernel,offset,global,local)
         if(!Complete(kernel))
           {
            ReturnFalse
           }
        }
     }

   if(!m_flags.BufferRead())
     {
      ReturnFalse
     }
   for(int c=0;c<count;c++)
     {
      int report=(int)m_flags.At(c);
      if(report==0)
         continue;
      m_status=(report%4==2?AQCM_NUMERIC_ERROR:AG_TECHNICAL);
      ReturnFalseEx(StringFormat("candidate=%I64u token_position=%d reason=%s",first_candidate+(ulong)c,
                                 report/4,report%4==2?"nonfinite legal score":"invalid grammar, token or draw"))
     }
   m_status=AG_OK;
   return(true);
  }

#ifdef AQCM_ANALYTIC_PROFILE

//+------------------------------------------------------------------+
//| CAlphaQCMProfileGenerator - Generate profile formulas on GPU     |
//+------------------------------------------------------------------+
class CAlphaQCMProfileGenerator
  {
private:
   CAlphaQCMOpenCL *OpenCL;
   CBufferFloat     m_grammar;
   CBufferFloat     m_packed;
   CBufferFloat     m_work;
   CBufferFloat     m_flags;
   CBufferFloat     m_projection;
   CBufferFloat     m_basis;
   CBufferFloat     m_phi;
   int              m_capacity;
   int              m_length;
   int              m_embed;
   int              m_hidden;
   int              m_frequencies;
   int              m_points;
   int              m_actions;
   int              m_channels;
   int              m_window;
   int              m_binary;
   int              m_chunk;
   int              m_steps;
   int              m_status;
   uint             m_lanes;
   uint             m_gridLanes;
   float            m_epsilon;
   float            m_bonus;
   float            m_positionScale;
   bool             m_unknown;
   bool             m_generated;

public:
                     CAlphaQCMProfileGenerator(void):OpenCL(NULL),m_capacity(0),m_status(AG_TECHNICAL),
                                                     m_unknown(false),m_generated(false) {}
   static bool       Register(CAlphaQCMOpenCL *context);
   bool              Configure(CAlphaQCMOpenCL *context,const int candidates,const int length,const int window,
                               const int &arity[],const int &lookback[],const int embed,const int hidden,
                               const int points,const float epsilon,const float bonus,const int frequencies,
                               const float position_scale);
   bool              Generate(const SAQCInferenceView &q,const SAQCInferenceView &iqn,const ulong seed,
                              const ulong first_candidate,const int count,const bool warmup);
   CBufferFloat     *Results(void) { return(m_generated?GetPointer(m_packed):NULL); }
   int               Status(void) const { return(m_status); }

private:
   bool              Allocate(CBufferFloat &buffer,const long elements);
   bool              Complete(const int kernel);
   bool              Grid(const int weights);
   bool              CompatibleView(const SAQCInferenceView &view,const bool iqn);
  };

//+------------------------------------------------------------------+
//| Register - Add the profile generator to the selective runtime    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Register(CAlphaQCMOpenCL *context)
  {
   if(!context||!context.Require(def_k_AQCMProfileGenerate,"AQCMProfileGenerate")||
      !context.Require(def_k_AQCMGridFeatures,"AQCMGridFeatures")||
      !context.Require(def_k_AQCMGridCosines,"AQCMGridCosines"))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Allocate - Reserve a checked device span                         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Allocate(CBufferFloat &buffer,const long elements)
  {
   if(elements<1||elements>INT_MAX/(int)sizeof(float)||
      !OpenCL.CanAllocate((ulong)elements,sizeof(float))||
      !buffer.BufferInit((uint)elements,0.0f)||!buffer.BufferCreate(OpenCL))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Complete - Confirm a dispatch before reusing its buffers         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Complete(const int kernel)
  {
   if(OpenCL.WaitAlphaGenKernel(kernel))
      return(true);
   if(OpenCL.ExecutionStatus(kernel)==CL_COMPLETE)
     {
      if(!IsStopped())
         return(true);
      ReturnFalse
     }
   m_unknown=true;
   m_status=AQCM_UPDATE_INCONSISTENT;
   ReturnFalseEx("OpenCL dispatch completion unknown; the profile generator is closed")
  }

//+------------------------------------------------------------------+
//| Grid - Evaluate the frozen IQN fraction embedding                |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Grid(const int weights)
  {
   const int kernel=def_k_AQCMGridFeatures;
   setBuffer(kernel,0,m_basis.GetIndex())
   setBuffer(kernel,1,weights)
   setBuffer(kernel,2,m_phi.GetIndex())
   setArgument(kernel,3,m_frequencies)
   uint offset[]={0,0};
   uint global[]={(uint)m_hidden*m_gridLanes,(uint)m_points};
   uint local[]={m_gridLanes,1};
   kernelExecuteLoc(kernel,offset,global,local)
   return(Complete(kernel));
  }

//+------------------------------------------------------------------+
//| Configure - Check the profile grammar and reserve GPU scratch    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Configure(CAlphaQCMOpenCL *context,const int candidates,
                                          const int length,const int window,const int &arity[],
                                          const int &lookback[],const int embed,const int hidden,
                                          const int points,const float epsilon,const float bonus,
                                          const int frequencies,const float position_scale)
  {
   m_status=AG_TECHNICAL;
   const int actions=ArraySize(arity);
   if(!context||m_capacity!=0||m_unknown||candidates<1||length<2||length>64||
      window<1||actions<=AG_OPEN||actions>64||ArraySize(lookback)!=actions||
      embed<2||hidden<1||points<4||frequencies<1||
      !MathIsValidNumber(epsilon)||epsilon<0.0f||epsilon>1.0f||
      !MathIsValidNumber(bonus)||bonus<0.0f||!MathIsValidNumber(position_scale)||position_scale<=0.0f)
     {
      ReturnFalseEx("Invalid AlphaQCM profile generator geometry")
     }

   float grammar[];
   if(ArrayResize(grammar,2*actions)!=2*actions)
     {
      m_status=AQCM_RESOURCE_UNSUPPORTED;
      ReturnFalseEx("Cannot allocate the AlphaQCM profile grammar")
     }
   int channels=0;
   int binary=0;
   bool operators=false;
   for(int action=0;action<actions;++action)
     {
      const int inputs=arity[action];
      const int lag=lookback[action];
      if(inputs<0||inputs>2||lag<0||lag>1||(lag!=0&&inputs!=1)||
         (action<AG_OPEN&&(inputs!=0||lag!=0))||(operators&&inputs==0))
        {
         ReturnFalseEx(StringFormat("Invalid arity or lookback for profile action %d",action))
        }
      if(action>=AG_OPEN)
        {
         if(inputs==0)
            channels++;
         else
            operators=true;
         if(inputs==2)
            binary=1;
        }
      grammar[action]=(float)inputs;
      grammar[actions+action]=(float)lag;
     }
   if(channels==0)
     {
      ReturnFalseEx("The AlphaQCM profile grammar has no input channel")
     }

   OpenCL=context;
   m_status=AQCM_RESOURCE_UNSUPPORTED;
   const uint maximum=actions>32||hidden>=64?64:32;
   m_lanes=OpenCL.GroupSize(def_k_AQCMProfileGenerate,maximum,2);
   m_gridLanes=OpenCL.GroupSize(def_k_AQCMGridFeatures,maximum,2);
   const long basis=(long)points*frequencies;
   const long grid=(long)points*hidden;
   const long packed_stride=1+(long)length*(4+actions);
   const long work_stride=15L*hidden+embed+1+2L*actions+2L*grid+1+length;
   if(m_lanes<2||m_gridLanes<2||basis>INT_MAX||grid>INT_MAX/2||
      work_stride>INT_MAX/(int)sizeof(float)||(long)hidden*m_gridLanes>UINT_MAX||
      packed_stride*candidates>INT_MAX/(int)sizeof(float)||
      !m_grammar.AssignArray(grammar)||!m_grammar.BufferCreate(OpenCL)||
      !Allocate(m_packed,packed_stride*candidates)||!Allocate(m_flags,candidates)||
      !Allocate(m_basis,basis)||!Allocate(m_phi,grid))
     {
      ReturnFalseEx("AlphaQCM profile generator does not fit the OpenCL limits")
     }

   m_chunk=candidates;
   while(m_chunk>0)
     {
      if((long)m_chunk*m_lanes<=UINT_MAX&&Allocate(m_work,work_stride*m_chunk))
         break;
      m_chunk/=2;
     }
   if(m_chunk==0)
     {
      ReturnFalseEx("Scratch for one AlphaQCM profile candidate could not be allocated")
     }

   m_status=AQCM_NUMERIC_ERROR;
   if(!AlphaQCMProjection(m_projection,OpenCL,points,m_status))
     {
      ReturnFalse
     }

   m_status=AQCM_OPENCL_ERROR;
   const int kernel=def_k_AQCMGridCosines;
   setBuffer(kernel,0,m_basis.GetIndex())
   setArgument(kernel,1,points)
   setArgument(kernel,2,frequencies)
   uint offset[]={0,0};
   uint global[]={(uint)frequencies,(uint)points};
   kernelExecute(kernel,offset,global)
   if(!Complete(kernel))
     {
      ReturnFalse
     }

   m_capacity=candidates;
   m_length=length;
   m_embed=embed;
   m_hidden=hidden;
   m_frequencies=frequencies;
   m_points=points;
   m_actions=actions;
   m_channels=channels;
   m_window=window;
   m_binary=binary;
   m_steps=(m_lanes>=32?4:2);
   m_epsilon=epsilon;
   m_bonus=bonus;
   m_positionScale=position_scale;
   m_status=AG_OK;
   PrintFormat("AlphaQCM profile generation: actions=%d length=%d embed=%d hidden=%d points=%d frequencies=%d "
               "candidate_chunk=%d token_chunk=%d group=%u grid_group=%u device_bytes=%I64d",
               actions,length,embed,hidden,points,frequencies,m_chunk,m_steps,m_lanes,m_gridLanes,
               4L*(2L*actions+packed_stride*candidates+candidates+basis+grid+points+work_stride*m_chunk));
   return(true);
  }

//+------------------------------------------------------------------+
//| CompatibleView - Validate dynamic native inference geometry      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::CompatibleView(const SAQCInferenceView &view,const bool iqn)
  {
   const int out=iqn?5:4;
   if(view.context!=OpenCL||view.iqn!=iqn||view.length!=m_length||view.matrix_count!=out+1||
      CheckPointer(view.owner)==POINTER_INVALID||!view.owner.ValidateInferenceView(view)||
      view.matrices[0].width!=m_embed||view.matrices[0].rows!=m_actions||
      view.matrices[1].width!=m_embed+m_hidden+1||view.matrices[1].rows!=4*m_hidden||
      view.matrices[2].width!=2*m_hidden+1||view.matrices[2].rows!=4*m_hidden||
      (iqn&&(view.matrices[3].width!=m_frequencies+1||view.matrices[3].rows!=m_hidden))||
      view.matrices[out-1].width!=m_hidden+1||view.matrices[out-1].rows!=m_hidden||
      view.matrices[out].width!=m_hidden+1||view.matrices[out].rows!=m_actions)
     {
      ReturnFalseEx("AlphaQCM profile received a stale or incompatible inference view")
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Generate - Produce packed replay episodes from fixed weights     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileGenerator::Generate(const SAQCInferenceView &q,const SAQCInferenceView &iqn,
                                         const ulong seed,const ulong first_candidate,const int count,
                                         const bool warmup)
  {
   m_generated=false;
   if(m_unknown)
     {
      ReturnFalse
     }
   m_status=AG_TECHNICAL;
   if(!OpenCL||count<1||count>m_capacity||(ulong)(count-1)>ULONG_MAX-first_candidate||
      !CompatibleView(q,false)||!CompatibleView(iqn,true))
     {
      ReturnFalse
     }

   m_status=AQCM_OPENCL_ERROR;
   if(!warmup&&!Grid(iqn.matrices[3].buffer))
     {
      ReturnFalse
     }

   const int kernel=def_k_AQCMProfileGenerate;
   const int uniform=warmup?1:0;
   setBuffer(kernel,0,m_grammar.GetIndex())
   for(int i=0;i<5;++i)
     {
      setBuffer(kernel,i+1,q.matrices[i].buffer)
     }
   for(int i=0;i<3;++i)
     {
      setBuffer(kernel,i+6,iqn.matrices[i].buffer)
     }
   setBuffer(kernel,9,iqn.matrices[4].buffer)
   setBuffer(kernel,10,iqn.matrices[5].buffer)
   setBuffer(kernel,11,m_phi.GetIndex())
   setBuffer(kernel,12,m_projection.GetIndex())
   setBuffer(kernel,13,m_packed.GetIndex())
   setBuffer(kernel,14,m_work.GetIndex())
   setBuffer(kernel,15,m_flags.GetIndex())
   setArgument(kernel,16,seed)
   setArgument(kernel,17,first_candidate)
   setArgument(kernel,19,m_length)
   setArgument(kernel,20,m_embed)
   setArgument(kernel,21,m_hidden)
   setArgument(kernel,22,m_points)
   setArgument(kernel,23,uniform)
   setArgument(kernel,24,m_epsilon)
   setArgument(kernel,25,m_bonus)
   setArgument(kernel,28,m_actions)
   setArgument(kernel,29,m_channels)
   setArgument(kernel,30,m_window)
   setArgument(kernel,31,m_binary)
   setArgument(kernel,32,m_positionScale)
   uint offset[]={0};
   uint local[]={m_lanes};
   uint global[]={0};
   for(int base=0;base<count;base+=m_chunk)
     {
      global[0]=(uint)MathMin(m_chunk,count-base)*m_lanes;
      setArgument(kernel,18,base)
      for(int begin=0;begin<m_length;begin+=m_steps)
        {
         const int end=(int)MathMin(m_length,begin+m_steps);
         setArgument(kernel,26,begin)
         setArgument(kernel,27,end)
         kernelExecuteLoc(kernel,offset,global,local)
         if(!Complete(kernel))
           {
            ReturnFalse
           }
        }
     }

   if(!m_flags.BufferRead())
     {
      ReturnFalse
     }
   for(int row=0;row<count;++row)
     {
      const int report=(int)m_flags.At(row);
      if(report==0)
         continue;
      const bool numeric=report%4==2;
      m_status=numeric?AQCM_NUMERIC_ERROR:AG_TECHNICAL;
      ReturnFalseEx(StringFormat("AlphaQCM profile candidate=%I64u position=%d: %s",
                                 first_candidate+(ulong)row,report/4,numeric?"nonfinite score":"invalid token or draw"))
     }

   m_generated=true;
   m_status=AG_OK;
   return(true);
  }

#define AQCM_PROFILE_VOCABULARY 64
#define AQCM_PROFILE_MAX_TOKENS 64
#define AQCM_PROFILE_POOL_MAGIC 0x41515046
#define AQCM_PROFILE_POOL_VERSION 1

//+------------------------------------------------------------------+
//| ENUM_AQCM_PROFILE_OPERATOR - Scalar formula operations           |
//+------------------------------------------------------------------+
enum ENUM_AQCM_PROFILE_OPERATOR
  {
   AQCM_PROFILE_ADD,
   AQCM_PROFILE_SUB,
   AQCM_PROFILE_MUL,
   AQCM_PROFILE_DIV,
   AQCM_PROFILE_ABS,
   AQCM_PROFILE_NEG,
   AQCM_PROFILE_DELTA,
   AQCM_PROFILE_LOG,
   AQCM_PROFILE_SQRT,
   AQCM_PROFILE_OPERATOR_COUNT
  };

//+------------------------------------------------------------------+
//| ENUM_AQCM_PROFILE_SCORE - Candidate ranking objective            |
//+------------------------------------------------------------------+
enum ENUM_AQCM_PROFILE_SCORE
  {
   AQCM_PROFILE_PEARSON,
   AQCM_PROFILE_COVARIANCE
  };

//+------------------------------------------------------------------+
//| AQCProfileFormula - Fitted formula and its normalized column     |
//+------------------------------------------------------------------+
struct AQCProfileFormula
  {
   int    length;
   int    tokens[AQCM_PROFILE_MAX_TOKENS];
   double score;
   double mean;
   double inverse_sd;
   double weight;
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileEpisodes - Provide candidates and consume scores |
//+------------------------------------------------------------------+
class CAlphaQCMProfileEpisodes
  {
public:
   virtual bool Next(const int attempt,float &episode[])=0;
   virtual bool Commit(const float reward)=0;
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileSearch - Deterministic profile formula pool      |
//+------------------------------------------------------------------+
class CAlphaQCMProfileSearch
  {
private:
   int               m_channels;
   int               m_window;
   int               m_max_tokens;
   int               m_budget;
   int               m_pool_size;
   int               m_horizon;
   int               m_score_kind;
   int               m_actions;
   int               m_attempts;
   ulong             m_seed;
   bool              m_has_binary;
   double            m_intercept;
   int               m_operators[AQCM_PROFILE_VOCABULARY];
   int               m_arity[AQCM_PROFILE_VOCABULARY];
   int               m_history[AQCM_PROFILE_VOCABULARY];
   AQCProfileFormula m_formulas[];

public:
//+------------------------------------------------------------------+
//| CAlphaQCMProfileSearch - Start without a profile                 |
//+------------------------------------------------------------------+
   CAlphaQCMProfileSearch(void):m_channels(0),m_window(0),m_max_tokens(0),m_budget(0),m_pool_size(0),
                               m_horizon(0),m_score_kind(0),m_actions(0),m_attempts(0),m_seed(0),
                               m_has_binary(false),m_intercept(0.0) {}
   bool Configure(const ENUM_AQCM_PROFILE_OPERATOR &ops[],const int channels,const int window,
                  const int max_tokens,const int budget,const int pool_size,const int horizon,
                  const ulong seed,const int score_kind=AQCM_PROFILE_PEARSON);
   bool Select(const float &data[],const float &labels[],const bool &label_valid[],
               CAlphaQCMProfileEpisodes *episodes=NULL);
   bool Grammar(int &arity[],int &lookback[]) const;
   bool Episode(const int attempt,float &payload[]) const;
   bool Apply(const float &window_data[],float &features[]) const;
   bool Apply(const float &window_data[],float &features[],bool &valid[]) const;
   bool Forecast(const float &features[],double &value) const;
   bool Save(const int file) const;
   bool Load(const int file);
//+------------------------------------------------------------------+
//| Count - Return the number of selected formulas                   |
//+------------------------------------------------------------------+
   int Count(void) const { return(ArraySize(m_formulas)); }
//+------------------------------------------------------------------+
//| Attempts - Return the number of candidate attempts               |
//+------------------------------------------------------------------+
   int Attempts(void) const { return(m_attempts); }

private:
   ulong RandomWord(const int attempt,const int position) const;
   int ResultHistory(const int token,const int depth,const int &history[]) const;
   ulong Legal(const int position,const int depth,const int &history[]) const;
   void Advance(const int token,int &depth,int &history[]) const;
   void Generate(const int attempt,AQCProfileFormula &formula) const;
   bool DecodeEpisode(const float &episode[],AQCProfileFormula &formula) const;
   bool ValidFormula(const AQCProfileFormula &formula) const;
   bool SameFormula(const AQCProfileFormula &left,const AQCProfileFormula &right) const;
   double Calculate(const int op,const double left,const double right) const;
   int Evaluate(const AQCProfileFormula &formula,const float &data[],const int stride,
                const int rows,double &work[]) const;
   bool FitColumn(AQCProfileFormula &formula,const float &labels[],const bool &label_valid[],
                  const int rows,const double &work[],const int offset) const;
   bool FitWeights(AQCProfileFormula &selected[],const int count,const float &data[],
                   const float &labels[],const bool &label_valid[],const int stride,
                   const int rows,double &work[],double &intercept) const;
   bool Publish(const AQCProfileFormula &formulas[],const int count,const int attempts,const double intercept);
  };

//+------------------------------------------------------------------+
//| Configure - Compile the ordered scalar grammar                   |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Configure(const ENUM_AQCM_PROFILE_OPERATOR &ops[],const int channels,
                                      const int window,const int max_tokens,const int budget,
                                      const int pool_size,const int horizon,const ulong seed,
                                      const int score_kind)
  {
   const int count=ArraySize(ops);
   const long actions=3L+channels+count;
   if(actions>AQCM_PROFILE_VOCABULARY)
     {
      ReturnFalseEx(StringFormat("formula vocabulary %I64d exceeds AlphaQCM maximum %d",
                                 actions,AQCM_PROFILE_VOCABULARY));
     }
   if(channels<1||window<1||window>INT_MAX/channels||max_tokens<2||
      max_tokens>AQCM_PROFILE_MAX_TOKENS||window>INT_MAX/max_tokens||budget<1||
      pool_size<1||horizon<1||horizon>INT_MAX-window-2||
      (score_kind!=AQCM_PROFILE_PEARSON&&score_kind!=AQCM_PROFILE_COVARIANCE))
     {
      ReturnFalseEx("invalid AlphaQCM formula search geometry or score");
     }

   bool seen[AQCM_PROFILE_OPERATOR_COUNT];
   ArrayInitialize(seen,false);
   for(int i=0;i<count;++i)
     {
      const int op=(int)ops[i];
      if(op<0||op>=AQCM_PROFILE_OPERATOR_COUNT||seen[op])
        {
         ReturnFalseEx(StringFormat("invalid or duplicate AlphaQCM operator at index %d",i));
        }
      seen[op]=true;
     }

   m_channels=channels;
   m_window=window;
   m_max_tokens=max_tokens;
   m_budget=budget;
   m_pool_size=pool_size;
   m_horizon=horizon;
   m_seed=seed;
   m_score_kind=score_kind;
   m_actions=(int)actions;
   m_attempts=0;
   m_has_binary=false;
   m_intercept=0.0;
   ArrayInitialize(m_operators,-1);
   ArrayInitialize(m_arity,0);
   ArrayInitialize(m_history,0);
   for(int i=0;i<count;++i)
     {
      const int token=AG_OPEN+channels+i;
      const int op=(int)ops[i];
      m_operators[token]=op;
      m_arity[token]=(op<=AQCM_PROFILE_DIV)?2:1;
      m_history[token]=(op==AQCM_PROFILE_DELTA)?1:0;
      m_has_binary=m_has_binary||m_arity[token]==2;
     }
   ArrayFree(m_formulas);
   return(true);
  }

//+------------------------------------------------------------------+
//| Grammar - Share the exact token layout with the GPU generator    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Grammar(int &arity[],int &lookback[]) const
  {
   if(m_actions<AG_OPEN+1||
      ArrayResize(arity,m_actions)!=m_actions||ArrayResize(lookback,m_actions)!=m_actions||
      ArrayCopy(arity,m_arity,0,0,m_actions)!=m_actions||
      ArrayCopy(lookback,m_history,0,0,m_actions)!=m_actions)
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| DecodeEpisode - Verify the GPU masks before scoring or Replay    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::DecodeEpisode(const float &episode[],AQCProfileFormula &formula) const
  {
   const int stride=4+m_actions;
   if(ArraySize(episode)!=1+m_max_tokens*stride||!MathIsValidNumber(episode[0])||
      episode[0]<2||episode[0]>m_max_tokens||episode[0]!=MathFloor(episode[0]))
     {
      ReturnFalse
     }
   formula.length=(int)episode[0];
   int history[AQCM_PROFILE_MAX_TOKENS];
   int depth=0;
   for(int i=0;i<formula.length;++i)
     {
      const int offset=1+i*stride;
      const ulong legal=Legal(i,depth,history);
      const float action=episode[offset];
      if(!MathIsValidNumber(action)||action<AG_STOP||action>=m_actions||action!=MathFloor(action))
        {
         ReturnFalse
        }
      const int token=(int)action;
      if((token==AG_STOP)!=(i==formula.length-1)||(legal&((ulong)1<<token))==0)
        {
         ReturnFalse
        }
      for(int a=0;a<m_actions;++a)
         if(episode[offset+4+a]!=(float)((legal>>a)&1))
           {
            ReturnFalseEx(StringFormat("GPU grammar mask mismatch at step %d token %d",i,a))
           }
      formula.tokens[i]=token;
      if(token!=AG_STOP)
         Advance(token,depth,history);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| RandomWord - Derive a draw from the seed and logical position    |
//+------------------------------------------------------------------+
ulong CAlphaQCMProfileSearch::RandomWord(const int attempt,const int position) const
  {
   const ulong gamma=0x9e3779b97f4a7c15;
   ulong word=m_seed+gamma*(1+(ulong)attempt*AQCM_PROFILE_MAX_TOKENS+(ulong)position);
   word=(word^(word>>30))*(ulong)0xbf58476d1ce4e5b9;
   word=(word^(word>>27))*(ulong)0x94d049bb133111eb;
   return(word^(word>>31));
  }

//+------------------------------------------------------------------+
//| ResultHistory - Determine the required lookback of a token       |
//+------------------------------------------------------------------+
int CAlphaQCMProfileSearch::ResultHistory(const int token,const int depth,const int &history[]) const
  {
   const int arity=m_arity[token];
   if(arity>depth)
      return(-1);
   if(arity==0)
      return(0);
   if(arity==1)
      return(history[depth-1]+m_history[token]);
   return((int)MathMax(history[depth-2],history[depth-1]));
  }

//+------------------------------------------------------------------+
//| Legal - Encode valid next actions in the shared token order      |
//+------------------------------------------------------------------+
ulong CAlphaQCMProfileSearch::Legal(const int position,const int depth,const int &history[]) const
  {
   ulong legal=(depth==1)?((ulong)1<<AG_STOP):0;
   const int room=m_max_tokens-position-1;
   for(int token=AG_OPEN;token<m_actions;++token)
     {
      const int lag=ResultHistory(token,depth,history);
      const int next_depth=depth+1-m_arity[token];
      if(lag<0||lag>=m_window||next_depth>room||(!m_has_binary&&next_depth>1))
         continue;
      legal|=(ulong)1<<token;
     }
   return(legal);
  }

//+------------------------------------------------------------------+
//| Advance - Update the grammar stack after an admitted token       |
//+------------------------------------------------------------------+
void CAlphaQCMProfileSearch::Advance(const int token,int &depth,int &history[]) const
  {
   const int lag=ResultHistory(token,depth,history);
   depth=depth+1-m_arity[token];
   history[depth-1]=lag;
  }

//+------------------------------------------------------------------+
//| Generate - Search legal reverse Polish expressions               |
//+------------------------------------------------------------------+
void CAlphaQCMProfileSearch::Generate(const int attempt,AQCProfileFormula &formula) const
  {
   int history[AQCM_PROFILE_MAX_TOKENS];
   int depth=0;
   const int first_channel=(int)(RandomWord(0,0)%(ulong)m_channels);
   for(int position=0;position<m_max_tokens;++position)
     {
      const ulong legal=Legal(position,depth,history);
      int choices[AQCM_PROFILE_VOCABULARY];
      int count=0;
      for(int token=AG_STOP;token<m_actions;++token)
         if((legal&((ulong)1<<token))!=0)
            choices[count++]=token;

      int chosen=choices[(int)(RandomWord(attempt,position)%(ulong)count)];
      if(attempt<m_channels)
         chosen=(position==0)?AG_OPEN+(first_channel+attempt)%m_channels:AG_STOP;
      formula.tokens[position]=chosen;
      if(chosen==AG_STOP)
        {
         formula.length=position+1;
         return;
        }
      Advance(chosen,depth,history);
     }
  }

//+------------------------------------------------------------------+
//| Episode - Export the ordered decisions to AlphaQCM Replay        |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Episode(const int attempt,float &payload[]) const
  {
   if(m_channels<1||attempt<0||attempt>=m_budget)
     {
      ReturnFalseEx("invalid AlphaQCM formula attempt index");
     }
   const int stride=4+m_actions;
   const int width=1+m_max_tokens*stride;
   if(ArrayResize(payload,width)!=width)
     {
      ReturnFalseEx("cannot allocate AlphaQCM Replay episode payload");
     }
   ArrayInitialize(payload,0.0f);

   AQCProfileFormula formula={};
   Generate(attempt,formula);
   payload[0]=(float)formula.length;
   int history[AQCM_PROFILE_MAX_TOKENS];
   int depth=0;
   for(int i=0;i<formula.length;++i)
     {
      const int token=formula.tokens[i];
      const int offset=1+i*stride;
      const ulong legal=Legal(i,depth,history);
      payload[offset]=(float)token;
      for(int action=AG_STOP;action<m_actions;++action)
         payload[offset+4+action]=(float)((legal>>action)&1);
      if(token!=AG_STOP)
         Advance(token,depth,history);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| ValidFormula - Check a restored formula against generation rules |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::ValidFormula(const AQCProfileFormula &formula) const
  {
   if(formula.length<2||formula.length>m_max_tokens)
      return(false);
   int history[AQCM_PROFILE_MAX_TOKENS];
   int depth=0;
   for(int i=0;i<formula.length;++i)
     {
      const int token=formula.tokens[i];
      if(token<AG_STOP||token>=m_actions||(token==AG_STOP)!=(i==formula.length-1)||
         (Legal(i,depth,history)&((ulong)1<<token))==0)
         return(false);
      if(token!=AG_STOP)
         Advance(token,depth,history);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| SameFormula - Compare the ordered tokens in two candidates       |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::SameFormula(const AQCProfileFormula &left,const AQCProfileFormula &right) const
  {
   if(left.length!=right.length)
      return(false);
   for(int i=0;i<left.length;++i)
      if(left.tokens[i]!=right.tokens[i])
         return(false);
   return(true);
  }

//+------------------------------------------------------------------+
//| Calculate - Evaluate a scalar operation within its domain        |
//+------------------------------------------------------------------+
double CAlphaQCMProfileSearch::Calculate(const int op,const double left,const double right) const
  {
   if(left==EMPTY_VALUE||right==EMPTY_VALUE)
      return(EMPTY_VALUE);
   double value=0.0;
   switch(op)
     {
      case AQCM_PROFILE_ADD:   value=left+right; break;
      case AQCM_PROFILE_SUB:   value=left-right; break;
      case AQCM_PROFILE_MUL:   value=left*right; break;
      case AQCM_PROFILE_DIV:   value=(right!=0.0)?left/right:EMPTY_VALUE; break;
      case AQCM_PROFILE_ABS:   value=MathAbs(left); break;
      case AQCM_PROFILE_NEG:   value=-left; break;
      case AQCM_PROFILE_DELTA: value=left-right; break;
      case AQCM_PROFILE_LOG:   value=(left>0.0)?MathLog(left):EMPTY_VALUE; break;
      case AQCM_PROFILE_SQRT:  value=(left>=0.0)?MathSqrt(left):EMPTY_VALUE; break;
      default:                return(EMPTY_VALUE);
     }
   return(MathIsValidNumber(value)&&MathAbs(value)<=FLT_MAX?value:EMPTY_VALUE);
  }

//+------------------------------------------------------------------+
//| Evaluate - Produce the causal formula series in token workspace  |
//+------------------------------------------------------------------+
int CAlphaQCMProfileSearch::Evaluate(const AQCProfileFormula &formula,const float &data[],
                                     const int stride,const int rows,double &work[]) const
  {
   int stack[AQCM_PROFILE_MAX_TOKENS];
   int depth=0;
   for(int i=0;i<formula.length-1;++i)
     {
      const int token=formula.tokens[i];
      const int offset=i*rows;
      const int arity=m_arity[token];
      if(arity==0)
        {
         const int source=(token-AG_OPEN)*stride;
         for(int row=0;row<rows;++row)
           {
            const float value=data[source+row];
            work[offset+row]=MathIsValidNumber(value)?(double)value:EMPTY_VALUE;
           }
        }
      else
        {
         const int left=stack[depth-arity];
         const int right=stack[depth-1];
         const int op=m_operators[token];
         const int lag=m_history[token];
         for(int row=0;row<rows;++row)
           {
            const double other=(arity==2)?work[right+row]:
                               (lag==0?0.0:(row>=lag?work[left+row-lag]:EMPTY_VALUE));
            work[offset+row]=Calculate(op,work[left+row],other);
           }
        }
      depth-=arity;
      stack[depth++]=offset;
     }
   return(stack[0]);
  }

//+------------------------------------------------------------------+
//| FitColumn - Score and normalize using eligible label rows only   |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::FitColumn(AQCProfileFormula &formula,const float &labels[],
                                       const bool &label_valid[],const int rows,
                                       const double &work[],const int offset) const
  {
   int count=0;
   double mean_x=0.0;
   double mean_y=0.0;
   double sum_xx=0.0;
   double sum_yy=0.0;
   double sum_xy=0.0;
   for(int row=0;row<rows;++row)
     {
      const double x=work[offset+row];
      if(!label_valid[row]||x==EMPTY_VALUE)
         continue;
      const double y=labels[row];
      ++count;
      const double dx=x-mean_x;
      const double dy=y-mean_y;
      mean_x+=dx/count;
      mean_y+=dy/count;
      sum_xx+=dx*(x-mean_x);
      sum_yy+=dy*(y-mean_y);
      sum_xy+=dx*(y-mean_y);
     }
   if(count<3||sum_xx<=0.0||sum_yy<=0.0)
      return(false);

   formula.score=(m_score_kind==AQCM_PROFILE_PEARSON)?
                 MathMin(1.0,MathAbs(sum_xy)/MathSqrt(sum_xx)/MathSqrt(sum_yy)):
                 MathAbs(sum_xy)/count;
   formula.mean=mean_x;
   formula.inverse_sd=1.0/MathSqrt(sum_xx/count);
   return(MathIsValidNumber(formula.score)&&MathIsValidNumber(formula.inverse_sd));
  }

//+------------------------------------------------------------------+
//| FitWeights - Fit a ridge forecast on the same normalized columns |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::FitWeights(AQCProfileFormula &selected[],const int count,const float &data[],
                                        const float &labels[],const bool &label_valid[],const int stride,
                                        const int rows,double &work[],double &intercept) const
  {
   int observations=0;
   intercept=0.0;
   for(int row=0;row<rows;++row)
      if(label_valid[row])
         intercept+=(labels[row]-intercept)/++observations;
   if(count==0)
      return(true);
   if((long)count*rows>INT_MAX||(long)count*count>INT_MAX)
     {
      ReturnFalseEx("AlphaQCM formula pool fit exceeds the supported workspace");
     }

   double columns[];
   double gram[];
   double rhs[];
   if(ArrayResize(columns,count*rows)!=count*rows||
      ArrayResize(gram,count*count)!=count*count||ArrayResize(rhs,count)!=count)
     {
      ReturnFalseEx("cannot allocate AlphaQCM formula pool fit workspace");
     }
   ArrayInitialize(gram,0.0);
   ArrayInitialize(rhs,0.0);

   for(int i=0;i<count;++i)
     {
      const int offset=Evaluate(selected[i],data,stride,rows,work);
      const int column=i*rows;
      for(int row=0;row<rows;++row)
        {
         const double x=work[offset+row];
         const double normalized=(label_valid[row]&&x!=EMPTY_VALUE)?
                                 (x-selected[i].mean)*selected[i].inverse_sd:0.0;
         columns[column+row]=normalized;
         if(label_valid[row])
            rhs[i]+=normalized*(labels[row]-intercept);
        }
      for(int j=0;j<=i;++j)
         for(int row=0;row<rows;++row)
            gram[i*count+j]+=columns[column+row]*columns[j*rows+row];
      gram[i*count+i]+=observations*1e-6;
     }

//--- In-place Cholesky and forward solve for the centered target.
   for(int i=0;i<count;++i)
     {
      const int offset=i*count;
      for(int j=0;j<=i;++j)
        {
         double value=gram[offset+j];
         for(int k=0;k<j;++k)
            value-=gram[offset+k]*gram[j*count+k];
         if(i==j)
           {
            if(!MathIsValidNumber(value)||value<=0.0)
              {
               ReturnFalseEx("invalid AlphaQCM formula pool factorization");
              }
            gram[offset+i]=MathSqrt(value);
           }
         else
            gram[offset+j]=value/gram[j*count+j];
        }
      for(int j=0;j<i;++j)
         rhs[i]-=gram[offset+j]*rhs[j];
      rhs[i]/=gram[offset+i];
     }

//--- Back substitution retains the same ordering as the pool columns.
   for(int i=count-1;i>=0;--i)
     {
      double value=rhs[i];
      for(int j=i+1;j<count;++j)
         value-=gram[j*count+i]*selected[j].weight;
      selected[i].weight=value/gram[i*count+i];
      if(!MathIsValidNumber(selected[i].weight))
        {
         ReturnFalseEx("nonfinite AlphaQCM formula pool fit weight");
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Select - Publish ranked formulas after consuming the full budget |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Select(const float &data[],const float &labels[],const bool &label_valid[],
                                    CAlphaQCMProfileEpisodes *episodes)
  {
   const int stride=ArraySize(labels);
   const int rows=stride-m_horizon;
   if(m_channels<1||rows<1||ArraySize(label_valid)!=stride||
      (long)stride*m_channels!=ArraySize(data)||(long)rows*m_max_tokens>INT_MAX)
     {
      ReturnFalseEx("invalid AlphaQCM formula training series geometry");
     }

   double work[];
   AQCProfileFormula selected[];
   const int capacity=(int)MathMin(m_pool_size,m_budget);
   if(ArrayResize(work,rows*m_max_tokens)!=rows*m_max_tokens||ArrayResize(selected,capacity)!=capacity)
     {
      ReturnFalseEx("cannot allocate AlphaQCM formula search workspace");
     }
   for(int row=0;row<rows;++row)
     {
      if(label_valid[row]&&!MathIsValidNumber(labels[row]))
        {
         ReturnFalseEx(StringFormat("nonfinite AlphaQCM selection label at row %d",row));
        }
     }

   int count=0;
   float payload[];
   for(int attempt=0;attempt<m_budget;++attempt)
     {
      AQCProfileFormula formula={};
      if(!episodes)
         Generate(attempt,formula);
      else if(!episodes.Next(attempt,payload)||!DecodeEpisode(payload,formula))
        {
         ReturnFalseEx(StringFormat("Invalid generator payload for attempt %d",attempt))
        }
      const int offset=Evaluate(formula,data,stride,rows,work);
      const bool scored=FitColumn(formula,labels,label_valid,rows,work,offset);
      if(episodes&&!episodes.Commit(scored?(float)(formula.score/(1.0+formula.score)):-1.0f))
        {
         ReturnFalseEx(StringFormat("Failed to commit attempt %d",attempt))
        }
      if(!scored)
         continue;

      int insert=count;
      bool duplicate=false;
      for(int i=0;i<count;++i)
        {
         duplicate=duplicate||SameFormula(selected[i],formula);
         if(insert==count&&formula.score>selected[i].score)
            insert=i;
        }
      if(duplicate||insert>=capacity)
         continue;
      if(count<capacity)
         ++count;
      for(int i=count-1;i>insert;--i)
         selected[i]=selected[i-1];
      selected[insert]=formula;
     }

   double intercept=0.0;
   if(!FitWeights(selected,count,data,labels,label_valid,stride,rows,work,intercept))
     {
      ReturnFalse
     }
   return(Publish(selected,count,m_budget,intercept));
  }

//+------------------------------------------------------------------+
//| Publish - Replace the fitted recipes and their state together    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Publish(const AQCProfileFormula &formulas[],const int count,
                                     const int attempts,const double intercept)
  {
   if(ArrayResize(m_formulas,count)!=count)
     {
      ReturnFalseEx("cannot publish AlphaQCM formula pool");
     }
   for(int i=0;i<count;++i)
      m_formulas[i]=formulas[i];
   m_intercept=intercept;
   m_attempts=attempts;
   return(true);
  }

//+------------------------------------------------------------------+
//| Apply - Emit the normalized feature vector                       |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Apply(const float &window_data[],float &features[]) const
  {
   bool valid[];
   return(Apply(window_data,features,valid));
  }

//+------------------------------------------------------------------+
//| Apply - Return mean imputation and individual validity flags     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Apply(const float &window_data[],float &features[],bool &valid[]) const
  {
   if(m_channels<1||ArraySize(window_data)!=m_channels*m_window)
     {
      ReturnFalseEx("invalid AlphaQCM formula inference window geometry");
     }
   double work[];
   const int size=m_max_tokens*m_window;
   if(ArrayResize(work,size)!=size||ArrayResize(features,m_pool_size)!=m_pool_size||
      ArrayResize(valid,m_pool_size)!=m_pool_size)
     {
      ReturnFalseEx("cannot allocate AlphaQCM formula inference workspace");
     }
   ArrayInitialize(features,0.0f);
   ArrayInitialize(valid,false);
   for(int i=0;i<Count();++i)
     {
      const int offset=Evaluate(m_formulas[i],window_data,m_window,m_window,work);
      const double value=work[offset+m_window-1];
      if(value==EMPTY_VALUE)
         continue;
      const double normalized=(value-m_formulas[i].mean)*m_formulas[i].inverse_sd;
      if(!MathIsValidNumber(normalized)||MathAbs(normalized)>FLT_MAX)
         continue;
      features[i]=(float)normalized;
      valid[i]=true;
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Forecast - Evaluate the fitted formula pool selection objective  |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Forecast(const float &features[],double &value) const
  {
   if(m_attempts==0||ArraySize(features)!=m_pool_size)
     {
      ReturnFalseEx("AlphaQCM formula forecast requires fitted features");
     }
   value=m_intercept;
   for(int i=0;i<Count();++i)
      value+=m_formulas[i].weight*features[i];
   if(!MathIsValidNumber(value))
     {
      ReturnFalseEx("nonfinite AlphaQCM formula pool forecast");
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Save - Write the selected recipes and normalization parameters   |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Save(const int file) const
  {
   if(file==INVALID_HANDLE||m_channels<1)
     {
      ReturnFalseEx("AlphaQCM formula profile is not configured");
     }
   dFileWriteUInt(file,AQCM_PROFILE_POOL_MAGIC)
   dFileWriteUInt(file,AQCM_PROFILE_POOL_VERSION)
   dFileWriteUInt(file,m_attempts)
   dFileWriteUInt(file,Count())
   if(FileWriteDouble(file,m_intercept)!=sizeof(double))
     {
      ReturnFalseEx("cannot write AlphaQCM formula pool intercept");
     }
   for(int i=0;i<Count();++i)
     {
      const int length=m_formulas[i].length;
      dFileWriteUInt(file,length)
      for(int j=0;j<length;++j)
        {
         dFileWriteUInt(file,m_formulas[i].tokens[j])
        }
      if(FileWriteDouble(file,m_formulas[i].score)!=sizeof(double)||
         FileWriteDouble(file,m_formulas[i].mean)!=sizeof(double)||
         FileWriteDouble(file,m_formulas[i].inverse_sd)!=sizeof(double)||
         FileWriteDouble(file,m_formulas[i].weight)!=sizeof(double))
        {
         ReturnFalseEx("cannot write AlphaQCM formula normalization");
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Validate a saved pool under the configured profile        |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileSearch::Load(const int file)
  {
   if(file==INVALID_HANDLE||m_channels<1||FileSize(file)-FileTell(file)<4*sizeof(uint)+sizeof(double))
     {
      ReturnFalseEx("invalid AlphaQCM formula checkpoint header");
     }
   uint magic=0;
   uint version=0;
   uint attempts=0;
   uint count=0;
   dFileReadUInt(file,magic)
   dFileReadUInt(file,version)
   dFileReadUInt(file,attempts)
   dFileReadUInt(file,count)
   const double intercept=FileReadDouble(file);
   if(magic!=AQCM_PROFILE_POOL_MAGIC||version!=AQCM_PROFILE_POOL_VERSION||
      (attempts!=0&&attempts!=(uint)m_budget)||count>(uint)m_pool_size||count>attempts||
      !MathIsValidNumber(intercept))
     {
      ReturnFalseEx("incompatible AlphaQCM formula checkpoint header");
     }

   AQCProfileFormula restored[];
   if(ArrayResize(restored,(int)count)!=(int)count)
     {
      ReturnFalseEx("cannot allocate the saved AlphaQCM formula pool");
     }
   for(int i=0;i<(int)count;++i)
     {
      uint length=0;
      dFileReadUInt(file,length)
      if(length<2||length>(uint)m_max_tokens||FileSize(file)-FileTell(file)<length*sizeof(uint)+4*sizeof(double))
        {
         ReturnFalseEx("invalid AlphaQCM formula checkpoint record");
        }
      restored[i].length=(int)length;
      for(int j=0;j<(int)length;++j)
        {
         uint token=0;
         dFileReadUInt(file,token)
         restored[i].tokens[j]=(int)token;
        }
      restored[i].score=FileReadDouble(file);
      restored[i].mean=FileReadDouble(file);
      restored[i].inverse_sd=FileReadDouble(file);
      restored[i].weight=FileReadDouble(file);
      if(!ValidFormula(restored[i])||!MathIsValidNumber(restored[i].score)||
         restored[i].score<0.0||(m_score_kind==AQCM_PROFILE_PEARSON&&restored[i].score>1.0)||
         !MathIsValidNumber(restored[i].mean)||!MathIsValidNumber(restored[i].inverse_sd)||
         restored[i].inverse_sd<=0.0||!MathIsValidNumber(restored[i].weight)||
         (i>0&&restored[i].score>restored[i-1].score))
        {
         ReturnFalseEx(StringFormat("invalid saved AlphaQCM formula at slot %d",i));
        }
     }
   return(Publish(restored,(int)count,(int)attempts,intercept));
  }

#endif

#endif // NEURONET_ALPHAQCM_GENERATOR_MQH
