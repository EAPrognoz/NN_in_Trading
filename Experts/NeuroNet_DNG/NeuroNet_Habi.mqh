//+------------------------------------------------------------------+
//|                                                NeuroNet_Habi.mqh |
//|                                                     NeuroNet_DNG |
//|                                              Copyright 2026, DNG |
//|                                https://www.mql5.com/ru/users/dng |
//|                           https://www.mql5.com/ru/articles/25646 |
//+------------------------------------------------------------------+
#ifndef NEURONET_DECLARATIONS_MQH
#include "NeuroNet.mqh"
#endif

#ifndef NEURONET_HABI_MQH
#define NEURONET_HABI_MQH
//+------------------------------------------------------------------+
//| EHabiMode - frame modes accepted by the Habi layers              |
//+------------------------------------------------------------------+
enum EHabiMode
  {
   F_GAUSSIAN_BC=1,F_GAUSSIAN_EVAL=2,F_GAUSSIAN_POLICY=3,
   B_PRIOR_KL=11,B_POSTERIOR_BC=12,B_PRIOR_POLICY=13,
   F_DECODER_SAMPLE=21,B_DECODER_BC=23,B_DECODER_POLICY=24,
   F_CRITIC_TRAIN=31,B_CRITIC_MC=32,B_CRITIC_TD=33,
   B_CRITIC_POLICY=34,F_CRITIC_EVAL=35,F_CRITIC_POLICY=36
  };
//+------------------------------------------------------------------+
//| SHabiFrame - forward and backward frame state of a leaf          |
//+------------------------------------------------------------------+
struct SHabiFrame
  {
   uint id;
   int  mode;
   bool live;

//+------------------------------------------------------------------+
//| Reset - Implement Reset                                          |
//+------------------------------------------------------------------+
   void Reset()
     {
      id=0;
      mode=0;
      live=false;
     }
   bool Header(CBufferFloat*ctx,int&m,uint&token);
   bool Forward(CBufferFloat*ctx,int payload,bool training);
   bool Backward(CBufferFloat*ctx,int payload);
  };
//+------------------------------------------------------------------+
//| Header - SHabiFrame::Header - parse the frame header             |
//+------------------------------------------------------------------+
bool SHabiFrame::Header(CBufferFloat*ctx,int&m,uint&token)
  {
   if(!ctx||!ctx.BufferRead()||ctx.Total()<4||ctx.At(0)!=3)
     {
      ReturnFalse
     }

   for(int i=0;i<ctx.Total();i++)
      if(!MathIsValidNumber(ctx.At(i)))
        {
         ReturnFalse
        }

   double lo=ctx.At(2);
   double hi=ctx.At(3);
   double md=ctx.At(1);

   if(lo<0||lo>65535||hi<0||hi>65535||lo!=MathFloor(lo)||
      hi!=MathFloor(hi)||md!=MathFloor(md))
     {
      ReturnFalse
     }

   m=(int)md;
   token=(uint)lo|((uint)hi<<16);

   return(true);
  }
//+------------------------------------------------------------------+
//| Forward - SHabiFrame::Forward - open a frame from the context    |
//+------------------------------------------------------------------+
bool SHabiFrame::Forward(CBufferFloat*ctx,int payload,bool training)
  {
   int  m;
   uint token;

   if(live||!Header(ctx,m,token)||ctx.Total()!=4+payload)
     {
      ReturnFalse
     }

   if(m!=1&&m!=2&&m!=3&&m!=21&&m!=31&&m!=35&&m!=36)
     {
      ReturnFalse
     }

   id=token;
   mode=m;
   live=training&&m!=2&&m!=35;

   return(true);
  }
//+------------------------------------------------------------------+
//| Backward - SHabiFrame::Backward - match a backward frame         |
//+------------------------------------------------------------------+
bool SHabiFrame::Backward(CBufferFloat*ctx,int payload)
  {
   int  m;
   uint token;

   if(!live||!Header(ctx,m,token)||ctx.Total()!=4+payload||token!=id)
     {
      ReturnFalse
     }

   bool pair=(mode==1&&(m==11||m==12))||(mode==3&&m==13)||
             (mode==21&&(m==23||m==24))||(mode==31&&(m==32||m==33))||
             (mode==36&&m==34);

   if(!pair)
     {
      ReturnFalse
     }

   live=false;

   return(true);
  }
//+------------------------------------------------------------------+
//| HabiScratch - Allocate or rebind a scratch buffer                |
//+------------------------------------------------------------------+
bool HabiScratch(CBufferFloat*buf,COpenCLMy*cl,int size)
  {
   if(!buf||!cl||size<1)
     {
      ReturnFalse
     }

   if(buf.Total()!=size)
     {
      if(buf.GetIndex()>=0&&!buf.BufferFree())
        {
         ReturnFalse
        }

      if(!buf.BufferInit(size,0))
        {
         ReturnFalse
        }
     }

   if(buf.GetOpenCL()!=cl||buf.GetIndex()<0)
      return(buf.BufferCreate(cl));

   return(true);
  }
//+------------------------------------------------------------------+
//| HabiPayload - Copy a payload slice of a buffer                   |
//+------------------------------------------------------------------+
bool HabiPayload(CBufferFloat*ctx,int offset,int size,CBufferFloat*dst,COpenCLMy*cl)
  {
   if(!ctx||offset<0||size<1||offset+size>ctx.Total()||!HabiScratch(dst,cl,size))
     {
      ReturnFalse
     }

   for(int i=0;i<size;i++)
      if(!dst.Update(i,ctx.At(offset+i)))
        {
         ReturnFalse
        }

   return(dst.BufferWrite());
  }
//+------------------------------------------------------------------+
//| HabiTransferBuffer - Move a buffer to a context                  |
//+------------------------------------------------------------------+
bool HabiTransferBuffer(CBufferFloat*buf,COpenCLMy*cl)
  {
   if(!buf||buf.Total()==0||buf.GetOpenCL()==cl)
      return(true);

   if(buf.GetIndex()>=0&&!buf.BufferRead())
     {
      ReturnFalse
     }

   return(buf.BufferCreate(cl));
  }
//+------------------------------------------------------------------+
//| CNeuronHabiLeafOCL - base leaf of the Habi protocol              |
//+------------------------------------------------------------------+
class CNeuronHabiLeafOCL:public CNeuronBaseOCL
  {
protected:
   uint         N;
   uint         L;
   uint         A;
   uint         M;
   uint         Norm;
   bool         posterior;
   SHabiFrame   frame;
   CBufferFloat scratch[9];
public:
                     CNeuronHabiLeafOCL();
   virtual bool Configure(CLayerDescription*d);

//+------------------------------------------------------------------+
//| SupportsOpenCLChecked - Report success without changing state    |
//+------------------------------------------------------------------+
   virtual bool SupportsOpenCLChecked(void)const override
     {
      return(true);
     }
   virtual bool SetOpenCLChecked(COpenCLMy*cl);

//+------------------------------------------------------------------+
//| SetOpenCL - Assign the OpenCL context                            |
//+------------------------------------------------------------------+
   virtual void SetOpenCL(COpenCLMy*cl)override
     {
      SetOpenCLChecked(cl);
     }

//+------------------------------------------------------------------+
//| ReleaseFrame - Implement ReleaseFrame                            |
//+------------------------------------------------------------------+
   void ReleaseFrame()
     {
      frame.Reset();
     }

//+------------------------------------------------------------------+
//| Rows - Implement Rows                                            |
//+------------------------------------------------------------------+
   uint Rows()const
     {
      return(N);
     }

//+------------------------------------------------------------------+
//| Latent - Implement Latent                                        |
//+------------------------------------------------------------------+
   uint Latent()const
     {
      return(L);
     }

//+------------------------------------------------------------------+
//| Geometry - Implement Geometry                                    |
//+------------------------------------------------------------------+
   bool Geometry(uint n,uint l,uint a,uint m,bool post)const
     {
      return((n==0||N==n)&&L==l&&A==a&&M==m&&posterior==post);
     }

//+------------------------------------------------------------------+
//| Clear - Reset stored data                                        |
//+------------------------------------------------------------------+
   virtual bool Clear()override
     {
      frame.Reset();

      return(CNeuronBaseOCL::Clear());
     }

//+------------------------------------------------------------------+
//| WeightsUpdate - Copy weights from the source layer               |
//+------------------------------------------------------------------+
   virtual bool WeightsUpdate(CNeuronBaseOCL*s,float tau)override
     {
      return(s&&s.Type()==Type()&&s.Neurons()==Neurons()&&tau>=0&&tau<=1);
     }
   virtual bool Save(const int h);
   virtual bool Load(const int h);
protected:
//+------------------------------------------------------------------+
//| updateInputWeights - Complete without updating weights           |
//+------------------------------------------------------------------+
   virtual bool updateInputWeights(CNeuronBaseOCL*p)override
     {
      return(true);
     }

//+------------------------------------------------------------------+
//| updateInputWeights - Update the input weights                    |
//+------------------------------------------------------------------+
   virtual bool updateInputWeights(CNeuronBaseOCL*p,CBufferFloat*ctx)override
     {
      return(updateInputWeights(p));
     }

//+------------------------------------------------------------------+
//| Ready - Implement Ready                                          |
//+------------------------------------------------------------------+
   bool Ready(int slot,int count)
     {
      return(HabiScratch(GetPointer(scratch[slot]),OpenCL,count));
     }
   bool Finite(int count);

//+------------------------------------------------------------------+
//| Pass - Implement Pass                                            |
//+------------------------------------------------------------------+
   bool Pass(CNeuronBaseOCL*p)
     {
      return(p&&p.Neurons()==Neurons()&&CopyBufferRaw(p.getOutput(),Output,Neurons()));
     }
  };
//+------------------------------------------------------------------+
//| CNeuronHabiLeafOCL - CNeuronHabiLeafOCL::CNeuronHabiLeafOCL -... |
//+------------------------------------------------------------------+
CNeuronHabiLeafOCL::CNeuronHabiLeafOCL()
  {
   N=1;
   L=1;
   A=6;
   M=45;
   Norm=100000;
   posterior=false;

   frame.Reset();
  }
//+------------------------------------------------------------------+
//| Configure - CNeuronHabiLeafOCL::Configure - apply a layer...     |
//+------------------------------------------------------------------+
bool CNeuronHabiLeafOCL::Configure(CLayerDescription*d)
  {
   N=d.window;
   L=d.window_out;
   A=d.step;
   M=d.layers;
   Norm=d.variables;
   posterior=d.probability>0;

   return(N>0&&L>0&&A==6&&M>0&&Norm>1);
  }
//+------------------------------------------------------------------+
//| SetOpenCLChecked - CNeuronHabiLeafOCL::SetOpenCLChecked -...     |
//+------------------------------------------------------------------+
bool CNeuronHabiLeafOCL::SetOpenCLChecked(COpenCLMy*cl)
  {
   for(int i=0;i<9;i++)
      if(!HabiTransferBuffer(GetPointer(scratch[i]),cl))
        {
         ReturnFalse
        }

   return(CNeuronBaseOCL::SetOpenCLChecked(cl));
  }
//+------------------------------------------------------------------+
//| Finite - CNeuronHabiLeafOCL::Finite - check that buffer values...|
//+------------------------------------------------------------------+
bool CNeuronHabiLeafOCL::Finite(int count)
  {
   if(!Ready(7,1))
      return(false);

   setBuffer(def_k_DPCCOperatorReduce,0,scratch[6].GetIndex())
   setBuffer(def_k_DPCCOperatorReduce,1,scratch[7].GetIndex())
   setArgument(def_k_DPCCOperatorReduce,2,count)

   uint off[]={0};
   uint sz[]={1};

   kernelExecute(def_k_DPCCOperatorReduce,off,sz)

   if(!scratch[7].BufferRead())
      return(false);

   return(scratch[7].At(0)==0);
  }
//+------------------------------------------------------------------+
//| Save - CNeuronHabiLeafOCL::Save - write the leaf state           |
//+------------------------------------------------------------------+
bool CNeuronHabiLeafOCL::Save(const int h)
  {
   if(!CNeuronBaseOCL::Save(h))
     {
      ReturnFalse
     }

   dFileWriteUInt(h,N)
   dFileWriteUInt(h,L)
   dFileWriteUInt(h,A)
   dFileWriteUInt(h,M)
   dFileWriteUInt(h,Norm)
   dFileWriteUInt(h,posterior)

   return(true);
  }
//+------------------------------------------------------------------+
//| Load - CNeuronHabiLeafOCL::Load - read the leaf state            |
//+------------------------------------------------------------------+
bool CNeuronHabiLeafOCL::Load(const int h)
  {
   frame.Reset();

   if(!CNeuronBaseOCL::Load(h)||FileSize(h)-FileTell(h)<24)
     {
      ReturnFalse
     }

   uint stored=0;

   dFileReadUInt(h,N)
   dFileReadUInt(h,L)
   dFileReadUInt(h,A)
   dFileReadUInt(h,M)
   dFileReadUInt(h,Norm)

   dFileReadUInt(h,stored)
   posterior=(stored!=0);

   return(N>0&&L>0&&A==6&&M>0&&Norm>1&&Gradient.Total()==Output.Total());
  }
//+------------------------------------------------------------------+
//| CNeuronHabiObservationOCL - observation encoder of the market    |
//+------------------------------------------------------------------+
class CNeuronHabiObservationOCL:public CNeuronHabiLeafOCL
  {
protected:
   CNeuronBaseOCL      market;
   CNeuronBatchNormOCL bn;
   bool                initialized;
public:
//+------------------------------------------------------------------+
//| CNeuronHabiObservationOCL - Implement CNeuronHabiObservationOCL  |
//+------------------------------------------------------------------+
                     CNeuronHabiObservationOCL()
     {
      initialized=false;
     }

//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiObservationOCL);
     }
   bool BNReady();
   bool BNStateValid(bool ready);

//+------------------------------------------------------------------+
//| BNStateValid - Implement BNStateValid                            |
//+------------------------------------------------------------------+
   bool BNStateValid()
     {
      return(BNStateValid(initialized));
     }
   bool         BNGeometry();
   bool         CopyBN(CNeuronHabiObservationOCL*src);
   virtual bool Configure(CLayerDescription*d)override;
   virtual bool SetOpenCLChecked(COpenCLMy*cl)override;
   virtual bool Save(const int h)override;
   virtual bool Load(const int h)override;
   virtual bool WeightsUpdate(CNeuronBaseOCL*src,float tau)override;
protected:
   virtual bool        feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override;
   virtual bool        calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                          ENUM_ACTIVATION ac=None)override;
   virtual bool updateInputWeights(CNeuronBaseOCL*p)override;
  };
//+------------------------------------------------------------------+
//| feedForward - CNeuronHabiObservationOCL::feedForward - encode... |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)
  {
   if(!p||p.Neurons()!=Neurons()||!frame.Forward(ctx,0,bTrain)||
      !Ready(0,Neurons()-M))
     {
      ReturnFalse
     }

   if(!DeConcat(market.getOutput(),GetPointer(scratch[0]),p.getOutput(),M,Neurons()-M,1))
     {
      ReturnFalse
     }

   bool startup=!initialized;

   if(startup)
     {
      if(!bTrain||frame.mode==F_GAUSSIAN_EVAL||!market.getOutput().BufferRead())
        {
         ReturnFalse
        }

      CBufferFloat *o=bn.getBatchOptions();

      for(uint j=0;j<M;j++)
         for(int k=0;k<9;k++)
            if(!o.Update((int)j*9+k,k==0?market.getOutput().At(j):(k==3?1.0f:0.0f)))
              {
               ReturnFalse
              }

      if(!o.BufferWrite()||!bn.SetBatchCount(2))
        {
         ReturnFalse
        }
     }

   bool accumulate=!startup&&bTrain&&frame.mode==F_GAUSSIAN_BC;
   int  count=bn.GetBatchCount();
   bn.TrainMode(accumulate);
   bool ok=bn.FeedForward(GetPointer(market));

   if(!accumulate&&!bn.SetBatchCount(count))
     {
      ReturnFalse
     }

   if(!ok||!Concat(bn.getOutput(),GetPointer(scratch[0]),Output,M,Neurons()-M,1))
     {
      ReturnFalse
     }

   initialized=true;

   return(true);
  }
//+------------------------------------------------------------------+
//| calcInputGradients - calcInputGradients -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                                   CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   int  mode;
   uint token;

   if(!frame.Header(ctx,mode,token))
     {
      ReturnFalse
     }

   int payload=(int)(mode==11?2*L+1:(mode==12?4*L+1:2*L));

   if(!frame.Backward(ctx,payload)||!Ready(1,Neurons()-M))
     {
      ReturnFalse
     }

   if(!DeConcat(bn.getGradient(),GetPointer(scratch[1]),Gradient,M,Neurons()-M,1)||
      !market.CalcHiddenGradients(GetPointer(bn)))
     {
      ReturnFalse
     }

   return(Concat(market.getGradient(),GetPointer(scratch[1]),p.getGradient(),M,Neurons()-M,1));
  }
//+------------------------------------------------------------------+
//| updateInputWeights - updateInputWeights -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::updateInputWeights(CNeuronBaseOCL*p)
  {
   return(bn.UpdateInputWeights(GetPointer(market)));
  }
//+------------------------------------------------------------------+
//| BNReady - CNeuronHabiObservationOCL::BNReady - check batch...    |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::BNReady()
  {
   return(initialized&&BNStateValid(true));
  }
//+------------------------------------------------------------------+
//| BNStateValid - Check statistics and the actual batch counter     |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::BNStateValid(bool ready)
  {
   CBufferFloat *options=bn.getBatchOptions();
   int          count=bn.GetBatchCount();

   if(!BNGeometry()||(ready?(count<2||(long)count>(long)Norm+1):count!=1)||
      !options||!options.BufferRead())

      return(false);

   for(int j=0;j<options.Total();j++)
      if(!MathIsValidNumber(options.At(j))||(j%9==1&&options.At(j)<0))
         return(false);

   return(true);
  }
//+------------------------------------------------------------------+
//| BNGeometry - CNeuronHabiObservationOCL::BNGeometry - check the...|
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::BNGeometry()
  {
   CLayerDescription *info=bn.GetLayerInfo();

   if(!info)
      return(false);

   bool ok=(bn.Neurons()==M&&info.batch==Norm&&bn.getBatchOptions()!=NULL&&
            bn.getBatchOptions().Total()==9*M);

   DeleteObj(info)

   return(ok);
  }
//+------------------------------------------------------------------+
//| CopyBN - CNeuronHabiObservationOCL::CopyBN - copy BN from a...   |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::CopyBN(CNeuronHabiObservationOCL*src)
  {
   if(!src||src.M!=M||!src.BNReady()||!bn.WeightsUpdate(GetPointer(src.bn),1))
     {
      ReturnFalse
     }

   initialized=true;

   return(bn.SetBatchCount(src.bn.GetBatchCount()));
  }
//+------------------------------------------------------------------+
//| Configure - CNeuronHabiObservationOCL::Configure - apply a...    |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::Configure(CLayerDescription*d)
  {
   if(!CNeuronHabiLeafOCL::Configure(d)||Neurons()!=M+13+(posterior?A:0))
     {
      ReturnFalse
     }

   return(market.Init(0,0,OpenCL,M,ADAM,iBatch)&&bn.Init(0,0,OpenCL,M,Norm,ADAM));
  }
//+------------------------------------------------------------------+
//| SetOpenCLChecked - CNeuronHabiObservationOCL::SetOpenCLChecked...|
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::SetOpenCLChecked(COpenCLMy*cl)
  {
   return(market.SetOpenCLChecked(cl)&&bn.SetOpenCLChecked(cl)&&
          CNeuronHabiLeafOCL::SetOpenCLChecked(cl));
  }
//+------------------------------------------------------------------+
//| Save - CNeuronHabiObservationOCL::Save - write encoder state     |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::Save(const int h)
  {
   if(!BNStateValid()||!CNeuronHabiLeafOCL::Save(h))
     {
      ReturnFalse
     }

//--- local state version; older checkpoints are unsupported
   dFileWriteUInt(h,0x48424E31)
   dFileWriteUInt(h,1)
   dFileWriteUInt(h,M)
   dFileWriteUInt(h,Norm)
   dFileWriteUInt(h,posterior)
   dFileWriteUInt(h,initialized)
   dFileWriteUInt(h,bn.GetBatchCount())

   ulong position=FileTell(h);

   dFileWriteUInt(h,0)

   ulong start=FileTell(h);

   if(!bn.Save(h))
     {
      ReturnFalse
     }

   ulong size=FileTell(h)-start;

   if(size>0xFFFFFFFF)
     {
      ReturnFalse
     }

   dFileWriteUInt(h,0x48424E31)

   ulong end=FileTell(h);

   if(!FileSeek(h,(long)position,SEEK_SET))
     {
      ReturnFalse
     }

   dFileWriteUInt(h,size)

   return(FileSeek(h,(long)end,SEEK_SET));
  }
//+------------------------------------------------------------------+
//| Load - CNeuronHabiObservationOCL::Load - read encoder state      |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::Load(const int h)
  {
   initialized=false;
   frame.Reset();

   if(!CNeuronHabiLeafOCL::Load(h)||FileSize(h)-FileTell(h)<32)
     {
      ReturnFalse
     }

   uint marker=0;
   uint version=0;
   uint width=0;
   uint norm=0;
   uint role=0;
   uint ready=0;
   uint count=0;
   uint size=0;
   //+------------------------------------------------------------------+
   //| dFileReadUInt - Implement dFileReadUInt                          |
   //+------------------------------------------------------------------+
   dFileReadUInt(h,marker)
   dFileReadUInt(h,version)

   if(marker!=0x48424E31||version!=1)
     {
      Print("Habi Observation: unsupported checkpoint version");

      ReturnFalse
     }

   dFileReadUInt(h,width)
   dFileReadUInt(h,norm)
   dFileReadUInt(h,role)
   dFileReadUInt(h,ready)
   dFileReadUInt(h,count)
   dFileReadUInt(h,size)

   if(width!=M||norm!=Norm||role>1||(role!=0)!=posterior||ready>1||
      Neurons()!=M+13+(posterior?A:0)||
      (ready==1?(count<2||(ulong)count>(ulong)Norm+1):count!=1)||
      count>0x7FFFFFFF||size<4||FileSize(h)-FileTell(h)<(ulong)size+4)
     {
      ReturnFalse
     }

//--- validate the nested state boundary before restoring it
   ulong start=FileTell(h);
   ulong end=start+size;

   if(!FileSeek(h,(long)end,SEEK_SET))
     {
      ReturnFalse
     }

   dFileReadUInt(h,marker)

   if(marker!=0x48424E31||!FileSeek(h,(long)start,SEEK_SET))
     {
      ReturnFalse
     }

   dFileReadUInt(h,marker)

   if(marker!=defNeuronBatchNormOCL)
     {
      ReturnFalse
     }

   bn.AttachOpenCL(OpenCL);

   if(!bn.Load(h)||FileTell(h)!=end||!BNGeometry()||
      !bn.SetBatchCount((int)count)||!BNStateValid(ready==1)||
      !market.Init(0,0,OpenCL,M,ADAM,iBatch)||
      !FileSeek(h,(long)(end+4),SEEK_SET))
     {
      ReturnFalse
     }

   initialized=(ready==1);

   return(true);
  }
//+------------------------------------------------------------------+
//| WeightsUpdate - CNeuronHabiObservationOCL::WeightsUpdate -...    |
//+------------------------------------------------------------------+
bool CNeuronHabiObservationOCL::WeightsUpdate(CNeuronBaseOCL*src,float tau)
  {
   if(!CNeuronHabiLeafOCL::WeightsUpdate(src,tau))
     {
      ReturnFalse
     }

   CNeuronHabiObservationOCL *s=src;

   if(s.M!=M||!CNeuronBaseOCL::WeightsUpdate(src,tau)||
      !bn.WeightsUpdate(GetPointer(s.bn),tau))
     {
      ReturnFalse
     }

   initialized=s.initialized;

   return(bn.SetBatchCount(s.bn.GetBatchCount()));
  }
//+------------------------------------------------------------------+
//| CNeuronHabiGaussianOCL - gaussian posterior of a leaf            |
//+------------------------------------------------------------------+
class CNeuronHabiGaussianOCL:public CNeuronHabiLeafOCL
  {
protected:
   bool   adaptive;
   double beta_fixed;
   double b;
   double mb;
   double vb;
   double eta;
   double rho1;
   double rho2;
   double eps;
   double target;
   uint   bt;
   double cached_K;
public:
                     CNeuronHabiGaussianOCL();

//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiGaussianOCL);
     }
   bool Beta(bool use_adaptive,double value,double lr_beta,double k_target,
             double r1,double r2,double epsilon);

//+------------------------------------------------------------------+
//| LastKL - Return the latest KL divergence                         |
//+------------------------------------------------------------------+
   double LastKL()const
     {
      return(cached_K);
     }

//+------------------------------------------------------------------+
//| IsBetaAdaptive - Check beta adaptive                             |
//+------------------------------------------------------------------+
   bool   IsBetaAdaptive()const
     {
      return(adaptive);
     }

//+------------------------------------------------------------------+
//| EffectiveBeta - Implement EffectiveBeta                          |
//+------------------------------------------------------------------+
   float EffectiveBeta()
     {
      return((float)(adaptive?MathExp(b):beta_fixed));
     }
   virtual bool Save(const int h)override;
   virtual bool Load(const int h)override;
protected:
   virtual bool feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override;
   virtual bool calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                   ENUM_ACTIVATION ac=None)override;
   virtual bool updateInputWeights(CNeuronBaseOCL*p)override;
  };
//+------------------------------------------------------------------+
//| CNeuronHabiGaussianOCL - CNeuronHabiGaussianOCL -...             |
//+------------------------------------------------------------------+
CNeuronHabiGaussianOCL::CNeuronHabiGaussianOCL()
  {
   adaptive=false;
   beta_fixed=0;
   b=0;
   mb=0;
   vb=0;
   bt=0;
   eta=0;
   rho1=.9;
   rho2=.999;
   eps=1e-8;
   target=1;
   cached_K=0;
  }
//+------------------------------------------------------------------+
//| feedForward - CNeuronHabiGaussianOCL::feedForward - evaluate...  |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)
  {
   if(!p||p.Neurons()!=2*L||Neurons()!=2*L||!frame.Forward(ctx,0,bTrain)||
      !Ready(0,L)||!Ready(6,L))
     {
      ReturnFalse
     }

   int k=def_k_HabiGaussianForward;

   setBuffer(k,0,p.getOutputIndex())
   setBuffer(k,1,Output.GetIndex())
   setBuffer(k,2,scratch[0].GetIndex())
   setBuffer(k,3,scratch[6].GetIndex())
   setArgument(k,4,(int)L)

   uint off[]={0};
   uint sz[]={L};

   kernelExecute(k,off,sz)

   return(Finite(L));
  }
//+------------------------------------------------------------------+
//| calcInputGradients - calcInputGradients -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                                CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   int  mode;
   uint token;

   if(!frame.Header(ctx,mode,token)||(posterior?mode!=12:(mode!=11&&mode!=13)))
     {
      ReturnFalse
     }

   int payload=(int)(mode==12?4*L+1:(mode==11?2*L+1:2*L));

   if(!frame.Backward(ctx,payload)||!Ready(1,2*L)||!Ready(2,2*L)||!Ready(3,L)||
      !Ready(4,1)||!Ready(5,L)||!Ready(8,L))
     {
      ReturnFalse
     }

   float beta=0;

   if(mode==13)
     {
      if(!HabiPayload(ctx,4,2*L,GetPointer(scratch[2]),OpenCL))
        {
         ReturnFalse
        }
     }
   else
     {
      if(!HabiPayload(ctx,4,2*L,GetPointer(scratch[1]),OpenCL))
        {
         ReturnFalse
        }

      beta=ctx.At(4+(mode==12?4:2)*L);

      if(beta<0)
        {
         ReturnFalse
        }

      if(mode==12&&!HabiPayload(ctx,4+2*L,2*L,GetPointer(scratch[2]),OpenCL))
        {
         ReturnFalse
        }
     }

   int k=def_k_HabiGaussianBackward;

   setBuffer(k,0,Output.GetIndex())
   setBuffer(k,1,scratch[1].GetIndex())
   setBuffer(k,2,scratch[2].GetIndex())
   setBuffer(k,3,scratch[0].GetIndex())
   setBuffer(k,4,scratch[5].GetIndex())
   setBuffer(k,5,scratch[8].GetIndex())
   setBuffer(k,6,scratch[3].GetIndex())
   setBuffer(k,7,scratch[6].GetIndex())
   setArgument(k,8,(int)L)
   setArgument(k,9,mode)
   setArgument(k,10,beta)

   uint off[]={0};
   uint sz[]={L};

   kernelExecute(k,off,sz)

   if(!Finite(L)||!Concat(GetPointer(scratch[5]),GetPointer(scratch[8]),Gradient,L,L,1)||
      !DeActivation(p.getOutput(),p.getGradient(),Gradient,None))
     {
      ReturnFalse
     }

   if(mode==12)
     {
      k=def_k_DPCCDenoiserBroadcastGradient;

      setBuffer(k,0,scratch[3].GetIndex())
      setBuffer(k,1,scratch[4].GetIndex())
      setBuffer(k,2,scratch[6].GetIndex())
      setArgument(k,3,(int)L)
      setArgument(k,4,1)

      sz[0]=1;

      kernelExecute(k,off,sz)

      if(!Finite(1)||!scratch[4].BufferRead())
        {
         ReturnFalse
        }

      cached_K=scratch[4].At(0);
     }

   return(true);
  }
//+------------------------------------------------------------------+
//| updateInputWeights - updateInputWeights -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::updateInputWeights(CNeuronBaseOCL*p)
  {
   if(!posterior||!adaptive)
      return(true);

   double g=MathLog10(MathMax(cached_K,1e-9))-MathLog10(target);

   mb=rho1*mb+(1-rho1)*g;
   vb=rho2*vb+(1-rho2)*g*g;
   bt++;
   b+=eta*(mb/(1-MathPow(rho1,bt)))/(MathSqrt(vb/(1-MathPow(rho2,bt)))+eps);

   return(MathIsValidNumber(MathExp(b)));
  }
//+------------------------------------------------------------------+
//| Beta - CNeuronHabiGaussianOCL::Beta - set the beta schedule      |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::Beta(bool use_adaptive,double value,double lr_beta,
                                  double k_target,double r1,double r2,double epsilon)
  {
   if(!MathIsValidNumber(value)||value<0||
      (use_adaptive&&(value<=0||lr_beta<=0||k_target<=0||r1<=0||r1>=1||
                        r2<=0||r2>=1||epsilon<=0||
                        !MathIsValidNumber(lr_beta+k_target+r1+r2+epsilon))))
     {
      ReturnFalse
     }

   adaptive=use_adaptive;
   beta_fixed=value;

   if(adaptive)
     {
      b=MathLog(value);
      rho1=r1;
      rho2=r2;
      eps=epsilon;
      eta=lr_beta;
      target=k_target;
     }

   mb=0;
   vb=0;
   bt=0;

   return(true);
  }
//+------------------------------------------------------------------+
//| Save - CNeuronHabiGaussianOCL::Save - write the gaussian state   |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::Save(const int h)
  {
   if(!CNeuronHabiLeafOCL::Save(h))
     {
      ReturnFalse
     }

   dFileWriteUInt(h,adaptive)
   dFileWriteUInt(h,bt)

   double v[]=
     {
      beta_fixed,b,mb,vb,eta,rho1,rho2,eps,target
     };

   return(FileWriteArray(h,v)==ArraySize(v));
  }
//+------------------------------------------------------------------+
//| Load - CNeuronHabiGaussianOCL::Load - read the gaussian state    |
//+------------------------------------------------------------------+
bool CNeuronHabiGaussianOCL::Load(const int h)
  {
   if(!CNeuronHabiLeafOCL::Load(h)||Neurons()!=2*L)
     {
      ReturnFalse
     }

   uint stored=0;

   dFileReadUInt(h,stored)
   adaptive=(stored!=0);

   dFileReadUInt(h,bt)

   double v[9];

   if(FileReadArray(h,v)!=9)
     {
      ReturnFalse
     }

   for(int i=0;i<9;i++)
      if(!MathIsValidNumber(v[i]))
        {
         ReturnFalse
        }

   beta_fixed=v[0];
   b=v[1];
   mb=v[2];
   vb=v[3];
   eta=v[4];
   rho1=v[5];
   rho2=v[6];
   eps=v[7];
   target=v[8];

   return(beta_fixed>=0&&vb>=0&&rho1>=0&&rho1<1&&rho2>=0&&rho2<1&&
          eps>0&&(!adaptive||(eta>0&&target>0&&MathExp(b)>0&&
                                  MathIsValidNumber(MathExp(b)))));
  }
//+------------------------------------------------------------------+
//| CNeuronHabiVAEOCL - VAE sampler of the decoder path              |
//+------------------------------------------------------------------+
class CNeuronHabiVAEOCL:public CVAE
  {
protected:
   uint         N;
   uint         L;
   SHabiFrame   frame;
   CBufferFloat direct;
   CBufferFloat flags;
public:
                     CNeuronHabiVAEOCL();

//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiVAEOCL);
     }
   virtual bool Configure(CLayerDescription*d);

//+------------------------------------------------------------------+
//| ReleaseFrame - Implement ReleaseFrame                            |
//+------------------------------------------------------------------+
   void ReleaseFrame()
     {
      frame.Reset();
     }

//+------------------------------------------------------------------+
//| Rows - Implement Rows                                            |
//+------------------------------------------------------------------+
   uint Rows()const
     {
      return(N);
     }

//+------------------------------------------------------------------+
//| Latent - Implement Latent                                        |
//+------------------------------------------------------------------+
   uint Latent()const
     {
      return(L);
     }

//+------------------------------------------------------------------+
//| Clear - Reset stored data                                        |
//+------------------------------------------------------------------+
   virtual bool Clear()override
     {
      frame.Reset();

      return(CVAE::Clear());
     }

//+------------------------------------------------------------------+
//| SupportsOpenCLChecked - Report success without changing state    |
//+------------------------------------------------------------------+
   virtual bool SupportsOpenCLChecked()const override
     {
      return(true);
     }
   virtual bool SetOpenCLChecked(COpenCLMy*cl)override;

//+------------------------------------------------------------------+
//| SetOpenCL - Assign the OpenCL context                            |
//+------------------------------------------------------------------+
   virtual void SetOpenCL(COpenCLMy*cl)override
     {
      SetOpenCLChecked(cl);
     }

//+------------------------------------------------------------------+
//| WeightsUpdate - Copy weights from the source layer               |
//+------------------------------------------------------------------+
   virtual bool WeightsUpdate(CNeuronBaseOCL*src,float tau)override
     {
      return(src&&src.Type()==Type()&&src.Neurons()==Neurons());
     }
   virtual bool Save(const int h)override;
   virtual bool Load(const int h)override;
protected:
   virtual bool feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override;
   virtual bool calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                   ENUM_ACTIVATION ac=None)override;
  };
//+------------------------------------------------------------------+
//| CNeuronHabiVAEOCL - CNeuronHabiVAEOCL::CNeuronHabiVAEOCL - set...|
//+------------------------------------------------------------------+
CNeuronHabiVAEOCL::CNeuronHabiVAEOCL()
  {
   N=1;
   L=1;

   frame.Reset();
   SetKLDMult(0);
  }
//+------------------------------------------------------------------+
//| feedForward - CNeuronHabiVAEOCL::feedForward - sample the...     |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)
  {
   if(!p||p.Neurons()!=2*L||!frame.Forward(ctx,0,bTrain)||frame.mode!=21||
      !HabiScratch(GetPointer(flags),OpenCL,N*L))
     {
      ReturnFalse
     }

   double draws[];

   if(!MathRandomNormal(0,1,N*L,draws)||!m_cRandom.AssignArray(draws)||
      !m_cRandom.BufferWrite())
     {
      ReturnFalse
     }

   int k=def_k_VAEFeedForward;

   setBuffer(k,0,p.getOutputIndex())
   setBuffer(k,1,m_cRandom.GetIndex())
   setBuffer(k,2,Output.GetIndex())
   setBuffer(k,3,flags.GetIndex())
   setArgument(k,4,1)

   uint off[]={0,0};
   uint sz[]={L,N};

   kernelExecute(k,off,sz)

   if(!flags.BufferRead())
     {
      ReturnFalse
     }

   for(int i=0;i<flags.Total();i++)
      if(flags.At(i)!=0)
        {
         ReturnFalse
        }

   return(true);
  }
//+------------------------------------------------------------------+
//| calcInputGradients - CNeuronHabiVAEOCL::calcInputGradients -...  |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                           CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   int  mode;
   uint token;

   if(!frame.Header(ctx,mode,token))
     {
      ReturnFalse
     }

   if(mode!=B_DECODER_BC&&mode!=B_DECODER_POLICY)
     {
      ReturnFalse
     }

   int payload=(int)(mode==B_DECODER_BC?6:N*6+2*L);

   if(!frame.Backward(ctx,payload))
     {
      ReturnFalse
     }

   long memory=0;

   if(N>(uint)OpenCL.GetMaxWorkGroupSize()||N>(uint)OpenCL.GetMaxLocalSize(1)||
      OpenCL.GetKernelInfoInteger(def_k_VAECalcHiddenGradient,CL_KERNEL_WORK_GROUP_SIZE)<N||
      !OpenCL.GetLocalMemorySize(memory)||
      OpenCL.GetKernelInfoInteger(def_k_VAECalcHiddenGradient,CL_KERNEL_LOCAL_MEM_SIZE)>memory)
     {
      ReturnFalse
     }

   int k=def_k_VAECalcHiddenGradient;

   setBuffer(k,0,p.getOutputIndex())
   setBuffer(k,1,p.getGradientIndex())
   setBuffer(k,2,m_cRandom.GetIndex())
   setBuffer(k,3,Gradient.GetIndex())
   setArgument(k,4,0.0f)

   uint off[]={0,0};
   uint sz[]={L,N};
   uint local[]={1,N};

   kernelExecuteLoc(k,off,sz,local)

   if(mode!=B_DECODER_POLICY)
      return(true);

   CBufferFloat *input_gradient=p.getGradient();

   if(!HabiPayload(ctx,4+N*6,2*L,GetPointer(direct),OpenCL)||
      !HabiScratch(GetPointer(flags),OpenCL,2*L)||
      !SumAndNormalize(input_gradient,GetPointer(direct),input_gradient,2*L,
                       false,0,0,0,1,GetPointer(flags))||!flags.BufferRead())
     {
      ReturnFalse
     }

   for(int i=0;i<flags.Total();i++)
      if(flags.At(i)!=0)
        {
         ReturnFalse
        }

   return(true);
  }
//+------------------------------------------------------------------+
//| Configure - CNeuronHabiVAEOCL::Configure - apply a description   |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::Configure(CLayerDescription*d)
  {
   N=d.window;
   L=d.window_out;

   return(N>0&&L>0&&Neurons()==N*L);
  }
//+------------------------------------------------------------------+
//| SetOpenCLChecked - CNeuronHabiVAEOCL::SetOpenCLChecked -...      |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::SetOpenCLChecked(COpenCLMy*cl)
  {
   return(HabiTransferBuffer(GetPointer(direct),cl)&&
          HabiTransferBuffer(GetPointer(flags),cl)&&CVAE::SetOpenCLChecked(cl));
  }
//+------------------------------------------------------------------+
//| Save - CNeuronHabiVAEOCL::Save - write the sampler state         |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::Save(const int h)
  {
   if(!CVAE::Save(h))
     {
      ReturnFalse
     }

   dFileWriteUInt(h,N)
   dFileWriteUInt(h,L)

   return(true);
  }
//+------------------------------------------------------------------+
//| Load - CNeuronHabiVAEOCL::Load - read the sampler state          |
//+------------------------------------------------------------------+
bool CNeuronHabiVAEOCL::Load(const int h)
  {
   frame.Reset();

   if(!CVAE::Load(h))
     {
      ReturnFalse
     }

   dFileReadUInt(h,N)
   dFileReadUInt(h,L)

   SetKLDMult(0);
   SetSampleMode(VAE_SAMPLE_RANDOM);

   return(N>0&&L>0&&Neurons()==N*L);
  }
//+------------------------------------------------------------------+
//| CNeuronHabiDecoderHeadOCL - decoder head of a latent sample      |
//+------------------------------------------------------------------+
class CNeuronHabiDecoderHeadOCL:public CNeuronHabiLeafOCL
  {
public:
//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiDecoderHeadOCL);
     }
protected:
//+------------------------------------------------------------------+
//| feedForward - Compute the layer output                           |
//+------------------------------------------------------------------+
   virtual bool feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override
     {
      return(frame.Forward(ctx,0,bTrain)&&frame.mode==21&&Pass(p));
     }
   virtual bool calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                   ENUM_ACTIVATION ac=None)override;
  };
//+------------------------------------------------------------------+
//| calcInputGradients - calcInputGradients -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiDecoderHeadOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                                   CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   int  mode;
   uint token;

   if(!frame.Header(ctx,mode,token)||(mode!=23&&mode!=24)||
      !frame.Backward(ctx,mode==23?A:N*A+2*L))
     {
      ReturnFalse
     }

   if(mode==23)
     {
      if(!Ready(0,N)||!scratch[0].Fill(1)||
         !HabiPayload(ctx,4,A,GetPointer(scratch[1]),OpenCL)||!Ready(2,N*A)||
         !MatMul(GetPointer(scratch[0]),GetPointer(scratch[1]),GetPointer(scratch[2]),N,1,A)||
         !Different(GetPointer(scratch[2]),Output,Gradient,N*A,0,0,0,2.0f/(N*A)))
        {
         ReturnFalse
        }
     }
   else
      if(!HabiPayload(ctx,4,N*A,Gradient,OpenCL))
        {
         ReturnFalse
        }

   return(DeActivation(p.getOutput(),p.getGradient(),Gradient,SIGMOID));
  }
//+------------------------------------------------------------------+
//| CNeuronHabiCriticInputOCL - Critic input of distribution and...  |
//+------------------------------------------------------------------+
class CNeuronHabiCriticInputOCL:public CNeuronHabiLeafOCL
  {
protected:
   bool direct_valid;
public:
//+------------------------------------------------------------------+
//| CNeuronHabiCriticInputOCL - Initialize the object state          |
//+------------------------------------------------------------------+
   CNeuronHabiCriticInputOCL()
     {
      direct_valid=false;
     }

//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiCriticInputOCL);
     }

//+------------------------------------------------------------------+
//| DirectGradient - Implement DirectGradient                        |
//+------------------------------------------------------------------+
   bool DirectGradient(float&v[])
     {
      return(direct_valid&&scratch[2].GetData(v)==(int)(2*L));
     }
protected:
   virtual bool feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override;
   virtual bool calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                   ENUM_ACTIVATION ac=None)override;
  };
//+------------------------------------------------------------------+
//| feedForward - CNeuronHabiCriticInputOCL::feedForward - build...  |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticInputOCL::feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)
  {
   direct_valid=false;
   ulong width=2*(ulong)L+A;

   if(!p||N==0||L==0||A==0||width>INT_MAX||N>INT_MAX/width||
      p.Neurons()!=N*A||Neurons()!=N*width||
      !frame.Forward(ctx,2*L,bTrain)||
      (frame.mode!=31&&frame.mode!=35&&frame.mode!=36)||
      !HabiPayload(ctx,4,2*L,GetPointer(scratch[0]),OpenCL))
     {
      ReturnFalse
     }

   for(int i=0;i<scratch[0].Total();i++)
      if(!MathIsValidNumber(scratch[0].At(i)))
        {
         ReturnFalse
        }

   return(ConcatVecMatrix(GetPointer(scratch[0]),p.getOutput(),Output,2*L,N,A,1,true));
  }
//+------------------------------------------------------------------+
//| calcInputGradients - calcInputGradients -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticInputOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                                   CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   direct_valid=false;
   int  mode;
   uint token;

   if(!p||!frame.Header(ctx,mode,token)||!frame.Backward(ctx,mode==32?N:(mode==33?3*N:0))||
      !Ready(1,N*2*L)||
      !DeConcat(GetPointer(scratch[1]),p.getGradient(),Gradient,2*L,A,N))
     {
      ReturnFalse
     }

   if(mode!=34)
      return(true);

   if(!Ready(2,2*L)||!Ready(6,2*L))
     {
      ReturnFalse
     }

   int k=def_k_DPCCDenoiserBroadcastGradient;

   setBuffer(k,0,scratch[1].GetIndex())
   setBuffer(k,1,scratch[2].GetIndex())
   setBuffer(k,2,scratch[6].GetIndex())
   setArgument(k,3,(int)N)
   setArgument(k,4,(int)(2*L))

   uint off[]={0};
   uint size[]={2*L};

   kernelExecute(k,off,size)

   direct_valid=Finite(2*L);

   return(direct_valid);
  }
//+------------------------------------------------------------------+
//| CNeuronHabiCriticHeadOCL - Critic head of the risk value         |
//+------------------------------------------------------------------+
class CNeuronHabiCriticHeadOCL:public CNeuronHabiLeafOCL
  {
protected:
   float gamma;
public:
//+------------------------------------------------------------------+
//| CNeuronHabiCriticHeadOCL - Implement CNeuronHabiCriticHeadOCL    |
//+------------------------------------------------------------------+
                     CNeuronHabiCriticHeadOCL()
     {
      gamma=.5f;
     }

//+------------------------------------------------------------------+
//| Type - Return the layer type identifier                          |
//+------------------------------------------------------------------+
   virtual int Type()const override
     {
      return(defNeuronHabiCriticHeadOCL);
     }
   bool         Discount(float v);
   virtual bool Save(const int h)override;
   virtual bool Load(const int h)override;
protected:
//+------------------------------------------------------------------+
//| feedForward - Compute the layer output                           |
//+------------------------------------------------------------------+
   virtual bool feedForward(CNeuronBaseOCL*p,CBufferFloat*ctx)override
     {
      return(frame.Forward(ctx,2*L,bTrain)&&(frame.mode==31||frame.mode==35||
             frame.mode==36)&&Pass(p));
     }
   virtual bool calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,CBufferFloat*sg,
                                   ENUM_ACTIVATION ac=None)override;
  };
//+------------------------------------------------------------------+
//| calcInputGradients - calcInputGradients -...                     |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticHeadOCL::calcInputGradients(CNeuronBaseOCL*p,CBufferFloat*ctx,
                                                  CBufferFloat *sg,ENUM_ACTIVATION ac=None)
  {
   int  mode;
   uint token;

   if(!frame.Header(ctx,mode,token)||(mode!=32&&mode!=33&&mode!=34)||
      !frame.Backward(ctx,mode==32?N:(mode==33?3*N:0))||!Ready(6,N))
     {
      ReturnFalse
     }

   if(mode==33)
      for(uint i=0;i<N;i++)
         if(ctx.At(4+N+i)!=0&&ctx.At(4+N+i)!=1)
           {
            ReturnFalse
           }

   int k=def_k_HabiCriticSeed;

   setBuffer(k,0,Output.GetIndex())
   setBuffer(k,1,ctx.GetIndex())
   setBuffer(k,2,Gradient.GetIndex())
   setBuffer(k,3,scratch[6].GetIndex())
   setArgument(k,4,(int)N)
   setArgument(k,5,mode)
   setArgument(k,6,gamma)

   uint off[]={0};
   uint sz[]={N};

   kernelExecute(k,off,sz)

   return(Finite(N)&&DeActivation(p.getOutput(),p.getGradient(),Gradient,None));
  }
//+------------------------------------------------------------------+
//| Discount - CNeuronHabiCriticHeadOCL::Discount - set the...       |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticHeadOCL::Discount(float v)
  {
   if(!MathIsValidNumber(v)||v<0||v>1)
     {
      ReturnFalse
     }

   gamma=v;

   return(true);
  }
//+------------------------------------------------------------------+
//| Save - CNeuronHabiCriticHeadOCL::Save - write the discount state |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticHeadOCL::Save(const int h)
  {
   if(!CNeuronHabiLeafOCL::Save(h))
     {
      ReturnFalse
     }

   dFileWriteFloat(h,gamma)

   return(true);
  }
//+------------------------------------------------------------------+
//| Load - CNeuronHabiCriticHeadOCL::Load - read the discount state  |
//+------------------------------------------------------------------+
bool CNeuronHabiCriticHeadOCL::Load(const int h)
  {
   if(!CNeuronHabiLeafOCL::Load(h))
     {
      ReturnFalse
     }

   float stored=0;

   dFileReadUFloat(h,stored)

   return(Discount(stored));
  }
//+------------------------------------------------------------------+
//| HabiNew - create a Habi layer instance by its type id            |
//+------------------------------------------------------------------+
CNeuronBaseOCL*HabiNew(uint type)
  {
   switch(type)
     {
      case defNeuronHabiObservationOCL:

         return(new CNeuronHabiObservationOCL());
      case defNeuronHabiGaussianOCL:

         return(new CNeuronHabiGaussianOCL());
      case defNeuronHabiVAEOCL:

         return(new CNeuronHabiVAEOCL());
      case defNeuronHabiDecoderHeadOCL:

         return(new CNeuronHabiDecoderHeadOCL());
      case defNeuronHabiCriticInputOCL:

         return(new CNeuronHabiCriticInputOCL());
      case defNeuronHabiCriticHeadOCL:

         return(new CNeuronHabiCriticHeadOCL());
     }

   return(NULL);
  }
//+------------------------------------------------------------------+
//| HabiConfigure - Configure any Habi layer from a description      |
//+------------------------------------------------------------------+
bool HabiConfigure(CNeuronBaseOCL*obj,CLayerDescription*d)
  {
   if(!obj||!d)
     {
      ReturnFalse
     }

   if(obj.Type()==defNeuronHabiVAEOCL)
      return(((CNeuronHabiVAEOCL*)obj).Configure(d));

   return(((CNeuronHabiLeafOCL*)obj).Configure(d));
  }
#endif
//+------------------------------------------------------------------+
