//+------------------------------------------------------------------+
//|                                         NeuroNet_AlphaMarket.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26450 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHA_MARKET_MQH
#define NEURONET_ALPHA_MARKET_MQH
#define AG_CONTEXT_METADATA 5
#define AG_LIMB_BITS 16
#define AG_LIMB_MASK 65535
#define AG_TIME_LIMBS 4

//+------------------------------------------------------------------+
//| AlphaMarketInteger - Encode exact integers in FP32 service words |
//+------------------------------------------------------------------+
void AlphaMarketInteger(float &data[],int offset,ulong value)
  {
   for(int i=0;i<AG_TIME_LIMBS;i++)
     {
      data[offset+i]=(float)((value>>(AG_LIMB_BITS*i))&AG_LIMB_MASK);
     }
  }
//+------------------------------------------------------------------+
//| SAlphaMarketStart - Earliest valid start for each window type    |
//+------------------------------------------------------------------+
struct SAlphaMarketStart
  {
   int               gen;
   int               qcm;
   int               prime;
  };
//+------------------------------------------------------------------+
//| CAlphaMarket - Store OHLCV rows and per-bar metadata separately  |
//+------------------------------------------------------------------+
class CAlphaMarket
  {
private:
   float             channels[];
   float             metadata[];
   SAlphaMarketStart first[];
   int               stride;
   int               ready;

public:
                     CAlphaMarket(void);
   bool              Prepare(const MqlRates &bars[],int end,bool reuse);
   bool              Valid(int end,int count,bool qcm) const;
   bool              Prime(int end,int count) const;
   bool              Slice(float &values[],int end,int count) const;
   bool              Context(float &context[],int end,int count) const;
  };
//+------------------------------------------------------------------+
//| CAlphaMarket - Start without a snapshot                          |
//+------------------------------------------------------------------+
CAlphaMarket::CAlphaMarket(void)
  {
   stride=0;
   ready=0;
  }
//+------------------------------------------------------------------+
//| Prepare - Extend immutable Study history or replace a snapshot   |
//+------------------------------------------------------------------+
bool CAlphaMarket::Prepare(const MqlRates &bars[],int end,bool reuse)
  {
   int size=reuse?ArraySize(bars):end;
   if(end<=0||end>ArraySize(bars)||size>INT_MAX/5)
     {
      ReturnFalse
     }
   if(!reuse||size!=stride)
      ready=0;
   if(size!=stride)
     {
      stride=0;
      if(ArrayResize(channels,5*size)!=5*size||
         ArrayResize(metadata,AG_CONTEXT_METADATA*size)!=AG_CONTEXT_METADATA*size||
         ArrayResize(first,size)!=size)
        {
         ReturnFalse
        }
      stride=size;
     }
//--- Only closed bars enter the cache. Each prefix has its own bounds.
   for(int i=ready;i<end;i++)
     {
      MqlRates bar=bars[i];
      if(i>0)
         first[i]=first[i-1];
      else
         ZeroMemory(first[i]);
      double sum=bar.open+bar.high+bar.low+bar.close;
      bool price=bar.open>0&&bar.close>0&&bar.high>=bar.low&&MathIsValidNumber(sum);
      if(!price||bar.spread<0)
         first[i].gen=i+1;
      if(i>0&&bar.time<=bars[i-1].time)
        {
         first[i].prime=i;
         first[i].qcm=i;
        }
      if(!price||bar.spread<0||bar.tick_volume<0)
         first[i].qcm=i+1;
      if(!price||bar.time<=0||bar.tick_volume<0||!MathIsValidNumber((float)sum))
         first[i].prime=i+1;
      channels[i]=(float)bar.open;
      channels[stride+i]=(float)bar.high;
      channels[2*stride+i]=(float)bar.low;
      channels[3*stride+i]=(float)bar.close;
      channels[4*stride+i]=(float)bar.tick_volume;
      int offset=i*AG_CONTEXT_METADATA;
      AlphaMarketInteger(metadata,offset,(ulong)bar.time);
      metadata[offset+AG_TIME_LIMBS]=(float)bar.spread;
     }
   ready=MathMax(ready,end);
   return(true);
  }
//+------------------------------------------------------------------+
//| Valid - Check the application-specific window in constant time   |
//+------------------------------------------------------------------+
bool CAlphaMarket::Valid(int end,int count,bool qcm) const
  {
   return(count>0&&end>=count&&end<=ready&&end-count>=(qcm?first[end-1].qcm:first[end-1].gen));
  }
//+------------------------------------------------------------------+
//| Prime - Check the normalization window independently of spread   |
//+------------------------------------------------------------------+
bool CAlphaMarket::Prime(int end,int count) const
  {
   return(count>0&&end>=count&&end<=ready&&end-count>=first[end-1].prime);
  }
//+------------------------------------------------------------------+
//| Slice - Copy five rows directly to the model's flat matrix       |
//+------------------------------------------------------------------+
bool CAlphaMarket::Slice(float &values[],int end,int count) const
  {
   if(count<=0||end<count||end>ready||ArraySize(values)<5*count)
     {
      ReturnFalse
     }
   for(int row=0;row<5;row++)
     {
      if(ArrayCopy(values,channels,row*count,row*stride+end-count,count)!=count)
        {
         ReturnFalse
        }
     }
   return(true);
  }
//+------------------------------------------------------------------+
//| Context - Copy packed timestamps and spreads as one block        |
//+------------------------------------------------------------------+
bool CAlphaMarket::Context(float &context[],int end,int count) const
  {
   if(count<=0||end<count||end>ready||ArraySize(context)-AG_CTX_SIZE<count*AG_CONTEXT_METADATA||
      ArrayCopy(context,metadata,AG_CTX_SIZE,(end-count)*AG_CONTEXT_METADATA,count*AG_CONTEXT_METADATA)!=count*AG_CONTEXT_METADATA)
     {
      ReturnFalse
     }
   return(true);
  }
#endif // NEURONET_ALPHA_MARKET_MQH
