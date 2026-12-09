//+------------------------------------------------------------------+
//|                                 NeuroNet_AlphaQCMApplication.mqh |
//|                                                     NeuroNet_DNG |
//|                           https://www.mql5.com/ru/articles/26115 |
//+------------------------------------------------------------------+
#ifndef NEURONET_ALPHAQCM_APPLICATION_MQH
#define NEURONET_ALPHAQCM_APPLICATION_MQH

#ifdef AQCM_ANALYTIC_PROFILE

//+------------------------------------------------------------------+
//| SAQCMProfileObservation - Keep the event and publication times   |
//+------------------------------------------------------------------+
struct SAQCMProfileObservation
  {
   datetime       observed;
   datetime       available;
   float          value;
  };

//+------------------------------------------------------------------+
//| UAQCMProfileFloat - Serialize a value by its binary32 bits       |
//+------------------------------------------------------------------+
union UAQCMProfileFloat
  {
   float          value;
   uint           bits;
  };

//+------------------------------------------------------------------+
//| SAQCMProfileSeries - Own the resources for one feature           |
//+------------------------------------------------------------------+
struct SAQCMProfileSeries
  {
   SAQCMProfileFeature      feature;
   int                      indicator;
   SAQCMProfileObservation observations[];
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileData - Read observations at closed-bar cutoffs   |
//+------------------------------------------------------------------+
class CAlphaQCMProfileData
  {
private:
   SAQCMProfileSeries m_series[];
   string             m_clock_symbol;
   ENUM_TIMEFRAMES    m_clock_period;
   int                m_window;
   string             m_error;
   string             m_identity;
   datetime           m_clock_opens[];
   datetime           m_cutoffs[];
   float              m_values[];
   datetime           m_cached_cutoffs[];
   float              m_cached_values[];

public:
//+------------------------------------------------------------------+
//| CAlphaQCMProfileData - Start with no configured features         |
//+------------------------------------------------------------------+
                     CAlphaQCMProfileData():m_window(0) {}
                    ~CAlphaQCMProfileData() { Clear(); }
   bool              Configure(const SAQCMProfileFeature &features[],const string clock_symbol,
                               const ENUM_TIMEFRAMES clock_period,const int window);
//--- 1 = valid, 0 = missing/stale, -1 = technical or invalid value.
//--- Window output is channel-major, oldest first. Value uses its cutoff directly.
   int               Window(const datetime boundary,float &out[]);
   int               Value(const int feature,const datetime boundary,float &out);
   int               ClockValue(const int feature,const datetime boundary,float &out);
   datetime          LastCutoff() const;
   string            Error() const { return(m_error); }
   string            Identity() const { return(m_identity); }
   string            CsvIdentity(const datetime cutoff);

private:
   void              Clear();
   bool              Setup(SAQCMProfileSeries &series);
   bool              LoadCsv(SAQCMProfileSeries &series);
   int               ReadClock(const datetime boundary,const int required,int &closed);
   int               ClockCutoffs(const datetime boundary);
   int               Read(const SAQCMProfileSeries &series,const datetime cutoff,float &out);
   int               ReadCsv(const SAQCMProfileSeries &series,const datetime cutoff,float &out);
   int               ReadNative(const SAQCMProfileSeries &series,const datetime cutoff,float &out);
   static int        Published(const SAQCMProfileSeries &series,const datetime cutoff);
   static string     CsvDigest(const SAQCMProfileSeries &series,const int count);
   bool              Fresh(const SAQCMProfileFeature &feature,const datetime observed,const datetime cutoff) const;
   int               HistoryStatus(const string source,const int error);
   int               Fail(const string message) { m_error=message; return(-1); }
   int               Missing(const string message) { m_error=message; return(0); }
   static datetime   CloseTime(const datetime open,const ENUM_TIMEFRAMES period);
   static bool       ParseTimestamp(const string text,datetime &value);
   static bool       ParseValue(const string text,float &value);
   static string     CsvLine(const uchar &bytes[],int &position);
   static int        ReadDigits(const string text,int &position);
   static string     IdentityField(const string value) { return(IntegerToString(StringLen(value))+":"+value); }
  };

//+------------------------------------------------------------------+
//| Clear - Release indicator handles and cached observations        |
//+------------------------------------------------------------------+
void CAlphaQCMProfileData::Clear()
  {
   for(int i=0;i<ArraySize(m_series);i++)
      if(m_series[i].indicator!=INVALID_HANDLE)
         IndicatorRelease(m_series[i].indicator);
   ArrayFree(m_series);
   ArrayFree(m_clock_opens);
   ArrayFree(m_cutoffs);
   ArrayFree(m_values);
   ArrayFree(m_cached_cutoffs);
   ArrayFree(m_cached_values);
   m_window=0;
   m_identity="";
  }

//+------------------------------------------------------------------+
//| Configure - Prepare the ordered features and decision clock      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::Configure(const SAQCMProfileFeature &features[],const string clock_symbol,
                                    const ENUM_TIMEFRAMES clock_period,const int window)
  {
   Clear();
   m_error="";
   const int count=ArraySize(features);
   if(count<=0||window<=0||window>=INT_MAX/count||clock_symbol==""||
      clock_period==PERIOD_CURRENT||PeriodSeconds(clock_period)<=0)
     {
      m_error="Invalid AlphaQCM profile geometry or clock";
      ReturnFalseEx(m_error)
     }
   ResetLastError();
   if(!SymbolSelect(clock_symbol,true))
     {
      m_error=StringFormat("Cannot select AlphaQCM clock symbol %s, error %d",clock_symbol,GetLastError());
      ReturnFalseEx(m_error)
     }
   if(ArrayResize(m_series,count)!=count)
     {
      m_error="Cannot allocate AlphaQCM profile features";
      ReturnFalseEx(m_error)
     }
   for(int i=0;i<count;i++)
      m_series[i].indicator=INVALID_HANDLE;
   string identity="AQCMProfileData/1|"+IdentityField(clock_symbol)+
                   StringFormat("|%d|%d|%d",clock_period,window,count);
   for(int i=0;i<count;i++)
     {
      m_series[i].feature=features[i];
      for(int prior=0;prior<i;prior++)
         if(features[prior].name==features[i].name)
           {
            m_error="Duplicate AlphaQCM feature name: "+features[i].name;
            Clear();
            ReturnFalseEx(m_error)
           }
      if(!Setup(m_series[i]))
        {
         Clear();
         ReturnFalseEx(m_error)
        }
      identity+="|"+IdentityField(features[i].name)+"|"+IdentityField(features[i].symbol)+"|"+
                IdentityField(features[i].location)+"|"+IdentityField(features[i].units)+
                StringFormat("|%d|%d|%d|%d",features[i].source,features[i].timeframe,features[i].buffer,
                             features[i].max_age_seconds);
     }
   m_clock_symbol=clock_symbol;
   m_clock_period=clock_period;
   m_window=window;
   m_identity=identity;
   return(true);
  }

//+------------------------------------------------------------------+
//| Setup - Validate and open a feature's source                     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::Setup(SAQCMProfileSeries &series)
  {
   const SAQCMProfileFeature feature=series.feature;
   if(feature.name==""||feature.source<AQCM_FEATURE_OPEN||feature.source>AQCM_FEATURE_CSV||
      feature.max_age_seconds<0)
     {
      m_error="Invalid AlphaQCM feature declaration: "+feature.name;
      ReturnFalseEx(m_error)
     }
   if(feature.source==AQCM_FEATURE_CSV)
      return(LoadCsv(series));
   ResetLastError();
   if(feature.symbol==""||feature.timeframe==PERIOD_CURRENT||PeriodSeconds(feature.timeframe)<=0||
      !SymbolSelect(feature.symbol,true))
     {
      m_error=StringFormat("Invalid source symbol or period for %s, error %d",feature.name,GetLastError());
      ReturnFalseEx(m_error)
     }
   if(feature.source==AQCM_FEATURE_INDICATOR)
     {
      if(feature.location==""||feature.buffer<0)
        {
         m_error="Invalid custom indicator name or buffer for "+feature.name;
         ReturnFalseEx(m_error)
        }
      // The configured default-input buffer must be causal and stable after bar close.
      // Strategy Tester deployments with a dynamic name must declare tester_indicator.
      ResetLastError();
      series.indicator=iCustom(feature.symbol,feature.timeframe,feature.location);
      if(series.indicator==INVALID_HANDLE)
        {
         m_error=StringFormat("Cannot load custom indicator %s for %s, error %d",
                              feature.location,feature.name,GetLastError());
         ReturnFalseEx(m_error)
        }
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| LoadCsv - Snapshot a strict observation/publication CSV          |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::LoadCsv(SAQCMProfileSeries &series)
  {
//--- UTF-8 FILE_COMMON with header observation,availability,value and no quoting.
//--- Times are broker-clock YYYY.MM.DD HH:MM:SS or integer datetime seconds.
//--- Both timestamp columns increase strictly and availability is at or after observation.
   const string location=series.feature.location;
   uchar bytes[];
   ResetLastError();
   const long size=FileLoad(location,bytes,FILE_COMMON);
   if(size<0)
     {
      m_error=StringFormat("Cannot read AlphaQCM CSV %s, error %d",location,GetLastError());
      ReturnFalseEx(m_error)
     }
   int position=(size>=3&&bytes[0]==0xEF&&bytes[1]==0xBB&&bytes[2]==0xBF)?3:0;
   if(CsvLine(bytes,position)!="observation,availability,value")
     {
      m_error="Invalid AlphaQCM CSV header in "+location;
      ReturnFalseEx(m_error)
     }
   int count=0;
   datetime previous_observed=0;
   datetime previous_available=0;
   string columns[];
   while(position<size)
     {
      const string line=CsvLine(bytes,position);
      SAQCMProfileObservation row;
      if(StringSplit(line,',',columns)!=3||!ParseTimestamp(columns[0],row.observed)||
         !ParseTimestamp(columns[1],row.available)||!ParseValue(columns[2],row.value)||
         row.observed<=previous_observed||row.available<=previous_available||row.available<row.observed)
        {
         m_error=StringFormat("Invalid AlphaQCM CSV row %d in %s",count+2,location);
         ReturnFalseEx(m_error)
        }
      if(ArrayResize(series.observations,count+1,1024)!=count+1)
        {
         m_error="Cannot allocate AlphaQCM CSV observations for "+location;
         ReturnFalseEx(m_error)
        }
      series.observations[count++]=row;
      previous_observed=row.observed;
      previous_available=row.available;
     }
   if(count==0)
     {
      m_error="No AlphaQCM CSV observations in "+location;
      ReturnFalseEx(m_error)
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| CsvLine - Read LF or CRLF without accepting embedded nulls       |
//+------------------------------------------------------------------+
string CAlphaQCMProfileData::CsvLine(const uchar &bytes[],int &position)
  {
   const int start=position;
   const int size=ArraySize(bytes);
   bool valid=true;
   while(position<size&&bytes[position]!='\n')
     {
      valid=(valid&&bytes[position]!=0);
      position++;
     }
   int end=position;
   if(position<size)
      position++;
   if(end>start&&bytes[end-1]=='\r')
      end--;
   return(valid&&end>start?CharArrayToString(bytes,start,end-start,CP_UTF8):"");
  }

//+------------------------------------------------------------------+
//| ReadDigits - Consume ASCII decimal digits                        |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ReadDigits(const string text,int &position)
  {
   const int start=position;
   for(;position<StringLen(text);position++)
     {
      const ushort character=StringGetCharacter(text,position);
      if(character<'0'||character>'9')
         break;
     }
   return(position-start);
  }

//+------------------------------------------------------------------+
//| ParseTimestamp - Reject normalized or partial timestamp strings  |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::ParseTimestamp(const string text,datetime &value)
  {
   const int length=StringLen(text);
   if(length<=0)
      return(false);
   int position=0;
   if(ReadDigits(text,position)==length)
     {
      if(length>12)
         return(false);
      value=(datetime)StringToInteger(text);
      return(value>0&&value<=D'3000.12.31 23:59:59');
     }
   if(length!=19)
      return(false);
   value=StringToTime(text);
   return(value>0&&TimeToString(value,TIME_DATE|TIME_SECONDS)==text);
  }

//+------------------------------------------------------------------+
//| ParseValue - Validate a finite decimal that fits a float         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::ParseValue(const string text,float &value)
  {
   const int length=StringLen(text);
   if(length<=0)
      return(false);
   int position=0;
   ushort character=StringGetCharacter(text,position);
   if(character=='+'||character=='-')
      position++;
   int digits=ReadDigits(text,position);
   if(position<length&&StringGetCharacter(text,position)=='.')
     {
      position++;
      digits+=ReadDigits(text,position);
     }
   if(digits==0)
      return(false);
   if(position<length)
     {
      character=StringGetCharacter(text,position++);
      if((character!='e'&&character!='E')||position>=length)
         return(false);
      character=StringGetCharacter(text,position);
      if(character=='+'||character=='-')
         position++;
      if(ReadDigits(text,position)==0||position!=length)
         return(false);
     }
   const double parsed=StringToDouble(text);
   if(!MathIsValidNumber(parsed)||MathAbs(parsed)>FLT_MAX)
      return(false);
   value=(float)parsed;
   return(MathIsValidNumber(value));
  }

//+------------------------------------------------------------------+
//| CloseTime - Find when a native observation becomes available     |
//+------------------------------------------------------------------+
datetime CAlphaQCMProfileData::CloseTime(const datetime open,const ENUM_TIMEFRAMES period)
  {
   if(open<=0)
      return(0);
   if(period!=PERIOD_MN1)
      return(open+PeriodSeconds(period));
   MqlDateTime date;
   if(!TimeToStruct(open,date))
      return(0);
   date.day=1;
   date.hour=0;
   date.min=0;
   date.sec=0;
   if(++date.mon>12)
     {
      date.mon=1;
      date.year++;
     }
   return(StructToTime(date));
  }

//+------------------------------------------------------------------+
//| HistoryStatus - Distinguish absent observations and API errors   |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::HistoryStatus(const string source,const int error)
  {
   if(error==0||error==ERR_HISTORY_NOT_FOUND||error==ERR_INDICATOR_DATA_NOT_FOUND)
      return(Missing("Missing AlphaQCM observations for "+source));
   return(Fail(StringFormat("Cannot read AlphaQCM history for %s, error %d",source,error)));
  }

//+------------------------------------------------------------------+
//| ReadClock - Copy the needed closed clock bars at a boundary      |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ReadClock(const datetime boundary,const int required,int &closed)
  {
   const datetime end=boundary-1;
   ResetLastError();
   const int copied=CopyTime(m_clock_symbol,m_clock_period,end,required+1,m_clock_opens);
   const int error=GetLastError();
   if(copied<required)
      return(HistoryStatus(m_clock_symbol,error));
   closed=copied;
   if(CloseTime(m_clock_opens[closed-1],m_clock_period)>boundary)
      closed--;
   if(closed<required)
      return(Missing("Insufficient closed bars on the AlphaQCM clock"));
   return(1);
  }

//+------------------------------------------------------------------+
//| ClockCutoffs - Record closed clock bars in chronological order   |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ClockCutoffs(const datetime boundary)
  {
   int closed=0;
   const int status=ReadClock(boundary,m_window,closed);
   if(status!=1)
      return(status);
   if(ArrayResize(m_cutoffs,m_window)!=m_window)
      return(Fail("Cannot allocate AlphaQCM clock cutoffs"));
   for(int i=0;i<m_window;i++)
     {
      const datetime close=CloseTime(m_clock_opens[closed-m_window+i],m_clock_period);
      if(close<=0||close>boundary||(i>0&&close<=m_cutoffs[i-1]))
         return(Fail("Invalid ordering in AlphaQCM clock history"));
      m_cutoffs[i]=close;
     }
   return(1);
  }

//+------------------------------------------------------------------+
//| Window - Build a transactional channel-major market window       |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::Window(const datetime boundary,float &out[])
  {
   m_error="";
   if(m_window<=0||boundary<=0||ArrayGetAsSeries(out))
      return(Fail("Invalid AlphaQCM window or decision boundary"));
   const int status=ClockCutoffs(boundary);
   if(status!=1)
      return(status);
   const int channels=ArraySize(m_series);
   const int count=channels*m_window;
   if(ArrayResize(m_values,count)!=count)
      return(Fail("Cannot allocate AlphaQCM market window"));
   const int cached=ArraySize(m_cached_cutoffs);
   int previous=0;
   for(int i=0;i<m_window;i++)
     {
      const datetime cutoff=m_cutoffs[i];
      while(previous<cached&&m_cached_cutoffs[previous]<cutoff)
         previous++;
      const bool reused=(previous<cached&&m_cached_cutoffs[previous]==cutoff);
      for(int channel=0;channel<channels;channel++)
        {
         const int offset=channel*m_window;
         if(reused)
            m_values[offset+i]=m_cached_values[offset+previous];
         else
           {
            const int read=Read(m_series[channel],cutoff,m_values[offset+i]);
            if(read!=1)
               return(read);
           }
        }
     }
   if(ArrayResize(out,count)!=count||ArraySize(out)!=count||ArrayCopy(out,m_values,0,0,count)!=count)
      return(Fail("Cannot publish AlphaQCM market window"));
   ArraySwap(m_cached_cutoffs,m_cutoffs);
   ArraySwap(m_cached_values,m_values);
   return(1);
  }

//+------------------------------------------------------------------+
//| LastCutoff - Return the newest slot of the last valid window     |
//+------------------------------------------------------------------+
datetime CAlphaQCMProfileData::LastCutoff() const
  {
   const int count=ArraySize(m_cached_cutoffs);
   return(count>0?m_cached_cutoffs[count-1]:0);
  }

//+------------------------------------------------------------------+
//| CsvIdentity - Fingerprint data published by a saved boundary     |
//+------------------------------------------------------------------+
string CAlphaQCMProfileData::CsvIdentity(const datetime cutoff)
  {
   m_error="";
   if(m_window<=0||cutoff<0)
     {
      m_error="Invalid AlphaQCM CSV identity boundary";
      return("");
     }
   string identity="AQCMCsv/1";
   for(int i=0;i<ArraySize(m_series);i++)
     {
      if(m_series[i].feature.source!=AQCM_FEATURE_CSV)
         continue;
      const int count=Published(m_series[i],cutoff);
      const string digest=CsvDigest(m_series[i],count);
      if(digest=="")
        {
         m_error="Cannot fingerprint AlphaQCM CSV observations for "+m_series[i].feature.name;
         return("");
        }
      identity+=StringFormat("|%d|%d|%s",i,count,digest);
     }
   return(identity);
  }

//+------------------------------------------------------------------+
//| Value - Read one feature at the requested cutoff                 |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::Value(const int feature,const datetime boundary,float &out)
  {
   m_error="";
   if(m_window<=0||feature<0||feature>=ArraySize(m_series)||boundary<=0)
      return(Fail("Invalid AlphaQCM feature index or observation cutoff"));
   return(Read(m_series[feature],boundary,out));
  }

//+------------------------------------------------------------------+
//| ClockValue - Read a feature at the newest closed clock slot      |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ClockValue(const int feature,const datetime boundary,float &out)
  {
   m_error="";
   if(m_window<=0||feature<0||feature>=ArraySize(m_series)||boundary<=0)
      return(Fail("Invalid AlphaQCM feature index or clock boundary"));
   int closed=0;
   const int status=ReadClock(boundary,1,closed);
   if(status!=1)
      return(status);
   const datetime cutoff=CloseTime(m_clock_opens[closed-1],m_clock_period);
   if(cutoff<=0||cutoff>boundary)
      return(Fail("Invalid cutoff in AlphaQCM clock history"));
   return(Read(m_series[feature],cutoff,out));
  }

//+------------------------------------------------------------------+
//| Read - Dispatch the causal lookup for the configured source      |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::Read(const SAQCMProfileSeries &series,const datetime cutoff,float &out)
  {
   if(series.feature.source==AQCM_FEATURE_CSV)
      return(ReadCsv(series,cutoff,out));
   return(ReadNative(series,cutoff,out));
  }

//+------------------------------------------------------------------+
//| Fresh - Test an observation against the profile's age bound      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileData::Fresh(const SAQCMProfileFeature &feature,const datetime observed,
                                const datetime cutoff) const
  {
   return(observed<=cutoff&&cutoff-observed<=feature.max_age_seconds);
  }

//+------------------------------------------------------------------+
//| ReadCsv - Select the most recent published and fresh observation |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ReadCsv(const SAQCMProfileSeries &series,const datetime cutoff,float &out)
  {
   const int count=Published(series,cutoff);
   if(count==0)
      return(Missing("No published AlphaQCM CSV observation for "+series.feature.name));
   if(!Fresh(series.feature,series.observations[count-1].observed,cutoff))
      return(Missing("Stale AlphaQCM CSV observation for "+series.feature.name));
   out=series.observations[count-1].value;
   return(1);
  }

//+------------------------------------------------------------------+
//| Published - Count observations available at an inclusive cutoff  |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::Published(const SAQCMProfileSeries &series,const datetime cutoff)
  {
   int first=0;
   int end=ArraySize(series.observations);
   while(first<end)
     {
      const int middle=first+(end-first)/2;
      if(series.observations[middle].available<=cutoff)
         first=middle+1;
      else
         end=middle;
     }
   return(first);
  }

//+------------------------------------------------------------------+
//| CsvDigest - Hash canonical observation timestamps and values     |
//+------------------------------------------------------------------+
string CAlphaQCMProfileData::CsvDigest(const SAQCMProfileSeries &series,const int count)
  {
   const int row_size=2*sizeof(datetime)+sizeof(float);
   if(count>(INT_MAX-1)/row_size)
      return("");
   const int size=1+count*row_size;
   uchar bytes[];
   if(ArrayResize(bytes,size)!=size)
      return("");
   bytes[0]=1;
   int position=1;
   for(int i=0;i<count;i++)
     {
      const ulong observed=(ulong)series.observations[i].observed;
      const ulong available=(ulong)series.observations[i].available;
      UAQCMProfileFloat value;
      value.value=series.observations[i].value;
      for(int byte=0;byte<sizeof(datetime);byte++)
         bytes[position++]=(uchar)(observed>>(8*byte));
      for(int byte=0;byte<sizeof(datetime);byte++)
         bytes[position++]=(uchar)(available>>(8*byte));
      for(int byte=0;byte<sizeof(float);byte++)
         bytes[position++]=(uchar)(value.bits>>(8*byte));
     }
   uchar key[];
   uchar digest[];
   if(CryptEncode(CRYPT_HASH_SHA256,bytes,key,digest)!=32)
      return("");
   string hex="";
   for(int i=0;i<ArraySize(digest);i++)
      hex+=StringFormat("%02x",digest[i]);
   return(hex);
  }

//+------------------------------------------------------------------+
//| ReadNative - Read a completed bar or its exact indicator slot    |
//+------------------------------------------------------------------+
int CAlphaQCMProfileData::ReadNative(const SAQCMProfileSeries &series,const datetime cutoff,float &out)
  {
   const SAQCMProfileFeature feature=series.feature;
   MqlRates rates[2];
   const datetime end=cutoff-1;
   ResetLastError();
   const int copied=CopyRates(feature.symbol,feature.timeframe,end,2,rates);
   const int error=GetLastError();
   if(copied<=0)
      return(HistoryStatus(feature.name,error));
   int index=copied-1;
   datetime closed=CloseTime(rates[index].time,feature.timeframe);
   if(closed>cutoff&&index>0)
     {
      index--;
      closed=CloseTime(rates[index].time,feature.timeframe);
     }
   if(closed<=0)
      return(Fail("Invalid AlphaQCM native timestamp for "+feature.name));
   if(!Fresh(feature,closed,cutoff))
      return(Missing("No fresh closed AlphaQCM observation for "+feature.name));

   double value=0;
   switch(feature.source)
     {
      case AQCM_FEATURE_OPEN:
         value=rates[index].open;
         break;
      case AQCM_FEATURE_HIGH:
         value=rates[index].high;
         break;
      case AQCM_FEATURE_LOW:
         value=rates[index].low;
         break;
      case AQCM_FEATURE_CLOSE:
         value=rates[index].close;
         break;
      case AQCM_FEATURE_VOLUME:
         value=(double)rates[index].tick_volume;
         break;
      case AQCM_FEATURE_INDICATOR:
        {
         double buffer[1];
         const datetime open=rates[index].time;
         ResetLastError();
         if(CopyBuffer(series.indicator,feature.buffer,open,open,buffer)!=1)
            return(HistoryStatus(feature.name,GetLastError()));
         value=buffer[0];
         if(value==EMPTY_VALUE)
            return(Missing("Empty AlphaQCM indicator value for "+feature.name));
         break;
        }
      default:
         return(Fail("Unsupported AlphaQCM native source for "+feature.name));
     }
   if(!MathIsValidNumber(value)||MathAbs(value)>FLT_MAX)
      return(Fail("Non-finite or out-of-range AlphaQCM value for "+feature.name));
   out=(float)value;
   return(1);
  }

#define AQCM_ANALYSIS_FORMAT 0x41515003
#define AQCM_ANALYSIS_INFERENCE_FORMAT 0x41515002

//+------------------------------------------------------------------+
//| CAlphaQCMProfileApplication - Run the analytical advisor         |
//+------------------------------------------------------------------+
class CAlphaQCMProfileApplication
  {
private:
   CAlphaQCMProfileData    m_data;
   CAlphaQCMProfileSearch  m_search;
   CAlphaQCMProfileLearner m_learner;
   CAlphaQCMProfileHeads   m_heads;
   string                  m_fields[];
   int                     m_inference_fields;
   datetime                m_schedule[];
   datetime                m_last;
   datetime                m_pool_boundary;
   datetime                m_first;
   datetime                m_until;
   int                     m_next;
   int                     m_schedule_attempts;
   int                     m_horizon;
   int                     m_inputs;
   int                     m_outputs;
   int                     m_report;
   bool                    m_failed;
   bool                    m_done;
   bool                    m_study;

public:
                      CAlphaQCMProfileApplication(void);
                     ~CAlphaQCMProfileApplication(void);
   int                Init(const bool study);
   void               OfflineStep(void);
   void               Test(void);

private:
   bool               Fail(const string message);
   bool               Describe(void);
   void               Field(const string name,const string value);
   bool               ConfigureModel(CAlphaQCMProfileSearch &search,CAlphaQCMProfileHeads &heads,
                                     CAlphaQCMProfileLearner &learner);
   bool               Input(const float &window[],float &model_input[]);
   bool               Fit(const datetime boundary,const float &window[]);
   bool               Sample(const datetime boundary);
   void               PredictBoundary(const datetime boundary);
   bool               CheckProfile(const int handle,const bool prior_allowed,bool &prior);
   bool               ReadState(const int handle,CAlphaQCMProfileSearch &search,CAlphaQCMProfileHeads &heads,
                                CAlphaQCMProfileLearner &learner,const bool restore,const bool prior,
                                datetime &last,datetime &pool_boundary);
   bool               WriteState(const int handle);
   bool               Save(void);
   bool               Load(void);
  };

//+------------------------------------------------------------------+
//| CAlphaQCMProfileApplication - Initialize the analytical advisor  |
//+------------------------------------------------------------------+
CAlphaQCMProfileApplication::CAlphaQCMProfileApplication(void) :
   m_inference_fields(0),m_last(0),m_pool_boundary(0),m_first(0),m_until(0),m_next(0),m_schedule_attempts(0),
   m_horizon(0),m_inputs(0),m_outputs(0),m_report(INVALID_HANDLE),m_failed(false),m_done(false),m_study(false)
  {
  }

//+------------------------------------------------------------------+
//| ~CAlphaQCMProfileApplication - Close the analysis report         |
//+------------------------------------------------------------------+
CAlphaQCMProfileApplication::~CAlphaQCMProfileApplication(void)
  {
   if(m_report!=INVALID_HANDLE)
      FileClose(m_report);
  }

//+------------------------------------------------------------------+
//| Fail - Record a controlled analytical failure                    |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Fail(const string message)
  {
   m_failed=true;
   Print("AlphaQCM profile ",AQCMProfileName," TECHNICAL_ERROR ",message);
   ReturnFalse
  }

//+------------------------------------------------------------------+
//| Field - Record one ordered profile field                         |
//+------------------------------------------------------------------+
void CAlphaQCMProfileApplication::Field(const string name,const string value)
  {
   int index=ArraySize(m_fields);
   if(ArrayResize(m_fields,index+1,64)==index+1)
      m_fields[index]=name+"="+value;
   else
      m_failed=true;
  }

//+------------------------------------------------------------------+
//| Describe - Validate and serialize the configured profile         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Describe(void)
  {
   int channels=ArraySize(AQCMProfileFeatures);
   if(StringLen(AQCMProfileName)==0||StringLen(AQCMProfileDataVersion)==0)
      return(Fail("profile.name and data.version are required"));
   if(channels<1||AQCMProfileWindow<2||AQCMProfileWindow>4096)
      return(Fail("features/window: expected at least one feature and a window of 2..4096"));
   if(AQCMProfileSearchFeature<0||AQCMProfileSearchFeature>=channels ||
      AQCMProfileSearchHorizon<1||AQCMProfileSearchHorizon>=AQCMProfileWindow)
      return(Fail("search.feature or search.horizon is outside the profile"));
   if(ArraySize(AQCMProfileOutputs)<1||ArraySize(AQCMProfileTargets)<1)
      return(Fail("outputs and targets must be declared"));
   Field("profile.name",AQCMProfileName);
   Field("data.version",AQCMProfileDataVersion);
   Field("data.clock",AQCMProfileClock);
   Field("data.period",IntegerToString(AQCMProfilePeriod));
   Field("data.window",IntegerToString(AQCMProfileWindow));
   for(int i=0;i<channels;i++)
     {
      string key=StringFormat("feature[%d].",i);
      Field(key+"name",AQCMProfileFeatures[i].name);
      Field(key+"source",IntegerToString(AQCMProfileFeatures[i].source));
      Field(key+"symbol",AQCMProfileFeatures[i].symbol);
      Field(key+"period",IntegerToString(AQCMProfileFeatures[i].timeframe));
      Field(key+"location",AQCMProfileFeatures[i].location);
      Field(key+"buffer",IntegerToString(AQCMProfileFeatures[i].buffer));
      Field(key+"max_age_seconds",IntegerToString(AQCMProfileFeatures[i].max_age_seconds));
      Field(key+"units",AQCMProfileFeatures[i].units);
     }
   Field("search.feature",IntegerToString(AQCMProfileSearchFeature));
   Field("search.horizon",IntegerToString(AQCMProfileSearchHorizon));
   Field("search.budget",IntegerToString(AQCMProfileBudget));
   Field("search.max_tokens",IntegerToString(AQCMProfileMaxTokens));
   Field("search.pool",IntegerToString(AQCMProfilePool));
   Field("search.score",IntegerToString(AQCMProfileScore));
   Field("search.seed",IntegerToString((long)AQCMProfileSeed));
   for(int i=0;i<ArraySize(AQCMProfileOperators);i++)
      Field(StringFormat("operator[%d]",i),IntegerToString(AQCMProfileOperators[i]));
   for(int i=0;i<ArraySize(AQCMProfileHidden);i++)
      Field(StringFormat("hidden[%d]",i),IntegerToString(AQCMProfileHidden[i]));
   for(int i=0;i<ArraySize(AQCMProfileOutputs);i++)
     {
      string key=StringFormat("head[%d].",i);
      Field(key+"name",AQCMProfileOutputs[i].name);
      Field(key+"loss",IntegerToString(AQCMProfileOutputs[i].loss));
      Field(key+"weight",DoubleToString(AQCMProfileOutputs[i].weight,16));
      Field(key+"size",IntegerToString(AQCMProfileOutputs[i].size));
      if(AQCMProfileOutputs[i].size<1||AQCMProfileOutputs[i].size>256)
         return(Fail(key+"size must be 1..256"));
      m_outputs+=AQCMProfileOutputs[i].size;
     }
   if(m_outputs!=ArraySize(AQCMProfileTargets))
      return(Fail("targets: declare one target for each output element"));
   int target_index=0;
   for(int h=0;h<ArraySize(AQCMProfileOutputs);h++)
      for(int j=0;j<AQCMProfileOutputs[h].size;j++,target_index++)
        {
         SAQCMProfileTarget target=AQCMProfileTargets[target_index];
         string key=StringFormat("target[%d].",target_index);
         if(target.name=="" || target.feature<0||target.feature>=channels ||
            target.horizon<1||target.horizon>=AQCMProfileWindow ||
            (target.kind!=AQCM_TARGET_RETURN&&target.kind!=AQCM_TARGET_POSITIVE))
            return(Fail(key+"invalid name, feature, horizon or kind"));
         if(AQCMProfileOutputs[h].loss==AQCM_PROFILE_BCE&&target.kind!=AQCM_TARGET_POSITIVE)
            return(Fail(key+"BCE requires a binary target"));
         for(int k=0;k<target_index;k++)
            if(AQCMProfileTargets[k].name==target.name)
               return(Fail(key+"duplicate name"));
         m_horizon=MathMax(m_horizon,target.horizon);
         Field(key+"name",target.name);
         Field(key+"feature",IntegerToString(target.feature));
         Field(key+"horizon",IntegerToString(target.horizon));
         Field(key+"kind",IntegerToString(target.kind));
        }
   m_inputs=channels*AQCMProfileWindow+2*AQCMProfilePool;
   m_inference_fields=ArraySize(m_fields);
   Field("search.gpu.candidates",IntegerToString(AQCMProfileLearning.candidates));
   Field("search.gpu.capacity",IntegerToString(AQCMProfileLearning.capacity));
   Field("search.gpu.batch",IntegerToString(AQCMProfileLearning.batch));
   Field("search.gpu.quantiles",IntegerToString(AQCMProfileLearning.quantiles));
   Field("search.gpu.target_quantiles",IntegerToString(AQCMProfileLearning.target_quantiles));
   Field("search.gpu.embedding",IntegerToString(AQCMProfileLearning.embedding));
   Field("search.gpu.hidden",IntegerToString(AQCMProfileLearning.hidden));
   Field("search.gpu.frequencies",IntegerToString(AQCMProfileLearning.frequencies));
   Field("search.gpu.points",IntegerToString(AQCMProfileLearning.points));
   Field("search.gpu.sync",IntegerToString(AQCMProfileLearning.sync));
   Field("search.gpu.epsilon",DoubleToString(AQCMProfileLearning.epsilon,16));
   Field("search.gpu.bonus",DoubleToString(AQCMProfileLearning.bonus,16));
   Field("search.gpu.gamma",DoubleToString(AQCMProfileLearning.gamma,16));
   Field("search.gpu.kappa",DoubleToString(AQCMProfileLearning.kappa,16));
   Field("search.gpu.position_scale",DoubleToString(AQCMProfileLearning.position_scale,16));
   return(!m_failed);
  }

//+------------------------------------------------------------------+
//| ConfigureModel - Configure the search and output model           |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::ConfigureModel(CAlphaQCMProfileSearch &search,CAlphaQCMProfileHeads &heads,
                                                  CAlphaQCMProfileLearner &learner)
  {
   if(!search.Configure(AQCMProfileOperators,ArraySize(AQCMProfileFeatures),AQCMProfileWindow,
                        AQCMProfileMaxTokens,AQCMProfileBudget,AQCMProfilePool,
                        AQCMProfileSearchHorizon,AQCMProfileSeed,AQCMProfileScore))
      return(Fail("invalid search grammar, budget, pool size or horizon"));
   int arity[];
   int lookback[];
   if(!search.Grammar(arity,lookback)||
      !learner.Configure(AQCMProfileLearning,AQCMProfileMaxTokens,AQCMProfileWindow,
                         AQCMProfileBudget,ArraySize(AQCMProfileFeatures),arity,lookback,AQCMProfileSeed))
      return(Fail("invalid GPU search learning configuration"));
   if(!heads.Configure(AQCMProfileOutputs,AQCMProfileHidden,m_inputs,AQCMProfileSeed))
      return(Fail(heads.Error()));
   return(true);
  }

//+------------------------------------------------------------------+
//| Init - Initialize the requested analytical mode                  |
//+------------------------------------------------------------------+
int CAlphaQCMProfileApplication::Init(const bool study)
  {
   m_study=study;
   if(!Describe())
      return(INIT_PARAMETERS_INCORRECT);
   string model_name=ModelFile,report_name=ProfileOutput;
   StringToLower(model_name);
   StringToLower(report_name);
   if(StringLen(model_name)<4||StringSubstr(model_name,StringLen(model_name)-3)!=".nn" ||
      (!study&&(StringLen(report_name)<5||StringSubstr(report_name,StringLen(report_name)-4)!=".csv")))
     {
      Fail("ModelFile requires a .nn extension and ProfileOutput requires a .csv extension");
      return(INIT_PARAMETERS_INCORRECT);
     }
   if(!m_data.Configure(AQCMProfileFeatures,AQCMProfileClock,AQCMProfilePeriod,AQCMProfileWindow))
     {
      Fail(m_data.Error());
      return(INIT_FAILED);
     }
   if((!study||ProfileContinue) ? !Load() : !ConfigureModel(m_search,m_heads,m_learner))
      return(INIT_FAILED);
   if(study||ProfileTestFrom!=0||ProfileTestUntil!=0)
     {
      m_first=(study ? (ProfileContinue ? m_last+1 : ProfileStudyFrom) : ProfileTestFrom);
      m_until=(study ? ProfileStudyUntil : ProfileTestUntil);
      datetime now=TimeCurrent();
      if(!MQLInfoInteger(MQL_TESTER)&&!TerminalInfoInteger(TERMINAL_CONNECTED))
         now=TimeLocal();
      if(m_first<=0||m_first>=m_until||m_until>now||(!study&&m_first<=m_last))
        {
         Fail(study ? "Study interval must be nonempty and end in available history" :
                      "offline Test interval must begin after training and end in available history");
         return(INIT_PARAMETERS_INCORRECT);
        }
      if(!EventSetTimer(1))
        {
         Fail("could not start the offline profile timer");
         return(INIT_FAILED);
        }
     }
   if(!study)
     {
      m_report=FileOpen(ProfileOutput,FILE_WRITE|FILE_CSV|FILE_ANSI|FILE_COMMON,',',CP_UTF8);
      if(m_report==INVALID_HANDLE ||
         FileWrite(m_report,"profile","boundary","status","head","target","instrument","value")==0)
        {
         Fail("could not write ProfileOutput");
         return(INIT_FAILED);
        }
     }
   Print("AlphaQCM profile ",AQCMProfileName," READY ",m_data.Identity());
   return(INIT_SUCCEEDED);
  }

//+------------------------------------------------------------------+
//| Input - Build the normalized model input                         |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Input(const float &window[],float &model_input[])
  {
   float factors[];
   bool valid[];
   if(!m_search.Apply(window,factors,valid))
      return(Fail("could not apply the fitted formula pool"));
   if(ArraySize(factors)!=AQCMProfilePool||ArraySize(valid)!=AQCMProfilePool ||
      ArrayResize(model_input,m_inputs)!=m_inputs)
      return(Fail("invalid network input shape"));
   int raw=ArraySize(window);
   for(int offset=0;offset<raw;offset+=AQCMProfileWindow)
     {
      float minimum=window[offset],maximum=minimum;
      for(int i=1;i<AQCMProfileWindow;i++)
        {
         minimum=MathMin(minimum,window[offset+i]);
         maximum=MathMax(maximum,window[offset+i]);
        }
      double span=(double)maximum-minimum;
      for(int i=0;i<AQCMProfileWindow;i++)
         model_input[offset+i]=(span>0.0 ? (float)(((double)window[offset+i]-minimum)/span) : 0.0f);
     }
   for(int i=0;i<AQCMProfilePool;i++)
     {
      model_input[raw+i]=(valid[i] ? (float)MathTanh(factors[i]) : 0.0f);
      model_input[raw+AQCMProfilePool+i]=(valid[i] ? 1.0f : 0.0f);
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| Fit - Search and fit factors on the pinned window                |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Fit(const datetime boundary,const float &window[])
  {
   float labels[];
   bool valid[];
   int length=AQCMProfileWindow;
   if(ArrayResize(labels,length)!=length||ArrayResize(valid,length)!=length)
      return(Fail("could not allocate search labels"));
   int offset=AQCMProfileSearchFeature*length;
   for(int i=0;i<length;i++)
     {
      valid[i]=false;
      labels[i]=0.0f;
      int future=i+AQCMProfileSearchHorizon;
      if(future>=length||window[offset+i]==0.0f)
         continue;
      labels[i]=(float)((double)window[offset+future]/window[offset+i]-1.0);
      valid[i]=MathIsValidNumber(labels[i]);
     }
   if(!m_learner.Start(boundary)||!m_search.Select(window,labels,valid,GetPointer(m_learner)))
      return(Fail("GPU Replay and Q/IQN search did not publish a fitted pool"));
   m_pool_boundary=boundary;
   PrintFormat("AlphaQCM profile %s POOL_READY %s attempts=%d factors=%d replay=%I64u q_iqn_updates=%I64u target_syncs=%I64u",
               AQCMProfileName,TimeToString(boundary),m_search.Attempts(),m_search.Count(),
               m_learner.Verified(),m_learner.Updates(),m_learner.Syncs());
   return(true);
  }

//+------------------------------------------------------------------+
//| Sample - Train after the required labels are available           |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Sample(const datetime boundary)
  {
   float window[];
   if(m_pool_boundary==0)
     {
      int status=m_data.Window(boundary,window);
      if(status<0)
         return(Fail(m_data.Error()));
      if(status==0)
        {
         Print("AlphaQCM profile SKIP ",TimeToString(boundary)," ",m_data.Error());
         return(true);
        }
      return(Fit(boundary,window));
     }
   // Reconstruct the historical example with the same frozen factors.
   datetime clock[];
   int shift=iBarShift(AQCMProfileClock,AQCMProfilePeriod,boundary,true);
   if(shift<0||CopyTime(AQCMProfileClock,AQCMProfilePeriod,shift,m_horizon+1,clock)!=m_horizon+1)
      return(Fail("Study decision history is unavailable"));
   datetime decision=clock[0];
   if(decision<m_pool_boundary)
      return(true);
   int status=m_data.Window(decision,window);
   if(status<0)
      return(Fail(m_data.Error()));
   if(status==0)
     {
      Print("AlphaQCM profile SKIP ",TimeToString(decision)," ",m_data.Error());
      return(true);
     }
   float model_input[],target[];
   bool valid[];
   if(!Input(window,model_input)||ArrayResize(target,m_outputs)!=m_outputs||ArrayResize(valid,m_outputs)!=m_outputs)
      return(Fail("could not prepare Study sample"));
   int present=0;
   for(int i=0;i<m_outputs;i++)
     {
      SAQCMProfileTarget definition=AQCMProfileTargets[i];
      float first=window[definition.feature*AQCMProfileWindow+AQCMProfileWindow-1];
      float last=0;
      int available=m_data.ClockValue(definition.feature,clock[definition.horizon],last);
      if(available<0)
         return(Fail(m_data.Error()));
      valid[i]=(available>0&&first!=0.0f);
      target[i]=0.0f;
      if(!valid[i])
        {
         Print("AlphaQCM profile LABEL_MISSING ",TimeToString(decision)," ",definition.name);
         continue;
        }
      double change=(double)last/first-1.0;
      target[i]=(definition.kind==AQCM_TARGET_POSITIVE ? (change>0.0 ? 1.0f : 0.0f) : (float)change);
      valid[i]=MathIsValidNumber(target[i]);
      if(valid[i])
         present++;
     }
   if(present==0)
      return(true);
   double loss=0.0;
   if(!m_heads.Train(model_input,target,valid,loss))
      return(Fail(m_heads.Error()));
   return(true);
  }

//+------------------------------------------------------------------+
//| OfflineStep - Process bounded historical batches                 |
//+------------------------------------------------------------------+
void CAlphaQCMProfileApplication::OfflineStep(void)
  {
   if(m_until==0)
      return;
   if(m_failed||m_done)
     {
      EventKillTimer();
      return;
     }
   if(ArraySize(m_schedule)==0 &&
      CopyTime(AQCMProfileClock,AQCMProfilePeriod,m_first,m_until-1,m_schedule)<=0)
     {
      if(++m_schedule_attempts>=10)
        {
         Fail("no decision boundaries in the requested offline interval");
         EventKillTimer();
        }
      return;
     }
   int stop=MathMin(m_next+4,ArraySize(m_schedule));
   for(;m_next<stop;m_next++)
     {
      datetime boundary=m_schedule[m_next];
      if(!m_study)
         PredictBoundary(boundary);
      else if(Sample(boundary))
         m_last=boundary;
      if(m_failed)
        {
         EventKillTimer();
         return;
        }
     }
   if(m_next==ArraySize(m_schedule))
     {
      EventKillTimer();
      m_done=true;
      if(!m_study)
        {
         PrintFormat("AlphaQCM profile %s TEST_COMPLETE through=%s",AQCMProfileName,TimeToString(m_last));
         return;
        }
      if(m_heads.Updates()==0||m_pool_boundary==0)
        {
         Fail("Study completed without a valid training sample");
         return;
        }
      if(Save())
         PrintFormat("AlphaQCM profile %s STUDY_COMPLETE updates=%d through=%s",
                     AQCMProfileName,m_heads.Updates(),TimeToString(m_last));
     }
  }

//+------------------------------------------------------------------+
//| Test - Read the current decision boundary                        |
//+------------------------------------------------------------------+
void CAlphaQCMProfileApplication::Test(void)
  {
   if(m_failed||m_until!=0)
      return;
   PredictBoundary(iTime(AQCMProfileClock,AQCMProfilePeriod,0));
  }

//+------------------------------------------------------------------+
//| PredictBoundary - Evaluate and report one decision               |
//+------------------------------------------------------------------+
void CAlphaQCMProfileApplication::PredictBoundary(const datetime boundary)
  {
   if(boundary<=m_last)
      return;
   m_last=boundary;
   float window[],model_input[],output[];
   int status=m_data.Window(boundary,window);
   if(status<=0)
     {
      if(status<0)
         Fail(m_data.Error());
      else
        {
         Print("AlphaQCM profile SKIP ",TimeToString(boundary)," ",m_data.Error());
         if(FileWrite(m_report,AQCMProfileName,TimeToString(boundary),"SKIP","","","",m_data.Error())==0)
            Fail("could not write skipped decision");
        }
      return;
     }
   if(!Input(window,model_input))
      return;
   if(!m_heads.Predict(model_input,output)||ArraySize(output)!=m_outputs)
     {
      Fail(m_heads.Error());
      return;
     }
   int row=0;
   for(int i=0;i<ArraySize(AQCMProfileOutputs);i++)
      for(int j=0;j<AQCMProfileOutputs[i].size;j++,row++)
        {
         int channel=AQCMProfileTargets[row].feature;
         if(FileWrite(m_report,AQCMProfileName,TimeToString(boundary),"VALID",AQCMProfileOutputs[i].name,
                      AQCMProfileTargets[row].name,AQCMProfileFeatures[channel].symbol,output[row])==0)
           {
            Fail("could not write profile result");
            return;
           }
        }
   FileFlush(m_report);
  }

//+------------------------------------------------------------------+
//| WriteState - Write a verified-format profile checkpoint          |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::WriteState(const int handle)
  {
   dFileWriteUInt(handle,AQCM_ANALYSIS_FORMAT)
   dFileWriteUInt(handle,ArraySize(m_fields))
   for(int i=0;i<ArraySize(m_fields);i++)
     {
      const int length=StringLen(m_fields[i]);
      dFileWriteUInt(handle,length)
      if(FileWriteString(handle,m_fields[i],length)!=(uint)(length*sizeof(ushort)))
        {
         ReturnFalse
        }
     }
   const string identity=m_data.CsvIdentity(m_last);
   const int length=StringLen(identity);
   if(length<1||length>65536||FileWriteLong(handle,m_last)!=sizeof(long)||
      FileWriteLong(handle,m_pool_boundary)!=sizeof(long))
     {
      ReturnFalse
     }
   dFileWriteUInt(handle,length)
   if(FileWriteString(handle,identity,length)!=(uint)(length*sizeof(ushort))||
      !m_search.Save(handle)||!m_heads.Save(handle)||!m_learner.Save(handle))
     {
      ReturnFalse
     }
   return(true);
  }

//+------------------------------------------------------------------+
//| CheckProfile - Identify the first incompatible profile field     |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::CheckProfile(const int handle,const bool prior_allowed,bool &prior)
  {
   if(FileSize(handle)<2*sizeof(int))
      return(Fail("checkpoint.format is incompatible"));
   const int version=FileReadInteger(handle);
   prior=(version==AQCM_ANALYSIS_INFERENCE_FORMAT);
   if(prior&&!prior_allowed)
      return(Fail("prior analysis checkpoint supports Test only; start a fresh GPU Study"));
   if(!prior&&version!=AQCM_ANALYSIS_FORMAT)
      return(Fail("checkpoint.format is incompatible"));
   const int expected=(prior?m_inference_fields:ArraySize(m_fields));
   int count=FileReadInteger(handle);
   if(count<0||count>65536)
      return(Fail("checkpoint field count is invalid"));
   int shared=MathMin(count,expected);
   for(int i=0;i<shared;i++)
     {
      if(FileSize(handle)-FileTell(handle)<sizeof(int))
         return(Fail("checkpoint profile is truncated"));
      int length=FileReadInteger(handle);
      if(length<1||length>16384||FileSize(handle)-FileTell(handle)<(ulong)length*sizeof(ushort))
         return(Fail("checkpoint field length is invalid"));
      if(FileReadString(handle,length)!=m_fields[i])
        {
         int split=StringFind(m_fields[i],"=");
         return(Fail("checkpoint incompatible field "+StringSubstr(m_fields[i],0,split)));
        }
     }
   if(count!=expected)
      return(Fail("checkpoint profile field count is incompatible"));
   return(true);
  }

//+------------------------------------------------------------------+
//| ReadState - Read the fitted pool and model state                 |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::ReadState(const int handle,CAlphaQCMProfileSearch &search,
                                           CAlphaQCMProfileHeads &heads,CAlphaQCMProfileLearner &learner,
                                           const bool restore,const bool prior,datetime &last,datetime &pool_boundary)
  {
   if(FileSize(handle)-FileTell(handle)<2*sizeof(long)+sizeof(int))
      return(Fail("checkpoint state is truncated"));
   last=(datetime)FileReadLong(handle);
   pool_boundary=(datetime)FileReadLong(handle);
   int length=FileReadInteger(handle);
   if(length<1||length>65536||FileSize(handle)-FileTell(handle)<(ulong)length*sizeof(ushort))
      return(Fail("checkpoint data identity length is invalid"));
   string identity=FileReadString(handle,length);
   if(identity!=m_data.CsvIdentity(last))
      return(Fail("checkpoint incompatible field data.csv_available_history"));
   if(pool_boundary<=0||last<pool_boundary||!search.Load(handle)||!heads.Load(handle) ||
      (!prior&&(!learner.Load(handle,restore)||learner.Boundary()!=(ulong)pool_boundary))||
      FileTell(handle)!=FileSize(handle))
      return(Fail("checkpoint state failed validation: "+heads.Error()));
   return(true);
  }

//+------------------------------------------------------------------+
//| Load - Load the selected profile checkpoint                      |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Load(void)
  {
   int handle=FileOpen(ModelFile,FILE_READ|FILE_COMMON|FILE_BIN|FILE_UNICODE);
   if(handle==INVALID_HANDLE)
      return(Fail("could not open checkpoint "+ModelFile));
   bool prior=false;
   bool success=CheckProfile(handle,!m_study,prior)&&ConfigureModel(m_search,m_heads,m_learner)&&
                ReadState(handle,m_search,m_heads,m_learner,m_study,prior,m_last,m_pool_boundary);
   FileClose(handle);
   return(success);
  }

//+------------------------------------------------------------------+
//| Save - Verify and publish a profile checkpoint                   |
//+------------------------------------------------------------------+
bool CAlphaQCMProfileApplication::Save(void)
  {
   string temp=ModelFile+".tmp";
   int handle=FileOpen(temp,FILE_WRITE|FILE_COMMON|FILE_BIN|FILE_UNICODE);
   if(handle==INVALID_HANDLE)
      return(Fail("could not open temporary checkpoint"));
   bool written=WriteState(handle);
   FileFlush(handle);
   FileClose(handle);
   if(!written)
      return(Fail("could not write temporary checkpoint"));
   CAlphaQCMProfileSearch search;
   CAlphaQCMProfileHeads heads;
   CAlphaQCMProfileLearner learner;
   if(!ConfigureModel(search,heads,learner))
      return(false);
   handle=FileOpen(temp,FILE_READ|FILE_COMMON|FILE_BIN|FILE_UNICODE);
   if(handle==INVALID_HANDLE)
      return(Fail("could not reopen temporary checkpoint for VERIFY"));
   datetime last=0,pool_boundary=0;
   bool prior=false;
   bool verified=CheckProfile(handle,false,prior)&&ReadState(handle,search,heads,learner,false,prior,last,pool_boundary);
   FileClose(handle);
   if(!verified||last!=m_last||pool_boundary!=m_pool_boundary||heads.Updates()!=m_heads.Updates())
      return(Fail("checkpoint VERIFY failed"));
   if(FileIsExist(ModelFile,FILE_COMMON) &&
      !FileCopy(ModelFile,FILE_COMMON,ModelFile+".bak",FILE_COMMON|FILE_REWRITE))
      return(Fail("could not back up checkpoint"));
   if(!FileMove(temp,FILE_COMMON,ModelFile,FILE_COMMON|FILE_REWRITE))
      return(Fail("could not publish verified checkpoint"));
   Print("AlphaQCM profile VERIFY_OK ",ModelFile);
   return(true);
  }

#ifdef AQCM_ENTRY_STUDY_ONLINE
//+------------------------------------------------------------------+
//| OnInit - Reject live training for the analytical profile         |
//+------------------------------------------------------------------+
int OnInit(void)
  {
   Print("AlphaQCM profile ",AQCMProfileName," does not support StudyOnline");
   return(INIT_PARAMETERS_INCORRECT);
  }

//+------------------------------------------------------------------+
//| OnTick - Leave the unsupported entry point inactive              |
//+------------------------------------------------------------------+
void OnTick(void)
  {
  }
#else
//+------------------------------------------------------------------+
//| Global variables                                                 |
//+------------------------------------------------------------------+
CAlphaQCMProfileApplication AlphaQCMProfile;

#ifdef ALPHAGEN_STUDY
//+------------------------------------------------------------------+
//| OnInit - Initialize the analytical Study                         |
//+------------------------------------------------------------------+
int OnInit(void)
  {
   return(AlphaQCMProfile.Init(true));
  }

//+------------------------------------------------------------------+
//| OnTimer - Advance the offline training schedule                  |
//+------------------------------------------------------------------+
void OnTimer(void)
  {
   AlphaQCMProfile.OfflineStep();
  }

//+------------------------------------------------------------------+
//| OnDeinit - Stop the offline training timer                       |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
  }
#else
//+------------------------------------------------------------------+
//| OnInit - Load an analytical checkpoint for inference             |
//+------------------------------------------------------------------+
int OnInit(void)
  {
   return(AlphaQCMProfile.Init(false));
  }

//+------------------------------------------------------------------+
//| OnTick - Infer at eligible observation boundaries                |
//+------------------------------------------------------------------+
void OnTick(void)
  {
   AlphaQCMProfile.Test();
  }

//+------------------------------------------------------------------+
//| OnTimer - Advance scheduled inference                            |
//+------------------------------------------------------------------+
void OnTimer(void)
  {
   AlphaQCMProfile.OfflineStep();
  }

//+------------------------------------------------------------------+
//| OnDeinit - Stop the scheduled inference timer                    |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
  }
#endif
#endif

#else

#include "NeuroNet_AlphaQCMOpenCL.mqh"
#include "NeuroNet_AlphaQCMExecution.mqh"

// The runtime must outlive the inherited CNet and every borrowed buffer.
CAlphaQCMOpenCL AlphaQCMRuntime;

//+------------------------------------------------------------------+
//| CAlphaQCMApplication - Run the AlphaQCM advisor                  |
//+------------------------------------------------------------------+
class CAlphaQCMApplication : public CAlphaQCMApplicationBase
  {
public:
   bool              save_retry_pending;

private:
   CNeuronAlphaQCMOCL *qcm;
   int               checkpoint_stage;
   datetime          working_boundary;
   datetime          resume_boundary;
   datetime          blocked_action_boundary;
   datetime          publication_checked_boundary;
   bool              publication_only;
   bool              pool_warmup_staged;
   bool              signal_seen;
   bool              rewarm_required;
   bool              protective_flat_pending;
   bool              recoverable_fault;
   bool              recovery_saving;
   ulong             init_started;
   ulong             ready_at;
   ulong             save_ms;
   ulong             decisions;
   ulong             processed_bars;

public:
//+------------------------------------------------------------------+
//| CAlphaQCMApplication - Initialize the object state               |
//+------------------------------------------------------------------+
   CAlphaQCMApplication(void) :
      save_retry_pending(false),qcm(NULL),checkpoint_stage(0),working_boundary(0),resume_boundary(0),
      blocked_action_boundary(0),publication_checked_boundary(0),publication_only(false),pool_warmup_staged(false),
      signal_seen(false),rewarm_required(false),protective_flat_pending(false),recoverable_fault(false),
      recovery_saving(false),init_started(0),ready_at(0),save_ms(0),decisions(0),processed_bars(0) {}
   virtual bool      ReconcileDeals(datetime now) override;
   virtual bool      Config(float &config[]) override;
   bool              InitializeModel(const string path,const bool train,const bool common,bool &exists);
   bool              Init(bool train,bool offline);
   bool              Context(int phase,int flags,datetime boundary);
   string            ComputationStatus() const;
   bool              Forward(int phase,int flags,datetime boundary);
   bool              Train(bool drain=false);
   bool              Feedback(bool terminal,bool ready,bool ruin,datetime boundary);
   bool              AdvanceProtectiveFlat();
   bool              StageHistory(MqlRates &bars[],int end,bool &valid);
   bool              AdvancePoolWarmup();
   void              ClearPoolWarmup();
   bool              SkipBoundary(const datetime boundary);
   bool              Boundary(MqlRates &bars[],int end,datetime boundary,double bid,double ask);
   bool              SavePhase(int phase);
   bool              Save();
   bool              ConfirmFinanceBoundary();
   void              PrintTestFinance(const bool complete);
   void              PrintRunTiming();
   bool              FinishTestReport();
   bool              FinishExcluded(bool save,datetime time);
   bool              Finish(bool ruin,bool save,bool final_pass=false,bool prepare_only=false,bool training_done=false);
   void              Tick();
#ifdef ALPHAGEN_STUDY
   bool              WaitForRecovery();
   void              StudyFinishProgress();
   bool              BeginStudyFinish(int reason,bool ruin);
   bool              StudyFinishStep();
   bool              StudyStep();
#endif
  };

//+------------------------------------------------------------------+
//| ReconcileDeals - Guard the training model before reconciliation  |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::ReconcileDeals(datetime now)
  {
   if(training&&(!qcm||agent!=qcm))
     {
      ReturnFalse
     }
   return(CAlphaQCMApplicationBase::ReconcileDeals(now));
  }

//+------------------------------------------------------------------+
//| Config - Extend the shared model configuration                   |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Config(float &config[])
  {
   if(!CAlphaQCMApplicationBase::Config(config)||ArraySize(config)!=AG_CFG_SIZE||
      ArrayResize(config,AQCM_CFG_SIZE)!=AQCM_CFG_SIZE)
     {
      ReturnFalse
     }
   config[AQCM_CFG_BATCH]=(float)AQCM_PROFILE_BATCH;
   config[AQCM_CFG_CANDIDATES]=(float)AQCM_PROFILE_CANDIDATES;
   config[AQCM_CFG_QUANTILES]=(float)AQCM_PROFILE_QUANTILES;
   config[AQCM_CFG_TARGET_QUANTILES]=(float)AQCM_PROFILE_TARGET_QUANTILES;
   config[AQCM_CFG_POINTS]=(float)AQCM_PROFILE_POINTS;
   config[AQCM_CFG_REPLAY]=(float)AQCM_PROFILE_REPLAY;
   config[AQCM_CFG_WARMUP]=(float)AQCM_PROFILE_WARMUP;
   config[AQCM_CFG_CREDIT]=(float)AQCM_PROFILE_CREDIT;
   config[AQCM_CFG_SYNC]=(float)AQCM_PROFILE_SYNC;
   config[AQCM_CFG_GAMMA]=(float)AQCM_PROFILE_GAMMA;
   config[AQCM_CFG_KAPPA]=(float)AQCM_PROFILE_KAPPA;
   config[AQCM_CFG_EPSILON]=(float)AQCM_PROFILE_EPSILON;
   config[AQCM_CFG_BONUS]=(float)AQCM_PROFILE_BONUS;
   config[AQCM_CFG_FREQUENCIES]=(float)AQCM_PROFILE_FREQUENCIES;
   config[AQCM_CFG_PER_EPSILON]=(float)AQCM_PROFILE_PER_EPSILON;
   config[AQCM_CFG_PER_BETA]=(float)AQCM_PROFILE_PER_BETA;
   config[AQCM_CFG_PER_BETA_UPDATES]=(float)AQCM_PROFILE_PER_BETA_UPDATES;
   config[AQCM_CFG_PER_ALPHA]=(float)AQCM_PROFILE_PER_ALPHA;
   return(true);
  }

//+------------------------------------------------------------------+
//| InitializeModel - Create or restore the typed model              |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::InitializeModel(const string path,const bool train,const bool common,bool &exists)
  {
   const ulong started=GetTickCount64();
   if(!SelectiveOpenCL)
     {
      ReturnFalseEx("AlphaQCM requires its selective GPU runtime")
     }
   exists=FileIsExist(path,common?FILE_COMMON:0);
   if(!train&&!exists)
     {
      ReturnFalseEx("AlphaQCM inference requires a checkpoint")
     }
   AlphaQCMLoadMode=train?AQCM_TRAIN:AQCM_INFER;
   if(!Config(AlphaQCMExpectedConfig))
     {
      ReturnFalse
     }
   if(!AlphaQCMRuntime.Begin()||!model.UseOpenCLRuntime(GetPointer(AlphaQCMRuntime)))
     {
      ReturnFalse
     }
   float error=0,undefined=0,forecast=0;
   datetime stamp=0;
   if(exists)
     {
      if(!model.Load(path,error,undefined,forecast,stamp,common))
        {
         ReturnFalseEx("AlphaQCM checkpoint load failed: "+path)
        }
     }
   else
     {
      CArrayObj description;
      CLayerDescription *in=new CLayerDescription();
      if(!in)
        {
         ReturnFalse
        }
      if(!description.Add(in))
        {
         delete in;
         ReturnFalse
        }
      CLayerDescription *out=new CLayerDescription();
      if(!out)
        {
         ReturnFalse
        }
      if(!description.Add(out))
        {
         delete out;
         ReturnFalse
        }
      in.type=defNeuronBaseOCL;
      in.count=AG_CHANNELS*window+AG_ACCOUNT_SIZE;
      in.activation=None;
      in.optimization=ADAM;
      in.batch=1;
      out.type=defNeuronAlphaQCMOCL;
      out.count=AG_OUTPUT_SIZE;
      out.activation=None;
      out.optimization=ADAM;
      out.batch=1;
      out.window=window;
      out.window_out=AG_POOL_SIZE;
      out.step=AG_LOOKBACK;
      out.layers=AG_MAX_TOKENS;
      if(!model.Create(GetPointer(description)))
        {
         ReturnFalse
        }
     }
   if(!model.Layer(0)||model.Layer(0).Type()!=defNeuronBaseOCL||!model.Layer(1)||CheckPointer(model.Layer(2))!=POINTER_INVALID||
      model.Layer(1).Type()!=defNeuronAlphaQCMOCL||
      model.Layer(1).Neurons()!=AG_OUTPUT_SIZE)
     {
      ReturnFalseEx("Incompatible AlphaQCM model geometry")
     }
   qcm=(CNeuronAlphaQCMOCL*)model.Layer(1);
   // The donor's ledger calls AdjustReward only on these same trade rows.
   agent=qcm;
   if(!exists&&!qcm.Configure(AlphaQCMExpectedConfig,Seed))
     {
      ReturnFalse
     }
   ENUM_TIMEFRAMES timeframe=TimeFrame==PERIOD_CURRENT?_Period:TimeFrame;
   if(!AlphaQCMRuntime.Build()||!qcm.AfterBuild(!exists)||!qcm.CausalIdentity(_Symbol,timeframe))
     {
      ReturnFalse
     }
   resume_boundary=(datetime)qcm.CausalWatermark();
   event_id=qcm.LastServiceEvent();
   decision_id=qcm.LastServiceDecision();
   PrintFormat("AlphaQCM OpenCL initialized in %I64u ms, context %d program %d",
               GetTickCount64()-started,model.GetOpenCL().GetContext(),model.GetOpenCL().GetProgram());
   return(true);
  }

//+------------------------------------------------------------------+
//| Init - validate the run and initialize the shared state.         |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Init(bool train,bool offline)
  {
   init_started=GetTickCount64();
   training=train;
   service_rebase=true;
   simulated=offline;
   LastBarTime=0;
   finance_started=TimeCurrent();
   if(window<AG_LOOKBACK+MathMax(AG_IC_WINDOW+AG_HORIZON,AG_NORM_WINDOW))
     {
      ReturnFalse
     }
   if(train&&!offline&&!MQLInfoInteger(MQL_TESTER))
     {
      Print("StudyOnline requires Strategy Tester");
      ReturnFalse
     }
   bool exists=false;
   if(!InitializeModel(ModelFile,train,true,exists))
     {
      ReturnFalse
     }
   qcm.SetBoundedLearner(offline);
   if(!offline)
     {
      // Online runs start a separate external session. Reuse the fit,
      // but rebuild its working normalizer on the current history.
      resume_boundary=0;
     }
   window=(int)qcm.ConfigValue(AG_CFG_W);
   context_bars=(int)qcm.ConfigValue(AG_CFG_CONTEXT);
   trade_gamma=(double)qcm.ConfigValue(AG_CFG_TRADE_GAMMA);
   int  lookback=(int)qcm.ConfigValue(AG_CFG_LOOKBACK),norm=(int)qcm.ConfigValue(AG_CFG_NORM_WINDOW);
   int  ic=(int)qcm.ConfigValue(AG_CFG_IC_WINDOW),horizon=(int)qcm.ConfigValue(AG_CFG_HORIZON);
   long required=(long)window+context_bars-1;
   long inputs=(long)AG_CHANNELS*window+AG_ACCOUNT_SIZE;
   long metadata=(long)AG_CTX_SIZE+AG_CONTEXT_METADATA*window;
   if(!MathIsValidNumber(trade_gamma)||trade_gamma<=0||trade_gamma>1||window<=0||
      context_bars<=0||lookback<0||norm<=0||ic<=0||horizon<=0||required>INT_MAX||
      inputs>INT_MAX||metadata>INT_MAX||(long)window<(long)lookback+MathMax((long)ic+horizon,(long)norm)||
      model.Layer(0).Neurons()!=AG_CHANNELS*window+AG_ACCOUNT_SIZE)
     {
      ReturnFalse
     }
   warmup_bars=(int)MathMax(window,required);
   if(!model.TrainMode(train))
     {
      ReturnFalse
     }
   if(ArrayResize(context,(int)metadata)!=(int)metadata||ArrayResize(input_values,(int)inputs)!=(int)inputs)
     {
      ReturnFalse
     }
   ArrayInitialize(context,0);
   ArrayInitialize(input_values,0);
   double capital=AccountInfoDouble(ACCOUNT_BALANCE);
#ifdef ALPHAGEN_STUDY
   if(offline)
     {
      if(Start>=End||Epochs<1||MinBalance<=0||MaxBalance<MinBalance)
        {
         ReturnFalse
        }
      capital=Deposit();
      // Include enough real prehistory; CopyRates never synthesizes missing bars.
      int start_shift=iBarShift(_Symbol,TimeFrame,Start,false);
      if(start_shift<0)
        {
         ReturnFalse
        }
      int last_shift=MathMax(1,iBarShift(_Symbol,TimeFrame,End-1,false));
      int earliest=start_shift;
      if(resume_boundary>0&&resume_boundary<Start)
        {
         int saved_shift=iBarShift(_Symbol,TimeFrame,resume_boundary,true);
         if(saved_shift>=start_shift)
            earliest=saved_shift;
        }
      long requested=(long)earliest+warmup_bars-last_shift+1;
      if(requested<1||requested>INT_MAX)
        {
         ReturnFalse
        }
      int copied=CopyRates(_Symbol,TimeFrame,last_shift,(int)requested,history);
      if(copied<=0)
        {
         ReturnFalse
        }
      cursor=0;
      while(cursor<copied&&history[cursor].time<Start)
        {
         cursor++;
        }
      if(cursor<window||cursor>=copied||history[cursor].time>=End)
        {
         ReturnFalse
        }
      epoch=1;
     }
#endif
   external_cash=reported_equity=capital;
   finance_balance=finance_equity=capital;
   finance_boundary_msc=(long)finance_started*1000;
   if(!money.Init(offline,capital))
     {
      ReturnFalse
     }
   if(!training&&qcm.ActiveCount()<1)
     {
      Print("AlphaQCM Test requires a checkpoint with a published Active Pool");
      ReturnFalse
     }
   if(training)
      PrintFormat("AlphaQCM initial V=%I64u U=%I64u target_syncs=%I64u prepared_revision=%I64u active_generation=%I64u trade_updates=%I64u",
                  qcm.SearchV(),qcm.SearchU(),qcm.TargetSyncs(),qcm.PreparedRevision(),qcm.ActiveGeneration(),qcm.TradeUpdates());
   PrintFormat("AlphaQCM %s model %s | initial seed %I64u | TimeFrame %s | W %d | context %d",exists?"loaded":"created",ModelFile,qcm.InitialSeed(),EnumToString(TimeFrame),window,context_bars);
#ifdef ALPHAGEN_STUDY
   PrintFormat("AlphaQCM Study requested history [%s, %s), epochs %d, initial virtual capital %.2f",TimeToString(Start),TimeToString(End),Epochs,capital);
#endif
   ready_at=GetTickCount64();
   PrintFormat("AlphaQCM READY profile=IQN-QCM-v1 init_ms=%I64u",ready_at-init_started);
   return(true);
  }

//+------------------------------------------------------------------+
//| Context - Encode exact IDs and publish CPU service metadata      |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Context(int phase,int flags,datetime boundary)
  {
   context[AG_CTX_PHASE]=(float)phase;
   context[AG_CTX_FLAGS]=(float)flags;
   AlphaQCMInteger(context,AG_CTX_DECISION,decision_id);
   AlphaQCMInteger(context,AG_CTX_EVENT,event_id);
   AlphaQCMInteger(context,AG_CTX_BOUNDARY,(ulong)boundary);
   context[AG_CTX_EQUITY]=(float)money.equity;
   context[AG_CTX_REFERENCE]=(float)money.reference;
   if(!service.AssignArray(context)||!(service.GetIndex()<0?service.BufferCreate(model.GetOpenCL()):service.BufferWrite()))
     {
      ReturnFalse
     }
   qcm.Phase(phase);

   return(true);
  }

//+------------------------------------------------------------------+
//| ComputationStatus - name each terminal computation status.       |
//+------------------------------------------------------------------+
string CAlphaQCMApplication::ComputationStatus() const
  {
   int status=qcm.Status();
   switch(status)
     {
      case AQCM_RESOURCE_UNSUPPORTED:
         return("RESOURCE_UNSUPPORTED");
      case AQCM_OPENCL_ERROR:
         return("OPENCL_ERROR");
      case AQCM_NUMERIC_ERROR:
         return("NUMERIC_ERROR");
      case AQCM_UPDATE_INCONSISTENT:
      case AG_CORRUPTED:
         return("UPDATE_INCONSISTENT");
      case AQCM_INCOMPLETE_DATA:
         return("INCOMPLETE_DATA");
      case AG_TECHNICAL:
         return("TECHNICAL_ERROR");
     }
   return(IntegerToString(status));
  }

//+------------------------------------------------------------------+
//| Forward - run one native phase and propagate numerical failures. |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Forward(int phase,int flags,datetime boundary)
  {
   if(failed)
     {
      ReturnFalse
     }
   ulong start=GetMicrosecondCount();
   if(!Context(phase,flags,boundary)||!raw.AssignArray(input_values)||!model.feedForward(GetPointer(raw),1,false,GetPointer(service)))
     {
      recoverable_fault=simulated&&qcm.CanRecover();
      Fault("native forward failed; status="+ComputationStatus());
      ReturnFalse
     }
   ulong elapsed=GetMicrosecondCount()-start;
   forward_us+=elapsed;
   max_forward=MathMax(max_forward,elapsed);
   forward_calls++;
   if(qcm.Status()==AG_CORRUPTED||qcm.Status()==AG_TECHNICAL||qcm.Status()>=AQCM_RESOURCE_UNSUPPORTED)
     {
      recoverable_fault=simulated&&qcm.CanRecover();
      Fault("native computation failed; status="+ComputationStatus());
      ReturnFalse
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| Train - Apply one PPO example or drain the terminal tail         |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Train(bool drain)
  {
   if(!training)
     {
      return(true);
     }
   ulong begin=GetMicrosecondCount();
   while(qcm.HasTraining())
     {
      if(!qcm.PrepareUpdate())
        {
         Fault("native PPO preparation failed");
         ReturnFalse
        }
      if(!Forward(AG_BACKWARD,0,LastBarTime))
        {
         ReturnFalse
        }
      CBufferFloat echo;
      float        zeros[];
      ArrayResize(zeros,AG_OUTPUT_SIZE);
      ArrayInitialize(zeros,0);
      ulong previous_trade_updates=qcm.TradeUpdates();
      if(!echo.AssignArray(zeros)||!model.backProp(GetPointer(echo),GetPointer(service)))
        {
         Fault("native PPO backward failed");
         ReturnFalse
        }
      updates++;
      if(qcm.TradeUpdates()>previous_trade_updates)
        {
         for(int i=0;i<ArraySize(sealed);i++)
           {
            if(sealed[i].trained)
              {
               continue;
              }
            sealed[i].trained=true;
            trained_money_msc=MathMax(trained_money_msc,sealed[i].end_msc);
           }
        }
      if(!drain)
        {
         break;
        }
     }
   ulong elapsed=GetMicrosecondCount()-begin;
   ppo_us+=elapsed;
   max_ppo=MathMax(max_ppo,elapsed);
   ppo_calls++;

   return(true);
  }

//+------------------------------------------------------------------+
//| Feedback - Confirm a transition without synthetic bootstrap data |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Feedback(bool terminal,bool ready,bool ruin,datetime boundary)
  {
   if(!training||!open_decision)
     {
      return(true);
     }
   // Reconcile against the same available quote as the equity sample.
   datetime confirmed_at=snapshot_msc>0?(datetime)(snapshot_msc/1000):TimeCurrent();
   if(!simulated&&!ReconcileDeals(confirmed_at))
     {
      Fault("INCOMPLETE_DATA: pre-feedback cash reconciliation failed");

      ReturnFalse
     }
   if(!qcm.IssueEvent(event_id))
     {
      ReturnFalse
     }
   context[AG_CTX_MONEY_CONFIRMED]=(!money.pending&&!money.reconciling&&!money.unknown_request)?1.0f:0.0f;
   context[AG_CTX_TERMINAL]=terminal?1.0f:0.0f;
   context[AG_CTX_NEXT_READY]=ready?1.0f:0.0f;
   context[AG_CTX_DELTA]=(float)MathMax(delta,1);
   context[AG_CTX_REWARD]=(float)(interval_reward-(invalid?AG_INVALID_PENALTY:0)-MathPow(trade_gamma,MathMax(delta-1,0))*(ruin?AG_RUIN_PENALTY:0));
   if(!Forward(AG_FLUSH,terminal?AG_FLAG_END:0,boundary))
     {
      ReturnFalse
     }
   if(qcm.Status()!=AG_WAIT&&!money.pending&&!money.reconciling&&!money.unknown_request&&(terminal||ready))
     {
      if(!SealInterval(boundary))
        {
         Fault("financial interval ledger allocation failed");
         ReturnFalse
        }
      policy_cash+=money.equity-start_equity;
      reported_equity=money.equity;
      confirmed_boundary=boundary;
      open_decision=false;
      invalid=false;
      context[AG_CTX_MONEY_CONFIRMED]=context[AG_CTX_TERMINAL]=context[AG_CTX_NEXT_READY]=context[AG_CTX_REWARD]=0;
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| AdvanceProtectiveFlat - confirm online protection before ACT.    |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::AdvanceProtectiveFlat()
  {
   protective_flat_pending=true;
   datetime boundary=iTime(_Symbol,TimeFrame,0);
   if(boundary>0)
      blocked_action_boundary=boundary;
   money.intended_volume=0;
   money.intended_sl=0;
   money.intended_tp=0;
   if(money.pending||money.unknown_request)
      return(true);

   MqlTick quote;
   if(!SymbolInfoTick(_Symbol,quote))
      return(true);
   if(money.volume!=0)
     {
      SAlphaQCMTarget flat;
      ZeroMemory(flat);
      ulong owner=money.reconciling?request_decision:0;
      if(!ExecuteTarget(flat,quote.bid,quote.ask,quote.time,owner)||money.pending)
         return(true);
     }
   if(!SymbolInfoTick(_Symbol,quote))
      return(true);
   if(!money.Snapshot(quote.bid,quote.ask,quote.time))
     {
      ReturnFalse
     }
   if(money.volume!=0||money.pending||money.unknown_request)
      return(true);

   money.reconciling=false;
   snapshot_msc=quote.time_msc;
   if(!ReconcileDeals(quote.time))
     {
      Fault("INCOMPLETE_DATA: protective cash reconciliation failed");
      ReturnFalse
     }
   if(money.pending||MathAbs(ledger_volume-money.volume)>AG_LOT_EPSILON)
      return(true);
   if(training&&open_decision)
     {
      RealMoneySample(true);
      if(!Feedback(true,false,false,quote.time))
        {
         ReturnFalse
        }
      if(open_decision)
         return(true);
     }
   else
      if(training)
        {
         if(!qcm.IssueEvent(event_id))
           {
            ReturnFalse
           }
         context[AG_CTX_TERMINAL]=1.0f;
         context[AG_CTX_MONEY_CONFIRMED]=1.0f;
         context[AG_CTX_NEXT_READY]=0.0f;
         if(!Forward(AG_FLUSH,0,quote.time))
           {
            ReturnFalse
           }
         context[AG_CTX_TERMINAL]=0.0f;
         context[AG_CTX_MONEY_CONFIRMED]=0.0f;
        }
   boundary=iTime(_Symbol,TimeFrame,0);
   if(boundary>0)
      blocked_action_boundary=boundary;
   service_rebase=true;
   protective_flat_pending=false;
   return(true);
  }

//+------------------------------------------------------------------+
//| StageHistory - Stage closed market history                       |
//+------------------------------------------------------------------+
//--- Stage closed OHLCV only. The pool owns the device copy for both
//--- independent Active rewarm and preparation of a candidate publication.
bool CAlphaQCMApplication::StageHistory(MqlRates &bars[],int end,bool &valid)
  {
   valid=false;
   if(end<warmup_bars)
      return(true);
   if(end>ArraySize(bars)||warmup_bars<window||warmup_bars>INT_MAX/5)
     {
      ReturnFalse
     }
   float history_values[];
   if(ArrayResize(history_values,5*warmup_bars)!=5*warmup_bars)
     {
      ReturnFalse
     }
   for(int i=0;i<warmup_bars;i++)
     {
      MqlRates bar=bars[end-warmup_bars+i];
      if(!MathIsValidNumber(bar.open+bar.high+bar.low+bar.close)||bar.open<=0||
         bar.high<bar.low||bar.close<=0||bar.spread<0||bar.tick_volume<0||
         (i>0&&bar.time<=bars[end-warmup_bars+i-1].time))
         return(true);
      history_values[i]=(float)bar.open;
      history_values[warmup_bars+i]=(float)bar.high;
      history_values[2*warmup_bars+i]=(float)bar.low;
      history_values[3*warmup_bars+i]=(float)bar.close;
      history_values[4*warmup_bars+i]=(float)bar.tick_volume;
     }
   valid=true;
   return(qcm.SetPoolWarmupHistory(history_values,warmup_bars));
  }

//+------------------------------------------------------------------+
//| AdvancePoolWarmup - Advance market context and pool warmup       |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::AdvancePoolWarmup()
  {
   int end=ArraySize(pool_warmup_rates);
   if(pool_warmup_end<window||pool_warmup_end>end)
     {
      Fault("invalid pinned pool warmup cursor");
      ReturnFalse
     }
   if(!pool_warmup_staged)
     {
      bool valid=false;
      if(!StageHistory(pool_warmup_rates,end,valid))
        {
         ReturnFalse
        }
      if(!valid)
        {
         if(!qcm.AbortPoolWarmup())
           {
            ReturnFalse
           }
         ClearPoolWarmup();
         return(true);
        }
      if(!Pack(pool_warmup_rates,end,pool_warmup_boundary,false)||
         !Forward(AG_PREPARE,AG_FLAG_WARMUP|AG_FLAG_RESET_WORK,pool_warmup_boundary))
        {
         ReturnFalse
        }
      pool_warmup_staged=qcm.NeedsPoolWarmup();
      if(!pool_warmup_staged)
        {
         ClearPoolWarmup();
        }

      return(true);
     }

   if(!simulated&&iTime(_Symbol,TimeFrame,0)!=pool_warmup_boundary)
     {
      if(!qcm.AbortPoolWarmup())
        {
         ReturnFalse
        }
      ClearPoolWarmup();
      publication_only=true;
      return(true);
     }
   if(!Forward(AG_PREPARE,AG_FLAG_WARMUP|AG_FLAG_END,pool_warmup_boundary))
     {
      ReturnFalse
     }
   bool published=qcm.Status()==AG_PUBLISHED;
   if(published)
     {
      service_rebase=true;
      observed_boundary=pool_warmup_boundary;
      LastBarTime=pool_warmup_boundary;
      publication_only=false;
      signal_seen=true;
      rewarm_required=false;
      if(!simulated)
         processed_bars++;
     }
   ClearPoolWarmup();
   cycle_complete=published;

   return(true);
  }

//+------------------------------------------------------------------+
//| ClearPoolWarmup - release the prepared publication snapshot.     |
//+------------------------------------------------------------------+
void CAlphaQCMApplication::ClearPoolWarmup()
  {
   pool_warmup_end=0;
   pool_warmup_boundary=0;
   pool_warmup_staged=false;
   ArrayFree(pool_warmup_rates);
  }

//+------------------------------------------------------------------+
//| SkipBoundary - Advance context without a trading action          |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::SkipBoundary(const datetime boundary)
  {
   if(!simulated&&LastBarTime!=boundary)
      processed_bars++;
   LastBarTime=boundary;
   cycle_complete=true;
   publication_only=false;
   return(true);
  }

//+------------------------------------------------------------------+
//| Boundary - Process one decision boundary                         |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Boundary(MqlRates &bars[],int end,datetime boundary,double bid,double ask)
  {
   cycle_complete=false;
   ulong begin=GetMicrosecondCount();
   if(money.pending||money.reconciling||money.unknown_request)
     {
      return(true);
     }
   if(pool_warmup_end>0)
     {
      if(pool_warmup_boundary==boundary)
         return(AdvancePoolWarmup());
      if(!qcm.AbortPoolWarmup())
        {
         ReturnFalse
        }
      ClearPoolWarmup();
      publication_only=true;
     }
   if(training&&working_boundary!=0&&working_boundary!=boundary)
     {
      if(qcm.BootstrapPending())
        {
         if(!qcm.ContinueBootstrap())
           {
            Fault("pinned bootstrap failed; status="+ComputationStatus());
            ReturnFalse
           }
         if(qcm.BootstrapPending())
            return(true);
        }
      if(!qcm.FinishSearch(true))
        {
         ReturnFalse
        }
      working_boundary=0;
      publication_only=true;
     }
   if(training&&qcm.HasTraining()&&observed_boundary!=boundary)
     {
      if(!Train())
        {
         ReturnFalse
        }

      return(true);
     }
   if(!Pack(bars,end,boundary,true))
     {
      return(SkipBoundary(boundary));
     }
   int count=1;
   bool resume_here=!rewarm_required&&resume_boundary==boundary&&qcm.ActiveCount()>0;
   datetime market_cursor=rewarm_required?0:observed_boundary;
   if(resume_boundary>0&&resume_boundary<boundary)
     {
      // Require the exact saved boundary and its lookback in the same stream.
      for(int i=end-1;i>=window-1;i--)
         if(bars[i].time<=resume_boundary)
           {
            if(bars[i].time==resume_boundary)
               market_cursor=resume_boundary;
            break;
           }
     }
   resume_boundary=0;
   if(market_cursor!=0)
     {
      count=0;
      for(int i=end-1;i>=0&&bars[i].time>=market_cursor;i--)
        {
         count++;
        }
      if(count==0&&observed_boundary!=boundary)
        {
         return(SkipBoundary(boundary));
        }
     }
   bool reset=!resume_here&&(market_cursor==0||end-count<window-1);
   if(reset&&qcm.ActiveCount()>0)
     {
      bool valid=false;
      if(!StageHistory(bars,end,valid))
        {
         ReturnFalse
        }
      if(!valid)
         return(SkipBoundary(boundary));
     }
   if(observed_boundary==boundary&&open_decision)
     {
      if(!Forward(AG_OBSERVE,AG_FLAG_VALUE,boundary))
        {
         ReturnFalse
        }
      if(qcm.Status()!=AG_OK)
         return(SkipBoundary(boundary));
      RealMoneySample();
      if(!Feedback(false,true,false,boundary))
        {
         ReturnFalse
        }
      if(open_decision)
         return(true);
     }
   if(observed_boundary!=boundary)
     {
      int first=reset?end-1:end-count;
      if(first<window-1||(reset&&end<window))
        {
         return(SkipBoundary(boundary));
        }
      // Fixed-normalizer warmup consumes all valid rows in one W-window.
      for(int i=first;i<end;i++)
        {
         bool     latest=i==end-1;
         datetime at=latest?boundary:bars[i+1].time;
         if(!reset&&at<=observed_boundary)
           {
            continue;
           }
         if(!Pack(bars,i+1,at,latest))
           {
            return(SkipBoundary(boundary));
           }
         int flags=reset?(AG_FLAG_WARMUP|AG_FLAG_RESET_WORK|AG_FLAG_END):(resume_here?AG_FLAG_VALUE:AG_FLAG_ADVANCE);
         if(latest&&open_decision)
           {
            flags|=AG_FLAG_VALUE;
           }
         if(!Forward(AG_OBSERVE,flags,at))
           {
            ReturnFalse
           }
         if(qcm.Status()==AG_OK)
           {
            observed_boundary=at;
            signal_seen=true;
            rewarm_required=false;
           }
        }
      if(qcm.Status()==AG_WAIT&&(open_decision||!training))
        {
         return(SkipBoundary(boundary));
        }
      if(qcm.Status()==AG_INVALID)
        {
         if(reset)
           {
            rewarm_required=true;
            if(!training&&!signal_seen)
              {
               Fault("NO_VALID_RESULT: checkpoint Active is unusable after causal rewarm");
               ReturnFalse
              }
           }
         if(!simulated)
           {
            if(blocked_action_boundary!=boundary&&!AdvanceProtectiveFlat())
              {
               ReturnFalse
              }
            if(protective_flat_pending)
               return(true);
           }
         else
           {
            SAlphaQCMTarget flat;
            ZeroMemory(flat);
            if(!ExecuteTarget(flat,bid,ask,boundary)||money.pending||money.reconciling||money.volume!=0)
              {
               return(true);
              }
            blocked_action_boundary=boundary;
            if(open_decision)
              {
               interval_reward+=MathPow(trade_gamma,MathMax(delta-1,0))*(money.equity-last_equity)/money.reference;
               last_equity=money.equity;
               if(!Feedback(true,false,false,boundary))
                 {
                  ReturnFalse
                 }
              }
            else
               if(training)
                 {
                  service_rebase=true;
                  if(!qcm.IssueEvent(event_id))
                    {
                     ReturnFalse
                    }
                  context[AG_CTX_TERMINAL]=1.0f;
                  context[AG_CTX_MONEY_CONFIRMED]=1.0f;
                  context[AG_CTX_NEXT_READY]=0.0f;
                  if(!Forward(AG_FLUSH,0,boundary))
                    {
                     ReturnFalse
                    }
                  context[AG_CTX_TERMINAL]=0.0f;
                  context[AG_CTX_MONEY_CONFIRMED]=0.0f;
                 }
           }
        }
      else
        {
         if(open_decision&&qcm.Status()!=AG_OK)
           {
            return(SkipBoundary(boundary));
           }
         else
           {
            if(open_decision)
              {
               RealMoneySample();
               if(!Feedback(false,true,false,boundary))
                 {
                  ReturnFalse
                 }
                if(open_decision)
                   return(true);
              }
           }
        }
      observed_boundary=boundary;
     }
   if(training)
     {
      bool preparation_done=false;
      if(qcm.HasTraining())
        {
         if(!Train())
           {
            ReturnFalse
           }
         if(simulated||qcm.HasTraining())
           {
            return(true);
           }
        }
      if(simulated&&qcm.HasSearchDebt())
        {
         if(!qcm.DrainSearchStep())
           {
            recoverable_fault=qcm.CanRecover();
             Fault("search update failed; status="+ComputationStatus());
            ReturnFalse
           }
         return(true);
        }
      if(qcm.NeedsPoolWarmup()&&end<warmup_bars)
        {
         if(!qcm.AbortPoolWarmup())
           {
            ReturnFalse
           }
         pool_warmup_end=0;
         preparation_done=true;
        }
      if(qcm.NeedsPoolWarmup())
        {
         // Pin the closed history and publication boundary for this bounded job.
         // New bars are caught up only after commit; no stale ACT is issued.
         if(ArrayCopy(pool_warmup_rates,bars,0,end-warmup_bars,warmup_bars)!=warmup_bars)
           {
            Fault("pool warmup snapshot allocation failed");
            ReturnFalse
           }
         pool_warmup_boundary=boundary;
         pool_warmup_end=window;

         return(AdvancePoolWarmup());
        }
      if(!preparation_done&&(!publication_only||publication_checked_boundary!=boundary))
        {
         if(!Pack(bars,end,boundary,true))
            return(SkipBoundary(boundary));
         int flags=publication_only?AQCM_FLAG_PUBLICATION_ONLY:0;
         if(!Forward(AG_PREPARE,flags,boundary))
           {
            ReturnFalse
           }
         working_boundary=qcm.Status()==AG_WORKING?boundary:0;
         if(working_boundary!=0)
            return(true);
         if(publication_only)
           {
            publication_checked_boundary=boundary;
           }
         if(!simulated&&iTime(_Symbol,TimeFrame,0)!=boundary)
           {
            if(qcm.NeedsPoolWarmup()&&!qcm.AbortPoolWarmup())
              {
               ReturnFalse
              }
            publication_only=true;
            return(true);
           }
         if(qcm.NeedsPoolWarmup()&&end>=warmup_bars)
           {
            if(ArrayCopy(pool_warmup_rates,bars,0,end-warmup_bars,warmup_bars)!=warmup_bars)
              {
               ReturnFalse
              }
            pool_warmup_boundary=boundary;
            pool_warmup_end=window;
            return(AdvancePoolWarmup());
           }
         if(qcm.NeedsPoolWarmup()&&!qcm.AbortPoolWarmup())
           {
            ReturnFalse
           }
         if(qcm.Status()==AG_WAIT)
           {
            return(SkipBoundary(boundary));
           }
         if(!Train())
           {
            ReturnFalse
           }
         if(qcm.HasTraining())
           {
            return(true);
           }
         if(qcm.Status()==AG_PUBLISHED)
           {
            service_rebase=true;
            LastBarTime=boundary;
            cycle_complete=true;
            publication_only=false;
            if(!simulated)
               processed_bars++;

            return(true);
           }
        }
     }
   if(!simulated&&iTime(_Symbol,TimeFrame,0)!=boundary)
     {
      publication_only=training;
      return(true);
     }
   if(blocked_action_boundary==boundary)
      return(SkipBoundary(boundary));
   if(!simulated)
     {
      MqlTick current;
      if(!SymbolInfoTick(_Symbol,current)||!money.Snapshot(current.bid,current.ask,current.time))
         return(true);
      // A broker-side closure can arrive while search is running. Reconcile
      // it against the existing intervals before taking a new equity anchor.
      if(!ReconcileDeals(current.time))
        {
         Fault("INCOMPLETE_DATA: pre-action cash reconciliation failed");
         ReturnFalse
        }
      if(iTime(_Symbol,TimeFrame,0)!=boundary)
        {
         publication_only=training;
         return(true);
        }
      if(money.pending||money.reconciling||money.unknown_request)
         return(true);
      bid=current.bid;
      ask=current.ask;
      snapshot_msc=current.time_msc;
     }
   if(!simulated&&LastBarTime!=boundary)
      processed_bars++;
   LastBarTime=boundary;
   cycle_complete=true;
   publication_only=false;
   if(service_rebase)
     {
      money.Commit();
     }
   if(!Pack(bars,end,boundary,true))
     {
      return(SkipBoundary(boundary));
     }
   service_cash+=money.equity-reported_equity;
   reported_equity=money.equity;
   money.Commit();
   if(!qcm.IssueDecision(decision_id))
     {
      ReturnFalse
     }
   if(!Forward(training?AG_ACT:AG_INFER,0,boundary))
     {
      ReturnFalse
     }
   if(!simulated&&iTime(_Symbol,TimeFrame,0)!=boundary)
     {
      if(training&&qcm.Status()==AG_ACTION_READY&&!qcm.DiscardDecision())
        {
         Fault("stale native decision cancellation failed");
         ReturnFalse
        }
      service_rebase=true;
      publication_only=training;
      return(true);
     }
#ifdef ALPHAGEN_DECISION_TRACE
   PrintFormat("AlphaQCM decision %s status=%d active=%d prepared=%d",
               TimeToString(boundary),qcm.Status(),qcm.ActiveCount(),qcm.PreparedCount());
#endif
   if(qcm.Status()!=AG_ACTION_READY)
     {
      service_rebase=true;
      if(qcm.Status()==AG_INVALID)
        {
         SAlphaQCMTarget flat;
         ZeroMemory(flat);
         if(!ExecuteTarget(flat,bid,ask,boundary))
           {
            return(true);
           }
        }

      return(true);
     }
   service_rebase=false;
   float action[AG_OUTPUT_SIZE];
   CBufferFloat *output=qcm.getOutput();
   if(!output||output.Total()!=AG_OUTPUT_SIZE||
      !model.GetOpenCL().BufferRead(output.GetIndex(),action,0,0,AG_OUTPUT_SIZE))
     {
      Fault("OPENCL_ERROR: trading action read failed");
      ReturnFalse
     }
   SAlphaQCMTarget target;
   if(!money.Map(action,bid,ask,target))
     {
      ReturnFalse
     }
   if(!simulated&&iTime(_Symbol,TimeFrame,0)!=boundary)
     {
      if(training&&!qcm.DiscardDecision())
        {
         ReturnFalse
        }
      service_rebase=true;
      publication_only=training;
      return(true);
     }
   decisions++;
#ifdef ALPHAGEN_DECISION_TRACE
   if(ArraySize(action)==AG_OUTPUT_SIZE)
      PrintFormat("AlphaQCM action [%.9f %.9f %.9f %.9f %.9f %.9f] volume=%.8f invalid=%d sl=%.8f tp=%.8f",
                  action[0],action[1],action[2],action[3],action[4],action[5],
                  target.volume,(int)target.invalid,target.sl,target.tp);
#endif
   if(training)
     {
      start_equity=last_equity=money.equity;
      interval_reward=0;
      delta=0;
      decision_time=boundary;
      decision_start_msc=snapshot_msc>0?snapshot_msc:(long)boundary*1000;
     }
   open_decision=training;
   invalid=target.invalid;
   double before_volume=money.volume;
   ulong  before_requests=money.successful_requests;
   bool   executed=ExecuteTarget(target,bid,ask,boundary,decision_id);
   invalid=target.invalid;
#ifdef ALPHAGEN_DECISION_TRACE
   PrintFormat("AlphaQCM execution result=%d invalid=%d requested=%.8f actual=%.8f requests=%I64u pending=%d search_updates=%I64u trade_updates=%I64u",
               (int)executed,(int)invalid,target.volume,money.volume,money.successful_requests,
               (int)money.pending,qcm.SearchU(),qcm.TradeUpdates());
#endif
   if(!executed&&!money.pending&&before_volume==money.volume&&before_requests==money.successful_requests)
     {
      // A rejected technical request is not a fictitious policy sample.
      if(!qcm.DiscardDecision())
        {
         Fault("native decision cancellation failed");
         ReturnFalse
        }
      open_decision=false;
      service_rebase=true;
      excluded++;
     }
   bool partial_failure=!executed&&!money.pending&&
                        (before_volume!=money.volume||before_requests!=money.successful_requests);
   if(!simulated&&(partial_failure||target.invalid))
     {
      if(!AdvanceProtectiveFlat())
        {
         ReturnFalse
        }
      if(protective_flat_pending)
         return(true);
     }
   if(simulated&&partial_failure)
     {
      SAlphaQCMTarget flat;
      ZeroMemory(flat);
      if(!ExecuteTarget(flat,bid,ask,boundary,decision_id)||money.pending)
        {
         money.intended_volume=0;
         money.intended_sl=0;
         money.intended_tp=0;
         money.reconciling=true;

         return(true);
        }
      if(training)
        {
         interval_reward+=MathPow(trade_gamma,MathMax(delta-1,0))*(money.equity-last_equity)/money.reference;
         last_equity=money.equity;
         if(!Feedback(true,false,false,boundary)||!Train())
           {
            ReturnFalse
           }
        }
     }
   if(simulated&&training&&target.invalid&&!money.pending&&!money.reconciling&&money.volume==0)
     {
      interval_reward+=(money.equity-last_equity)/money.reference;
      last_equity=money.equity;
      if(!Feedback(true,false,false,boundary)||!Train())
        {
         ReturnFalse
        }
     }
   ulong elapsed=GetMicrosecondCount()-begin;
   total_us+=elapsed;
   max_us=MathMax(max_us,elapsed);
   boundaries++;

   return(true);
  }

//+------------------------------------------------------------------+
//| SavePhase - Advance the checkpoint protocol                      |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::SavePhase(int phase)
  {
   if(!training||failed||!qcm||qcm.Type()!=defNeuronAlphaQCMOCL||
      qcm.Status()==AG_CORRUPTED||qcm.Status()==AG_TECHNICAL||
      qcm.Status()>=AQCM_RESOURCE_UNSUPPORTED||!qcm.SafeToSave()||phase<0||phase>2)
     {
      ReturnFalse
     }
   ulong begin=GetTickCount64();
   string temp=ModelFile+".tmp",backup=ModelFile+".bak";
   if(phase==0)
     {
      checkpoint_stage=0;
      if(!model.Save(temp,0,0,0,TimeCurrent(),true))
        {
         ReturnFalse
        }
      checkpoint_stage=1;
      save_ms+=GetTickCount64()-begin;
      return(true);
     }
   if(checkpoint_stage!=phase)
     {
      ReturnFalse
     }
   if(phase==1)
     {
      CNet verify;
      if(!verify.UseOpenCLRuntime(model.GetOpenCL()))
        {
         ReturnFalse
        }
      int previous=AlphaQCMLoadMode;
      AlphaQCMLoadMode=AQCM_VERIFY;
      float a=0,b=0,c=0;
      datetime t=0;
      bool valid=verify.Load(temp,a,b,c,t,true);
      AlphaQCMLoadMode=previous;
      if(!valid||!verify.Layer(0)||verify.Layer(0).Type()!=defNeuronBaseOCL||
         verify.Layer(0).Neurons()!=AG_CHANNELS*window+AG_ACCOUNT_SIZE||
         !verify.Layer(1)||CheckPointer(verify.Layer(2))!=POINTER_INVALID||verify.Layer(1).Type()!=defNeuronAlphaQCMOCL||
         verify.Layer(1).Neurons()!=AG_OUTPUT_SIZE)
        {
         ReturnFalse
        }
      checkpoint_stage=2;
      save_ms+=GetTickCount64()-begin;
      return(true);
     }
   bool had=FileIsExist(ModelFile,FILE_COMMON);
   if(had&&!FileCopy(ModelFile,FILE_COMMON,backup,FILE_COMMON|FILE_REWRITE))
     {
      ReturnFalse
     }
   if(!FileMove(temp,FILE_COMMON,ModelFile,FILE_COMMON|FILE_REWRITE))
     {
      if(had&&!FileCopy(backup,FILE_COMMON,ModelFile,FILE_COMMON|FILE_REWRITE))
         Print("AlphaQCM checkpoint restore failed: ",GetLastError());
      ReturnFalse
     }
   checkpoint_stage=0;
   save_ms+=GetTickCount64()-begin;
   return(true);
  }

//+------------------------------------------------------------------+
//| Save - Synchronously save and verify the checkpoint              |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Save()
  {
   for(int phase=0;phase<3;phase++)
     {
      if(!SavePhase(phase))
        {
         ReturnFalse
        }
     }

   return(true);
  }

//+------------------------------------------------------------------+
//| ConfirmFinanceBoundary - align the ledger with the account.      |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::ConfirmFinanceBoundary()
  {
   double ledger_balance=money.reference+money.gross_profit-money.gross_loss;
   double tolerance=0.5*MathPow(10.0,-(double)AccountInfoInteger(ACCOUNT_CURRENCY_DIGITS));
   if(money.pending||money.reconciling||money.unknown_request||
      !MathIsValidNumber(ledger_balance)||!MathIsValidNumber(ledger_volume)||
      MathAbs(ledger_balance-money.balance)>tolerance||
      MathAbs(ledger_volume-money.volume)>AG_LOT_EPSILON)
      return(false);
   finance_boundary_msc=snapshot_msc>last_deal_msc?snapshot_msc:last_deal_msc;
   finance_deal_msc=last_deal_msc;
   finance_deal_ticket=last_deal_ticket;
   finance_balance=money.balance;
   finance_equity=money.equity;
   finance_gross_profit=money.gross_profit;
   finance_gross_loss=money.gross_loss;
   return(true);
  }

//+------------------------------------------------------------------+
//| PrintTestFinance - report the last confirmed monetary boundary.  |
//+------------------------------------------------------------------+
void CAlphaQCMApplication::PrintTestFinance(const bool complete)
  {
   string profit_factor=finance_gross_loss>0?
                        DoubleToString(finance_gross_profit/finance_gross_loss,6):
                        "undefined (no realized losses)";
   PrintFormat("AlphaQCM Test finance %s boundary_msc=%I64d last_deal_msc=%I64d last_deal=%I64u "
               "balance=%.2f equity=%.2f gross_profit=%.2f gross_loss=%.2f cash_profit_factor=%s",
               complete?"CONFIRMED":"PRELIMINARY",finance_boundary_msc,finance_deal_msc,finance_deal_ticket,
               finance_balance,finance_equity,finance_gross_profit,finance_gross_loss,profit_factor);
   if(!complete&&MQLInfoInteger(MQL_TESTER))
     {
      Print("AlphaQCM Tester report can include end-of-test events beyond this confirmed boundary");
     }
  }

//+------------------------------------------------------------------+
//| PrintRunTiming - record elapsed time and actual work performed.  |
//+------------------------------------------------------------------+
void CAlphaQCMApplication::PrintRunTiming()
  {
   ulong now=GetTickCount64();
   PrintFormat("AlphaQCM workload total_ms=%I64u run_ms=%I64u save_ms=%I64u bars=%I64u "
               "decisions=%I64u virtual_trades=%I64u confirmed_deals=%d",
               now-init_started,now-ready_at,save_ms,processed_bars,decisions,money.trades,ArraySize(ledger));
   if(training)
     {
      PrintFormat("AlphaQCM search workload attempts=%I64u verified_episodes=%I64u transitions=%I64u",
                  qcm.SearchAttempts(),qcm.SearchEpisodes(),qcm.SearchV());
     }
  }

//+------------------------------------------------------------------+
//| FinishTestReport - reconcile Tester cash without another order.  |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::FinishTestReport()
  {
   if(Finalized)
      return(true);
   if(training||failed)
     {
      ReturnFalse
     }
   MqlTick quote;
   bool complete=false;
   if(SymbolInfoTick(_Symbol,quote))
     {
      snapshot_msc=quote.time_msc;
      datetime latest=TimeCurrent();
      if(latest<quote.time)
         latest=quote.time;
      if(money.Snapshot(quote.bid,quote.ask,quote.time)&&ReconcileDeals(latest))
        {
         complete=ConfirmFinanceBoundary()&&money.volume==0;
        }
     }
   PrintTestFinance(complete);
   PrintRunTiming();
   Finalized=true;
   return(true);
  }

//+------------------------------------------------------------------+
//| FinishExcluded - Close and reconcile before optional saving      |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::FinishExcluded(bool save,datetime time)
  {
   if(training&&!qcm.FinishSearch(!stop_requested))
     {
      ReturnFalse
     }
   if(training&&open_decision)
     {
      excluded++;
      excluded_cash+=money.equity-start_equity;
      reported_equity=money.equity;
      if(!qcm.DiscardDecision())
        {
         Fault("unfinished decision cancellation failed");
         ReturnFalse
        }
      open_decision=false;
      invalid=false;
     }
   context[AG_CTX_TERMINAL]=context[AG_CTX_MONEY_CONFIRMED]=context[AG_CTX_NEXT_READY]=context[AG_CTX_REWARD]=0;
   if(training)
     {
      if(stop_requested)
        {
         if(!qcm.CancelTraining())
           {
            Fault("unfinished finalization cancellation failed");
            ReturnFalse
           }
        }
      else
        {
         // DISCARD preserves ready predecessors' recorded bootstrap and ends GAE
         // at their buffer edge. It never invents money or a value for the open row.
         if(!Forward(AG_FLUSH,AG_FLAG_DISCARD|AG_FLAG_END,time)||!Train(true))
           {
            ReturnFalse
           }
        }
     }
   if(save&&!Save())
     {
      ReturnFalse
     }
   Finalized=true;
   Print("AlphaQCM terminal money unresolved; unfinished sample excluded; coherent weights retained");

   return(true);
  }

//+------------------------------------------------------------------+
//| Finish - Close, reconcile and finalize before optional saving    |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::Finish(bool ruin,bool save,bool final_pass,bool prepare_only,bool training_done)
  {
   if(failed)
     {
      FaultCleanup();

      return(false);
     }
   if(Finalized)
     {
      return(true);
     }
   double   bid=0,ask=0;
   datetime time=LastBarTime;
   if(simulated&&virtual_gap_terminal&&cursor<ArraySize(history))
     {
      MqlRates current=history[cursor];
      bid=current.open;
      ask=bid+current.spread*money.point;
      time=current.time;
      snapshot_msc=(long)time*1000;
     }
   else
     {
      if(simulated&&cursor>0&&cursor<=ArraySize(history))
        {
         MqlRates last=history[cursor-1];
         bid=last.close;
         ask=bid+last.spread*money.point;
         time=last.time+PeriodSeconds(TimeFrame);
         snapshot_msc=(long)time*1000;
        }
      else
        {
         MqlTick quote;
         if(!SymbolInfoTick(_Symbol,quote))
           {
            return(final_pass?FinishExcluded(save,time):false);
           }
         bid=quote.bid;
         ask=quote.ask;
         time=quote.time;
         snapshot_msc=quote.time_msc;
        }
     }
   // A stop overrides the old desired exposure, not the unresolved request.
   // Execute still waits for pending/unknown reconciliation before sending.
   if(controlled_stopping)
     {
      money.intended_volume=0;
      money.intended_sl=0;
      money.intended_tp=0;
     }
   SAlphaQCMTarget flat;
   ZeroMemory(flat);
   bool settled=ExecuteTarget(flat,bid,ask,time);
   if(!money.Snapshot(bid,ask,time))
     {
      settled=false;
     }
   if(!simulated&&!ReconcileDeals(time))
     {
      Fault("INCOMPLETE_DATA: terminal cash reconciliation failed");
      ReturnFalse
     }
   settled=settled&&!money.pending&&!money.reconciling&&!money.unknown_request&&money.volume==0;
   if(!settled)
     {
      return(final_pass?FinishExcluded(save,time):false);
     }
   ruin=ruin||money.stopout||controlled_stopping;
   if(training&&open_decision)
     {
      if(!simulated)
        {
         RealMoneySample(true);
        }
      else
        {
         interval_reward+=MathPow(trade_gamma,MathMax(delta-1,0))*(money.equity-last_equity)/money.reference;
         last_equity=money.equity;
        }
      if(stop_requested)
        {
         if(!qcm.DiscardDecision())
           {
            ReturnFalse
           }
         excluded++;
         excluded_cash+=money.equity-start_equity;
         reported_equity=money.equity;
         open_decision=false;
         invalid=false;
         Print("AlphaQCM Stop discarded the final untrained trading interval after accounting for cash");
        }
      else
        if(!Feedback(true,false,ruin,time))
        {
         ReturnFalse
        }
     }
   if(training&&!training_done&&!qcm.FinishSearch(!stop_requested))
     {
      ReturnFalse
     }
   if(prepare_only)
     {
      return(true);
     }
   if(training&&!training_done&&stop_requested)
     {
      if(!qcm.CancelTraining())
        {
         ReturnFalse
        }
     }
   if(training&&!training_done&&!stop_requested&&!Train(true))
     {
      ReturnFalse
     }
   if(training&&!training_done&&!stop_requested)
     {
      context[AG_CTX_TERMINAL]=1.0f;
      context[AG_CTX_MONEY_CONFIRMED]=1.0f;
      context[AG_CTX_NEXT_READY]=0.0f;
      if(!Forward(AG_FLUSH,AG_FLAG_END,time)||!Train(true))
        {
         ReturnFalse
        }
      context[AG_CTX_TERMINAL]=context[AG_CTX_MONEY_CONFIRMED]=0.0f;
     }
   if(!open_decision)
     {
      service_cash+=money.equity-reported_equity;
      reported_equity=money.equity;
     }
   if(save&&!Save())
     {
      ReturnFalse
     }
   Finalized=true;
   string profit_factor=money.gross_loss>0?DoubleToString(money.gross_profit/money.gross_loss,6):"undefined (no realized losses)";
   if(training)
     {
      PrintFormat("AlphaQCM actual realized cash gross profit %.2f gross loss %.2f cash profit factor %s max equity drawdown %.2f fraction %.6f",
                  money.gross_profit,money.gross_loss,profit_factor,money.max_drawdown,money.max_drawdown_fraction);
     }
   else
     {
      PrintTestFinance(ConfirmFinanceBoundary());
     }
   PrintFormat("AlphaQCM mean/max us preparation %.1f/%I64u forward %.1f/%I64u PPO %.1f/%I64u",
               prep_calls>0?(double)prep_us/prep_calls:0,max_prep,forward_calls>0?(double)forward_us/forward_calls:0,
               max_forward,ppo_calls>0?(double)ppo_us/ppo_calls:0,max_ppo);
   PrintFormat("AlphaQCM cash attribution policy %.2f service %.2f excluded %.2f external %.2f",
               policy_cash,service_cash,excluded_cash,external_cash);
   if(training)
      PrintFormat("AlphaQCM final V=%I64u U=%I64u target_syncs=%I64u prepared_revision=%I64u active_generation=%I64u trade_updates=%I64u",
                  qcm.SearchV(),qcm.SearchU(),qcm.TargetSyncs(),qcm.PreparedRevision(),qcm.ActiveGeneration(),qcm.TradeUpdates());
   PrintFormat("AlphaQCM final balance %.2f equity %.2f updates %I64u excluded %I64u boundaries %I64u mean_us %.1f max_us %I64u",
               money.balance,money.equity,updates,excluded,boundaries,boundaries>0?(double)total_us/boundaries:0,
               max_us);
   if(!simulated)
      PrintRunTiming();

   return(true);
  }

//+------------------------------------------------------------------+
//| Tick - reconcile risk before processing any new bar boundary.    |
//+------------------------------------------------------------------+
void CAlphaQCMApplication::Tick()
  {
   if(Finalized)
     {
      return;
     }
   if(failed)
     {
      FaultCleanup();
      return;
     }
   if(!TerminalInfoInteger(TERMINAL_CONNECTED)&&!MQLInfoInteger(MQL_TESTER))
     {
      return;
     }
   MqlTick quote;
   if(!SymbolInfoTick(_Symbol,quote))
     {
      return;
     }
   snapshot_msc=quote.time_msc;
   if(!money.Snapshot(quote.bid,quote.ask,quote.time))
     {
      Fault("financial snapshot failed");
      return;
     }
   if(!ReconcileDeals(quote.time))
     {
      Fault("INCOMPLETE_DATA: sealed cash has no mutable causal owner");
      return;
     }
   if(!training)
      ConfirmFinanceBoundary();
   bool ruin=money.stopout||money.equity<=AG_EQUITY_FLOOR*money.reference||(training
             &&money.balance<=AG_MIN_TRADING_BALANCE)||
             (!money.reconciling&&!money.unknown_request&&money.Exhausted(quote.bid,quote.ask)&&
              money.TradeSessionOpen(quote.time));
   if(ruin||controlled_stopping)
     {
      controlled_stopping=true;
      if(Finish(true,training))
        {
         ExpertRemove();
        }
      return;
     }
   if(protective_flat_pending||(money.volume!=0&&(money.sl<=0||money.tp<=0)))
     {
      if(!AdvanceProtectiveFlat())
        {
         Fault("protective terminal reconciliation failed");
         return;
        }
      if(protective_flat_pending)
         return;
     }
   if(money.reconciling&&!money.pending)
     {
      SAlphaQCMTarget remaining;
      remaining.volume=money.intended_volume;
      remaining.sl=money.intended_sl;
      remaining.tp=money.intended_tp;
      remaining.invalid=false;
      if(MathAbs(remaining.volume-money.volume)<money.lot_step-AG_LOT_EPSILON)
        {
         money.reconciling=false;
        }
      else
        {
         ulong owner=request_decision;
         if(!ExecuteTarget(remaining,quote.bid,quote.ask,quote.time,owner))
           {
            if(!AdvanceProtectiveFlat())
               Fault("partial fill protective reconciliation failed");
            return;
           }
        }
     }
   datetime current=iTime(_Symbol,TimeFrame,0);
   if(current>0&&current!=sample_boundary)
     {
      RealMoneySample();
      sample_boundary=current;
     }
   if(current<=0||(current==LastBarTime&&pool_warmup_end==0)||money.pending||money.reconciling)
     {
      return;
     }
   MqlRates bars[];
   int      required=warmup_bars;
   datetime previous=observed_boundary>0?observed_boundary:resume_boundary;
   if(previous>0&&previous<current)
     {
      int missing=iBarShift(_Symbol,TimeFrame,previous,true);
      if(missing>0&&missing<=INT_MAX-window)
        {
         required=MathMax(required,window+missing);
        }
     }
   int copied=CopyRates(_Symbol,TimeFrame,1,required,bars);
   if(copied<window&&required>window)
     {
      copied=CopyRates(_Symbol,TimeFrame,1,window,bars);
     }
   if(copied<window)
     {
      return;
     }
   if(!Boundary(bars,copied,current,quote.bid,quote.ask))
     {
      Fault("bar boundary processing failed");
     }
  }

#ifdef ALPHAGEN_STUDY

//+------------------------------------------------------------------+
//| WaitForRecovery - allow an explicit Study recovery save only.    |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::WaitForRecovery()
  {
   if(!simulated||recovery_saving||!recoverable_fault||!qcm||!qcm.CanRecover())
      return(false);
   stop_requested=false;
   Print("AlphaQCM Study stopped at a recoverable boundary. Use Stop and save to save recovery.");
   Comment("AlphaQCM Study stopped. Use Stop and save to save a recovery checkpoint.");
   ChartRedraw();
   return(true);
  }

//+------------------------------------------------------------------+
//| StudyFinishProgress - Show the next finalization operation       |
//+------------------------------------------------------------------+
void CAlphaQCMApplication::StudyFinishProgress()
  {
   string stage="Closing the final virtual trajectory";
   if(study_finish_stage==2||study_finish_stage==4)
     {
      stage=StringFormat("Final PPO | batch %d/%d | final updates %I64u | flush %d/%d",
                         study_finish_batch_completed,study_finish_batch_total,
                         updates-study_finish_updates,study_finish_contour,1);
     }
   if(study_finish_stage==3)
     {
      stage=StringFormat("Preparing final flush %d/%d",study_finish_contour+1,1);
     }
   if(study_finish_stage==5)
     {
      stage="Final accounting";
     }
   if(study_finish_stage==6)
     {
      stage="Saving 1/3: writing temporary model (indivisible operation)";
     }
   if(study_finish_stage==7)
     {
      stage="Saving 2/3: native reload and OpenCL verification (indivisible operation)";
     }
   if(study_finish_stage==8)
     {
      stage="Saving 3/3: replacing the verified checkpoint";
     }
   if(study_finish_stage==9)
     {
      stage="Finalization complete";
     }
   if(study_finish_stage==10)
     {
      stage="Applying one confirmed search update";
     }
   Comment("\n\nAlphaQCM Study | finalization\n",stage,
           StringFormat("\nElapsed %.1f s | total updates %I64u",
                        (GetMicrosecondCount()-study_finish_started)/1000000.0,updates));
   ChartRedraw();
  }

//+------------------------------------------------------------------+
//| BeginStudyFinish - Start the Study finalizer                     |
//+------------------------------------------------------------------+
//--- Finish reasons: end=1, stop=2, opening ruin=3, bar ruin=4.
bool CAlphaQCMApplication::BeginStudyFinish(int reason,bool ruin)
  {
   study_finish_reason=reason;
   study_finish_ruin=ruin;
   study_finish_saved=false;
   study_finish_batch_total=0;
   study_finish_batch_completed=0;
   study_finish_contour=0;
   study_finish_updates=updates;
   study_finish_started=GetMicrosecondCount();
   study_finish_stage=!stop_requested&&qcm.HasSearchDebt()?10:1;
   PrintFormat("AlphaQCM Study finalization BEGIN reason=%d",reason);
   StudyFinishProgress();

   return(true);
  }

//+------------------------------------------------------------------+
//| StudyFinishStep - Advance one phase of Study finalization        |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::StudyFinishStep()
  {
   if(study_finish_stage==10)
     {
      if(stop_requested||!qcm.HasSearchDebt())
        {
         study_finish_stage=1;
         StudyFinishProgress();
         return(true);
        }
      if(!qcm.DrainSearchStep())
        {
         recoverable_fault=qcm.CanRecover();
         ReturnFalse
        }
      StudyFinishProgress();
      return(true);
     }
   if(stop_requested&&study_finish_stage>1&&study_finish_stage<5)
     {
      if(!qcm.CancelTraining())
        {
         ReturnFalse
        }
      context[AG_CTX_TERMINAL]=context[AG_CTX_MONEY_CONFIRMED]=0.0f;
      study_finish_stage=5;
      study_finish_reason=2;
      StudyFinishProgress();

      return(true);
     }
   int   previous=study_finish_stage;
   ulong begin=GetMicrosecondCount();
   if(study_finish_stage==1)
     {
      if(!Finish(study_finish_ruin,false,false,true))
        {
         ReturnFalse
        }
      study_finish_batch_total=qcm.TrainingTotal();
      study_finish_batch_completed=qcm.TrainingCompleted();
      study_finish_stage=2;
     }
   else
      if(study_finish_stage==2||study_finish_stage==4)
        {
         if(qcm.HasTraining())
           {
            study_finish_batch_total=qcm.TrainingTotal();
            if(!Train())
              {
               ReturnFalse
              }
            study_finish_batch_completed=qcm.HasTraining()?qcm.TrainingCompleted():study_finish_batch_total;
           }
         else
           {
            study_finish_stage=study_finish_contour<1?3:5;
           }
        }
      else
         if(study_finish_stage==3)
           {
            context[AG_CTX_TERMINAL]=1.0f;
            context[AG_CTX_MONEY_CONFIRMED]=1.0f;
            context[AG_CTX_NEXT_READY]=0.0f;
            datetime time=(datetime)(snapshot_msc/1000);
            if(!Forward(AG_FLUSH,AG_FLAG_END,time))
              {
               ReturnFalse
              }
            study_finish_batch_total=qcm.TrainingTotal();
            study_finish_batch_completed=qcm.TrainingCompleted();
            study_finish_contour++;
            study_finish_stage=4;
           }
         else
            if(study_finish_stage==5)
              {
               context[AG_CTX_TERMINAL]=context[AG_CTX_MONEY_CONFIRMED]=0.0f;
               if(!Finish(study_finish_ruin,false,false,false,true))
                 {
                  ReturnFalse
                 }
               Finalized=false;
               bool save=stop_requested||study_finish_reason==2||
                         (study_finish_reason==1&&epoch>=Epochs);
               study_finish_stage=save?6:9;
              }
            else
               if(study_finish_stage>=6&&study_finish_stage<=8)
                 {
                  int phase=study_finish_stage-6;
                  PrintFormat("AlphaQCM checkpoint phase %d/3 BEGIN",phase+1);
                  if(!SavePhase(phase))
                    {
                     PrintFormat("AlphaQCM checkpoint phase %d/3 FAILED error=%d",phase+1,GetLastError());

                     save_retry_pending=true;
                     ObjectSetString(0,"AlphaQCMStop",OBJPROP_TEXT,"Retry save");
                     Comment("AlphaQCM checkpoint write failed. Click Retry save to retry.");
                     return(true);
                    }
                  PrintFormat("AlphaQCM checkpoint phase %d/3 END elapsed_ms=%I64u",phase+1,
                              (GetMicrosecondCount()-begin)/1000);
                  if(phase==2)
                    {
                     study_finish_saved=true;
                    }
                  study_finish_stage++;
                 }
               else
                  if(study_finish_stage==9)
                    {
                     if(stop_requested&&!study_finish_saved)
                       {
                        study_finish_reason=2;
                        study_finish_stage=6;
                        StudyFinishProgress();

                        return(true);
                       }
                     study_finish_stage=0;
                     if(stop_requested||study_finish_reason==2||(study_finish_reason==1&&epoch>=Epochs))
                       {
                        Finalized=true;
                         PrintRunTiming();
                         if(recovery_saving)
                            Print("AlphaQCM RECOVERY_SAVED; verified recovery checkpoint saved");
                         else
                            Print("AlphaQCM Study finalization complete; verified checkpoint saved");
                        ExpertRemove();

                        return(true);
                       }
                     if(study_finish_reason==1)
                       {
                        epoch++;
                        LastBarTime=0;
                        observed_boundary=0;
                        cursor=0;
                        while(cursor<ArraySize(history)&&history[cursor].time<Start)
                          {
                           cursor++;
                          }
                       }
                     if(study_finish_reason==3)
                       {
                        virtual_gap_terminal=false;
                        cursor++;
                       }
                     ResetFinance();

                     return(true);
                    }
   if(previous!=study_finish_stage)
     {
      PrintFormat("AlphaQCM Study finalization stage %d complete; last operation %I64u ms",previous,
                  (GetMicrosecondCount()-begin)/1000);
     }
   StudyFinishProgress();

   return(true);
  }

//+------------------------------------------------------------------+
//| StudyStep - Process one bounded virtual Study step               |
//+------------------------------------------------------------------+
bool CAlphaQCMApplication::StudyStep()
  {
   if(Finalized)
     {
      return(false);
     }
   if(failed)
     {
      if(!recoverable_fault||!qcm.CanRecover())
        {
         ReturnFalse
        }
      if(!stop_requested)
         return(true);
      if(!qcm.ResumeRecovery())
        {
         ReturnFalse
        }
      failed=false;
      recoverable_fault=false;
      recovery_saving=true;
      study_finish_stage=0;
     }
   if(study_finish_stage>0)
     {
      return(StudyFinishStep());
     }
   if(stop_requested)
     {
      if(qcm.NeedsPoolWarmup()&&!qcm.AbortPoolWarmup())
        {
         ReturnFalse
        }
      ClearPoolWarmup();
      // An opening gap may already have been reconciled before a bounded
      // search/PPO operation returned. Finish this bar under its existing
      // protection without another search step or policy action.
      bool partial_bar=cursor<ArraySize(history)&&history[cursor].time+PeriodSeconds(TimeFrame)<=End&&
                        virtual_open_boundary==history[cursor].time&&!cycle_complete&&!virtual_gap_terminal;
      if(partial_bar)
        {
         MqlRates last=history[cursor];
         if(!money.Bar(last))
           {
            Fault("Study stop could not finish the protected virtual bar");
            ReturnFalse
           }
         cursor++;
          processed_bars++;
         MoneySample();
         snapshot_msc=(long)(last.time+PeriodSeconds(TimeFrame))*1000;
        }
      bool stop_ruin=money.equity<=AG_EQUITY_FLOOR*money.reference;

      return(BeginStudyFinish(2,stop_ruin));
     }
   if(cursor>=ArraySize(history)||history[cursor].time+PeriodSeconds(TimeFrame)>End)
     {
      return(BeginStudyFinish(1,false));
     }
   MqlRates bar=history[cursor];
   if(virtual_open_boundary!=bar.time)
     {
      snapshot_msc=(long)bar.time*1000;
      if(!money.PathPoint(bar.open,bar.spread*money.point,bar.time))
        {
         Fault("virtual opening-gap reconciliation failed");
         ReturnFalse
        }
      virtual_open_boundary=bar.time;
      bool gap_ruin=money.equity<=AG_EQUITY_FLOOR*money.reference;
      if(gap_ruin)
        {
         if(open_decision)
           {
            interval_reward+=MathPow(trade_gamma,MathMax(delta-1,0))*(money.equity-last_equity)/money.reference;
            last_equity=money.equity;
           }
         virtual_gap_terminal=true;

         return(BeginStudyFinish(3,true));
        }
     }
   if(!money.Snapshot(bar.open,bar.open+bar.spread*money.point,bar.time))
     {
      ReturnFalse
     }
   if(open_decision)
     {
      interval_reward+=MathPow(trade_gamma,MathMax(delta-1,0))*(money.equity-last_equity)/money.reference;
      last_equity=money.equity;
     }
   if(!Boundary(history,cursor,bar.time,bar.open,bar.open+bar.spread*money.point))
     {
      ReturnFalse
     }
   if(!cycle_complete)
     {
      string stage=StringFormat("IQN-QCM | V %I64u | U %I64u",qcm.SearchV(),qcm.SearchU());
      if(pool_warmup_end>0)
        {
         stage=pool_warmup_staged?"Pool staged | awaiting publication":"Preparing pool context";
        }
      else
         if(qcm.HasTraining())
            stage="Applying a training update";
      Comment(StringFormat("AlphaQCM Study | epoch %d/%d | %s\n%s\nActive pool %d | prepared pool %d\nQ/IQN updates %I64u | trade PPO updates %I64u",
                           epoch,Epochs,TimeToString(bar.time),stage,qcm.ActiveCount(),qcm.PreparedCount(),
                           qcm.SearchU(),qcm.TradeUpdates()));

      return(true);
     }
   if(!money.Bar(bar))
     {
      ReturnFalse
     }
   cursor++;
   processed_bars++;
   MoneySample();
   bool ruin=money.equity<=AG_EQUITY_FLOOR*money.reference||money.Exhausted(bar.close,bar.close+bar.spread*money.point);
   if(ruin)
     {
      return(BeginStudyFinish(4,true));
     }
   string pools=StringFormat("Active %d gen %I64u | prepared %d rev %I64u | V %I64u U %I64u | trade PPO %I64u",
                             qcm.ActiveCount(),qcm.ActiveGeneration(),qcm.PreparedCount(),qcm.PreparedRevision(),
                             qcm.SearchV(),qcm.SearchU(),qcm.TradeUpdates());
   Comment(pools,"\n",StringFormat("AlphaQCM Study | epoch %d/%d | %s\nbalance %.2f equity %.2f | virtual trades %I64u | updates %I64u\nUse the button to stop and save",epoch,Epochs,TimeToString(bar.time),money.balance,money.equity,money.trades,updates));

   return(true);
  }

#endif
#endif

#endif
//+------------------------------------------------------------------+
