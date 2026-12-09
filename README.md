# NN_in_Trading

Language / Язык / Мова  
🇬🇧 [English](#english) | 🇷🇺 [Русский](#русский) | 🇺🇦 [Українська](#українська)

---

## English

This repository contains the source code for the article series **“Neural Networks in Trading”**. It includes implementations in MQL5 and OpenCL, usage examples, and auxiliary scripts for reproducing experiments with neural network components in the MetaTrader 5 environment.

The main objective of the project is to demonstrate the practical integration of neural network modules into trading Expert Advisors and to provide a reproducible foundation for research and development of algorithmic trading systems.

### Technical requirements

1. MetaTrader 5 and MetaEditor for compiling and running MQL5 projects.
2. OpenCL runtime and drivers for GPU/CPU (Intel / AMD / NVIDIA).
3. Basic knowledge of MQL5 development and OpenCL concepts.

---

## Русский

Этот репозиторий содержит код к серии статей **«Нейросети в трейдинге»**. Здесь собраны реализации на MQL5 и OpenCL, примеры использования и вспомогательные скрипты для воспроизведения экспериментов с нейросетевыми компонентами в среде MetaTrader 5.

Основная цель проекта — показать практическую интеграцию нейросетевых модулей в торговые советники и предоставить воспроизводимую основу для исследований и разработки алгоритмических торговых систем.

### Технические требования

1. MetaTrader 5 и MetaEditor для компиляции и запуска проектов на MQL5.
2. Среда выполнения OpenCL и драйверы для GPU/CPU (Intel / AMD / NVIDIA).
3. Базовые знания разработки на MQL5 и принципов работы OpenCL.

---

## Українська

Цей репозиторій містить код до серії статей **«Нейромережі в трейдингу»**. Тут зібрані реалізації на MQL5 та OpenCL, приклади використання й допоміжні скрипти для відтворення експериментів із нейромережевими компонентами в середовищі MetaTrader 5.

Головна мета проєкту — продемонструвати практичну інтеграцію нейромережевих модулів у торгові радники та надати відтворювану основу для досліджень і розробки алгоритмічних торгових систем.

### Технічні вимоги

1. MetaTrader 5 і MetaEditor для компіляції та запуску програм на MQL5.
2. Середовище виконання OpenCL та драйвери для GPU/CPU (Intel / AMD / NVIDIA).
3. Базові знання розробки на MQL5 та принципів роботи OpenCL.

## Configuring AlphaQCM profiles

The standard profile in [Trajectory.mqh](Experts/AlphaQCM/Trajectory.mqh) builds Study, StudyOnline and Test for the AlphaQCM trading example. Keep its existing model files and presets for that profile.

Uncomment `#define AQCM_ANALYTIC_PROFILE` in Trajectory.mqh to select the analysis example. Rebuild Study and Test with the same Trajectory.mqh. StudyOnline rejects this profile during initialization. Study and Test in the analysis profile emit no trade requests.

### Run the example

1. Save the indicator listing below as `MQL5/Indicators/AlphaQCMRange.mq5` and compile it in the terminal used by both programs.
2. Save the CSV listing below as `ExternalReference.csv` under `Terminal/Common/Files/AlphaQCM`. The data is synthetic. The three columns give the observation timestamp, availability timestamp and numeric value in broker server time.
3. Load H1 history for EURUSD and GBPUSD. If your broker uses suffixes, update the clock and feature symbols in Trajectory.mqh. Attach Study to a chart and keep it running through `POOL_READY`, `VERIFY_OK` and `STUDY_COMPLETE`. The default Study dates are 2026-02-02 through 2026-02-13, with the upper bound excluded.
4. Run Test on EURUSD H1 at a later date within the example data. In Strategy Tester use M1 OHLC, for example 2026-02-16 through 2026-02-20. Point Test to the same `ModelFile`. The named predictions and skipped decisions are written to `ProfileOutput` under `Terminal/Common/Files`. The four default outputs are the two-bar return and the probability of a positive two-bar return for each instrument.

Set `ProfileTestFrom` and `ProfileTestUntil` to run inference over a closed historical interval from a chart. Leave both at zero to evaluate incoming clock bars. An offline Test interval starts after the checkpoint's training boundary. Close or remove Test from the chart to release its CSV.

### Define another profile

| Declaration in Trajectory.mqh | Change |
| --- | --- |
| `AQCMProfileClock`, `AQCMProfilePeriod`, `AQCMProfileWindow` | Set the decision clock and the number of closed clock bars in each input window. |
| `AQCMProfileFeatures` | Declare ordered OHLCV channels, closed `iCustom` buffers or CSV sources. Set the source symbol, period, units and maximum age in seconds. Zero requires an exact match at the clock slot. `iCustom` sources use the compiled indicator's default inputs. Use buffers whose closed values are stable. |
| `AQCMProfileOperators`, `AQCMProfileMaxTokens`, `AQCMProfileBudget`, `AQCMProfilePool` | Configure the formula vocabulary, the maximum encoded expression length, the number of candidates and the number of retained slots. Three positions in the vocabulary are reserved for BOS, PAD and STOP. |
| `AQCMProfileSearchFeature`, `AQCMProfileSearchHorizon`, `AQCMProfileScore` | Select the feature and horizon for search-target returns and rank candidates by Pearson association or covariance. The analysis profile fits its formula pool once on the first complete causal window. |
| `AQCMProfileLearning` | Set the candidate wave size, prioritized Replay capacity and batch size, Q/IQN encoder widths, quantile samples, target sync interval and search policy parameters. |
| `AQCMProfileHidden`, `AQCMProfileOutputs`, `AQCMProfileTargets` | Choose hidden widths, named head widths and loss weights. List one target per output element in head order, with its source feature, clock-bar horizon and return or binary direction semantics. |

A changed profile needs a new model. A compatible analysis Study checkpoint can continue with `ProfileContinue=true` and a later `ProfileStudyUntil`. Increase `AQCMProfileDataVersion` when native history, indicator semantics or dataset conventions change. Checkpoints compare the ordered profile and the CSV records available through the saved training boundary.

The analysis example generates formulas and trains Q/IQN on the GPU with prioritized Replay. The causal scorer evaluates candidate formulas on the CPU and passes their terminal rewards back to Replay. CNet trains both named output heads with OpenCL.

Current analysis checkpoints include the online and target Q/IQN networks, optimizer state, Replay ring and search counters along with the fitted pool and output model. The previous analysis format remains readable by Test. Start a fresh Study to create a GPU training checkpoint for that profile.

### AlphaQCMRange.mq5

```cpp
//+------------------------------------------------------------------+
//|                                                AlphaQCMRange.mq5 |
//+------------------------------------------------------------------+
#property indicator_separate_window
#property indicator_buffers 1
#property indicator_plots   1
#property indicator_type1   DRAW_LINE
#property indicator_label1  "Bar range"

double BarRange[];

//+------------------------------------------------------------------+
int OnInit(void)
  {
   return(SetIndexBuffer(0,BarRange,INDICATOR_DATA) ? INIT_SUCCEEDED : INIT_FAILED);
  }

//+------------------------------------------------------------------+
int OnCalculate(const int rates_total,const int prev_calculated,const datetime &time[],
                const double &open[],const double &high[],const double &low[],const double &close[],
                const long &tick_volume[],const long &volume[],const int &spread[])
  {
   ArraySetAsSeries(high,false);
   ArraySetAsSeries(low,false);
   int first=MathMax(0,prev_calculated-1);
   for(int i=first;i<rates_total;i++)
      BarRange[i]=high[i]-low[i];
   return(rates_total);
  }
```

### ExternalReference.csv

```csv
observation,availability,value
2026.01.25 00:00:00,2026.01.25 02:00:00,100
2026.01.28 12:00:00,2026.01.28 14:00:00,102
2026.01.30 12:00:00,2026.01.30 14:00:00,101
2026.02.03 12:00:00,2026.02.03 14:00:00,105
2026.02.06 12:00:00,2026.02.06 14:00:00,104
2026.02.10 12:00:00,2026.02.10 14:00:00,103
2026.02.13 12:00:00,2026.02.13 14:00:00,107
2026.02.16 12:00:00,2026.02.16 14:00:00,106
2026.02.19 12:00:00,2026.02.19 14:00:00,108
```
