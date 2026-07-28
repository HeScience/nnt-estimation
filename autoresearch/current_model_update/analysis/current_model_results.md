# Current-Generation Temporal Replication

All values are from the locked 165-pair validation cohort. Parentheses show pair-bootstrap 95% confidence intervals.

## Strategy Performance

| Model | Direct NNT valid | Tier accuracy | Direct NNT ARR MAE | Direct ARR MAE | Decomposed ARR MAE | Paired n | Decomposition vs direct NNT |
|---|---:|---:|---:|---:|---:|---:|---:|
| Claude Sonnet 5 | 158/165 | 0.620 (0.544–0.696) | 0.102 (0.084–0.121) | 0.100 (0.084–0.117) | 0.132 (0.108–0.158) | 156 | -29.3% (-56.4% to -7.6%) |
| GPT-5.5 | 165/165 | 0.654 (0.582–0.727) | 0.102 (0.084–0.121) | 0.103 (0.083–0.125) | 0.154 (0.125–0.184) | 151 | -48.7% (-82.2% to -21.1%) |
| Gemini 3.1 Pro | 163/165 | 0.663 (0.589–0.736) | 0.099 (0.082–0.117) | 0.105 (0.087–0.125) | 0.146 (0.120–0.174) | 163 | -47.6% (-81.5% to -21.5%) |

## Component Accuracy

| Model | Component N | BER MAE | RR MAE | RR:BER native-scale ratio | RR:BER ARR-scale contribution ratio |
|---|---:|---:|---:|---:|---:|
| Claude Sonnet 5 | 14 | 0.137 (0.072–0.214) | 0.433 (0.124–0.914) | 3.16× (0.75–9.69) | 2.12× |
| GPT-5.5 | 14 | 0.170 (0.085–0.267) | 0.316 (0.101–0.617) | 1.86× (0.71–3.18) | 1.25× |
| Gemini 3.1 Pro | 15 | 0.231 (0.139–0.327) | 0.218 (0.071–0.391) | 0.94× (0.30–1.98) | 0.63× |

The paired component analysis is limited to validation pairs with both Cochrane control-event-rate and pooled-relative-risk references that pass the frozen reference checks (0 < BER <= 1; 0 < RR < 5). For direct comparison with the historical cohort, ARR-scale ratios apply the original 181-pair reference weights (0.4908 for BER error and 0.3297 for RR error). Pair-level validation-subset contributions and original-scorecard-compatible unpaired BER/RR summaries are retained in the JSON output as sensitivity analyses.
