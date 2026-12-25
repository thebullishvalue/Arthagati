# PE memory, the rescaling step, and a fault in the test

Data: the live sheet, 5,073 rows, 2006-06-08 to 2026-12-24. Run on v2.16.0; no app code was changed
for it. It led to v2.17.0 (see the end).

## Conclusion
1. PE was not made the default. The case for it, and for changing its memory and rescaling, rested on Validation's statistic against shifted copies of the score, and that comparison is biased.
2. Shifting breaks the link between the score and past prices, so the null is about zero. But PE, and any score built on it, falls when price falls. Ranked inside blocks of about 200 days, "low price, then higher price" appears even in a market nobody can predict.
3. Against unpredictable markets, neither Validation's edge nor Precedent's holdout order is established. The Measured profile has the best evidence of anything tested, borderline and only over the whole history.

## Part 1: memory and rescaling, on the raw statistic
A PE-only score, mean rho over re-cuts (`s1.out`). "Rescaled" is the engine's Layer 4; "direct" maps the percentile straight to a score.

| Memory (half-life) | dev, rescaled | dev, direct | holdout, rescaled | holdout, direct |
|---|---|---|---|---|
| 1 year (the engine) | .115 | .205 | .505 | .530 |
| 2 years | .143 | .236 | .542 | .567 |
| 5 years | .161 | .253 | .580 | .592 |
| never forgets | .171 | .265 | .596 | .601 |
| *Measured profile* | | *.238* | | *.485* |
| *raw −PE* | | *.307* | | *.606* |

- The rescale's drifting means (the expanding mean, then the OU mean) cost the ranking; its spreads barely matter.
- Chosen on past data only, a direct score that never forgets won at 8 of 8 origins, 2010 to 2024.
- Splicing the 2021-03-31 earnings break changes the level, not the ranking (+.001).
- Against shifted copies all of this read p .005 (`s2.out`).

**Part 2 withdraws the inference.** The same changes help in a random market about two thirds as much: 5-year direct spliced beats the engine's PE reading by +.131 on the holdout, and by +.087 on average where nothing is predictable (p .27, `s6.out`). A slower, more direct score is closer to minus the price, and minus the price ranks a random walk's returns well.

## Part 2: random markets
### Method
400 simulated markets: NIFTY's own daily returns redrawn in 20-day blocks (so nothing predicts them), divided by the real earnings path to give PE, beside the real predictors. The app's engine and every PE variant were run on each. p is one-sided: the share of random markets that score at least as high as the real one. Repeated with 1-day and 125-day blocks (160 markets each); the reading does not change.

Statistics: `holdrho`/`devrho` are Validation's (+20/60/125D, 6 blocks) on the holdout and before it; `rhoFull` ranks the whole scored history at once; `terc` is top-third minus bottom-third mean return in points; `bandDev`/`bandHold` are Bullish minus Bearish in points. Rows whose real value is NaN had under 20 days in a band and their p is meaningless.

### Variants
as-is = 1-year memory with the rescaling step; direct = the percentile mapped straight to a score; spl = 2021-03-31 earnings break spliced (factor 0.830).

### Limits
- "Not established" is not "disproved": twenty years holds about four valuation cycles, so only a large effect could pass.
- Measured's predictors were chosen on the rows before the holdout, so its full-history and pre-holdout p-values are flattering.
- The simulated earnings path is the real one and does not react to simulated prices.
- The holdout had been looked at many times before this study.

### Results
```
            sig        stat   real  null_mean  null95     p  nsim
         -price     holdrho  0.544      0.495   0.643 0.317   400
         -price      devrho  0.371      0.350   0.494 0.441   400
         -price   rhoFull60  0.069      0.105   0.274 0.641   400
         -price      terc60  1.090      2.186   6.641 0.661   400
         -price  rhoFull125  0.084      0.144   0.396 0.656   400
         -price     terc125  0.960      4.405  13.634 0.733   400
         -price  rhoFull250  0.095      0.184   0.509 0.648   400
         -price     terc250  0.808      8.426  27.730 0.738   400
            -PE     holdrho  0.604      0.510   0.642 0.120   400
            -PE      devrho  0.300      0.340   0.471 0.706   400
            -PE   rhoFull60  0.138      0.148   0.287 0.549   400
            -PE      terc60  4.106      3.309   6.949 0.397   400
            -PE  rhoFull125  0.183      0.208   0.399 0.581   400
            -PE     terc125  7.228      6.858  14.576 0.479   400
            -PE  rhoFull250  0.259      0.281   0.551 0.566   400
            -PE     terc250 11.939     13.653  30.358 0.581   400
PE engine-as-is     holdrho  0.457      0.377   0.526 0.247   400
PE engine-as-is      devrho  0.086      0.136   0.273 0.723   400
PE engine-as-is   rhoFull60  0.045      0.000   0.176 0.299   400
PE engine-as-is      terc60  0.608     -0.017   4.213 0.394   400
PE engine-as-is   bandDev60 -1.087     -0.132   4.682 0.618   400
PE engine-as-is  bandHold60  7.084      3.445  13.463 0.266   330
PE engine-as-is  rhoFull125  0.062      0.001   0.231 0.339   400
PE engine-as-is     terc125  2.024      0.055   8.631 0.369   400
PE engine-as-is  bandDev125  0.569     -0.203   9.259 0.456   400
PE engine-as-is bandHold125 13.346      7.078  25.197 0.304   318
PE engine-as-is  rhoFull250  0.190      0.007   0.346 0.187   400
PE engine-as-is     terc250 11.845      0.375  18.766 0.145   400
PE engine-as-is  bandDev250 15.839      0.177  19.195 0.090   400
PE engine-as-is bandHold250 13.325     15.931  45.978 0.563   276
   PE 1y direct     holdrho  0.502      0.412   0.553 0.180   400
   PE 1y direct      devrho  0.184      0.205   0.330 0.596   400
   PE 1y direct   rhoFull60  0.100      0.034   0.204 0.239   400
   PE 1y direct      terc60  2.477      0.705   4.655 0.244   400
   PE 1y direct   bandDev60  3.102      1.205   6.939 0.290   399
   PE 1y direct  bandHold60  6.255      4.169  15.194 0.352   343
   PE 1y direct  rhoFull125  0.150      0.051   0.289 0.249   400
   PE 1y direct     terc125  5.672      1.513   9.736 0.224   400
   PE 1y direct  bandDev125  8.738      2.465  13.278 0.182   399
   PE 1y direct bandHold125 11.576      8.647  26.224 0.407   331
   PE 1y direct  rhoFull250  0.293      0.079   0.397 0.165   400
   PE 1y direct     terc250 16.277      3.274  21.050 0.122   400
   PE 1y direct  bandDev250 25.710      5.266  24.895 0.045   399
   PE 1y direct bandHold250 12.757     18.589  47.150 0.659   298
      PE 2y spl     holdrho  0.573      0.444   0.584 0.065   400
      PE 2y spl      devrho  0.209      0.230   0.360 0.621   400
      PE 2y spl   rhoFull60  0.116      0.048   0.217 0.254   400
      PE 2y spl      terc60  2.917      0.997   5.334 0.242   400
      PE 2y spl   bandDev60  4.163      2.070   9.471 0.276   391
      PE 2y spl  bandHold60  7.764      6.378  17.635 0.411   235
      PE 2y spl  rhoFull125  0.189      0.071   0.320 0.232   400
      PE 2y spl     terc125  6.481      2.106  10.852 0.217   400
      PE 2y spl  bandDev125 11.526      4.105  17.964 0.176   391
      PE 2y spl bandHold125 13.509     13.002  30.947 0.480   224
      PE 2y spl  rhoFull250  0.332      0.105   0.434 0.160   400
      PE 2y spl     terc250 17.200      4.566  22.597 0.137   400
      PE 2y spl  bandDev250 29.211      8.167  31.716 0.079   391
      PE 2y spl bandHold250 12.460     26.433  57.767 0.763   193
      PE 5y spl     holdrho  0.588      0.464   0.611 0.087   400
      PE 5y spl      devrho  0.234      0.245   0.376 0.579   400
      PE 5y spl   rhoFull60  0.118      0.062   0.239 0.312   400
      PE 5y spl      terc60  3.329      1.349   5.320 0.237   400
      PE 5y spl   bandDev60  4.083      2.916  10.810 0.355   382
      PE 5y spl  bandHold60    NaN      8.652  18.432 0.010   104
      PE 5y spl  rhoFull125  0.200      0.090   0.343 0.237   400
      PE 5y spl     terc125  7.127      2.837  11.732 0.237   400
      PE 5y spl  bandDev125 12.084      5.452  19.793 0.217   382
      PE 5y spl bandHold125    NaN     17.436  34.664 0.010    97
      PE 5y spl  rhoFull250  0.325      0.131   0.472 0.195   400
      PE 5y spl     terc250 16.936      5.953  25.207 0.167   400
      PE 5y spl  bandDev250 28.163     10.519  35.822 0.141   382
      PE 5y spl bandHold250    NaN     35.340  66.460 0.012    84
       Measured     holdrho  0.455      0.318   0.489 0.110   400
       Measured      devrho  0.160      0.140   0.282 0.424   400
       Measured   rhoFull60  0.184      0.005   0.171 0.050   400
       Measured      terc60  4.304      0.059   4.319 0.055   400
       Measured   bandDev60  6.862     -0.008   5.746 0.035   400
       Measured  bandHold60  8.615      3.215  13.511 0.223   317
       Measured  rhoFull125  0.254      0.005   0.258 0.055   400
       Measured     terc125  9.873      0.107   9.600 0.047   400
       Measured  bandDev125 14.748     -0.218  11.736 0.020   400
       Measured bandHold125 14.172      6.281  28.243 0.290   309
       Measured  rhoFull250  0.350      0.009   0.342 0.047   400
       Measured     terc250 19.700      0.162  19.212 0.050   400
       Measured  bandDev250 27.887     -0.707  23.055 0.027   400
       Measured bandHold250 19.040     10.742  48.167 0.361   279
```

Without the splice, a 5-year memory reads Bearish on 0 of the holdout's 1,268 days.
With it, Bullish on 38. Either way Precedent cannot be tested on the holdout.

## Part 3: the app's own test, v2.17.0
v2.17.0 replaced the shifted null with 1,000 random markets on both pages, and added PE Only as an extra profile. Its verdicts (`v217.out`): no profile's holdout edge is established. Measured is the lowest, p .121; the rest run .146 to .351.

**Correction.** The `bandHold` rows above put Precedent's holdout gap at p .22 to .36. Those are raw points. The statistic the Analogs page tests divides each gap by the spread of returns, and on it Measured reads p .069 (2,000 markets, `v217_blocks.out`). With other block lengths, 500 markets each, it read .047, .081 and .050. It is near the line, and "not established" there is a close call.

**Market count matters.** One draw of 200 markets put that p at .047, which would have read Order Held. That is why the app uses 1,000.

**Not modelled.** In a random market breadth and VIX still follow the real one, so the null for profiles that lean on them is approximate. Price-to-book and dividend yield are moved with the simulated price from v2.17.0 on; Part 2 only tests Measured, which holds neither.
