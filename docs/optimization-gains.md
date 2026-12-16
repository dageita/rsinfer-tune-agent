# RSInfer 历史正向测量

正值表示吞吐增加或延迟下降。单次 A/B 正值可能来自测量波动。表中保留所有正值及原始对照和候选值，验收状态见对应产物。算子形状同时列出中位延迟变化和最差配对结果。

## run-L20-20261206T130222Z-ky4aqb00 / t001-config / ab

- 优化内容 {'sched.max_batch': 24}
- 阶段通过 False。候选状态 rejected。text-generation-c10/output_throughput: gain 0.80%, worst 0.80% (required 2.00%)
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/trials/t001-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | mean_ttft_ms | 0.156723 | 32188.838254 | 32138.390955 | 0.156723 |
| qa-c10 | mean_tpot_ms | 1.167239 | 28.981713 | 28.643427 | 1.167239 |
| text-generation-c10 | output_throughput | 0.797815 | 341.996107 | 344.724603 | 0.797815 |
| text-generation-c10 | request_throughput | 0.797815 | 0.333981 | 0.336645 | 0.797815 |
| text-generation-c10 | mean_ttft_ms | 0.760991 | 132637.876924 | 131628.514398 | 0.760991 |
| text-generation-c10 | p99_ttft_ms | 0.806740 | 265490.674485 | 263348.854326 | 0.806740 |
| text-generation-c10 | mean_tpot_ms | 0.802277 | 29.024197 | 28.791342 | 0.802277 |
| text-generation-c10 | p99_tpot_ms | 0.621338 | 29.223167 | 29.041592 | 0.621338 |
| text-generation-c10 | p99_e2e_latency_ms | 0.802857 | 295274.814123 | 292904.179018 | 0.802857 |
| summarization-c10 | p99_ttft_ms | 0.246563 | 77342.846373 | 77152.147841 | 0.246563 |

## run-L20-20261206T130222Z-ky4aqb00 / t002-config / ab

- 优化内容 {'sched.overlap': True}
- 阶段通过 True。候选状态 promoted。
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/trials/t002-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | output_throughput | 12.085863 | 338.169991 | 379.040752 | 12.085863 |
| qa-c10 | request_throughput | 12.085863 | 1.320977 | 1.480628 | 12.085863 |
| qa-c10 | mean_ttft_ms | 11.405961 | 32287.043069 | 28604.395510 | 11.405961 |
| qa-c10 | p99_ttft_ms | 11.585155 | 64406.305881 | 56944.735350 | 11.585155 |
| qa-c10 | mean_tpot_ms | 10.104872 | 28.697402 | 25.797566 | 10.104872 |
| qa-c10 | p99_tpot_ms | 11.135029 | 29.408761 | 26.134087 | 11.135029 |
| qa-c10 | p99_e2e_latency_ms | 11.439509 | 71742.246976 | 63535.286358 | 11.439509 |
| text-generation-c10 | output_throughput | 12.270927 | 344.722026 | 387.022616 | 12.270927 |
| text-generation-c10 | request_throughput | 12.270927 | 0.336643 | 0.377952 | 12.270927 |
| text-generation-c10 | mean_ttft_ms | 11.065333 | 131601.496707 | 117039.353043 | 11.065333 |
| text-generation-c10 | p99_ttft_ms | 11.087571 | 263455.032853 | 234244.270276 | 11.087571 |
| text-generation-c10 | mean_tpot_ms | 10.835456 | 28.785324 | 25.666303 | 10.835456 |
| text-generation-c10 | p99_tpot_ms | 11.228307 | 29.052429 | 25.790333 | 11.228307 |
| text-generation-c10 | p99_e2e_latency_ms | 11.090683 | 292906.265078 | 260420.958484 | 11.090683 |
| summarization-c10 | output_throughput | 10.616378 | 287.404144 | 317.916054 | 10.616378 |
| summarization-c10 | request_throughput | 10.616378 | 1.122672 | 1.241860 | 10.616378 |
| summarization-c10 | mean_ttft_ms | 9.777475 | 38918.138672 | 35112.927514 | 9.777475 |
| summarization-c10 | p99_ttft_ms | 10.149980 | 77416.342122 | 69558.598651 | 10.149980 |
| summarization-c10 | mean_tpot_ms | 10.322665 | 31.401373 | 28.159914 | 10.322665 |
| summarization-c10 | p99_tpot_ms | 10.220655 | 34.390916 | 30.875939 | 10.220655 |
| summarization-c10 | p99_e2e_latency_ms | 10.018556 | 85347.783027 | 76797.167407 | 10.018556 |

## run-L20-20261206T130222Z-ky4aqb00 / t002-config / serving

- 优化内容 {'sched.overlap': True}
- 阶段通过 True。候选状态 promoted。
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/trials/t002-config/serving/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | output_throughput | 12.361253 | 309.260817 | 347.488999 | 12.251817 |
| qa-c10 | request_throughput | 12.361253 | 1.208050 | 1.357379 | 12.251817 |
| qa-c10 | mean_ttft_ms | 11.554833 | 19783.939931 | 17497.921723 | 11.467706 |
| qa-c10 | p99_ttft_ms | 11.845837 | 43298.027655 | 38168.977413 | 11.759501 |
| qa-c10 | mean_tpot_ms | 11.031044 | 28.811764 | 25.633500 | 10.942306 |
| qa-c10 | p99_tpot_ms | 12.413508 | 29.769380 | 26.073638 | 12.108182 |
| qa-c10 | p99_e2e_latency_ms | 11.613207 | 50316.183710 | 44472.813915 | 11.522169 |
| text-generation-c10 | output_throughput | 12.480731 | 316.157881 | 355.612404 | 12.089977 |
| text-generation-c10 | request_throughput | 12.480731 | 0.308748 | 0.347278 | 12.089977 |
| text-generation-c10 | mean_ttft_ms | 11.345694 | 79809.981920 | 70754.196173 | 11.049614 |
| text-generation-c10 | p99_ttft_ms | 11.404143 | 176021.439536 | 155945.816692 | 11.096090 |
| text-generation-c10 | mean_tpot_ms | 11.072303 | 28.810727 | 25.620411 | 10.765163 |
| text-generation-c10 | p99_tpot_ms | 11.364573 | 29.132619 | 25.821330 | 10.978050 |
| text-generation-c10 | p99_e2e_latency_ms | 11.266547 | 204336.300642 | 181312.396504 | 10.953297 |
| summarization-c10 | output_throughput | 10.584516 | 268.038100 | 296.403706 | 10.133498 |
| summarization-c10 | request_throughput | 10.584516 | 1.047024 | 1.157827 | 10.133498 |
| summarization-c10 | mean_ttft_ms | 9.690499 | 23770.297017 | 21466.655955 | 9.428584 |
| summarization-c10 | p99_ttft_ms | 10.042720 | 51493.973041 | 46321.699269 | 9.651030 |
| summarization-c10 | mean_tpot_ms | 10.258385 | 31.188128 | 27.988148 | 9.849322 |
| summarization-c10 | p99_tpot_ms | 10.083418 | 34.328362 | 30.866728 | 9.877532 |
| summarization-c10 | p99_e2e_latency_ms | 10.015952 | 58637.012113 | 52763.003040 | 9.633304 |

## run-L20-20261206T130222Z-ky4aqb00 / t003-config / ab

- 优化内容 {'sched.token_budget': 4096}
- 阶段通过 False。候选状态 rejected。text-generation-c10/output_throughput: gain 0.02%, worst 0.02% (required 2.00%)
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/trials/t003-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | output_throughput | 0.121168 | 378.630004 | 379.088781 | 0.121168 |
| qa-c10 | request_throughput | 0.121168 | 1.479023 | 1.480816 | 0.121168 |
| qa-c10 | mean_ttft_ms | 0.127873 | 28633.437065 | 28596.822639 | 0.127873 |
| qa-c10 | p99_ttft_ms | 0.118976 | 57019.038908 | 56951.200139 | 0.118976 |
| qa-c10 | mean_tpot_ms | 0.001612 | 25.792853 | 25.792437 | 0.001612 |
| qa-c10 | p99_e2e_latency_ms | 0.030905 | 63545.221392 | 63525.582785 | 0.030905 |
| text-generation-c10 | output_throughput | 0.022355 | 386.951440 | 387.037944 | 0.022355 |
| text-generation-c10 | request_throughput | 0.022355 | 0.377882 | 0.377967 | 0.022355 |
| text-generation-c10 | mean_ttft_ms | 0.043843 | 117076.167453 | 117024.838246 | 0.043843 |
| text-generation-c10 | p99_ttft_ms | 0.057876 | 234281.787584 | 234146.193860 | 0.057876 |
| text-generation-c10 | mean_tpot_ms | 0.025868 | 25.665872 | 25.659233 | 0.025868 |
| text-generation-c10 | p99_tpot_ms | 0.108492 | 25.799085 | 25.771095 | 0.108492 |
| text-generation-c10 | p99_e2e_latency_ms | 0.022475 | 260468.166765 | 260409.626177 | 0.022475 |
| summarization-c10 | output_throughput | 0.037566 | 317.933814 | 318.053249 | 0.037566 |
| summarization-c10 | request_throughput | 0.037566 | 1.241929 | 1.242396 | 0.037566 |
| summarization-c10 | mean_tpot_ms | 1.619239 | 28.147053 | 27.691285 | 1.619239 |
| summarization-c10 | p99_tpot_ms | 0.062206 | 30.876620 | 30.857413 | 0.062206 |
| summarization-c10 | p99_e2e_latency_ms | 0.040595 | 76794.319602 | 76763.145214 | 0.040595 |

## run-L20-20261206T130222Z-ky4aqb00 / t004-config / ab

- 优化内容 {'sched.token_budget': 1024}
- 阶段通过 False。候选状态 rejected。text-generation-c10/output_throughput: gain -0.02%, worst -0.02% (required 2.00%)
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/trials/t004-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | mean_tpot_ms | 0.558622 | 25.787037 | 25.642985 | 0.558622 |
| qa-c10 | p99_tpot_ms | 0.137513 | 26.137942 | 26.101999 | 0.137513 |
| text-generation-c10 | mean_tpot_ms | 0.021750 | 25.668208 | 25.662625 | 0.021750 |

## run-L20-20261206T130222Z-ky4aqb00 / 最终验收 / run-L20-20261206T130222Z-ky4aqb00

- 优化内容 以交付报告为准
- 阶段通过 True。候选状态 见源文件。
- [原始测量](../runs/run-L20-20261206T130222Z-ky4aqb00/report.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c10 | output_throughput | 12.520968 | 335.843747 | 378.757828 | 11.374099 |
| qa-c10 | request_throughput | 12.520968 | 1.311890 | 1.479523 | 11.374099 |
| qa-c10 | mean_ttft_ms | 11.713544 | 32509.894888 | 28650.049071 | 10.903389 |
| qa-c10 | p99_ttft_ms | 11.758724 | 64817.584755 | 57059.476695 | 10.719471 |
| qa-c10 | mean_tpot_ms | 11.262031 | 28.943209 | 25.728356 | 10.581810 |
| qa-c10 | p99_tpot_ms | 11.485525 | 29.613444 | 26.210673 | 11.357982 |
| qa-c10 | p99_e2e_latency_ms | 11.735342 | 72217.239678 | 63585.807928 | 10.769416 |
| text-generation-c10 | output_throughput | 12.507956 | 343.912106 | 387.054776 | 11.978021 |
| text-generation-c10 | request_throughput | 12.507956 | 0.335852 | 0.377983 | 11.978021 |
| text-generation-c10 | mean_ttft_ms | 11.359586 | 132106.282487 | 117026.559950 | 10.880136 |
| text-generation-c10 | p99_ttft_ms | 11.325465 | 264176.864994 | 234169.607620 | 10.905340 |
| text-generation-c10 | mean_tpot_ms | 11.030575 | 28.859139 | 25.665751 | 10.559436 |
| text-generation-c10 | p99_tpot_ms | 11.502984 | 29.099970 | 25.768329 | 11.037765 |
| text-generation-c10 | p99_e2e_latency_ms | 11.278840 | 293609.270133 | 260399.723860 | 10.854894 |
| summarization-c10 | output_throughput | 10.490452 | 288.205437 | 318.021314 | 10.022752 |
| summarization-c10 | request_throughput | 10.490452 | 1.125802 | 1.242271 | 10.022752 |
| summarization-c10 | mean_ttft_ms | 9.825687 | 38878.651420 | 35087.391905 | 9.497481 |
| summarization-c10 | p99_ttft_ms | 9.811526 | 77032.696897 | 69564.263923 | 9.303545 |
| summarization-c10 | mean_tpot_ms | 10.198551 | 31.299182 | 28.148008 | 9.770672 |
| summarization-c10 | p99_tpot_ms | 9.933425 | 34.262444 | 30.875211 | 9.584589 |
| summarization-c10 | p99_e2e_latency_ms | 9.907842 | 85100.469136 | 76772.031728 | 9.510854 |
| holdout-qa-c20 | output_throughput | 13.855401 | 485.628413 | 553.405906 | 13.369688 |
| holdout-qa-c20 | request_throughput | 13.855401 | 1.896986 | 2.161742 | 13.369688 |
| holdout-qa-c20 | mean_ttft_ms | 13.389505 | 42539.332523 | 36839.170296 | 13.105286 |
| holdout-qa-c20 | p99_ttft_ms | 13.540268 | 88437.005545 | 76366.752164 | 13.076869 |
| holdout-qa-c20 | mean_tpot_ms | 12.751156 | 31.540113 | 27.493516 | 12.435544 |
| holdout-qa-c20 | p99_tpot_ms | 13.274140 | 32.156959 | 27.857451 | 12.750480 |
| holdout-qa-c20 | p99_e2e_latency_ms | 13.441323 | 95745.342036 | 82798.239972 | 13.011849 |
| holdout-text-generation-c20 | output_throughput | 13.133834 | 503.637645 | 569.736416 | 12.716284 |
| holdout-text-generation-c20 | request_throughput | 13.133834 | 0.491834 | 0.556383 | 12.716284 |
| holdout-text-generation-c20 | mean_ttft_ms | 12.129189 | 176149.734603 | 154753.159436 | 11.719793 |
| holdout-text-generation-c20 | p99_ttft_ms | 11.997595 | 367323.044080 | 323268.853111 | 11.635708 |
| holdout-text-generation-c20 | mean_tpot_ms | 11.719302 | 30.552853 | 26.972119 | 11.389364 |
| holdout-text-generation-c20 | p99_tpot_ms | 12.315835 | 30.924583 | 27.115721 | 11.867478 |
| holdout-text-generation-c20 | p99_e2e_latency_ms | 11.928790 | 396374.707127 | 349111.025454 | 11.587614 |
| holdout-translation-c20 | output_throughput | 11.877187 | 477.310194 | 533.000165 | 11.627373 |
| holdout-translation-c20 | request_throughput | 11.877187 | 0.932246 | 1.041016 | 11.627373 |
| holdout-translation-c20 | mean_ttft_ms | 11.156629 | 91366.984955 | 81311.860156 | 10.910179 |
| holdout-translation-c20 | p99_ttft_ms | 11.196232 | 189583.855840 | 168682.442727 | 10.970009 |
| holdout-translation-c20 | mean_tpot_ms | 10.383055 | 31.147325 | 27.931578 | 9.961533 |
| holdout-translation-c20 | p99_tpot_ms | 10.746666 | 32.378662 | 28.870636 | 10.245401 |
| holdout-translation-c20 | p99_e2e_latency_ms | 11.148724 | 204207.354964 | 181744.147084 | 10.880169 |
| holdout-summarization-c20 | output_throughput | 10.066666 | 392.551790 | 432.706179 | 9.435175 |
| holdout-summarization-c20 | request_throughput | 10.066666 | 1.533405 | 1.690259 | 9.435175 |
| holdout-summarization-c20 | mean_ttft_ms | 9.669877 | 55234.248794 | 49817.977606 | 9.174168 |
| holdout-summarization-c20 | p99_ttft_ms | 9.771154 | 113469.893624 | 102176.358678 | 9.163154 |
| holdout-summarization-c20 | mean_tpot_ms | 10.580020 | 34.564727 | 30.850655 | 9.988040 |
| holdout-summarization-c20 | p99_tpot_ms | 10.102007 | 38.886594 | 34.913204 | 9.642822 |
| holdout-summarization-c20 | p99_e2e_latency_ms | 9.778684 | 121127.282239 | 109092.585318 | 9.292365 |
| holdout-document-c20 | output_throughput | 10.068839 | 383.709003 | 422.487974 | 9.907252 |
| holdout-document-c20 | request_throughput | 10.068839 | 0.749432 | 0.825172 | 9.907252 |
| holdout-document-c20 | mean_ttft_ms | 9.175660 | 118041.885607 | 107201.097315 | 9.033122 |
| holdout-document-c20 | p99_ttft_ms | 9.350527 | 242282.921996 | 219644.308385 | 9.245457 |
| holdout-document-c20 | mean_tpot_ms | 10.329859 | 35.665319 | 31.974730 | 10.212448 |
| holdout-document-c20 | p99_tpot_ms | 9.600840 | 40.244546 | 36.387638 | 9.489326 |
| holdout-document-c20 | p99_e2e_latency_ms | 9.465511 | 258004.450773 | 233495.641370 | 9.316263 |
| holdout-longcontext-c20 | output_throughput | 7.513174 | 376.755249 | 404.304932 | 7.173921 |
| holdout-longcontext-c20 | request_throughput | 7.513174 | 0.367925 | 0.394829 | 7.173921 |
| holdout-longcontext-c20 | mean_ttft_ms | 6.901555 | 244511.530878 | 227976.418166 | 6.589625 |
| holdout-longcontext-c20 | p99_ttft_ms | 6.956802 | 502824.170658 | 468671.156593 | 6.644322 |
| holdout-longcontext-c20 | mean_tpot_ms | 7.769941 | 36.361714 | 33.603545 | 7.446097 |
| holdout-longcontext-c20 | p99_tpot_ms | 7.137244 | 40.946877 | 38.079979 | 6.736268 |
| holdout-longcontext-c20 | p99_e2e_latency_ms | 7.113175 | 534270.132835 | 497197.426772 | 6.818116 |

## run-L20-20261209T021940Z-0ks4jr8v / t001-config / ab

- 优化内容 {'sched.overlap': True}
- 阶段通过 True。候选状态 promoted。
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t001-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 12.824433 | 200.709553 | 226.449415 | 12.824433 |
| qa-c6 | request_throughput | 12.824433 | 0.784022 | 0.884568 | 12.824433 |
| qa-c6 | mean_ttft_ms | 11.898191 | 43302.222259 | 38150.040949 | 11.898191 |
| qa-c6 | p99_ttft_ms | 11.922610 | 91037.080811 | 80183.084425 | 11.922610 |
| qa-c6 | mean_tpot_ms | 11.242237 | 27.973899 | 24.829007 | 11.242237 |
| qa-c6 | p99_tpot_ms | 12.085508 | 28.537730 | 25.088800 | 12.085508 |
| qa-c6 | p99_e2e_latency_ms | 11.853714 | 97995.472157 | 86379.368944 | 11.853714 |
| text-generation-c6 | output_throughput | 11.919540 | 204.710469 | 229.111015 | 11.919540 |
| text-generation-c6 | request_throughput | 11.919540 | 0.199913 | 0.223741 | 11.919540 |
| text-generation-c6 | mean_ttft_ms | 10.845352 | 175413.544744 | 156389.328440 | 10.845352 |
| text-generation-c6 | p99_ttft_ms | 10.850087 | 368740.525613 | 328731.856719 | 10.850087 |
| text-generation-c6 | mean_tpot_ms | 10.672218 | 27.827827 | 24.857981 | 10.672218 |
| text-generation-c6 | p99_tpot_ms | 11.020309 | 28.080763 | 24.986176 | 11.020309 |
| text-generation-c6 | p99_e2e_latency_ms | 10.757229 | 396269.632064 | 353642.002102 | 10.757229 |
| summarization-c6 | output_throughput | 11.744772 | 182.010567 | 203.387293 | 11.744772 |
| summarization-c6 | request_throughput | 11.744772 | 0.710979 | 0.794482 | 11.744772 |
| summarization-c6 | mean_ttft_ms | 10.802033 | 48988.397022 | 43696.653995 | 10.802033 |
| summarization-c6 | p99_ttft_ms | 10.901570 | 102279.581843 | 91129.502030 | 10.901570 |
| summarization-c6 | mean_tpot_ms | 10.924775 | 29.345587 | 26.139647 | 10.924775 |
| summarization-c6 | p99_tpot_ms | 11.745429 | 31.406324 | 27.717517 | 11.745429 |
| summarization-c6 | p99_e2e_latency_ms | 10.847691 | 109220.468955 | 97372.570058 | 10.847691 |
| translation-c6 | output_throughput | 12.427044 | 198.269934 | 222.909027 | 12.427044 |
| translation-c6 | request_throughput | 12.427044 | 0.387246 | 0.435369 | 12.427044 |
| translation-c6 | mean_ttft_ms | 11.250872 | 89971.136008 | 79848.598817 | 11.250872 |
| translation-c6 | p99_ttft_ms | 11.271731 | 189087.667681 | 167774.214676 | 11.271731 |
| translation-c6 | mean_tpot_ms | 11.138006 | 28.207760 | 25.065978 | 11.138006 |
| translation-c6 | p99_tpot_ms | 11.929121 | 29.016462 | 25.555053 | 11.929121 |
| translation-c6 | p99_e2e_latency_ms | 11.253530 | 203099.590130 | 180243.716255 | 11.253530 |
| document-c6 | output_throughput | 10.776357 | 181.610600 | 201.181605 | 10.776357 |
| document-c6 | request_throughput | 10.776357 | 0.354708 | 0.392933 | 10.776357 |
| document-c6 | mean_ttft_ms | 9.877134 | 99139.009891 | 89346.916625 | 9.877134 |
| document-c6 | p99_ttft_ms | 9.936243 | 207258.016497 | 186664.356306 | 9.936243 |
| document-c6 | mean_tpot_ms | 10.234207 | 29.637325 | 26.604180 | 10.234207 |
| document-c6 | p99_tpot_ms | 10.855343 | 31.463480 | 28.048012 | 10.855343 |
| document-c6 | p99_e2e_latency_ms | 9.922138 | 221133.284623 | 199192.134850 | 9.922138 |
| longcontext-c6 | output_throughput | 10.585384 | 177.915884 | 196.748964 | 10.585384 |
| longcontext-c6 | request_throughput | 10.585384 | 0.173746 | 0.192138 | 10.585384 |
| longcontext-c6 | mean_ttft_ms | 9.722591 | 204735.365622 | 184829.783789 | 9.722591 |
| longcontext-c6 | p99_ttft_ms | 9.645746 | 427719.570946 | 386462.826498 | 9.645746 |
| longcontext-c6 | mean_tpot_ms | 10.204422 | 30.301476 | 27.209385 | 10.204422 |
| longcontext-c6 | p99_tpot_ms | 10.256011 | 31.938022 | 28.662455 | 10.256011 |
| longcontext-c6 | p99_e2e_latency_ms | 9.668247 | 455853.977246 | 411780.890839 | 9.668247 |
| qa-c40 | output_throughput | 13.129344 | 503.544330 | 569.656396 | 13.129344 |
| qa-c40 | request_throughput | 13.129344 | 1.966970 | 2.225220 | 13.129344 |
| qa-c40 | mean_ttft_ms | 13.916907 | 14555.791176 | 12530.075224 | 13.916907 |
| qa-c40 | p99_ttft_ms | 13.856945 | 29189.956868 | 25145.120587 | 13.856945 |
| qa-c40 | mean_tpot_ms | 12.227595 | 31.161617 | 27.351300 | 12.227595 |
| qa-c40 | p99_tpot_ms | 13.245403 | 32.133484 | 27.877275 | 13.245403 |
| qa-c40 | p99_e2e_latency_ms | 13.155187 | 36940.077370 | 32080.541246 | 13.155187 |
| text-generation-c40 | output_throughput | 13.384651 | 520.200613 | 589.827650 | 13.384651 |
| text-generation-c40 | request_throughput | 13.384651 | 0.508008 | 0.576004 | 13.384651 |
| text-generation-c40 | mean_ttft_ms | 12.207398 | 61700.504974 | 54168.478734 | 12.207398 |
| text-generation-c40 | p99_ttft_ms | 12.586117 | 123818.877781 | 108234.889343 | 12.586117 |
| text-generation-c40 | mean_tpot_ms | 11.844373 | 30.530366 | 26.914236 | 11.844373 |
| text-generation-c40 | p99_tpot_ms | 11.914077 | 30.780485 | 27.113274 | 11.914077 |
| text-generation-c40 | p99_e2e_latency_ms | 12.299176 | 154761.822999 | 135727.394005 | 12.299176 |
| summarization-c40 | output_throughput | 10.632958 | 402.739467 | 445.562584 | 10.632958 |
| summarization-c40 | request_throughput | 10.632958 | 1.573201 | 1.740479 | 10.632958 |
| summarization-c40 | mean_ttft_ms | 9.756875 | 19964.961872 | 18017.005500 | 9.756875 |
| summarization-c40 | p99_ttft_ms | 10.158885 | 39836.964058 | 35789.972700 | 10.158885 |
| summarization-c40 | mean_tpot_ms | 11.085177 | 34.811805 | 30.952855 | 11.085177 |
| summarization-c40 | p99_tpot_ms | 9.878592 | 39.267720 | 35.388622 | 9.878592 |
| summarization-c40 | p99_e2e_latency_ms | 10.213940 | 48155.856712 | 43237.246308 | 10.213940 |
| translation-c40 | output_throughput | 12.506753 | 489.619759 | 550.855292 | 12.506753 |
| translation-c40 | request_throughput | 12.506753 | 0.956289 | 1.075889 | 12.506753 |
| translation-c40 | mean_ttft_ms | 11.935118 | 31944.457561 | 28131.848956 | 11.935118 |
| translation-c40 | p99_ttft_ms | 11.919728 | 63643.046543 | 56056.968661 | 11.919728 |
| translation-c40 | mean_tpot_ms | 11.692661 | 31.324383 | 27.661729 | 11.692661 |
| translation-c40 | p99_tpot_ms | 12.118959 | 32.880900 | 28.896077 | 12.118959 |
| translation-c40 | p99_e2e_latency_ms | 11.803332 | 79893.912826 | 70463.769305 | 11.803332 |
| document-c40 | output_throughput | 10.117010 | 394.943561 | 434.900040 | 10.117010 |
| document-c40 | request_throughput | 10.117010 | 0.771374 | 0.849414 | 10.117010 |
| document-c40 | mean_ttft_ms | 9.216859 | 41791.286511 | 37939.442716 | 9.216859 |
| document-c40 | p99_ttft_ms | 9.041694 | 83386.793265 | 75847.214364 | 9.041694 |
| document-c40 | mean_tpot_ms | 10.364078 | 35.792212 | 32.082679 | 10.364078 |
| document-c40 | p99_tpot_ms | 9.989983 | 40.274112 | 36.250735 | 9.989983 |
| document-c40 | p99_e2e_latency_ms | 9.485932 | 100194.626074 | 90690.231847 | 9.485932 |
| longcontext-c40 | output_throughput | 7.971575 | 384.911185 | 415.594667 | 7.971575 |
| longcontext-c40 | request_throughput | 7.971575 | 0.375890 | 0.405854 | 7.971575 |
| longcontext-c40 | mean_ttft_ms | 7.457613 | 87977.759461 | 81416.718249 | 7.457613 |
| longcontext-c40 | p99_ttft_ms | 7.441231 | 175257.384624 | 162216.078164 | 7.441231 |
| longcontext-c40 | mean_tpot_ms | 8.265417 | 36.781646 | 33.741490 | 8.265417 |
| longcontext-c40 | p99_tpot_ms | 7.890086 | 41.193251 | 37.943068 | 7.890086 |
| longcontext-c40 | p99_e2e_latency_ms | 7.480351 | 209230.188414 | 193579.035800 | 7.480351 |
| qa-c80 | output_throughput | 13.604413 | 505.139319 | 573.860557 | 13.604413 |
| qa-c80 | request_throughput | 13.604413 | 1.973200 | 2.241643 | 13.604413 |
| qa-c80 | mean_ttft_ms | 13.352410 | 14809.728913 | 12832.273262 | 13.352410 |
| qa-c80 | p99_ttft_ms | 13.251069 | 29763.421366 | 25819.449909 | 13.251069 |
| qa-c80 | mean_tpot_ms | 12.483029 | 31.007495 | 27.136820 | 12.483029 |
| qa-c80 | p99_tpot_ms | 12.736483 | 31.838283 | 27.783205 | 12.736483 |
| qa-c80 | p99_e2e_latency_ms | 12.991625 | 37628.479417 | 32739.928536 | 12.991625 |
| text-generation-c80 | output_throughput | 14.802976 | 512.974081 | 588.909510 | 14.802976 |
| text-generation-c80 | request_throughput | 14.802976 | 0.500951 | 0.575107 | 14.802976 |
| text-generation-c80 | mean_ttft_ms | 13.842972 | 62597.870571 | 53932.465021 | 13.842972 |
| text-generation-c80 | p99_ttft_ms | 13.780506 | 125460.067108 | 108171.034820 | 13.780506 |
| text-generation-c80 | mean_tpot_ms | 12.931167 | 30.988136 | 26.981008 | 12.931167 |
| text-generation-c80 | p99_tpot_ms | 13.976951 | 31.554770 | 27.144375 | 13.976951 |
| text-generation-c80 | p99_e2e_latency_ms | 13.287705 | 156532.736093 | 135733.128609 | 13.287705 |
| summarization-c80 | output_throughput | 10.191558 | 404.324425 | 445.531381 | 10.191558 |
| summarization-c80 | request_throughput | 10.191558 | 1.579392 | 1.740357 | 10.191558 |
| summarization-c80 | mean_ttft_ms | 10.281153 | 19646.224132 | 17626.365859 | 10.281153 |
| summarization-c80 | p99_ttft_ms | 10.040953 | 38844.382063 | 34944.035837 | 10.040953 |
| summarization-c80 | mean_tpot_ms | 10.737911 | 34.661775 | 30.939824 | 10.737911 |
| summarization-c80 | p99_tpot_ms | 11.209951 | 39.823008 | 35.358868 | 11.209951 |
| summarization-c80 | p99_e2e_latency_ms | 9.896599 | 47368.485672 | 42680.616634 | 9.896599 |
| translation-c80 | output_throughput | 12.651658 | 486.656555 | 548.226676 | 12.651658 |
| translation-c80 | request_throughput | 12.651658 | 0.950501 | 1.070755 | 12.651658 |
| translation-c80 | mean_ttft_ms | 12.435881 | 32294.580330 | 28278.464627 | 12.435881 |
| translation-c80 | p99_ttft_ms | 12.178650 | 64488.571890 | 56634.734156 | 12.178650 |
| translation-c80 | mean_tpot_ms | 11.773851 | 31.788964 | 28.046179 | 11.773851 |
| translation-c80 | p99_tpot_ms | 12.685976 | 33.102157 | 28.902826 | 12.685976 |
| translation-c80 | p99_e2e_latency_ms | 11.925903 | 80213.234002 | 70647.081487 | 11.925903 |
| document-c80 | output_throughput | 10.302680 | 394.298616 | 434.921941 | 10.302680 |
| document-c80 | request_throughput | 10.302680 | 0.770114 | 0.849457 | 10.302680 |
| document-c80 | mean_ttft_ms | 9.889549 | 42000.215613 | 37846.583605 | 9.889549 |
| document-c80 | p99_ttft_ms | 9.747944 | 83688.666672 | 75530.742532 | 9.747944 |
| document-c80 | mean_tpot_ms | 10.570705 | 35.868352 | 32.076814 | 10.570705 |
| document-c80 | p99_tpot_ms | 10.617994 | 40.564456 | 36.257324 | 10.617994 |
| document-c80 | p99_e2e_latency_ms | 9.651997 | 100223.960789 | 90550.347254 | 9.651997 |
| longcontext-c80 | output_throughput | 8.158036 | 384.271155 | 415.620133 | 8.158036 |
| longcontext-c80 | request_throughput | 8.158036 | 0.375265 | 0.405879 | 8.158036 |
| longcontext-c80 | mean_ttft_ms | 7.951877 | 88992.257006 | 81915.702320 | 7.951877 |
| longcontext-c80 | p99_ttft_ms | 7.629682 | 176913.847050 | 163415.883139 | 7.629682 |
| longcontext-c80 | mean_tpot_ms | 8.436233 | 36.850290 | 33.741514 | 8.436233 |
| longcontext-c80 | p99_tpot_ms | 8.947305 | 41.679507 | 37.950315 | 8.947305 |
| longcontext-c80 | p99_e2e_latency_ms | 7.639183 | 210247.213101 | 194186.043242 | 7.639183 |

## run-L20-20261209T021940Z-0ks4jr8v / t001-config / serving

- 优化内容 {'sched.overlap': True}
- 阶段通过 True。候选状态 promoted。
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t001-config/serving/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| check-qa-c6 | output_throughput | 12.625716 | 199.838906 | 225.069999 | 12.622462 |
| check-qa-c6 | request_throughput | 12.625716 | 0.780621 | 0.879180 | 12.622462 |
| check-qa-c6 | mean_ttft_ms | 11.739100 | 43332.052987 | 38245.257524 | 11.717311 |
| check-qa-c6 | p99_ttft_ms | 11.864523 | 91080.360005 | 80274.108868 | 11.856998 |
| check-qa-c6 | mean_tpot_ms | 11.272680 | 28.329941 | 25.136216 | 11.034495 |
| check-qa-c6 | p99_tpot_ms | 12.558498 | 28.966858 | 25.325323 | 11.496998 |
| check-qa-c6 | p99_e2e_latency_ms | 11.760585 | 98042.515445 | 86512.138532 | 11.742557 |
| check-text-generation-c6 | output_throughput | 12.634187 | 203.436463 | 229.137398 | 12.335798 |
| check-text-generation-c6 | request_throughput | 12.634187 | 0.198668 | 0.223767 | 12.335798 |
| check-text-generation-c6 | mean_ttft_ms | 11.422403 | 176778.067857 | 156585.236043 | 11.259558 |
| check-text-generation-c6 | p99_ttft_ms | 11.365555 | 371675.716837 | 329430.539303 | 11.138035 |
| check-text-generation-c6 | mean_tpot_ms | 11.196773 | 27.985967 | 24.852287 | 10.975676 |
| check-text-generation-c6 | p99_tpot_ms | 12.063255 | 28.402496 | 24.975637 | 11.634292 |
| check-text-generation-c6 | p99_e2e_latency_ms | 11.308480 | 399527.125554 | 354344.157198 | 11.071755 |
| check-summarization-c6 | output_throughput | 10.335033 | 184.442671 | 203.504726 | 10.237902 |
| check-summarization-c6 | request_throughput | 10.335033 | 0.720479 | 0.794940 | 10.237902 |
| check-summarization-c6 | mean_ttft_ms | 9.898497 | 47896.618701 | 43155.512418 | 9.791514 |
| check-summarization-c6 | p99_ttft_ms | 9.801156 | 100096.016256 | 90285.409866 | 9.741185 |
| check-summarization-c6 | mean_tpot_ms | 9.708741 | 28.957167 | 26.145789 | 9.684266 |
| check-summarization-c6 | p99_tpot_ms | 10.721675 | 31.053513 | 27.724010 | 10.605995 |
| check-summarization-c6 | p99_e2e_latency_ms | 9.746094 | 106933.054674 | 96511.178564 | 9.663981 |
| check-translation-c6 | output_throughput | 11.366860 | 199.845694 | 222.552557 | 10.646337 |
| check-translation-c6 | request_throughput | 11.366860 | 0.390324 | 0.434673 | 10.646337 |
| check-translation-c6 | mean_ttft_ms | 10.357925 | 88562.526612 | 79385.950862 | 9.776857 |
| check-translation-c6 | p99_ttft_ms | 10.473039 | 186276.555114 | 166760.853827 | 9.897758 |
| check-translation-c6 | mean_tpot_ms | 10.230326 | 27.992129 | 25.127440 | 9.663428 |
| check-translation-c6 | p99_tpot_ms | 10.653929 | 28.658835 | 25.604655 | 10.127825 |
| check-translation-c6 | p99_e2e_latency_ms | 10.458058 | 200151.561271 | 179211.726917 | 9.864804 |
| check-document-c6 | output_throughput | 11.171413 | 181.087941 | 201.317856 | 11.070382 |
| check-document-c6 | request_throughput | 11.171413 | 0.353687 | 0.393199 | 11.070382 |
| check-document-c6 | mean_ttft_ms | 10.264403 | 98947.100708 | 88790.723587 | 10.198158 |
| check-document-c6 | p99_ttft_ms | 10.297709 | 207284.888351 | 185939.115655 | 10.209987 |
| check-document-c6 | mean_tpot_ms | 10.611146 | 29.759155 | 26.601328 | 10.501679 |
| check-document-c6 | p99_tpot_ms | 10.936230 | 31.492809 | 28.048608 | 10.790717 |
| check-document-c6 | p99_e2e_latency_ms | 10.281077 | 221269.150167 | 198520.126339 | 10.197446 |
| check-longcontext-c6 | output_throughput | 10.857509 | 177.378108 | 196.636249 | 10.647876 |
| check-longcontext-c6 | request_throughput | 10.857509 | 0.173221 | 0.192028 | 10.647876 |
| check-longcontext-c6 | mean_ttft_ms | 9.761977 | 205036.475011 | 185018.415889 | 9.433877 |
| check-longcontext-c6 | p99_ttft_ms | 9.860478 | 429054.416260 | 386746.330252 | 9.697178 |
| check-longcontext-c6 | mean_tpot_ms | 10.426597 | 30.386414 | 27.217973 | 10.200953 |
| check-longcontext-c6 | p99_tpot_ms | 11.443707 | 32.392536 | 28.685568 | 11.314215 |
| check-longcontext-c6 | p99_e2e_latency_ms | 9.889570 | 457380.366510 | 412145.912757 | 9.717470 |
| check-qa-c40 | output_throughput | 13.696863 | 501.452298 | 570.122536 | 13.154070 |
| check-qa-c40 | request_throughput | 13.696863 | 1.958798 | 2.227041 | 13.154070 |
| check-qa-c40 | mean_ttft_ms | 13.442626 | 14861.570780 | 12863.451734 | 13.001790 |
| check-qa-c40 | p99_ttft_ms | 13.649006 | 29548.173519 | 25514.480842 | 13.209643 |
| check-qa-c40 | mean_tpot_ms | 12.588921 | 31.183913 | 27.257584 | 12.175164 |
| check-qa-c40 | p99_tpot_ms | 13.207283 | 32.163855 | 27.914821 | 12.671838 |
| check-qa-c40 | p99_e2e_latency_ms | 13.325834 | 37453.604961 | 32461.406769 | 12.800413 |
| check-text-generation-c40 | output_throughput | 13.890851 | 515.721411 | 587.357860 | 13.700340 |
| check-text-generation-c40 | request_throughput | 13.890851 | 0.503634 | 0.573592 | 13.700340 |
| check-text-generation-c40 | mean_ttft_ms | 12.931183 | 61863.231086 | 53863.419835 | 12.779432 |
| check-text-generation-c40 | p99_ttft_ms | 12.898298 | 123709.777869 | 107752.780771 | 12.702992 |
| check-text-generation-c40 | mean_tpot_ms | 12.362754 | 30.826959 | 27.015835 | 12.229507 |
| check-text-generation-c40 | p99_tpot_ms | 13.279571 | 31.238714 | 27.089703 | 12.856884 |
| check-text-generation-c40 | p99_e2e_latency_ms | 12.560875 | 154635.118251 | 135211.248359 | 12.421021 |
| check-summarization-c40 | output_throughput | 10.778113 | 401.931340 | 445.241827 | 10.249841 |
| check-summarization-c40 | request_throughput | 10.778113 | 1.570044 | 1.739226 | 10.249841 |
| check-summarization-c40 | mean_ttft_ms | 10.500121 | 19908.791264 | 17818.232852 | 10.276431 |
| check-summarization-c40 | p99_ttft_ms | 10.842116 | 39269.612071 | 35011.815932 | 10.664326 |
| check-summarization-c40 | mean_tpot_ms | 11.235701 | 34.853579 | 30.936565 | 10.738700 |
| check-summarization-c40 | p99_tpot_ms | 11.293140 | 39.847825 | 35.347752 | 11.272417 |
| check-summarization-c40 | p99_e2e_latency_ms | 10.751266 | 47886.535635 | 42737.025557 | 10.298267 |
| check-translation-c40 | output_throughput | 13.493546 | 485.584933 | 551.107503 | 13.456834 |
| check-translation-c40 | request_throughput | 13.493546 | 0.948408 | 1.076382 | 13.456834 |
| check-translation-c40 | mean_ttft_ms | 12.443324 | 32447.763347 | 28410.127826 | 12.321244 |
| check-translation-c40 | p99_ttft_ms | 12.594337 | 64857.521914 | 56689.073389 | 12.494768 |
| check-translation-c40 | mean_tpot_ms | 12.465796 | 31.603529 | 27.663897 | 12.459957 |
| check-translation-c40 | p99_tpot_ms | 12.054857 | 32.863742 | 28.901954 | 11.882611 |
| check-translation-c40 | p99_e2e_latency_ms | 12.368214 | 81090.980209 | 71061.466409 | 12.339798 |
| check-document-c40 | output_throughput | 10.425882 | 393.503721 | 434.513784 | 9.752253 |
| check-document-c40 | request_throughput | 10.425882 | 0.768562 | 0.848660 | 9.752253 |
| check-document-c40 | mean_ttft_ms | 9.621215 | 41866.404784 | 37836.652891 | 9.016290 |
| check-document-c40 | p99_ttft_ms | 9.600074 | 83277.184134 | 75279.724216 | 9.049862 |
| check-document-c40 | mean_tpot_ms | 10.689028 | 35.942312 | 32.098932 | 10.079348 |
| check-document-c40 | p99_tpot_ms | 10.083015 | 40.348069 | 36.277662 | 9.398027 |
| check-document-c40 | p99_e2e_latency_ms | 9.493482 | 100105.445375 | 90593.822073 | 8.636069 |
| check-longcontext-c40 | output_throughput | 8.125909 | 384.203552 | 415.417588 | 7.715084 |
| check-longcontext-c40 | request_throughput | 8.125909 | 0.375199 | 0.405681 | 7.715084 |
| check-longcontext-c40 | mean_ttft_ms | 8.004156 | 88893.470993 | 81772.785521 | 7.248805 |
| check-longcontext-c40 | p99_ttft_ms | 7.616997 | 176768.600645 | 163299.715130 | 7.136014 |
| check-longcontext-c40 | mean_tpot_ms | 8.440300 | 36.865989 | 33.753795 | 8.056219 |
| check-longcontext-c40 | p99_tpot_ms | 9.217617 | 41.826355 | 37.961994 | 7.822503 |
| check-longcontext-c40 | p99_e2e_latency_ms | 7.630109 | 210202.314597 | 194160.232926 | 7.242723 |
| check-qa-c80 | output_throughput | 15.527093 | 494.347699 | 571.023105 | 14.139212 |
| check-qa-c80 | request_throughput | 15.527093 | 1.931046 | 2.230559 | 14.139212 |
| check-qa-c80 | mean_ttft_ms | 15.940077 | 15012.187981 | 12617.620336 | 14.989606 |
| check-qa-c80 | p99_ttft_ms | 15.498145 | 30261.977429 | 25569.339432 | 14.647270 |
| check-qa-c80 | mean_tpot_ms | 13.671181 | 31.609741 | 27.283412 | 12.513789 |
| check-qa-c80 | p99_tpot_ms | 15.192930 | 32.989908 | 27.977643 | 15.008787 |
| check-qa-c80 | p99_e2e_latency_ms | 14.893116 | 38101.160472 | 32422.129927 | 13.881599 |
| check-text-generation-c80 | output_throughput | 15.298567 | 510.832325 | 588.981791 | 15.186176 |
| check-text-generation-c80 | request_throughput | 15.298567 | 0.498860 | 0.575178 | 15.186176 |
| check-text-generation-c80 | mean_ttft_ms | 14.421743 | 62826.618040 | 53765.819334 | 14.302027 |
| check-text-generation-c80 | p99_ttft_ms | 14.014978 | 125428.635843 | 107849.542601 | 13.872025 |
| check-text-generation-c80 | mean_tpot_ms | 13.425613 | 31.121252 | 26.942994 | 13.321305 |
| check-text-generation-c80 | p99_tpot_ms | 14.846159 | 31.845926 | 27.118029 | 14.841984 |
| check-text-generation-c80 | p99_e2e_latency_ms | 13.626055 | 156545.950884 | 135214.682562 | 13.513164 |
| check-summarization-c80 | output_throughput | 10.913201 | 401.622510 | 445.447648 | 10.551637 |
| check-summarization-c80 | request_throughput | 10.913201 | 1.568838 | 1.740030 | 10.551637 |
| check-summarization-c80 | mean_ttft_ms | 10.539599 | 20140.557256 | 18017.699690 | 10.305313 |
| check-summarization-c80 | p99_ttft_ms | 10.518238 | 40147.519373 | 35924.142426 | 10.163299 |
| check-summarization-c80 | mean_tpot_ms | 11.337565 | 34.891000 | 30.934949 | 11.079763 |
| check-summarization-c80 | p99_tpot_ms | 11.143762 | 39.788101 | 35.353010 | 10.626049 |
| check-summarization-c80 | p99_e2e_latency_ms | 10.369048 | 48361.092621 | 43346.003607 | 10.063412 |
| check-translation-c80 | output_throughput | 13.965170 | 483.823489 | 551.387195 | 13.696369 |
| check-translation-c80 | request_throughput | 13.965170 | 0.944968 | 1.076928 | 13.696369 |
| check-translation-c80 | mean_ttft_ms | 13.056272 | 32917.719284 | 28619.890821 | 13.036534 |
| check-translation-c80 | p99_ttft_ms | 13.052817 | 65638.321183 | 57070.240635 | 12.813930 |
| check-translation-c80 | mean_tpot_ms | 12.820884 | 31.716342 | 27.649806 | 12.574791 |
| check-translation-c80 | p99_tpot_ms | 12.990839 | 33.209159 | 28.894407 | 12.593159 |
| check-translation-c80 | p99_e2e_latency_ms | 12.726013 | 81834.237754 | 71419.388879 | 12.470226 |
| check-document-c80 | output_throughput | 11.383749 | 390.304821 | 434.732147 | 11.046122 |
| check-document-c80 | request_throughput | 11.383749 | 0.762314 | 0.849086 | 11.046122 |
| check-document-c80 | mean_ttft_ms | 10.461566 | 42670.716544 | 38206.435868 | 10.230049 |
| check-document-c80 | p99_ttft_ms | 10.448339 | 84715.224646 | 75863.048181 | 10.149824 |
| check-document-c80 | mean_tpot_ms | 11.528037 | 36.267774 | 32.086445 | 11.229268 |
| check-document-c80 | p99_tpot_ms | 11.165072 | 40.817987 | 36.260526 | 11.015007 |
| check-document-c80 | p99_e2e_latency_ms | 10.578852 | 101848.026359 | 91073.038574 | 10.342620 |
| check-longcontext-c80 | output_throughput | 9.806575 | 378.034872 | 415.105847 | 9.612315 |
| check-longcontext-c80 | request_throughput | 9.806575 | 0.369175 | 0.405377 | 9.612315 |
| check-longcontext-c80 | mean_ttft_ms | 9.493506 | 90588.134434 | 81987.734485 | 9.291194 |
| check-longcontext-c80 | p99_ttft_ms | 9.188875 | 179815.274133 | 163290.324708 | 8.875102 |
| check-longcontext-c80 | mean_tpot_ms | 11.373846 | 38.089022 | 33.746792 | 9.845099 |
| check-longcontext-c80 | p99_tpot_ms | 10.617376 | 42.466404 | 37.957484 | 10.470649 |
| check-longcontext-c80 | p99_e2e_latency_ms | 8.923020 | 213289.968719 | 194258.059828 | 8.914433 |

## run-L20-20261209T021940Z-0ks4jr8v / t002-config / ab

- 优化内容 {'sched.token_budget': 4096}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t002-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.098153 | 226.173933 | 226.395930 | 0.098153 |
| qa-c6 | request_throughput | 0.098153 | 0.883492 | 0.884359 | 0.098153 |
| qa-c6 | mean_ttft_ms | 0.230682 | 38229.147567 | 38140.959931 | 0.230682 |
| qa-c6 | p99_ttft_ms | 0.112035 | 80292.949516 | 80202.993456 | 0.112035 |
| qa-c6 | mean_tpot_ms | 0.053484 | 24.857061 | 24.843766 | 0.053484 |
| qa-c6 | p99_tpot_ms | 0.084593 | 25.164453 | 25.143166 | 0.084593 |
| qa-c6 | p99_e2e_latency_ms | 0.102414 | 86489.462906 | 86400.885323 | 0.102414 |
| text-generation-c6 | mean_ttft_ms | 0.000992 | 156317.086280 | 156315.535272 | 0.000992 |
| text-generation-c6 | p99_tpot_ms | 0.018946 | 24.969390 | 24.964660 | 0.018946 |
| summarization-c6 | output_throughput | 0.024534 | 203.442923 | 203.492835 | 0.024534 |
| summarization-c6 | request_throughput | 0.024534 | 0.794699 | 0.794894 | 0.024534 |
| summarization-c6 | p99_ttft_ms | 0.028496 | 91102.833569 | 91076.872837 | 0.028496 |
| summarization-c6 | mean_tpot_ms | 1.319686 | 26.139272 | 25.794316 | 1.319686 |
| summarization-c6 | p99_tpot_ms | 0.035666 | 27.710585 | 27.700702 | 0.035666 |
| summarization-c6 | p99_e2e_latency_ms | 0.026424 | 97345.873583 | 97320.150604 | 0.026424 |
| translation-c6 | output_throughput | 0.058062 | 222.864790 | 222.994191 | 0.058062 |
| translation-c6 | request_throughput | 0.058062 | 0.435283 | 0.435536 | 0.058062 |
| translation-c6 | mean_ttft_ms | 0.008405 | 79883.103893 | 79876.390064 | 0.008405 |
| translation-c6 | p99_ttft_ms | 0.064027 | 167811.061502 | 167703.616641 | 0.064027 |
| translation-c6 | mean_tpot_ms | 0.221632 | 25.059528 | 25.003988 | 0.221632 |
| translation-c6 | p99_tpot_ms | 0.032769 | 25.554133 | 25.545759 | 0.032769 |
| translation-c6 | p99_e2e_latency_ms | 0.059112 | 180278.861081 | 180172.295291 | 0.059112 |
| document-c6 | output_throughput | 0.020462 | 201.189096 | 201.230263 | 0.020462 |
| document-c6 | request_throughput | 0.020462 | 0.392947 | 0.393028 | 0.020462 |
| document-c6 | p99_ttft_ms | 0.022143 | 186655.568557 | 186614.236943 | 0.022143 |
| document-c6 | mean_tpot_ms | 0.730418 | 26.602923 | 26.408611 | 0.730418 |
| document-c6 | p99_tpot_ms | 0.040759 | 28.046256 | 28.034824 | 0.040759 |
| document-c6 | p99_e2e_latency_ms | 0.020872 | 199184.454305 | 199142.879670 | 0.020872 |
| longcontext-c6 | output_throughput | 0.170266 | 196.648925 | 196.983751 | 0.170266 |
| longcontext-c6 | request_throughput | 0.170266 | 0.192040 | 0.192367 | 0.170266 |
| longcontext-c6 | mean_ttft_ms | 0.211520 | 184977.085248 | 184585.821273 | 0.211520 |
| longcontext-c6 | p99_ttft_ms | 0.181306 | 386648.187360 | 385947.169464 | 0.181306 |
| longcontext-c6 | mean_tpot_ms | 0.003198 | 27.213546 | 27.212676 | 0.003198 |
| longcontext-c6 | p99_e2e_latency_ms | 0.176851 | 411991.630699 | 411263.021372 | 0.176851 |
| qa-c40 | p99_tpot_ms | 0.026094 | 27.917399 | 27.910115 | 0.026094 |
| text-generation-c40 | output_throughput | 0.023932 | 589.729084 | 589.870221 | 0.023932 |
| text-generation-c40 | request_throughput | 0.023932 | 0.575907 | 0.576045 | 0.023932 |
| text-generation-c40 | mean_tpot_ms | 0.016832 | 26.919487 | 26.914956 | 0.016832 |
| text-generation-c40 | p99_tpot_ms | 0.060227 | 27.115374 | 27.099043 | 0.060227 |
| text-generation-c40 | p99_e2e_latency_ms | 0.002837 | 135747.424632 | 135743.574148 | 0.002837 |
| summarization-c40 | output_throughput | 0.054346 | 445.932452 | 446.174799 | 0.054346 |
| summarization-c40 | request_throughput | 0.054346 | 1.741924 | 1.742870 | 0.054346 |
| summarization-c40 | mean_tpot_ms | 1.741037 | 30.940766 | 30.402076 | 1.741037 |
| summarization-c40 | p99_tpot_ms | 0.097478 | 35.357235 | 35.322770 | 0.097478 |
| translation-c40 | output_throughput | 0.014713 | 551.178114 | 551.259211 | 0.014713 |
| translation-c40 | request_throughput | 0.014713 | 1.076520 | 1.076678 | 0.014713 |
| translation-c40 | p99_ttft_ms | 0.168558 | 56393.229768 | 56298.174307 | 0.168558 |
| translation-c40 | mean_tpot_ms | 0.753339 | 27.656172 | 27.447828 | 0.753339 |
| translation-c40 | p99_tpot_ms | 0.002497 | 28.898777 | 28.898055 | 0.002497 |
| translation-c40 | p99_e2e_latency_ms | 0.143023 | 70639.900642 | 70538.869470 | 0.143023 |
| document-c40 | output_throughput | 0.083164 | 434.952161 | 435.313883 | 0.083164 |
| document-c40 | request_throughput | 0.083164 | 0.849516 | 0.850222 | 0.083164 |
| document-c40 | p99_ttft_ms | 0.348656 | 75833.475528 | 75569.077367 | 0.348656 |
| document-c40 | mean_tpot_ms | 0.871120 | 32.079162 | 31.799714 | 0.871120 |
| document-c40 | p99_tpot_ms | 0.151952 | 36.248632 | 36.193551 | 0.151952 |
| longcontext-c40 | output_throughput | 0.061914 | 415.295653 | 415.552780 | 0.061914 |
| longcontext-c40 | request_throughput | 0.061914 | 0.405562 | 0.405813 | 0.061914 |
| longcontext-c40 | mean_ttft_ms | 0.067542 | 81486.475800 | 81431.437981 | 0.067542 |
| longcontext-c40 | p99_ttft_ms | 0.079219 | 162357.673330 | 162229.055261 | 0.079219 |
| longcontext-c40 | mean_tpot_ms | 0.018959 | 33.754660 | 33.748260 | 0.018959 |
| longcontext-c40 | p99_tpot_ms | 0.077489 | 37.976273 | 37.946845 | 0.077489 |
| longcontext-c40 | p99_e2e_latency_ms | 0.042015 | 193554.704485 | 193473.383017 | 0.042015 |
| qa-c80 | output_throughput | 0.091936 | 572.967953 | 573.494714 | 0.091936 |
| qa-c80 | request_throughput | 0.091936 | 2.238156 | 2.240214 | 0.091936 |
| qa-c80 | mean_ttft_ms | 0.126598 | 12846.921770 | 12830.657848 | 0.126598 |
| qa-c80 | mean_tpot_ms | 0.339808 | 27.248488 | 27.155895 | 0.339808 |
| qa-c80 | p99_tpot_ms | 0.619336 | 27.949941 | 27.776837 | 0.619336 |
| qa-c80 | p99_e2e_latency_ms | 0.106116 | 32737.292033 | 32702.552563 | 0.106116 |
| text-generation-c80 | output_throughput | 0.015482 | 589.076801 | 589.168000 | 0.015482 |
| text-generation-c80 | request_throughput | 0.015482 | 0.575270 | 0.575359 | 0.015482 |
| text-generation-c80 | mean_ttft_ms | 0.042237 | 53925.001483 | 53902.225104 | 0.042237 |
| text-generation-c80 | p99_ttft_ms | 0.107533 | 108131.176669 | 108014.899490 | 0.107533 |
| text-generation-c80 | mean_tpot_ms | 0.019069 | 26.964235 | 26.959093 | 0.019069 |
| text-generation-c80 | p99_tpot_ms | 0.077505 | 27.147850 | 27.126809 | 0.077505 |
| text-generation-c80 | p99_e2e_latency_ms | 0.094457 | 135695.239726 | 135567.066498 | 0.094457 |
| summarization-c80 | mean_tpot_ms | 1.679291 | 30.934570 | 30.415089 | 1.679291 |
| translation-c80 | mean_tpot_ms | 0.422004 | 28.062847 | 27.944421 | 0.422004 |
| document-c80 | output_throughput | 0.094018 | 434.909348 | 435.318240 | 0.094018 |
| document-c80 | request_throughput | 0.094018 | 0.849432 | 0.850231 | 0.094018 |
| document-c80 | p99_ttft_ms | 0.000982 | 75533.216977 | 75532.475352 | 0.000982 |
| document-c80 | mean_tpot_ms | 0.910989 | 32.078328 | 31.786097 | 0.910989 |
| document-c80 | p99_tpot_ms | 0.150427 | 36.251268 | 36.196736 | 0.150427 |
| document-c80 | p99_e2e_latency_ms | 0.091634 | 90551.152619 | 90468.176868 | 0.091634 |
| longcontext-c80 | mean_ttft_ms | 0.011839 | 81926.896214 | 81917.197290 | 0.011839 |
| longcontext-c80 | p99_e2e_latency_ms | 0.005105 | 194191.813439 | 194181.900771 | 0.005105 |

## run-L20-20261209T021940Z-0ks4jr8v / t003-config / ab

- 优化内容 {'sched.max_batch': 24}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.05%, worst -0.05% (required 2.00%) qa-c40/mean_tpot_ms: worst paired gain -13.10% exceeds regression limit qa-c40/p99_tpot_ms: worst paired gain -15.06% exceeds regression limit
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t003-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | p99_tpot_ms | 0.005734 | 25.090179 | 25.088740 | 0.005734 |
| text-generation-c6 | mean_tpot_ms | 0.055755 | 24.870077 | 24.856211 | 0.055755 |
| summarization-c6 | output_throughput | 0.041969 | 203.465102 | 203.550495 | 0.041969 |
| summarization-c6 | request_throughput | 0.041969 | 0.794786 | 0.795119 | 0.041969 |
| summarization-c6 | mean_ttft_ms | 0.105012 | 43674.339660 | 43628.476462 | 0.105012 |
| summarization-c6 | p99_ttft_ms | 0.048530 | 91091.979532 | 91047.772186 | 0.048530 |
| summarization-c6 | mean_tpot_ms | 0.013309 | 26.140190 | 26.136712 | 0.013309 |
| summarization-c6 | p99_e2e_latency_ms | 0.044196 | 97334.017651 | 97291.000193 | 0.044196 |
| translation-c6 | output_throughput | 0.001563 | 222.859570 | 222.863054 | 0.001563 |
| translation-c6 | request_throughput | 0.001563 | 0.435273 | 0.435279 | 0.001563 |
| translation-c6 | mean_ttft_ms | 0.013343 | 79889.823067 | 79879.163465 | 0.013343 |
| translation-c6 | p99_ttft_ms | 0.001300 | 167813.621031 | 167811.439872 | 0.001300 |
| translation-c6 | p99_e2e_latency_ms | 0.002383 | 180284.722622 | 180280.426800 | 0.002383 |
| document-c6 | mean_tpot_ms | 0.006852 | 26.607066 | 26.605243 | 0.006852 |
| qa-c40 | output_throughput | 14.641611 | 568.713092 | 651.981849 | 14.641611 |
| qa-c40 | request_throughput | 14.641611 | 2.221536 | 2.546804 | 14.641611 |
| qa-c40 | mean_ttft_ms | 33.762285 | 12572.421252 | 8327.684578 | 33.762285 |
| qa-c40 | p99_ttft_ms | 17.116220 | 25208.116902 | 20893.440034 | 17.116220 |
| qa-c40 | p99_e2e_latency_ms | 14.886359 | 32143.304396 | 27358.336687 | 14.886359 |
| text-generation-c40 | output_throughput | 14.679670 | 589.734385 | 676.305446 | 14.679670 |
| text-generation-c40 | request_throughput | 14.679670 | 0.575912 | 0.660455 | 14.679670 |
| text-generation-c40 | mean_ttft_ms | 31.961343 | 54182.430673 | 36864.998115 | 31.961343 |
| text-generation-c40 | p99_ttft_ms | 15.037419 | 108254.641753 | 91975.938044 | 15.037419 |
| text-generation-c40 | p99_e2e_latency_ms | 13.271988 | 135752.341188 | 117735.307174 | 13.271988 |
| summarization-c40 | output_throughput | 10.309477 | 445.962757 | 491.939185 | 10.309477 |
| summarization-c40 | request_throughput | 10.309477 | 1.742042 | 1.921637 | 10.309477 |
| summarization-c40 | mean_ttft_ms | 23.803979 | 17977.522781 | 13698.157085 | 23.803979 |
| summarization-c40 | p99_ttft_ms | 10.284806 | 35763.787474 | 32085.551361 | 10.284806 |
| summarization-c40 | p99_e2e_latency_ms | 9.966458 | 43090.928596 | 38796.289396 | 9.966458 |
| translation-c40 | output_throughput | 13.339532 | 551.089212 | 624.601937 | 13.339532 |
| translation-c40 | request_throughput | 13.339532 | 1.076346 | 1.219926 | 13.339532 |
| translation-c40 | mean_ttft_ms | 30.740515 | 28104.076760 | 19464.738787 | 30.740515 |
| translation-c40 | p99_ttft_ms | 14.013435 | 56034.929164 | 48182.510562 | 14.013435 |
| translation-c40 | p99_e2e_latency_ms | 13.460873 | 70564.489078 | 61065.892646 | 13.460873 |
| document-c40 | output_throughput | 9.796499 | 434.744212 | 477.333924 | 9.796499 |
| document-c40 | request_throughput | 9.796499 | 0.849110 | 0.932293 | 9.796499 |
| document-c40 | mean_ttft_ms | 22.706869 | 37963.826103 | 29343.429711 | 22.706869 |
| document-c40 | p99_ttft_ms | 9.433144 | 75677.346086 | 68538.593085 | 9.433144 |
| document-c40 | p99_e2e_latency_ms | 9.903431 | 90809.402207 | 81816.156043 | 9.903431 |
| longcontext-c40 | output_throughput | 8.813668 | 415.482075 | 452.101288 | 8.813668 |
| longcontext-c40 | request_throughput | 8.813668 | 0.405744 | 0.441505 | 8.813668 |
| longcontext-c40 | mean_ttft_ms | 21.184262 | 81446.781996 | 64192.882702 | 21.184262 |
| longcontext-c40 | p99_ttft_ms | 7.815007 | 162341.297252 | 149654.314170 | 7.815007 |
| longcontext-c40 | p99_e2e_latency_ms | 8.524648 | 193502.331337 | 177006.939501 | 8.524648 |
| qa-c80 | output_throughput | 14.269923 | 573.797793 | 655.678296 | 14.269923 |
| qa-c80 | request_throughput | 14.269923 | 2.241398 | 2.561243 | 14.269923 |
| qa-c80 | mean_ttft_ms | 33.179159 | 12840.091261 | 8579.856936 | 33.179159 |
| qa-c80 | p99_ttft_ms | 17.416347 | 25780.647947 | 21290.600957 | 17.416347 |
| qa-c80 | p99_e2e_latency_ms | 15.197022 | 32697.195306 | 27728.195375 | 15.197022 |
| text-generation-c80 | output_throughput | 14.698977 | 588.990941 | 675.566582 | 14.698977 |
| text-generation-c80 | request_throughput | 14.698977 | 0.575186 | 0.659733 | 14.698977 |
| text-generation-c80 | mean_ttft_ms | 31.892929 | 53936.907024 | 36734.847462 | 31.892929 |
| text-generation-c80 | p99_ttft_ms | 15.073945 | 108149.660831 | 91847.240554 | 15.073945 |
| text-generation-c80 | p99_e2e_latency_ms | 13.253817 | 135716.581194 | 117728.954347 | 13.253817 |
| summarization-c80 | output_throughput | 10.247154 | 446.019385 | 491.723679 | 10.247154 |
| summarization-c80 | request_throughput | 10.247154 | 1.742263 | 1.920796 | 10.247154 |
| summarization-c80 | mean_ttft_ms | 24.284505 | 17585.078736 | 13314.629343 | 24.284505 |
| summarization-c80 | p99_ttft_ms | 10.931417 | 34891.173650 | 31077.074079 | 10.931417 |
| summarization-c80 | p99_e2e_latency_ms | 11.040468 | 42627.951384 | 37921.626132 | 11.040468 |
| translation-c80 | output_throughput | 13.212685 | 548.242089 | 620.679591 | 13.212685 |
| translation-c80 | request_throughput | 13.212685 | 1.070785 | 1.212265 | 13.212685 |
| translation-c80 | mean_ttft_ms | 30.478034 | 28276.915000 | 19658.667134 | 30.478034 |
| translation-c80 | p99_ttft_ms | 14.045751 | 56629.479876 | 48675.444022 | 14.045751 |
| translation-c80 | p99_e2e_latency_ms | 12.871944 | 70641.958540 | 61548.965286 | 12.871944 |
| document-c80 | output_throughput | 9.815203 | 434.811438 | 477.489063 | 9.815203 |
| document-c80 | request_throughput | 9.815203 | 0.849241 | 0.932596 | 9.815203 |
| document-c80 | mean_ttft_ms | 22.783689 | 37866.913903 | 29239.434046 | 22.783689 |
| document-c80 | p99_ttft_ms | 9.658188 | 75550.815802 | 68253.975641 | 9.658188 |
| document-c80 | p99_e2e_latency_ms | 9.832522 | 90573.238175 | 81667.604262 | 9.832522 |
| longcontext-c80 | output_throughput | 8.837093 | 415.625223 | 452.354409 | 8.837093 |
| longcontext-c80 | request_throughput | 8.837093 | 0.405884 | 0.441752 | 8.837093 |
| longcontext-c80 | mean_ttft_ms | 21.081515 | 81903.060425 | 64636.654059 | 21.081515 |
| longcontext-c80 | p99_ttft_ms | 7.917016 | 163407.984866 | 150470.948432 | 7.917016 |
| longcontext-c80 | p99_e2e_latency_ms | 8.488383 | 194353.346571 | 177855.889373 | 8.488383 |

## run-L20-20261209T021940Z-0ks4jr8v / t004-config / ab

- 优化内容 {'sched.token_budget': 1024}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t004-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c6 | output_throughput | 0.014093 | 229.131874 | 229.164167 | 0.014093 |
| text-generation-c6 | request_throughput | 0.014093 | 0.223762 | 0.223793 | 0.014093 |
| text-generation-c6 | mean_ttft_ms | 0.017927 | 156362.506231 | 156334.474617 | 0.017927 |
| text-generation-c6 | p99_ttft_ms | 0.014502 | 328696.257858 | 328648.589175 | 0.014502 |
| text-generation-c6 | mean_tpot_ms | 0.016495 | 24.854112 | 24.850013 | 0.016495 |
| text-generation-c6 | p99_e2e_latency_ms | 0.014216 | 353609.099803 | 353558.832377 | 0.014216 |
| translation-c6 | mean_ttft_ms | 0.055904 | 79891.625522 | 79846.962951 | 0.055904 |
| document-c6 | mean_tpot_ms | 0.022757 | 26.612069 | 26.606013 | 0.022757 |
| text-generation-c40 | output_throughput | 0.003071 | 589.716790 | 589.734900 | 0.003071 |
| text-generation-c40 | request_throughput | 0.003071 | 0.575895 | 0.575913 | 0.003071 |
| text-generation-c40 | mean_tpot_ms | 0.046177 | 26.920095 | 26.907664 | 0.046177 |
| summarization-c40 | mean_ttft_ms | 0.047486 | 18023.648543 | 18015.089869 | 0.047486 |
| translation-c40 | mean_ttft_ms | 0.152880 | 28115.828642 | 28072.845078 | 0.152880 |
| qa-c80 | p99_tpot_ms | 0.003026 | 27.776487 | 27.775647 | 0.003026 |
| translation-c80 | mean_ttft_ms | 0.024794 | 28299.912044 | 28292.895465 | 0.024794 |

## run-L20-20261209T021940Z-0ks4jr8v / t005-config / ab

- 优化内容 {'plan.graph_buckets': [1, 2, 4, 8, 16]}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.19%, worst 0.19% (required 2.00%)
- [原始测量](../runs/run-L20-20261209T021940Z-0ks4jr8v/trials/t005-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | mean_ttft_ms | 0.006092 | 38168.442427 | 38166.117331 | 0.006092 |
| qa-c6 | mean_tpot_ms | 0.001995 | 24.841409 | 24.840913 | 0.001995 |
| qa-c6 | p99_tpot_ms | 0.015514 | 25.091236 | 25.087343 | 0.015514 |
| text-generation-c6 | output_throughput | 0.194961 | 228.786773 | 229.232817 | 0.194961 |
| text-generation-c6 | request_throughput | 0.194961 | 0.223425 | 0.223860 | 0.194961 |
| text-generation-c6 | mean_ttft_ms | 0.128252 | 156497.017330 | 156296.306577 | 0.128252 |
| text-generation-c6 | p99_ttft_ms | 0.224390 | 329278.223339 | 328539.356457 | 0.224390 |
| text-generation-c6 | mean_tpot_ms | 0.031929 | 24.852912 | 24.844977 | 0.031929 |
| text-generation-c6 | p99_tpot_ms | 0.024204 | 24.986655 | 24.980607 | 0.024204 |
| text-generation-c6 | p99_e2e_latency_ms | 0.196765 | 354148.661675 | 353451.822497 | 0.196765 |
| translation-c6 | output_throughput | 0.045936 | 222.831311 | 222.933671 | 0.045936 |
| translation-c6 | request_throughput | 0.045936 | 0.435217 | 0.435417 | 0.045936 |
| translation-c6 | mean_ttft_ms | 0.056633 | 79896.397256 | 79851.149428 | 0.056633 |
| translation-c6 | p99_ttft_ms | 0.049223 | 167837.226702 | 167754.612807 | 0.049223 |
| translation-c6 | mean_tpot_ms | 0.035574 | 25.065322 | 25.056405 | 0.035574 |
| translation-c6 | p99_tpot_ms | 0.015469 | 25.551985 | 25.548032 | 0.015469 |
| translation-c6 | p99_e2e_latency_ms | 0.046637 | 180306.996923 | 180222.906575 | 0.046637 |
| document-c6 | output_throughput | 0.018011 | 201.182798 | 201.219034 | 0.018011 |
| document-c6 | request_throughput | 0.018011 | 0.392935 | 0.393006 | 0.018011 |
| document-c6 | mean_ttft_ms | 0.038128 | 89375.301201 | 89341.224037 | 0.038128 |
| document-c6 | p99_ttft_ms | 0.019371 | 186661.243999 | 186625.086069 | 0.019371 |
| document-c6 | mean_tpot_ms | 0.042408 | 26.615472 | 26.604185 | 0.042408 |
| document-c6 | p99_tpot_ms | 0.026094 | 28.043921 | 28.036604 | 0.026094 |
| document-c6 | p99_e2e_latency_ms | 0.018449 | 199191.054959 | 199154.305503 | 0.018449 |
| longcontext-c6 | output_throughput | 0.044488 | 196.664093 | 196.751585 | 0.044488 |
| longcontext-c6 | request_throughput | 0.044488 | 0.192055 | 0.192140 | 0.044488 |
| longcontext-c6 | mean_ttft_ms | 0.041272 | 184906.974208 | 184830.660035 | 0.041272 |
| longcontext-c6 | p99_ttft_ms | 0.041811 | 386616.086449 | 386454.438547 | 0.041811 |
| longcontext-c6 | mean_tpot_ms | 0.021370 | 27.209877 | 27.204062 | 0.021370 |
| longcontext-c6 | p99_tpot_ms | 0.020600 | 28.665457 | 28.659552 | 0.020600 |
| longcontext-c6 | p99_e2e_latency_ms | 0.044591 | 411959.118908 | 411775.424127 | 0.044591 |
| qa-c40 | mean_ttft_ms | 0.175738 | 12569.880463 | 12547.790358 | 0.175738 |
| qa-c40 | p99_ttft_ms | 0.015478 | 25173.319357 | 25169.422980 | 0.015478 |
| qa-c40 | p99_tpot_ms | 1.312420 | 28.255382 | 27.884553 | 1.312420 |
| text-generation-c40 | output_throughput | 0.023260 | 589.507873 | 589.644993 | 0.023260 |
| text-generation-c40 | request_throughput | 0.023260 | 0.575691 | 0.575825 | 0.023260 |
| text-generation-c40 | mean_ttft_ms | 0.042535 | 54225.204183 | 54202.139722 | 0.042535 |
| text-generation-c40 | p99_ttft_ms | 0.012394 | 108308.412770 | 108294.989381 | 0.012394 |
| text-generation-c40 | p99_e2e_latency_ms | 0.004635 | 135800.864568 | 135794.570642 | 0.004635 |
| summarization-c40 | output_throughput | 0.076516 | 445.572032 | 445.912966 | 0.076516 |
| summarization-c40 | request_throughput | 0.076516 | 1.740516 | 1.741848 | 0.076516 |
| summarization-c40 | mean_ttft_ms | 0.223072 | 18025.338564 | 17985.129168 | 0.223072 |
| summarization-c40 | p99_ttft_ms | 0.228791 | 35831.160301 | 35749.181684 | 0.228791 |
| summarization-c40 | p99_tpot_ms | 0.006761 | 35.365380 | 35.362989 | 0.006761 |
| summarization-c40 | p99_e2e_latency_ms | 0.022062 | 43236.261707 | 43226.722948 | 0.022062 |
| translation-c40 | p99_ttft_ms | 0.312992 | 56304.433938 | 56128.205428 | 0.312992 |
| translation-c40 | p99_tpot_ms | 0.028731 | 28.922869 | 28.914559 | 0.028731 |
| document-c40 | output_throughput | 0.000064 | 434.843394 | 434.843674 | 0.000064 |
| document-c40 | request_throughput | 0.000064 | 0.849304 | 0.849304 | 0.000064 |
| document-c40 | p99_ttft_ms | 0.071611 | 75704.864653 | 75650.651749 | 0.071611 |
| document-c40 | p99_tpot_ms | 0.014721 | 36.253939 | 36.248602 | 0.014721 |
| qa-c80 | output_throughput | 0.002872 | 573.526717 | 573.543190 | 0.002872 |
| qa-c80 | request_throughput | 0.002872 | 2.240339 | 2.240403 | 0.002872 |
| qa-c80 | mean_tpot_ms | 0.075276 | 27.156548 | 27.136106 | 0.075276 |
| text-generation-c80 | mean_ttft_ms | 0.019889 | 53937.977260 | 53927.249584 | 0.019889 |
| text-generation-c80 | p99_ttft_ms | 0.011629 | 108167.130938 | 108154.551871 | 0.011629 |
| text-generation-c80 | p99_e2e_latency_ms | 0.001419 | 135731.334578 | 135729.407903 | 0.001419 |

## run-L20-20261210T063222Z-21uxh1uz / t001-config / ab

- 优化内容 {'plan.graph_buckets': [1, 2, 4, 8, 16]}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.08%, worst 0.08% (required 2.00%)
- [原始测量](../runs/run-L20-20261210T063222Z-21uxh1uz/trials/t001-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.023046 | 226.384000 | 226.436173 | 0.023046 |
| qa-c6 | request_throughput | 0.023046 | 0.884312 | 0.884516 | 0.023046 |
| qa-c6 | mean_ttft_ms | 0.052531 | 38162.954841 | 38142.907450 | 0.052531 |
| qa-c6 | p99_ttft_ms | 0.026845 | 80208.260441 | 80186.728602 | 0.026845 |
| qa-c6 | p99_e2e_latency_ms | 0.024259 | 86405.672943 | 86384.711815 | 0.024259 |
| text-generation-c6 | output_throughput | 0.082797 | 229.048818 | 229.238462 | 0.082797 |
| text-generation-c6 | request_throughput | 0.082797 | 0.223680 | 0.223866 | 0.082797 |
| text-generation-c6 | mean_ttft_ms | 0.092221 | 156409.460824 | 156265.218714 | 0.092221 |
| text-generation-c6 | p99_ttft_ms | 0.089728 | 328825.967148 | 328530.916665 | 0.089728 |
| text-generation-c6 | mean_tpot_ms | 0.031089 | 24.859780 | 24.852052 | 0.031089 |
| text-generation-c6 | p99_tpot_ms | 0.134531 | 24.989554 | 24.955935 | 0.134531 |
| text-generation-c6 | p99_e2e_latency_ms | 0.083620 | 353738.841958 | 353443.046644 | 0.083620 |
| summarization-c6 | output_throughput | 0.021130 | 203.633646 | 203.676675 | 0.021130 |
| summarization-c6 | request_throughput | 0.021130 | 0.795444 | 0.795612 | 0.021130 |
| summarization-c6 | mean_ttft_ms | 0.032787 | 43637.879418 | 43623.571970 | 0.032787 |
| summarization-c6 | p99_ttft_ms | 0.023054 | 91007.410081 | 90986.428829 | 0.023054 |
| summarization-c6 | mean_tpot_ms | 0.023635 | 26.125015 | 26.118841 | 0.023635 |
| summarization-c6 | p99_tpot_ms | 0.040992 | 27.692225 | 27.680873 | 0.040992 |
| summarization-c6 | p99_e2e_latency_ms | 0.021925 | 97251.572143 | 97230.249625 | 0.021925 |
| translation-c6 | output_throughput | 0.026319 | 222.918583 | 222.977253 | 0.026319 |
| translation-c6 | request_throughput | 0.026319 | 0.435388 | 0.435502 | 0.026319 |
| translation-c6 | mean_ttft_ms | 0.033488 | 79863.806270 | 79837.061339 | 0.033488 |
| translation-c6 | p99_ttft_ms | 0.028988 | 167764.992641 | 167716.361078 | 0.028988 |
| translation-c6 | mean_tpot_ms | 0.015019 | 25.060387 | 25.056623 | 0.015019 |
| translation-c6 | p99_tpot_ms | 0.009951 | 25.544082 | 25.541540 | 0.009951 |
| translation-c6 | p99_e2e_latency_ms | 0.027152 | 180235.370148 | 180186.432101 | 0.027152 |
| document-c6 | output_throughput | 0.017968 | 201.367916 | 201.404098 | 0.017968 |
| document-c6 | request_throughput | 0.017968 | 0.393297 | 0.393367 | 0.017968 |
| document-c6 | mean_ttft_ms | 0.022269 | 89260.870949 | 89240.993475 | 0.022269 |
| document-c6 | p99_ttft_ms | 0.018533 | 186470.975688 | 186436.416574 | 0.018533 |
| document-c6 | mean_tpot_ms | 0.056418 | 26.592464 | 26.577461 | 0.056418 |
| document-c6 | p99_tpot_ms | 0.026407 | 28.020741 | 28.013342 | 0.026407 |
| document-c6 | p99_e2e_latency_ms | 0.018384 | 199003.749629 | 198967.164500 | 0.018384 |
| longcontext-c6 | mean_tpot_ms | 0.008334 | 27.196807 | 27.194541 | 0.008334 |
| text-generation-c40 | output_throughput | 0.004945 | 589.722625 | 589.751788 | 0.004945 |
| text-generation-c40 | request_throughput | 0.004945 | 0.575901 | 0.575929 | 0.004945 |
| text-generation-c40 | mean_tpot_ms | 0.021518 | 26.920575 | 26.914783 | 0.021518 |
| translation-c40 | p99_ttft_ms | 0.464629 | 56016.854672 | 55756.583842 | 0.464629 |
| translation-c40 | p99_tpot_ms | 0.064612 | 28.882816 | 28.864154 | 0.064612 |
| translation-c40 | p99_e2e_latency_ms | 0.474543 | 70539.873289 | 70205.131227 | 0.474543 |
| text-generation-c80 | output_throughput | 0.014945 | 588.937259 | 589.025275 | 0.014945 |
| text-generation-c80 | request_throughput | 0.014945 | 0.575134 | 0.575220 | 0.014945 |
| text-generation-c80 | mean_tpot_ms | 0.035372 | 26.975940 | 26.966398 | 0.035372 |
| text-generation-c80 | p99_e2e_latency_ms | 0.000597 | 135624.400232 | 135623.589911 | 0.000597 |
| translation-c80 | p99_tpot_ms | 0.006990 | 28.915727 | 28.913705 | 0.006990 |
| longcontext-c80 | output_throughput | 0.034805 | 416.080785 | 416.225601 | 0.034805 |
| longcontext-c80 | request_throughput | 0.034805 | 0.406329 | 0.406470 | 0.034805 |
| longcontext-c80 | mean_ttft_ms | 0.052034 | 81796.355187 | 81753.793342 | 0.052034 |
| longcontext-c80 | p99_ttft_ms | 0.042775 | 163196.951900 | 163127.144141 | 0.042775 |
| longcontext-c80 | mean_tpot_ms | 0.003077 | 33.724693 | 33.723655 | 0.003077 |
| longcontext-c80 | p99_e2e_latency_ms | 0.034582 | 193948.166834 | 193881.095644 | 0.034582 |

## run-L20-20261210T063222Z-21uxh1uz / t002-config / ab

- 优化内容 {'sched.max_batch': 24}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.04%, worst -0.04% (required 2.00%) qa-c40/mean_tpot_ms: worst paired gain -12.76% exceeds regression limit qa-c40/p99_tpot_ms: worst paired gain -14.87% exceeds regression limit
- [原始测量](../runs/run-L20-20261210T063222Z-21uxh1uz/trials/t002-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.002635 | 226.399156 | 226.405122 | 0.002635 |
| qa-c6 | request_throughput | 0.002635 | 0.884372 | 0.884395 | 0.002635 |
| qa-c6 | p99_ttft_ms | 0.001363 | 80201.398652 | 80200.305210 | 0.001363 |
| qa-c6 | mean_tpot_ms | 0.000819 | 24.839918 | 24.839715 | 0.000819 |
| qa-c6 | p99_e2e_latency_ms | 0.002740 | 86399.481280 | 86397.114087 | 0.002740 |
| text-generation-c6 | mean_tpot_ms | 0.048413 | 24.869440 | 24.857400 | 0.048413 |
| summarization-c6 | mean_tpot_ms | 0.003956 | 26.130003 | 26.128969 | 0.003956 |
| translation-c6 | output_throughput | 0.021292 | 222.885076 | 222.932533 | 0.021292 |
| translation-c6 | request_throughput | 0.021292 | 0.435322 | 0.435415 | 0.021292 |
| translation-c6 | mean_ttft_ms | 0.028740 | 79878.427418 | 79855.470591 | 0.028740 |
| translation-c6 | p99_ttft_ms | 0.022786 | 167791.816391 | 167753.582787 | 0.022786 |
| translation-c6 | p99_tpot_ms | 0.012828 | 25.547186 | 25.543908 | 0.012828 |
| translation-c6 | p99_e2e_latency_ms | 0.021709 | 180262.370538 | 180223.236697 | 0.021709 |
| document-c6 | output_throughput | 0.036410 | 201.283957 | 201.357245 | 0.036410 |
| document-c6 | request_throughput | 0.036410 | 0.393133 | 0.393276 | 0.036410 |
| document-c6 | mean_ttft_ms | 0.040051 | 89300.300957 | 89264.534950 | 0.040051 |
| document-c6 | p99_ttft_ms | 0.040985 | 186558.314914 | 186481.853269 | 0.040985 |
| document-c6 | mean_tpot_ms | 0.045205 | 26.604413 | 26.592387 | 0.045205 |
| document-c6 | p99_tpot_ms | 0.042680 | 28.030673 | 28.018710 | 0.042680 |
| document-c6 | p99_e2e_latency_ms | 0.037147 | 199088.516913 | 199014.561636 | 0.037147 |
| qa-c40 | output_throughput | 14.836975 | 568.590068 | 652.951637 | 14.836975 |
| qa-c40 | request_throughput | 14.836975 | 2.221055 | 2.550592 | 14.836975 |
| qa-c40 | mean_ttft_ms | 33.954472 | 12572.462608 | 8303.549367 | 33.954472 |
| qa-c40 | p99_ttft_ms | 17.424817 | 25217.785778 | 20823.632775 | 17.424817 |
| qa-c40 | p99_e2e_latency_ms | 15.180726 | 32172.545221 | 27288.519306 | 15.180726 |
| text-generation-c40 | output_throughput | 14.702588 | 589.579112 | 676.262502 | 14.702588 |
| text-generation-c40 | request_throughput | 14.702588 | 0.575761 | 0.660413 | 14.702588 |
| text-generation-c40 | mean_ttft_ms | 31.966925 | 54184.854367 | 36863.622676 | 31.966925 |
| text-generation-c40 | p99_ttft_ms | 15.038679 | 108251.859790 | 91972.210022 | 15.038679 |
| text-generation-c40 | p99_e2e_latency_ms | 13.271742 | 135760.662027 | 117742.856849 | 13.271742 |
| summarization-c40 | output_throughput | 10.393840 | 446.795927 | 493.235182 | 10.393840 |
| summarization-c40 | request_throughput | 10.393840 | 1.745297 | 1.926700 | 10.393840 |
| summarization-c40 | mean_ttft_ms | 24.009774 | 17948.710270 | 13639.265557 | 24.009774 |
| summarization-c40 | p99_ttft_ms | 10.823356 | 35662.537543 | 31802.654020 | 10.823356 |
| summarization-c40 | p99_e2e_latency_ms | 10.385295 | 43005.161799 | 38538.949016 | 10.385295 |
| translation-c40 | output_throughput | 13.351459 | 551.549713 | 625.189646 | 13.351459 |
| translation-c40 | request_throughput | 13.351459 | 1.077246 | 1.221074 | 13.351459 |
| translation-c40 | mean_ttft_ms | 30.813892 | 28072.196684 | 19422.060338 | 30.813892 |
| translation-c40 | p99_ttft_ms | 14.787976 | 56069.965446 | 47778.352667 | 14.787976 |
| translation-c40 | p99_e2e_latency_ms | 13.709818 | 70590.568962 | 60912.730139 | 13.709818 |
| document-c40 | output_throughput | 9.899997 | 435.344305 | 478.443379 | 9.899997 |
| document-c40 | request_throughput | 9.899997 | 0.850282 | 0.934460 | 9.899997 |
| document-c40 | mean_ttft_ms | 22.802164 | 37883.697349 | 29245.394503 | 22.802164 |
| document-c40 | p99_ttft_ms | 9.780645 | 75595.791206 | 68202.035321 | 9.780645 |
| document-c40 | p99_e2e_latency_ms | 9.771106 | 90470.557600 | 81630.583301 | 9.771106 |
| longcontext-c40 | output_throughput | 8.877538 | 415.961261 | 452.888378 | 8.877538 |
| longcontext-c40 | request_throughput | 8.877538 | 0.406212 | 0.442274 | 8.877538 |
| longcontext-c40 | mean_ttft_ms | 21.289205 | 81330.982867 | 64016.263330 | 21.289205 |
| longcontext-c40 | p99_ttft_ms | 7.818249 | 162043.363923 | 149374.409806 | 7.818249 |
| longcontext-c40 | p99_e2e_latency_ms | 8.520677 | 193240.994068 | 176775.552791 | 8.520677 |
| qa-c80 | output_throughput | 14.116356 | 573.996673 | 655.024089 | 14.116356 |
| qa-c80 | request_throughput | 14.116356 | 2.242175 | 2.558688 | 14.116356 |
| qa-c80 | mean_ttft_ms | 33.135181 | 12831.801718 | 8579.961047 | 33.135181 |
| qa-c80 | p99_ttft_ms | 17.222883 | 25717.712607 | 21288.381055 | 17.222883 |
| qa-c80 | p99_e2e_latency_ms | 14.930894 | 32630.461376 | 27758.441843 | 14.930894 |
| text-generation-c80 | output_throughput | 14.606987 | 589.253721 | 675.325936 | 14.606987 |
| text-generation-c80 | request_throughput | 14.606987 | 0.575443 | 0.659498 | 14.606987 |
| text-generation-c80 | mean_ttft_ms | 31.813138 | 53896.448647 | 36750.297248 | 31.813138 |
| text-generation-c80 | p99_ttft_ms | 14.947225 | 108002.281316 | 91858.937850 | 14.947225 |
| text-generation-c80 | p99_e2e_latency_ms | 13.133233 | 135547.289375 | 117745.547459 | 13.133233 |
| summarization-c80 | output_throughput | 10.411809 | 446.695410 | 493.204481 | 10.411809 |
| summarization-c80 | request_throughput | 10.411809 | 1.744904 | 1.926580 | 10.411809 |
| summarization-c80 | mean_ttft_ms | 24.568289 | 17561.767032 | 13247.141372 | 24.568289 |
| summarization-c80 | p99_ttft_ms | 11.115249 | 34822.375000 | 30951.781202 | 11.115249 |
| summarization-c80 | p99_e2e_latency_ms | 11.191007 | 42559.459027 | 37796.626925 | 11.191007 |
| translation-c80 | output_throughput | 13.230399 | 548.434055 | 620.994070 | 13.230399 |
| translation-c80 | request_throughput | 13.230399 | 1.071160 | 1.212879 | 13.230399 |
| translation-c80 | mean_ttft_ms | 30.540203 | 28274.596424 | 19639.477174 | 30.540203 |
| translation-c80 | p99_ttft_ms | 14.067830 | 56608.066078 | 48644.539496 | 14.067830 |
| translation-c80 | p99_e2e_latency_ms | 12.887609 | 70616.148844 | 61515.415482 | 12.887609 |
| document-c80 | output_throughput | 9.640996 | 435.775602 | 477.788712 | 9.640996 |
| document-c80 | request_throughput | 9.640996 | 0.851124 | 0.933181 | 9.640996 |
| document-c80 | mean_ttft_ms | 22.630571 | 37756.328809 | 29211.856132 | 22.630571 |
| document-c80 | p99_ttft_ms | 9.484017 | 75345.961001 | 68200.136902 | 9.484017 |
| document-c80 | p99_e2e_latency_ms | 9.643139 | 90324.290298 | 81614.193529 | 9.643139 |
| longcontext-c80 | output_throughput | 8.714663 | 416.465636 | 452.759212 | 8.714663 |
| longcontext-c80 | request_throughput | 8.714663 | 0.406705 | 0.442148 | 8.714663 |
| longcontext-c80 | mean_ttft_ms | 20.990627 | 81705.934753 | 64555.346819 | 20.990627 |
| longcontext-c80 | p99_ttft_ms | 7.794217 | 163014.807586 | 150309.080098 | 7.794217 |
| longcontext-c80 | p99_e2e_latency_ms | 8.294940 | 193767.540677 | 177694.639374 | 8.294940 |

## run-L20-20261210T063222Z-21uxh1uz / t003-config / ab

- 优化内容 {'sched.token_budget': 4096}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.04%, worst -0.04% (required 2.00%)
- [原始测量](../runs/run-L20-20261210T063222Z-21uxh1uz/trials/t003-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.000962 | 226.411074 | 226.413253 | 0.000962 |
| qa-c6 | request_throughput | 0.000962 | 0.884418 | 0.884427 | 0.000962 |
| qa-c6 | mean_ttft_ms | 0.016058 | 38160.974271 | 38154.846423 | 0.016058 |
| qa-c6 | p99_ttft_ms | 0.007187 | 80198.409220 | 80192.645228 | 0.007187 |
| qa-c6 | p99_e2e_latency_ms | 0.001028 | 86394.768955 | 86393.880986 | 0.001028 |
| text-generation-c6 | mean_tpot_ms | 0.076701 | 24.872805 | 24.853728 | 0.076701 |
| summarization-c6 | output_throughput | 0.010157 | 203.644929 | 203.665613 | 0.010157 |
| summarization-c6 | request_throughput | 0.010157 | 0.795488 | 0.795569 | 0.010157 |
| summarization-c6 | p99_ttft_ms | 0.011337 | 91001.118802 | 90990.801940 | 0.011337 |
| summarization-c6 | mean_tpot_ms | 1.342880 | 26.125295 | 25.774464 | 1.342880 |
| summarization-c6 | p99_e2e_latency_ms | 0.011450 | 97245.768597 | 97234.633787 | 0.011450 |
| translation-c6 | output_throughput | 0.041873 | 222.932751 | 223.026100 | 0.041873 |
| translation-c6 | request_throughput | 0.041873 | 0.435416 | 0.435598 | 0.041873 |
| translation-c6 | p99_ttft_ms | 0.044867 | 167752.463233 | 167677.197447 | 0.044867 |
| translation-c6 | mean_tpot_ms | 0.267541 | 25.064959 | 24.997900 | 0.267541 |
| translation-c6 | p99_tpot_ms | 0.018916 | 25.548316 | 25.543483 | 0.018916 |
| translation-c6 | p99_e2e_latency_ms | 0.043074 | 180224.510336 | 180146.880185 | 0.043074 |
| document-c6 | mean_tpot_ms | 0.715160 | 26.602023 | 26.411776 | 0.715160 |
| document-c6 | p99_tpot_ms | 0.002311 | 28.017946 | 28.017299 | 0.002311 |
| longcontext-c6 | output_throughput | 0.154093 | 196.887049 | 197.190439 | 0.154093 |
| longcontext-c6 | request_throughput | 0.154093 | 0.192273 | 0.192569 | 0.154093 |
| longcontext-c6 | mean_ttft_ms | 0.149881 | 184654.693408 | 184377.930213 | 0.149881 |
| longcontext-c6 | p99_ttft_ms | 0.170017 | 386166.866533 | 385510.316378 | 0.170017 |
| longcontext-c6 | p99_e2e_latency_ms | 0.160749 | 411488.955477 | 410827.490427 | 0.160749 |
| qa-c40 | output_throughput | 0.218429 | 568.419573 | 569.661168 | 0.218429 |
| qa-c40 | request_throughput | 0.218429 | 2.220389 | 2.225239 | 0.218429 |
| qa-c40 | mean_ttft_ms | 0.242197 | 12564.105966 | 12533.676128 | 0.242197 |
| qa-c40 | p99_ttft_ms | 0.263560 | 25213.727137 | 25147.273947 | 0.263560 |
| qa-c40 | mean_tpot_ms | 0.177912 | 27.399887 | 27.351139 | 0.177912 |
| qa-c40 | p99_tpot_ms | 0.067978 | 27.896251 | 27.877288 | 0.067978 |
| qa-c40 | p99_e2e_latency_ms | 0.218815 | 32158.267630 | 32087.900545 | 0.218815 |
| text-generation-c40 | output_throughput | 0.032402 | 589.690640 | 589.881711 | 0.032402 |
| text-generation-c40 | request_throughput | 0.032402 | 0.575870 | 0.576056 | 0.032402 |
| text-generation-c40 | mean_ttft_ms | 0.026655 | 54193.241365 | 54178.796374 | 0.026655 |
| text-generation-c40 | p99_ttft_ms | 0.025365 | 108266.225455 | 108238.764197 | 0.025365 |
| text-generation-c40 | mean_tpot_ms | 0.052485 | 26.922493 | 26.908363 | 0.052485 |
| text-generation-c40 | p99_tpot_ms | 0.005752 | 27.111770 | 27.110210 | 0.005752 |
| text-generation-c40 | p99_e2e_latency_ms | 0.015369 | 135759.402221 | 135738.536716 | 0.015369 |
| summarization-c40 | output_throughput | 0.045654 | 446.641741 | 446.845649 | 0.045654 |
| summarization-c40 | request_throughput | 0.045654 | 1.744694 | 1.745491 | 0.045654 |
| summarization-c40 | mean_tpot_ms | 1.713051 | 30.912355 | 30.382811 | 1.713051 |
| summarization-c40 | p99_tpot_ms | 0.076659 | 35.292799 | 35.265744 | 0.076659 |
| summarization-c40 | p99_e2e_latency_ms | 0.449274 | 43195.431167 | 43001.365434 | 0.449274 |
| translation-c40 | output_throughput | 0.035130 | 551.393263 | 551.586969 | 0.035130 |
| translation-c40 | request_throughput | 0.035130 | 1.076940 | 1.077318 | 0.035130 |
| translation-c40 | mean_tpot_ms | 0.777593 | 27.656359 | 27.441305 | 0.777593 |
| translation-c40 | p99_tpot_ms | 0.028707 | 28.892586 | 28.884292 | 0.028707 |
| document-c40 | output_throughput | 0.063188 | 435.779155 | 436.054514 | 0.063188 |
| document-c40 | request_throughput | 0.063188 | 0.851131 | 0.851669 | 0.063188 |
| document-c40 | mean_tpot_ms | 0.865666 | 32.048838 | 31.771402 | 0.865666 |
| document-c40 | p99_tpot_ms | 0.079824 | 36.170738 | 36.141865 | 0.079824 |
| document-c40 | p99_e2e_latency_ms | 0.063639 | 90376.278590 | 90318.764342 | 0.063639 |
| text-generation-c80 | output_throughput | 0.082332 | 588.710497 | 589.195195 | 0.082332 |
| text-generation-c80 | request_throughput | 0.082332 | 0.574913 | 0.575386 | 0.082332 |
| text-generation-c80 | mean_ttft_ms | 0.086511 | 53946.917604 | 53900.247644 | 0.086511 |
| text-generation-c80 | p99_ttft_ms | 0.130798 | 108154.101701 | 108012.637764 | 0.130798 |
| text-generation-c80 | mean_tpot_ms | 0.105198 | 26.986621 | 26.958232 | 0.105198 |
| text-generation-c80 | p99_tpot_ms | 0.005817 | 27.126314 | 27.124736 | 0.005817 |
| text-generation-c80 | p99_e2e_latency_ms | 0.124182 | 135729.899090 | 135561.347105 | 0.124182 |
| summarization-c80 | output_throughput | 0.018810 | 446.773109 | 446.857148 | 0.018810 |
| summarization-c80 | request_throughput | 0.018810 | 1.745207 | 1.745536 | 0.018810 |
| summarization-c80 | mean_tpot_ms | 1.664593 | 30.902032 | 30.387639 | 1.664593 |
| summarization-c80 | p99_tpot_ms | 0.038818 | 35.297701 | 35.283999 | 0.038818 |
| summarization-c80 | p99_e2e_latency_ms | 0.017022 | 42550.153047 | 42542.910032 | 0.017022 |
| translation-c80 | output_throughput | 0.006990 | 548.400792 | 548.439126 | 0.006990 |
| translation-c80 | request_throughput | 0.006990 | 1.071095 | 1.071170 | 0.006990 |
| translation-c80 | mean_tpot_ms | 0.434100 | 28.042786 | 27.921052 | 0.434100 |
| translation-c80 | p99_tpot_ms | 0.102969 | 28.900378 | 28.870620 | 0.102969 |
| translation-c80 | p99_e2e_latency_ms | 0.007881 | 70621.172566 | 70615.606891 | 0.007881 |
| document-c80 | output_throughput | 0.069987 | 435.731200 | 436.036153 | 0.069987 |
| document-c80 | request_throughput | 0.069987 | 0.851038 | 0.851633 | 0.069987 |
| document-c80 | mean_tpot_ms | 0.893236 | 32.049908 | 31.763626 | 0.893236 |
| document-c80 | p99_tpot_ms | 0.107491 | 36.187647 | 36.148749 | 0.107491 |
| document-c80 | p99_e2e_latency_ms | 0.078914 | 90339.062518 | 90267.771933 | 0.078914 |

## run-L20-20261210T063222Z-21uxh1uz / t004-config / ab

- 优化内容 {'sched.max_batch': 8}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%) qa-c40/output_throughput: worst paired gain -45.28% exceeds regression limit qa-c40/request_throughput: worst paired gain -45.28% exceeds regression limit
- [原始测量](../runs/run-L20-20261210T063222Z-21uxh1uz/trials/t004-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.018449 | 226.377683 | 226.419446 | 0.018449 |
| qa-c6 | request_throughput | 0.018449 | 0.884288 | 0.884451 | 0.018449 |
| qa-c6 | mean_ttft_ms | 0.038295 | 38174.666745 | 38160.047676 | 0.038295 |
| qa-c6 | p99_ttft_ms | 0.022080 | 80210.406071 | 80192.695849 | 0.022080 |
| qa-c6 | p99_e2e_latency_ms | 0.019166 | 86407.981539 | 86391.420664 | 0.019166 |
| text-generation-c6 | p99_tpot_ms | 0.011840 | 24.989608 | 24.986649 | 0.011840 |
| summarization-c6 | output_throughput | 0.049363 | 203.537922 | 203.638395 | 0.049363 |
| summarization-c6 | request_throughput | 0.049363 | 0.795070 | 0.795462 | 0.049363 |
| summarization-c6 | mean_ttft_ms | 0.056929 | 43656.420536 | 43631.567197 | 0.056929 |
| summarization-c6 | p99_ttft_ms | 0.052981 | 91054.368058 | 91006.126197 | 0.052981 |
| summarization-c6 | mean_tpot_ms | 0.036998 | 26.131824 | 26.122156 | 0.036998 |
| summarization-c6 | p99_tpot_ms | 0.046375 | 27.698239 | 27.685394 | 0.046375 |
| summarization-c6 | p99_e2e_latency_ms | 0.051038 | 97297.344159 | 97247.685591 | 0.051038 |
| document-c6 | output_throughput | 0.003482 | 201.394180 | 201.401193 | 0.003482 |
| document-c6 | request_throughput | 0.003482 | 0.393348 | 0.393362 | 0.003482 |
| document-c6 | mean_ttft_ms | 0.008971 | 89252.823540 | 89244.817100 | 0.008971 |
| document-c6 | p99_ttft_ms | 0.002387 | 186445.450446 | 186441.000333 | 0.002387 |
| document-c6 | p99_tpot_ms | 0.015071 | 28.020032 | 28.015809 | 0.015071 |
| document-c6 | p99_e2e_latency_ms | 0.003544 | 198977.168819 | 198970.117288 | 0.003544 |
| longcontext-c6 | mean_tpot_ms | 0.004869 | 27.198202 | 27.196877 | 0.004869 |
| longcontext-c6 | p99_tpot_ms | 0.014503 | 28.636477 | 28.632324 | 0.014503 |
| qa-c40 | mean_tpot_ms | 8.005524 | 27.404359 | 25.210496 | 8.005524 |
| qa-c40 | p99_tpot_ms | 8.246254 | 27.922285 | 25.619742 | 8.246254 |
| text-generation-c40 | mean_tpot_ms | 6.326685 | 26.914135 | 25.211363 | 6.326685 |
| text-generation-c40 | p99_tpot_ms | 6.503689 | 27.107828 | 25.344819 | 6.503689 |
| summarization-c40 | mean_tpot_ms | 12.871417 | 30.930641 | 26.949429 | 12.871417 |
| summarization-c40 | p99_tpot_ms | 17.486150 | 35.314506 | 29.139359 | 17.486150 |
| translation-c40 | mean_tpot_ms | 7.831144 | 27.657109 | 25.491241 | 7.831144 |
| translation-c40 | p99_tpot_ms | 9.440427 | 28.895569 | 26.167704 | 9.440427 |
| document-c40 | mean_tpot_ms | 13.786185 | 32.069555 | 27.648387 | 13.786185 |
| document-c40 | p99_tpot_ms | 18.293111 | 36.214627 | 29.589845 | 18.293111 |
| longcontext-c40 | mean_tpot_ms | 15.540001 | 33.726121 | 28.485081 | 15.540001 |
| longcontext-c40 | p99_tpot_ms | 19.699402 | 37.910089 | 30.442028 | 19.699402 |
| qa-c80 | mean_tpot_ms | 7.109799 | 27.135460 | 25.206183 | 7.109799 |
| qa-c80 | p99_tpot_ms | 7.823669 | 27.779402 | 25.606034 | 7.823669 |
| text-generation-c80 | mean_tpot_ms | 6.412478 | 26.962383 | 25.233426 | 6.412478 |
| text-generation-c80 | p99_tpot_ms | 6.667661 | 27.149090 | 25.338881 | 6.667661 |
| summarization-c80 | mean_tpot_ms | 12.802056 | 30.905039 | 26.948558 | 12.802056 |
| summarization-c80 | p99_tpot_ms | 17.367718 | 35.284430 | 29.156330 | 17.367718 |
| translation-c80 | mean_tpot_ms | 7.577101 | 28.039471 | 25.914892 | 7.577101 |
| translation-c80 | p99_tpot_ms | 9.317267 | 28.896814 | 26.204420 | 9.317267 |
| document-c80 | mean_tpot_ms | 13.719008 | 32.044249 | 27.648096 | 13.719008 |
| document-c80 | p99_tpot_ms | 18.202152 | 36.167345 | 29.584110 | 18.202152 |
| longcontext-c80 | mean_tpot_ms | 15.485101 | 33.703293 | 28.484304 | 15.485101 |
| longcontext-c80 | p99_tpot_ms | 19.645894 | 37.866594 | 30.427363 | 19.645894 |

## run-L20-20261210T063222Z-21uxh1uz / t005-config / ab

- 优化内容 {'sched.token_budget': 1024}
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.00%, worst -0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261210T063222Z-21uxh1uz/trials/t005-config/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.000523 | 226.378931 | 226.380116 | 0.000523 |
| qa-c6 | request_throughput | 0.000523 | 0.884293 | 0.884297 | 0.000523 |
| qa-c6 | p99_ttft_ms | 0.001864 | 80209.674660 | 80208.179170 | 0.001864 |
| qa-c6 | mean_tpot_ms | 0.005835 | 24.839759 | 24.838310 | 0.005835 |
| qa-c6 | p99_e2e_latency_ms | 0.000554 | 86407.612633 | 86407.133816 | 0.000554 |
| summarization-c6 | mean_ttft_ms | 0.000174 | 43630.160810 | 43630.085079 | 0.000174 |
| translation-c6 | mean_ttft_ms | 0.046749 | 79864.491952 | 79827.155945 | 0.046749 |
| document-c6 | mean_tpot_ms | 0.012283 | 26.591144 | 26.587878 | 0.012283 |
| text-generation-c40 | output_throughput | 0.002887 | 589.660958 | 589.677982 | 0.002887 |
| text-generation-c40 | request_throughput | 0.002887 | 0.575841 | 0.575857 | 0.002887 |
| text-generation-c40 | mean_tpot_ms | 0.001222 | 26.922364 | 26.922035 | 0.001222 |
| translation-c40 | mean_ttft_ms | 0.087668 | 28078.904500 | 28054.288209 | 0.087668 |
| qa-c80 | mean_tpot_ms | 0.825221 | 27.131432 | 26.907538 | 0.825221 |
| qa-c80 | p99_tpot_ms | 0.103962 | 27.773205 | 27.744331 | 0.103962 |
| summarization-c80 | mean_ttft_ms | 0.162568 | 17592.054804 | 17563.455738 | 0.162568 |
| translation-c80 | p99_ttft_ms | 0.522040 | 56931.454029 | 56634.249069 | 0.522040 |
| translation-c80 | p99_e2e_latency_ms | 0.195169 | 70885.411531 | 70747.065291 | 0.195169 |

## run-L20-20261211T042702Z-hlnauwm1 / t001-kernel / ab

- 优化内容 The default BV tile is 32 on sm_89 producing NV=4 CTAs per (B,HV); reducing BV to 16 doubles CTA count to NV=8 halving per-thread state footprint on L20, improving occupancy and reducing the 42us mean of fused_recurrent_gated_delta_rule_packed_decode_kernel on text-generation-c40.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.05%, worst 0.05% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t001-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c6 | output_throughput | 0.051802 | 229.070403 | 229.189065 | 0.051802 |
| text-generation-c6 | request_throughput | 0.051802 | 0.223702 | 0.223817 | 0.051802 |
| text-generation-c6 | mean_ttft_ms | 0.125925 | 156529.531218 | 156332.421902 | 0.125925 |
| text-generation-c6 | p99_ttft_ms | 0.050082 | 328792.888509 | 328628.223874 | 0.050082 |
| text-generation-c6 | mean_tpot_ms | 0.069451 | 24.865738 | 24.848468 | 0.069451 |
| text-generation-c6 | p99_tpot_ms | 0.541729 | 25.113802 | 24.977753 | 0.541729 |
| text-generation-c6 | p99_e2e_latency_ms | 0.054477 | 353712.783365 | 353520.091496 | 0.054477 |
| text-generation-c40 | mean_tpot_ms | 0.016372 | 26.915237 | 26.910831 | 0.016372 |
| text-generation-c40 | p99_tpot_ms | 0.028153 | 27.107849 | 27.100217 | 0.028153 |
| text-generation-c80 | output_throughput | 0.003864 | 589.048267 | 589.071028 | 0.003864 |
| text-generation-c80 | request_throughput | 0.003864 | 0.575242 | 0.575265 | 0.003864 |
| text-generation-c80 | mean_ttft_ms | 0.004654 | 53921.012695 | 53918.503320 | 0.004654 |
| text-generation-c80 | mean_tpot_ms | 0.002938 | 26.964425 | 26.963633 | 0.002938 |
| text-generation-c80 | p99_tpot_ms | 0.024417 | 27.133613 | 27.126988 | 0.024417 |
| text-generation-c80 | p99_e2e_latency_ms | 0.002503 | 135621.262481 | 135617.868140 | 0.002503 |
| longcontext-c80 | output_throughput | 0.091240 | 416.063469 | 416.443083 | 0.091240 |
| longcontext-c80 | request_throughput | 0.091240 | 0.406312 | 0.406683 | 0.091240 |
| longcontext-c80 | mean_ttft_ms | 0.100418 | 81813.108283 | 81730.952875 | 0.100418 |
| longcontext-c80 | p99_ttft_ms | 0.111125 | 163207.596788 | 163026.232865 | 0.111125 |
| longcontext-c80 | mean_tpot_ms | 0.064867 | 33.725316 | 33.703439 | 0.064867 |
| longcontext-c80 | p99_tpot_ms | 0.090650 | 37.914106 | 37.879737 | 0.090650 |
| longcontext-c80 | p99_e2e_latency_ms | 0.092312 | 193957.126006 | 193778.079674 | 0.092312 |
| longcontext-c40 | output_throughput | 0.084145 | 416.057741 | 416.407832 | 0.084145 |
| longcontext-c40 | request_throughput | 0.084145 | 0.406306 | 0.406648 | 0.084145 |
| longcontext-c40 | mean_ttft_ms | 0.100283 | 81305.236138 | 81223.700419 | 0.100283 |
| longcontext-c40 | p99_ttft_ms | 0.140398 | 162060.115289 | 161832.585908 | 0.140398 |
| longcontext-c40 | mean_tpot_ms | 0.059362 | 33.725532 | 33.705512 | 0.059362 |
| longcontext-c40 | p99_tpot_ms | 0.090475 | 37.905111 | 37.870816 | 0.090475 |
| longcontext-c40 | p99_e2e_latency_ms | 0.221870 | 193344.739245 | 192915.766114 | 0.221870 |
| qa-c80 | output_throughput | 0.002221 | 573.787470 | 573.800214 | 0.002221 |
| qa-c80 | request_throughput | 0.002221 | 2.241357 | 2.241407 | 0.002221 |
| qa-c80 | mean_ttft_ms | 0.111889 | 12838.428254 | 12824.063513 | 0.111889 |
| qa-c80 | p99_ttft_ms | 0.078579 | 25726.291677 | 25706.076188 | 0.078579 |
| qa-c80 | mean_tpot_ms | 0.033214 | 27.133409 | 27.124397 | 0.033214 |
| qa-c80 | p99_tpot_ms | 0.065203 | 27.780843 | 27.762729 | 0.065203 |
| qa-c80 | p99_e2e_latency_ms | 0.071647 | 32644.013446 | 32620.624876 | 0.071647 |
| translation-c40 | output_throughput | 0.083449 | 551.086806 | 551.546684 | 0.083449 |
| translation-c40 | request_throughput | 0.083449 | 1.076341 | 1.077240 | 0.083449 |
| translation-c40 | mean_ttft_ms | 0.027394 | 28082.308003 | 28074.615071 | 0.027394 |
| translation-c40 | mean_tpot_ms | 1.539650 | 28.082570 | 27.650197 | 1.539650 |
| translation-c40 | p99_tpot_ms | 0.073020 | 28.904300 | 28.883194 | 0.073020 |
| summarization-c40 | p99_ttft_ms | 0.007778 | 35685.060037 | 35682.284631 | 0.007778 |
| summarization-c40 | p99_tpot_ms | 0.052569 | 35.312765 | 35.294201 | 0.052569 |
| qa-c6 | mean_tpot_ms | 0.000784 | 24.843199 | 24.843005 | 0.000784 |
| translation-c6 | output_throughput | 0.016100 | 222.860973 | 222.896853 | 0.016100 |
| translation-c6 | request_throughput | 0.016100 | 0.435275 | 0.435345 | 0.016100 |
| translation-c6 | mean_ttft_ms | 0.026052 | 79896.721272 | 79875.906911 | 0.026052 |
| translation-c6 | p99_ttft_ms | 0.008774 | 167810.372099 | 167795.647746 | 0.008774 |
| translation-c6 | mean_tpot_ms | 0.019391 | 25.062816 | 25.057956 | 0.019391 |
| translation-c6 | p99_e2e_latency_ms | 0.016440 | 180281.702263 | 180252.064444 | 0.016440 |

## run-L20-20261211T042702Z-hlnauwm1 / t001-kernel / kernel

- 优化内容 The default BV tile is 32 on sm_89 producing NV=4 CTAs per (B,HV); reducing BV to 16 doubles CTA count to NV=8 halving per-thread state footprint on L20, improving occupancy and reducing the 42us mean of fused_recurrent_gated_delta_rule_packed_decode_kernel on text-generation-c40.
- 阶段通过 True。候选状态 rejected。
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t001-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| 加权 | 算子延迟 | 8.230652 | — | — | — |
| single | 算子延迟 µs | 24.193547 | 4.753333 | 3.603333 | 22.406055 |
| batch8 | 算子延迟 µs | 2.123005 | 12.498000 | 12.232667 | 1.350044 |
| padded16 | 算子延迟 µs | 6.627685 | 18.699333 | 17.460000 | 5.160450 |
| padded24 | 算子延迟 µs | 5.662973 | 24.722000 | 23.322000 | 5.355603 |

## run-L20-20261211T042702Z-hlnauwm1 / t002-kernel / kernel

- 优化内容 The packed decode kernel uses num_warps=1 with BV=32, so each CTA has only 32 threads while loading/storing a 32x128 state tile; on sm_89 (L20) the single warp serializes the 4096-element h0 load and ht store, leaving memory-latency exposed (42us mean). Increasing to num_warps=4 spreads the state tile traffic and K-reduction across 4 warps without changing the BV tile or recurrence numerics, which should reduce fused_recurrent_gated_delta_rule_packed_decode_kernel time on text-generation-c40, with small ragged B/odd HV shapes possibly losing a little to reduced per-warp ILP.
- 阶段通过 False。候选状态 rejected。weighted operator latency gain 0.86% < 3.00%
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t002-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| 加权 | 算子延迟 | 0.858478 | — | — | — |
| single | 算子延迟 µs | 18.082264 | 4.992000 | 4.089333 | 14.410479 |

## run-L20-20261211T042702Z-hlnauwm1 / t005-kernel / kernel

- 优化内容 The packed decode kernel's single warp issues scalar strided loads/stores of the BV x BK state tile (rows stride K=128 elements), so memory transactions per warp are poorly coalesced; adding explicit 2D block pointers is not available, but the same effect is achieved by processing the K dimension in chunks of BV-sized vectors: keeping the recurrence math identical, launching with num_warps=1 but making BV cover the full K in the state-tile layout means each of the 4 BV-vector loads/stores per CTA moves 128 contiguous bf16/fp32 elements per row-lane group, improving coalescing of the h0/ht traffic that dominates the ~42us mean of fused_recurrent_gated_delta_rule_packed_decode_kernel on text-generation-c40. Renaming the kernel with the trace marker to prove engagement.
- 阶段通过 False。候选状态 rejected。weighted operator latency gain -0.12% < 3.00%
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t005-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| padded16 | 算子延迟 µs | 0.068243 | 18.562000 | 18.549333 | -1.249998 |
| padded24 | 算子延迟 µs | 0.146071 | 24.646000 | 24.610000 | -0.639286 |

## run-L20-20261211T042702Z-hlnauwm1 / t006-kernel / ab

- 优化内容 chunk_gated_delta_rule_fwd_kernel_h_blockdim64 runs with BV=32 (4 CTAs per (B,HV) along V) and num_warps=4; each CTA holds a 32xK fp32 state in registers and issues strided dot loads for w/k. Raising BV to 64 halves CTAs to NV=2 and doubles per-CTA state tile, improving K-reduction amortization and pipeline reuse on the long-context shapes while keeping recurrence math, dtype, and layout identical; small/ragged chunk shapes with short NT could see lower parallelism.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t006-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c80 | output_throughput | 0.008698 | 416.488653 | 416.524881 | 0.008698 |
| longcontext-c80 | request_throughput | 0.008698 | 0.406727 | 0.406763 | 0.008698 |
| longcontext-c80 | mean_ttft_ms | 0.022343 | 81708.308735 | 81690.052956 | 0.022343 |
| longcontext-c80 | p99_ttft_ms | 0.012429 | 163004.416484 | 162984.157378 | 0.012429 |
| longcontext-c80 | p99_e2e_latency_ms | 0.008927 | 193756.763780 | 193739.466269 | 0.008927 |
| text-generation-c40 | mean_ttft_ms | 0.003831 | 54172.411380 | 54170.335939 | 0.003831 |
| text-generation-c40 | p99_ttft_ms | 0.000369 | 108230.237046 | 108229.838084 | 0.000369 |
| text-generation-c80 | output_throughput | 0.011291 | 589.013446 | 589.079951 | 0.011291 |
| text-generation-c80 | request_throughput | 0.011291 | 0.575208 | 0.575273 | 0.011291 |
| text-generation-c80 | mean_ttft_ms | 0.018388 | 53931.460704 | 53921.543672 | 0.018388 |
| text-generation-c80 | p99_ttft_ms | 0.012371 | 108060.942752 | 108047.574522 | 0.012371 |
| text-generation-c80 | mean_tpot_ms | 0.014885 | 26.967103 | 26.963089 | 0.014885 |
| text-generation-c80 | p99_tpot_ms | 0.009491 | 27.151282 | 27.148705 | 0.009491 |
| text-generation-c80 | p99_e2e_latency_ms | 0.010858 | 135627.451614 | 135612.724911 | 0.010858 |
| qa-c6 | mean_ttft_ms | 0.020843 | 38160.199668 | 38152.246041 | 0.020843 |
| qa-c6 | p99_tpot_ms | 0.089681 | 25.176580 | 25.154002 | 0.089681 |
| qa-c40 | output_throughput | 0.323096 | 568.317756 | 570.153969 | 0.323096 |
| qa-c40 | request_throughput | 0.323096 | 2.219991 | 2.227164 | 0.323096 |
| qa-c40 | mean_ttft_ms | 0.346021 | 12568.788605 | 12525.297963 | 0.346021 |
| qa-c40 | p99_ttft_ms | 0.273479 | 25209.611688 | 25140.668659 | 0.273479 |
| qa-c40 | mean_tpot_ms | 0.361591 | 27.405625 | 27.306529 | 0.361591 |
| qa-c40 | p99_tpot_ms | 0.339327 | 27.912277 | 27.817563 | 0.339327 |
| qa-c40 | p99_e2e_latency_ms | 0.281609 | 32164.344886 | 32073.767345 | 0.281609 |
| qa-c80 | output_throughput | 0.046493 | 573.539522 | 573.806180 | 0.046493 |
| qa-c80 | request_throughput | 0.046493 | 2.240389 | 2.241430 | 0.046493 |
| qa-c80 | mean_tpot_ms | 0.104506 | 27.159758 | 27.131374 | 0.104506 |
| translation-c6 | output_throughput | 0.031698 | 222.870178 | 222.940823 | 0.031698 |
| translation-c6 | request_throughput | 0.031698 | 0.435293 | 0.435431 | 0.031698 |
| translation-c6 | mean_ttft_ms | 0.052747 | 79890.200795 | 79848.060727 | 0.052747 |
| translation-c6 | p99_ttft_ms | 0.036133 | 167805.661138 | 167745.027183 | 0.036133 |
| translation-c6 | p99_tpot_ms | 0.000220 | 25.545552 | 25.545496 | 0.000220 |
| translation-c6 | p99_e2e_latency_ms | 0.032651 | 180275.069540 | 180216.207540 | 0.032651 |
| translation-c40 | output_throughput | 0.025389 | 551.412595 | 551.552595 | 0.025389 |
| translation-c40 | request_throughput | 0.025389 | 1.076978 | 1.077251 | 0.025389 |
| translation-c40 | mean_ttft_ms | 0.041487 | 28083.921206 | 28072.270032 | 0.041487 |
| translation-c40 | mean_tpot_ms | 0.013923 | 27.658310 | 27.654459 | 0.013923 |
| translation-c40 | p99_tpot_ms | 0.017649 | 28.888266 | 28.883167 | 0.017649 |
| translation-c80 | output_throughput | 0.003923 | 548.439784 | 548.461300 | 0.003923 |
| translation-c80 | request_throughput | 0.003923 | 1.071171 | 1.071213 | 0.003923 |
| translation-c80 | mean_ttft_ms | 0.021393 | 28271.444971 | 28265.396973 | 0.021393 |
| translation-c80 | p99_ttft_ms | 0.009463 | 56609.911183 | 56604.554236 | 0.009463 |
| translation-c80 | mean_tpot_ms | 0.009058 | 28.040584 | 28.038044 | 0.009058 |
| translation-c80 | p99_tpot_ms | 0.019376 | 28.901757 | 28.896157 | 0.019376 |
| translation-c80 | p99_e2e_latency_ms | 0.004063 | 70615.584934 | 70612.715995 | 0.004063 |
| summarization-c6 | mean_tpot_ms | 0.023684 | 26.128960 | 26.122772 | 0.023684 |
| summarization-c6 | p99_tpot_ms | 0.035008 | 27.687834 | 27.678141 | 0.035008 |
| summarization-c40 | mean_tpot_ms | 0.009137 | 30.916377 | 30.913552 | 0.009137 |
| summarization-c80 | output_throughput | 0.053822 | 446.266714 | 446.506902 | 0.053822 |
| summarization-c80 | request_throughput | 0.053822 | 1.743229 | 1.744168 | 0.053822 |
| summarization-c80 | mean_ttft_ms | 0.044637 | 17590.047194 | 17582.195525 | 0.044637 |
| summarization-c80 | p99_ttft_ms | 0.073366 | 34869.718229 | 34844.135804 | 0.073366 |
| summarization-c80 | mean_tpot_ms | 0.033971 | 30.912616 | 30.902114 | 0.033971 |
| summarization-c80 | p99_tpot_ms | 0.013329 | 35.310571 | 35.305864 | 0.013329 |
| summarization-c80 | p99_e2e_latency_ms | 0.055481 | 42605.066560 | 42581.428634 | 0.055481 |
| document-c6 | output_throughput | 0.046589 | 201.320406 | 201.414200 | 0.046589 |
| document-c6 | request_throughput | 0.046589 | 0.393204 | 0.393387 | 0.046589 |
| document-c6 | mean_ttft_ms | 0.050279 | 89287.390615 | 89242.497956 | 0.050279 |
| document-c6 | p99_ttft_ms | 0.050257 | 186519.494375 | 186425.754746 | 0.050257 |
| document-c6 | mean_tpot_ms | 0.000110 | 26.601454 | 26.601424 | 0.000110 |
| document-c6 | p99_tpot_ms | 0.051997 | 28.030057 | 28.015482 | 0.051997 |
| document-c6 | p99_e2e_latency_ms | 0.047633 | 199051.819405 | 198957.004337 | 0.047633 |
| document-c40 | output_throughput | 0.036474 | 435.552477 | 435.711342 | 0.036474 |
| document-c40 | request_throughput | 0.036474 | 0.850688 | 0.850999 | 0.036474 |
| document-c40 | mean_ttft_ms | 0.039511 | 37868.304789 | 37853.342623 | 0.039511 |
| document-c40 | p99_ttft_ms | 0.136955 | 75567.562928 | 75464.069426 | 0.136955 |
| document-c40 | mean_tpot_ms | 0.017821 | 32.058637 | 32.052924 | 0.017821 |
| document-c40 | p99_tpot_ms | 0.063071 | 36.195143 | 36.172314 | 0.063071 |
| document-c40 | p99_e2e_latency_ms | 0.038317 | 90427.505126 | 90392.856210 | 0.038317 |
| document-c80 | output_throughput | 0.055339 | 435.559329 | 435.800363 | 0.055339 |
| document-c80 | request_throughput | 0.055339 | 0.850702 | 0.851173 | 0.055339 |
| document-c80 | mean_ttft_ms | 0.064901 | 37782.407104 | 37757.886038 | 0.064901 |
| document-c80 | p99_ttft_ms | 0.063308 | 75389.255997 | 75341.528727 | 0.063308 |
| document-c80 | mean_tpot_ms | 0.026570 | 32.056158 | 32.047641 | 0.026570 |
| document-c80 | p99_tpot_ms | 0.029956 | 36.193007 | 36.182165 | 0.029956 |
| document-c80 | p99_e2e_latency_ms | 0.070236 | 90382.565249 | 90319.084298 | 0.070236 |
| longcontext-c6 | mean_ttft_ms | 0.020762 | 184675.448009 | 184637.105761 | 0.020762 |
| longcontext-c40 | output_throughput | 0.083336 | 416.066316 | 416.413050 | 0.083336 |
| longcontext-c40 | request_throughput | 0.083336 | 0.406315 | 0.406653 | 0.083336 |
| longcontext-c40 | mean_ttft_ms | 0.070267 | 81267.559715 | 81210.455814 | 0.070267 |
| longcontext-c40 | p99_ttft_ms | 0.101811 | 161990.050212 | 161825.126605 | 0.101811 |
| longcontext-c40 | mean_tpot_ms | 0.047156 | 33.725771 | 33.709867 | 0.047156 |
| longcontext-c40 | p99_tpot_ms | 0.124394 | 37.925304 | 37.878127 | 0.124394 |
| longcontext-c40 | p99_e2e_latency_ms | 0.104345 | 193293.279517 | 193091.587825 | 0.104345 |
| text-generation-c6 | mean_tpot_ms | 0.015282 | 24.855089 | 24.851291 | 0.015282 |
| text-generation-c6 | p99_tpot_ms | 0.034388 | 24.977667 | 24.969077 | 0.034388 |

## run-L20-20261211T042702Z-hlnauwm1 / t007-kernel / ab

- 优化内容 _layer_norm_fwd_1pass_kernel is launched with num_warps = min(max(BLOCK_N//256,1),8) independent of ROWS_PER_BLOCK; for Qwen3.5-9B head_dim N=128 BLOCK_N=128 gives num_warps=1 while ROWS_PER_BLOCK is up to 4, so one warp serially reduces 4 rows. Making num_warps scale with ROWS_PER_BLOCK (at least 1 warp per row, capped at 8) spreads the row reductions across warps, lowering _layer_norm_fwd_1pass_kernel time (~19.4% of longcontext-c80, 16.0% of text-generation-c40) without changing numerics or launcher grid.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t007-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c40 | output_throughput | 0.019369 | 589.763823 | 589.878056 | 0.019369 |
| text-generation-c40 | request_throughput | 0.019369 | 0.575941 | 0.576053 | 0.019369 |
| text-generation-c40 | p99_ttft_ms | 0.008467 | 108250.587903 | 108241.422636 | 0.008467 |
| text-generation-c40 | mean_tpot_ms | 0.038677 | 26.917094 | 26.906684 | 0.038677 |
| text-generation-c40 | p99_tpot_ms | 0.004000 | 27.099613 | 27.098530 | 0.004000 |
| text-generation-c40 | p99_e2e_latency_ms | 0.005648 | 135745.025262 | 135737.358756 | 0.005648 |
| qa-c80 | mean_ttft_ms | 0.007885 | 12831.171911 | 12830.160190 | 0.007885 |
| qa-c80 | p99_tpot_ms | 0.037915 | 27.779578 | 27.769045 | 0.037915 |
| longcontext-c80 | mean_tpot_ms | 0.001042 | 33.709443 | 33.709092 | 0.001042 |
| document-c40 | output_throughput | 0.027552 | 435.218176 | 435.338089 | 0.027552 |
| document-c40 | request_throughput | 0.027552 | 0.850036 | 0.850270 | 0.027552 |
| document-c40 | mean_ttft_ms | 0.031753 | 37901.838911 | 37889.804062 | 0.031753 |
| document-c40 | p99_ttft_ms | 0.037644 | 75588.703645 | 75560.249269 | 0.037644 |
| document-c40 | mean_tpot_ms | 0.027515 | 32.077205 | 32.068379 | 0.027515 |
| document-c40 | p99_tpot_ms | 0.051034 | 36.233643 | 36.215152 | 0.051034 |
| document-c40 | p99_e2e_latency_ms | 0.031857 | 90603.382329 | 90574.518792 | 0.031857 |
| qa-c40 | mean_ttft_ms | 0.286844 | 12566.964462 | 12530.916860 | 0.286844 |
| qa-c40 | p99_ttft_ms | 0.246176 | 25196.611548 | 25134.583648 | 0.246176 |
| qa-c40 | p99_tpot_ms | 0.433518 | 28.049204 | 27.927606 | 0.433518 |
| qa-c40 | p99_e2e_latency_ms | 0.118941 | 32104.866855 | 32066.681083 | 0.118941 |
| translation-c40 | mean_tpot_ms | 0.043880 | 27.665967 | 27.653827 | 0.043880 |
| translation-c40 | p99_tpot_ms | 0.197160 | 28.940333 | 28.883274 | 0.197160 |
| summarization-c40 | mean_ttft_ms | 0.012439 | 17947.216419 | 17944.983953 | 0.012439 |
| summarization-c40 | p99_ttft_ms | 0.083827 | 35705.450227 | 35675.519390 | 0.083827 |
| summarization-c40 | p99_e2e_latency_ms | 0.293218 | 43139.590228 | 43013.097059 | 0.293218 |
| longcontext-c6 | p99_tpot_ms | 0.004798 | 28.657289 | 28.655914 | 0.004798 |
| document-c6 | output_throughput | 0.026608 | 201.352895 | 201.406472 | 0.026608 |
| document-c6 | request_throughput | 0.026608 | 0.393267 | 0.393372 | 0.026608 |
| document-c6 | mean_ttft_ms | 0.023946 | 89261.435521 | 89240.060973 | 0.023946 |
| document-c6 | p99_ttft_ms | 0.028661 | 186488.211028 | 186434.762448 | 0.028661 |
| document-c6 | p99_tpot_ms | 0.002966 | 28.021458 | 28.020627 | 0.002966 |
| document-c6 | p99_e2e_latency_ms | 0.027061 | 199018.864555 | 198965.008587 | 0.027061 |
| qa-c6 | output_throughput | 0.004843 | 226.367636 | 226.378600 | 0.004843 |
| qa-c6 | request_throughput | 0.004843 | 0.884249 | 0.884291 | 0.004843 |
| qa-c6 | p99_ttft_ms | 0.005353 | 80213.024542 | 80208.730631 | 0.005353 |
| qa-c6 | mean_tpot_ms | 0.023516 | 24.841102 | 24.835260 | 0.023516 |
| qa-c6 | p99_tpot_ms | 0.394828 | 25.183265 | 25.083835 | 0.394828 |
| qa-c6 | p99_e2e_latency_ms | 0.005094 | 86412.107941 | 86407.706331 | 0.005094 |
| translation-c6 | mean_tpot_ms | 0.054083 | 25.068903 | 25.055345 | 0.054083 |
| text-generation-c6 | output_throughput | 0.001782 | 229.116215 | 229.120298 | 0.001782 |
| text-generation-c6 | request_throughput | 0.001782 | 0.223746 | 0.223750 | 0.001782 |
| text-generation-c6 | mean_ttft_ms | 0.022243 | 156382.058737 | 156347.274933 | 0.022243 |
| text-generation-c6 | p99_ttft_ms | 0.002961 | 328721.401459 | 328711.667351 | 0.002961 |
| text-generation-c6 | p99_e2e_latency_ms | 0.001832 | 353633.720117 | 353627.241090 | 0.001832 |

## run-L20-20261211T042702Z-hlnauwm1 / t008-kernel / ab

- 优化内容 The conv1d update kernel is launched with BLOCK_SIZE=256 and num_warps=8, so a 256-lane vector is processed by 8 warps (256 elements / 8 warps = 32 lanes/warp = 1 element per lane, one iteration). With QKV_DIM ~ 4096+, grid is (batch, 16) CTAs each processing 256 elements; but each CTA does b/a/z stores which only touch the first BLOCK_SIZE=256 lanes. Reducing num_warps from 8 to 4 keeps the same tile and masked accesses but halves warp count, letting each warp process 2 elements/lane (better ILP per warp) and reducing warp-scheduling overhead on the tiny per-call work (mean 2.87us for text-generation-c40, high call count). Numerics unchanged since accumulation is element-wise independent of lane distribution. Renaming kernel to prove engagement.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.02%, worst -0.02% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t008-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c80 | mean_ttft_ms | 0.014474 | 81709.713905 | 81697.887086 | 0.014474 |
| text-generation-c6 | p99_tpot_ms | 0.005731 | 24.985427 | 24.983995 | 0.005731 |
| longcontext-c6 | output_throughput | 0.026898 | 196.860976 | 196.913928 | 0.026898 |
| longcontext-c6 | request_throughput | 0.026898 | 0.192247 | 0.192299 | 0.026898 |
| longcontext-c6 | mean_ttft_ms | 0.043722 | 184682.122862 | 184601.375812 | 0.043722 |
| longcontext-c6 | p99_ttft_ms | 0.029181 | 386193.847626 | 386081.154155 | 0.029181 |
| longcontext-c6 | mean_tpot_ms | 0.003531 | 27.203583 | 27.202623 | 0.003531 |
| longcontext-c6 | p99_tpot_ms | 0.012922 | 28.652313 | 28.648611 | 0.012922 |
| longcontext-c6 | p99_e2e_latency_ms | 0.027234 | 411542.632824 | 411430.552773 | 0.027234 |
| longcontext-c40 | output_throughput | 0.062610 | 415.985726 | 416.246176 | 0.062610 |
| longcontext-c40 | request_throughput | 0.062610 | 0.406236 | 0.406490 | 0.062610 |
| longcontext-c40 | mean_ttft_ms | 0.078884 | 81320.233917 | 81256.085547 | 0.078884 |
| longcontext-c40 | p99_ttft_ms | 0.130013 | 162110.592740 | 161899.827123 | 0.130013 |
| longcontext-c40 | mean_tpot_ms | 0.030229 | 33.727690 | 33.717494 | 0.030229 |
| longcontext-c40 | p99_tpot_ms | 0.059158 | 37.911912 | 37.889485 | 0.059158 |
| longcontext-c40 | p99_e2e_latency_ms | 0.094841 | 193328.223029 | 193144.869527 | 0.094841 |
| summarization-c40 | p99_e2e_latency_ms | 0.006122 | 43122.430002 | 43119.790077 | 0.006122 |
| summarization-c80 | p99_tpot_ms | 0.032374 | 35.320739 | 35.309304 | 0.032374 |
| document-c6 | mean_tpot_ms | 0.000758 | 26.596591 | 26.596389 | 0.000758 |
| qa-c6 | mean_tpot_ms | 0.126818 | 24.888274 | 24.856711 | 0.126818 |
| qa-c40 | output_throughput | 0.066372 | 569.279544 | 569.657386 | 0.066372 |
| qa-c40 | request_throughput | 0.066372 | 2.223748 | 2.225224 | 0.066372 |
| qa-c40 | mean_ttft_ms | 0.205878 | 12558.237330 | 12532.382742 | 0.205878 |
| qa-c40 | p99_ttft_ms | 0.196701 | 25195.796009 | 25146.235732 | 0.196701 |
| qa-c40 | mean_tpot_ms | 0.049394 | 27.364247 | 27.350731 | 0.049394 |
| qa-c40 | p99_tpot_ms | 0.185646 | 27.926643 | 27.874798 | 0.185646 |
| qa-c40 | p99_e2e_latency_ms | 0.154220 | 32130.248673 | 32080.697337 | 0.154220 |
| qa-c80 | output_throughput | 0.245916 | 572.185144 | 573.592238 | 0.245916 |
| qa-c80 | request_throughput | 0.245916 | 2.235098 | 2.240595 | 0.245916 |
| qa-c80 | mean_ttft_ms | 0.563813 | 12911.553000 | 12838.755951 | 0.563813 |
| qa-c80 | p99_ttft_ms | 0.445768 | 25826.864084 | 25711.736308 | 0.445768 |
| qa-c80 | mean_tpot_ms | 0.124729 | 27.174218 | 27.140324 | 0.124729 |
| qa-c80 | p99_tpot_ms | 0.557529 | 27.951388 | 27.795551 | 0.557529 |
| qa-c80 | p99_e2e_latency_ms | 0.346170 | 32743.917350 | 32630.567577 | 0.346170 |
| translation-c40 | output_throughput | 0.005411 | 551.450189 | 551.480027 | 0.005411 |
| translation-c40 | request_throughput | 0.005411 | 1.077051 | 1.077109 | 0.005411 |
| translation-c40 | mean_ttft_ms | 0.013214 | 28079.676536 | 28075.966216 | 0.013214 |
| translation-c40 | p99_ttft_ms | 0.230899 | 55986.353753 | 55857.081942 | 0.230899 |
| translation-c40 | mean_tpot_ms | 0.013293 | 27.659451 | 27.655774 | 0.013293 |
| translation-c40 | p99_tpot_ms | 0.062443 | 28.905528 | 28.887478 | 0.062443 |

## run-L20-20261211T042702Z-hlnauwm1 / t011-kernel / ab

- 优化内容 The fused QKV/z/b/a causal-conv1d update kernel launches grid=(batch, cdiv(qkv_dim,256)) with BLOCK_SIZE=256, num_warps=8, so each CTA wastes lanes (256 elems / 256 lanes = 1 elem per lane, 8 warps for tiny 2.9us work). Raising BLOCK_SIZE to 1024 lets each CTA use 1024 lanes with richer per-lane ILP and reduces the second grid dimension ~4x, cutting CTA launch/geometry overhead on the high-call-count decode path (26.2% of text-generation-c40, 19.4% of longcontext-c80) without changing per-element math or numerics.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.05%, worst -0.05% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t011-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c80 | p99_e2e_latency_ms | 0.004237 | 135761.901068 | 135756.148664 | 0.004237 |
| translation-c40 | p99_ttft_ms | 0.008019 | 56040.151823 | 56035.657689 | 0.008019 |
| translation-c40 | p99_e2e_latency_ms | 0.169200 | 70562.441906 | 70443.050044 | 0.169200 |
| longcontext-c80 | p99_ttft_ms | 0.004839 | 163067.566611 | 163059.676286 | 0.004839 |
| longcontext-c80 | p99_tpot_ms | 0.052555 | 37.908872 | 37.888949 | 0.052555 |

## run-L20-20261211T042702Z-hlnauwm1 / t012-kernel / ab

- 优化内容 chunk_gated_delta_rule_fwd_kernel_h_blockdim64 currently writes b_h to global h at the top of every chunk iteration before updating it; for the longcontext trace this is 64x64 fp32 per iteration of pure store traffic. Deferring stores so that each chunk's state is written once per (i_v,i_nh) program via the existing epilogue path is not equivalent (h is consumed by later kernels per-chunk), so instead we test whether doubling BV to 64 (grid dim 0 halves, each program covers all V=128 rows for head_dim64) reduces per-program launch and mask/mask-load overhead per unit of state traffic without spilling: BV=64 halves program count and amortizes the per-chunk b_w/b_k loads over twice the state, predicted to lower this kernel's 22.6% longcontext-c80 share, with K>64 branch (only 64 here) unaffected.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.02%, worst -0.02% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t012-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c40 | output_throughput | 0.042721 | 415.943670 | 416.121364 | 0.042721 |
| longcontext-c40 | request_throughput | 0.042721 | 0.406195 | 0.406369 | 0.042721 |
| longcontext-c40 | mean_ttft_ms | 0.023570 | 81299.563095 | 81280.400868 | 0.023570 |
| longcontext-c40 | p99_ttft_ms | 0.000887 | 162046.226805 | 162044.789251 | 0.000887 |
| longcontext-c40 | mean_tpot_ms | 0.025801 | 33.731094 | 33.722391 | 0.025801 |
| longcontext-c40 | p99_tpot_ms | 0.105412 | 37.941919 | 37.901924 | 0.105412 |
| text-generation-c40 | output_throughput | 0.003791 | 589.765569 | 589.787926 | 0.003791 |
| text-generation-c40 | request_throughput | 0.003791 | 0.575943 | 0.575965 | 0.003791 |
| text-generation-c80 | output_throughput | 0.058883 | 588.787952 | 589.134645 | 0.058883 |
| text-generation-c80 | request_throughput | 0.058883 | 0.574988 | 0.575327 | 0.058883 |
| text-generation-c80 | mean_ttft_ms | 0.051468 | 53942.561144 | 53914.797884 | 0.051468 |
| text-generation-c80 | p99_ttft_ms | 0.065844 | 108105.345909 | 108034.165222 | 0.065844 |
| text-generation-c80 | mean_tpot_ms | 0.084073 | 26.983835 | 26.961149 | 0.084073 |
| text-generation-c80 | p99_e2e_latency_ms | 0.061790 | 135683.292715 | 135599.453935 | 0.061790 |
| qa-c80 | output_throughput | 0.015130 | 573.554397 | 573.641179 | 0.015130 |
| qa-c80 | request_throughput | 0.015130 | 2.240447 | 2.240786 | 0.015130 |
| translation-c40 | p99_ttft_ms | 0.195611 | 56005.121689 | 55895.569727 | 0.195611 |
| translation-c40 | p99_tpot_ms | 0.124164 | 28.930742 | 28.894821 | 0.124164 |
| translation-c40 | p99_e2e_latency_ms | 0.483222 | 70528.093478 | 70187.286539 | 0.483222 |
| translation-c80 | output_throughput | 0.022789 | 548.334427 | 548.459385 | 0.022789 |
| translation-c80 | request_throughput | 0.022789 | 1.070966 | 1.071210 | 0.022789 |
| translation-c80 | mean_ttft_ms | 0.026024 | 28276.112077 | 28268.753518 | 0.026024 |
| translation-c80 | p99_ttft_ms | 0.027193 | 56620.875398 | 56605.478218 | 0.027193 |
| translation-c80 | mean_tpot_ms | 0.030280 | 28.046463 | 28.037971 | 0.030280 |
| translation-c80 | p99_tpot_ms | 0.036487 | 28.899561 | 28.889017 | 0.036487 |
| translation-c80 | p99_e2e_latency_ms | 0.024513 | 70630.035615 | 70612.721959 | 0.024513 |
| longcontext-c80 | mean_tpot_ms | 0.003673 | 33.727667 | 33.726429 | 0.003673 |
| text-generation-c6 | mean_tpot_ms | 0.001428 | 24.857087 | 24.856733 | 0.001428 |
| text-generation-c6 | p99_tpot_ms | 0.061202 | 24.988115 | 24.972822 | 0.061202 |

## run-L20-20261211T042702Z-hlnauwm1 / t013-kernel / ab

- 优化内容 The layer-norm fwd kernel is launch/geometry-bound (1.8us per call, one CTA per row at hidden=4096): calc_rows_per_block caps rows_per_block at MAX_ROWS_PER_BLOCK=4, but for small decode M (batch~6-80) triton.cdiv(M, 2*sm_count) yields 1, so each CTA handles a single row with BLOCK_N=4096 spread over 8 warps and grid=(M,1). Raising MAX_ROWS_PER_BLOCK to 8 lets the existing 2D-tile path pack up to 8 rows per CTA when M is large enough, cutting CTA count and amortizing weight/bias loads per block; numerics are per-row and unchanged. Predicted to lower _layer_norm_fwd_1pass_kernel time in both serving traces; regress risk is higher register pressure at ROWS_PER_BLOCK=8 with BLOCK_N=4096, which the M-dependent heuristic avoids for tiny M. Kernel renamed with trace marker to prove engagement.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.03%, worst 0.03% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t013-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c6 | output_throughput | 0.032908 | 229.164648 | 229.240061 | 0.032908 |
| text-generation-c6 | request_throughput | 0.032908 | 0.223794 | 0.223867 | 0.032908 |
| text-generation-c6 | mean_ttft_ms | 0.001018 | 156316.248712 | 156314.657905 | 0.001018 |
| text-generation-c6 | p99_ttft_ms | 0.035807 | 328643.299406 | 328525.622355 | 0.035807 |
| text-generation-c6 | p99_tpot_ms | 0.093537 | 24.961608 | 24.938260 | 0.093537 |
| text-generation-c6 | p99_e2e_latency_ms | 0.030952 | 353558.123609 | 353448.690565 | 0.030952 |
| longcontext-c40 | output_throughput | 0.125345 | 415.899272 | 416.420582 | 0.125345 |
| longcontext-c40 | request_throughput | 0.125345 | 0.406152 | 0.406661 | 0.125345 |
| longcontext-c40 | mean_ttft_ms | 0.165025 | 81349.628717 | 81215.381338 | 0.165025 |
| longcontext-c40 | p99_ttft_ms | 0.155187 | 162074.346131 | 161822.828360 | 0.155187 |
| longcontext-c40 | mean_tpot_ms | 0.067363 | 33.731192 | 33.708469 | 0.067363 |
| longcontext-c40 | p99_tpot_ms | 0.136172 | 37.921542 | 37.869904 | 0.136172 |
| longcontext-c40 | p99_e2e_latency_ms | 0.152209 | 193418.962592 | 193124.561947 | 0.152209 |
| document-c40 | output_throughput | 0.002993 | 435.705794 | 435.718835 | 0.002993 |
| document-c40 | request_throughput | 0.002993 | 0.850988 | 0.851013 | 0.002993 |
| document-c40 | p99_ttft_ms | 0.019728 | 75483.948793 | 75469.057184 | 0.019728 |
| document-c40 | p99_tpot_ms | 0.015401 | 36.193143 | 36.187569 | 0.015401 |
| document-c40 | p99_e2e_latency_ms | 0.057169 | 90493.232755 | 90441.498503 | 0.057169 |
| summarization-c40 | p99_e2e_latency_ms | 0.032452 | 43036.424246 | 43022.458021 | 0.032452 |
| text-generation-c40 | output_throughput | 0.010869 | 589.750876 | 589.814975 | 0.010869 |
| text-generation-c40 | request_throughput | 0.010869 | 0.575929 | 0.575991 | 0.010869 |
| text-generation-c40 | mean_ttft_ms | 0.032593 | 54191.584405 | 54173.921581 | 0.032593 |
| text-generation-c40 | p99_ttft_ms | 0.036106 | 108276.434172 | 108237.339910 | 0.036106 |
| text-generation-c40 | mean_tpot_ms | 0.033400 | 26.922632 | 26.913640 | 0.033400 |
| text-generation-c40 | p99_tpot_ms | 0.134682 | 27.138691 | 27.102140 | 0.134682 |
| text-generation-c40 | p99_e2e_latency_ms | 0.029004 | 135770.291699 | 135730.913019 | 0.029004 |
| text-generation-c80 | output_throughput | 0.008871 | 588.847672 | 588.899909 | 0.008871 |
| text-generation-c80 | request_throughput | 0.008871 | 0.575047 | 0.575098 | 0.008871 |
| text-generation-c80 | p99_ttft_ms | 0.054323 | 108096.141694 | 108037.420880 | 0.054323 |
| text-generation-c80 | mean_tpot_ms | 0.005012 | 26.982799 | 26.981447 | 0.005012 |
| text-generation-c80 | p99_tpot_ms | 0.053443 | 27.172810 | 27.158288 | 0.053443 |
| text-generation-c80 | p99_e2e_latency_ms | 0.010088 | 135668.267494 | 135654.580880 | 0.010088 |
| qa-c40 | output_throughput | 0.086996 | 569.459040 | 569.954448 | 0.086996 |
| qa-c40 | request_throughput | 0.086996 | 2.224449 | 2.226385 | 0.086996 |
| qa-c40 | mean_ttft_ms | 0.232337 | 12553.950468 | 12524.782966 | 0.232337 |
| qa-c40 | p99_ttft_ms | 0.217077 | 25185.003769 | 25130.332829 | 0.217077 |
| qa-c40 | mean_tpot_ms | 0.088938 | 27.350182 | 27.325858 | 0.088938 |
| qa-c40 | p99_tpot_ms | 0.057257 | 27.925181 | 27.909191 | 0.057257 |
| qa-c40 | p99_e2e_latency_ms | 0.177192 | 32119.229522 | 32062.316777 | 0.177192 |
| qa-c80 | mean_ttft_ms | 0.164866 | 12850.343233 | 12829.157441 | 0.164866 |
| qa-c80 | p99_ttft_ms | 0.182836 | 25762.047194 | 25714.944931 | 0.182836 |
| qa-c80 | p99_e2e_latency_ms | 0.137348 | 32678.395594 | 32633.512439 | 0.137348 |
| translation-c40 | mean_ttft_ms | 0.019225 | 28083.521367 | 28078.122266 | 0.019225 |
| translation-c40 | p99_ttft_ms | 0.908382 | 56313.643411 | 55802.100347 | 0.908382 |
| translation-c40 | p99_e2e_latency_ms | 0.522775 | 70561.575416 | 70192.697270 | 0.522775 |
| document-c6 | output_throughput | 0.003444 | 201.377897 | 201.384831 | 0.003444 |
| document-c6 | request_throughput | 0.003444 | 0.393316 | 0.393330 | 0.003444 |
| document-c6 | mean_ttft_ms | 0.004932 | 89251.594698 | 89247.193080 | 0.004932 |
| document-c6 | p99_ttft_ms | 0.003131 | 186462.842407 | 186457.004052 | 0.003131 |
| document-c6 | p99_e2e_latency_ms | 0.003514 | 198993.660057 | 198986.667585 | 0.003514 |
| longcontext-c6 | output_throughput | 0.010451 | 196.847678 | 196.868251 | 0.010451 |
| longcontext-c6 | request_throughput | 0.010451 | 0.192234 | 0.192254 | 0.010451 |
| longcontext-c6 | mean_ttft_ms | 0.038600 | 184747.786874 | 184676.473369 | 0.038600 |
| longcontext-c6 | p99_ttft_ms | 0.003312 | 386222.198769 | 386209.408127 | 0.003312 |
| longcontext-c6 | mean_tpot_ms | 0.004029 | 27.204107 | 27.203011 | 0.004029 |
| longcontext-c6 | p99_e2e_latency_ms | 0.010216 | 411570.863083 | 411528.818374 | 0.010216 |

## run-L20-20261211T042702Z-hlnauwm1 / t014-kernel / ab

- 优化内容 The 4096-wide row is reduced by ROWS_PER_BLOCK separate tl.sum reductions over BLOCK_N=4096 with num_warps=8; splitting the reduction geometry so that num_warps for the wide row is raised to 16 (more warps participate in the intra-row reduction, halving per-warp reduction work while keeping one-row-per-CTA semantics) should cut _layer_norm_fwd_1pass_kernel time on the 4096-wide prefill/decode rows without changing numerics.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t014-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c80 | output_throughput | 0.033410 | 416.003053 | 416.142042 | 0.033410 |
| longcontext-c80 | request_throughput | 0.033410 | 0.406253 | 0.406389 | 0.033410 |
| longcontext-c80 | mean_ttft_ms | 0.038296 | 81814.956539 | 81783.624378 | 0.038296 |
| longcontext-c80 | p99_ttft_ms | 0.036241 | 163232.025666 | 163172.869291 | 0.036241 |
| longcontext-c80 | mean_tpot_ms | 0.024214 | 33.729396 | 33.721229 | 0.024214 |
| longcontext-c80 | p99_tpot_ms | 0.032859 | 37.917899 | 37.905440 | 0.032859 |
| text-generation-c40 | mean_tpot_ms | 0.015893 | 26.928303 | 26.924023 | 0.015893 |
| text-generation-c40 | p99_tpot_ms | 0.002069 | 27.102297 | 27.101736 | 0.002069 |
| text-generation-c80 | output_throughput | 0.044522 | 588.881718 | 589.143899 | 0.044522 |
| text-generation-c80 | request_throughput | 0.044522 | 0.575080 | 0.575336 | 0.044522 |
| text-generation-c80 | mean_ttft_ms | 0.026964 | 53931.196291 | 53916.654370 | 0.026964 |
| text-generation-c80 | p99_ttft_ms | 0.030629 | 108082.837688 | 108049.733531 | 0.030629 |
| text-generation-c80 | mean_tpot_ms | 0.062189 | 26.979275 | 26.962497 | 0.062189 |
| text-generation-c80 | p99_e2e_latency_ms | 0.046038 | 135660.881415 | 135598.425791 | 0.046038 |
| qa-c6 | mean_ttft_ms | 0.026525 | 38167.916448 | 38157.792339 | 0.026525 |
| qa-c6 | mean_tpot_ms | 0.024350 | 24.839100 | 24.833052 | 0.024350 |
| qa-c6 | p99_tpot_ms | 0.377525 | 25.185736 | 25.090653 | 0.377525 |
| qa-c40 | p99_tpot_ms | 0.052701 | 27.933581 | 27.918860 | 0.052701 |
| translation-c6 | output_throughput | 0.015347 | 222.891291 | 222.925498 | 0.015347 |
| translation-c6 | request_throughput | 0.015347 | 0.435335 | 0.435401 | 0.015347 |
| translation-c6 | mean_ttft_ms | 0.027328 | 79876.452965 | 79854.624000 | 0.027328 |
| translation-c6 | p99_ttft_ms | 0.015916 | 167786.445074 | 167759.740885 | 0.015916 |
| translation-c6 | mean_tpot_ms | 0.027355 | 25.065193 | 25.058336 | 0.027355 |
| translation-c6 | p99_tpot_ms | 0.008067 | 25.546719 | 25.544658 | 0.008067 |
| translation-c6 | p99_e2e_latency_ms | 0.016357 | 180258.217456 | 180228.732565 | 0.016357 |
| translation-c40 | output_throughput | 0.001629 | 551.396069 | 551.405049 | 0.001629 |
| translation-c40 | request_throughput | 0.001629 | 1.076945 | 1.076963 | 0.001629 |
| translation-c40 | mean_ttft_ms | 0.012562 | 28084.794233 | 28081.266172 | 0.012562 |
| translation-c40 | p99_tpot_ms | 0.009693 | 28.894582 | 28.891781 | 0.009693 |
| longcontext-c40 | output_throughput | 0.066629 | 416.113136 | 416.390387 | 0.066629 |
| longcontext-c40 | request_throughput | 0.066629 | 0.406360 | 0.406631 | 0.066629 |
| longcontext-c40 | mean_ttft_ms | 0.058087 | 81263.877903 | 81216.673780 | 0.058087 |
| longcontext-c40 | p99_ttft_ms | 0.080392 | 161969.201487 | 161838.991303 | 0.080392 |
| longcontext-c40 | mean_tpot_ms | 0.039842 | 33.722521 | 33.709085 | 0.039842 |
| longcontext-c40 | p99_tpot_ms | 0.105084 | 37.918303 | 37.878457 | 0.105084 |
| longcontext-c40 | p99_e2e_latency_ms | 0.015903 | 193231.564367 | 193200.834248 | 0.015903 |
| document-c40 | mean_ttft_ms | 0.005717 | 37910.082896 | 37907.915531 | 0.005717 |
| summarization-c40 | output_throughput | 0.008551 | 446.707483 | 446.745683 | 0.008551 |
| summarization-c40 | request_throughput | 0.008551 | 1.744951 | 1.745100 | 0.008551 |
| summarization-c40 | mean_ttft_ms | 0.012313 | 17954.457800 | 17952.247037 | 0.012313 |
| summarization-c40 | p99_ttft_ms | 0.054192 | 35686.756859 | 35667.417429 | 0.054192 |
| summarization-c40 | mean_tpot_ms | 0.004094 | 30.918475 | 30.917210 | 0.004094 |
| summarization-c40 | p99_e2e_latency_ms | 0.191383 | 43153.345335 | 43070.757171 | 0.191383 |
| summarization-c80 | output_throughput | 0.038990 | 446.711837 | 446.886010 | 0.038990 |
| summarization-c80 | request_throughput | 0.038990 | 1.744968 | 1.745648 | 0.038990 |
| summarization-c80 | mean_ttft_ms | 0.154397 | 17562.001021 | 17534.885817 | 0.154397 |
| summarization-c80 | p99_ttft_ms | 0.051502 | 34823.527388 | 34805.592589 | 0.051502 |
| summarization-c80 | p99_tpot_ms | 0.002296 | 35.292637 | 35.291827 | 0.002296 |
| summarization-c80 | p99_e2e_latency_ms | 0.043285 | 42560.306104 | 42541.883795 | 0.043285 |
| text-generation-c6 | output_throughput | 0.002897 | 229.114442 | 229.121078 | 0.002897 |
| text-generation-c6 | request_throughput | 0.002897 | 0.223745 | 0.223751 | 0.002897 |
| text-generation-c6 | mean_ttft_ms | 0.005421 | 156369.379803 | 156360.902464 | 0.005421 |
| text-generation-c6 | mean_tpot_ms | 0.011613 | 24.856344 | 24.853457 | 0.011613 |
| text-generation-c6 | p99_e2e_latency_ms | 0.002936 | 353636.498533 | 353626.115918 | 0.002936 |

## run-L20-20261211T042702Z-hlnauwm1 / t015-kernel / ab

- 优化内容 chunk_gated_delta_rule_fwd_kernel_h_blockdim64 is the top Triton hotspot; per chunk it does 4 masked global stores of the running b_h state before updating it, which is pure write traffic not consumed until the next kernel, while the loads (b_w, b_v, b_g, b_k) are already fused. For K=64/V=128 there is only one b_h1 tile, so the m_h1 mask on the recurrent store is fully satisfied (o_v<i V and o_k1<64 always) and the mask predicate need not be materialized each iteration; removing the redundant mask compute from the hot per-chunk store (using a simpler unconditional store pointer arithmetic path) should reduce per-iteration integer/mask ops and register pressure in this 114us kernel, lowering its longcontext-c80 share without changing numerics. Risk: K>64 branches unaffected since only K=64 is used here.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t015-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c40 | output_throughput | 0.006941 | 589.731837 | 589.772773 | 0.006941 |
| text-generation-c40 | request_throughput | 0.006941 | 0.575910 | 0.575950 | 0.006941 |
| text-generation-c40 | mean_ttft_ms | 0.044333 | 54200.259430 | 54176.230651 | 0.044333 |
| text-generation-c40 | p99_ttft_ms | 0.036017 | 108281.155914 | 108242.156291 | 0.036017 |
| text-generation-c40 | mean_tpot_ms | 0.020176 | 26.922293 | 26.916861 | 0.020176 |
| text-generation-c40 | p99_tpot_ms | 0.078948 | 27.139579 | 27.118153 | 0.078948 |
| text-generation-c40 | p99_e2e_latency_ms | 0.025865 | 135775.465723 | 135740.347199 | 0.025865 |
| text-generation-c80 | output_throughput | 0.047053 | 588.827142 | 589.104205 | 0.047053 |
| text-generation-c80 | request_throughput | 0.047053 | 0.575027 | 0.575297 | 0.047053 |
| text-generation-c80 | mean_ttft_ms | 0.093624 | 53969.290427 | 53918.762414 | 0.093624 |
| text-generation-c80 | p99_ttft_ms | 0.061496 | 108108.652778 | 108042.170238 | 0.061496 |
| text-generation-c80 | mean_tpot_ms | 0.042724 | 26.974144 | 26.962620 | 0.042724 |
| text-generation-c80 | p99_tpot_ms | 0.018019 | 27.153716 | 27.148823 | 0.018019 |
| text-generation-c80 | p99_e2e_latency_ms | 0.048723 | 135672.174847 | 135606.071632 | 0.048723 |
| qa-c6 | p99_tpot_ms | 0.046876 | 25.179485 | 25.167682 | 0.046876 |
| qa-c40 | output_throughput | 0.224440 | 568.340814 | 569.616400 | 0.224440 |
| qa-c40 | request_throughput | 0.224440 | 2.220081 | 2.225064 | 0.224440 |
| qa-c40 | mean_ttft_ms | 0.256912 | 12567.332722 | 12535.045702 | 0.256912 |
| qa-c40 | p99_ttft_ms | 0.235863 | 25207.907615 | 25148.451470 | 0.235863 |
| qa-c40 | mean_tpot_ms | 0.203436 | 27.405079 | 27.349327 | 0.203436 |
| qa-c40 | p99_tpot_ms | 0.139939 | 27.914394 | 27.875331 | 0.139939 |
| qa-c40 | p99_e2e_latency_ms | 0.251552 | 32163.162759 | 32082.255803 | 0.251552 |
| qa-c80 | mean_ttft_ms | 0.056054 | 12834.769324 | 12827.574979 | 0.056054 |
| qa-c80 | p99_ttft_ms | 0.045257 | 25721.861774 | 25710.220782 | 0.045257 |
| qa-c80 | mean_tpot_ms | 0.012499 | 27.134717 | 27.131325 | 0.012499 |
| qa-c80 | p99_e2e_latency_ms | 0.039190 | 32641.119802 | 32628.327608 | 0.039190 |
| summarization-c6 | output_throughput | 0.023130 | 203.543395 | 203.590476 | 0.023130 |
| summarization-c6 | request_throughput | 0.023130 | 0.795091 | 0.795275 | 0.023130 |
| summarization-c6 | mean_ttft_ms | 0.005074 | 43652.359526 | 43650.144524 | 0.005074 |
| summarization-c6 | p99_ttft_ms | 0.025418 | 91052.280812 | 91029.136937 | 0.025418 |
| summarization-c6 | mean_tpot_ms | 0.090007 | 26.145473 | 26.121940 | 0.090007 |
| summarization-c6 | p99_tpot_ms | 0.048464 | 27.700178 | 27.686754 | 0.048464 |
| summarization-c6 | p99_e2e_latency_ms | 0.023081 | 97295.024890 | 97272.567960 | 0.023081 |
| summarization-c40 | output_throughput | 0.039619 | 446.617098 | 446.794046 | 0.039619 |
| summarization-c40 | request_throughput | 0.039619 | 1.744598 | 1.745289 | 0.039619 |
| summarization-c40 | mean_ttft_ms | 0.064091 | 17957.880384 | 17946.371035 | 0.064091 |
| summarization-c40 | p99_ttft_ms | 0.052493 | 35681.106158 | 35662.376054 | 0.052493 |
| summarization-c40 | mean_tpot_ms | 0.034256 | 30.925069 | 30.914475 | 0.034256 |
| summarization-c40 | p99_tpot_ms | 0.039223 | 35.315009 | 35.301158 | 0.039223 |
| summarization-c40 | p99_e2e_latency_ms | 0.035336 | 43022.282232 | 43007.079881 | 0.035336 |
| summarization-c80 | output_throughput | 0.021480 | 446.606361 | 446.702294 | 0.021480 |
| summarization-c80 | request_throughput | 0.021480 | 1.744556 | 1.744931 | 0.021480 |
| summarization-c80 | mean_ttft_ms | 0.010586 | 17563.890607 | 17562.031234 | 0.010586 |
| summarization-c80 | p99_ttft_ms | 0.033071 | 34834.955888 | 34823.435646 | 0.033071 |
| summarization-c80 | mean_tpot_ms | 0.024753 | 30.912672 | 30.905020 | 0.024753 |
| summarization-c80 | p99_e2e_latency_ms | 0.022538 | 42571.277503 | 42561.682735 | 0.022538 |
| document-c6 | output_throughput | 0.000572 | 201.360669 | 201.361822 | 0.000572 |
| document-c6 | request_throughput | 0.000572 | 0.393283 | 0.393285 | 0.000572 |
| document-c6 | p99_ttft_ms | 0.000093 | 186479.701977 | 186479.528422 | 0.000093 |
| document-c6 | mean_tpot_ms | 0.035940 | 26.598777 | 26.589218 | 0.035940 |
| document-c6 | p99_tpot_ms | 0.001360 | 28.024524 | 28.024143 | 0.001360 |
| document-c6 | p99_e2e_latency_ms | 0.000692 | 199011.147385 | 199009.770935 | 0.000692 |
| document-c40 | output_throughput | 0.000015 | 435.777156 | 435.777223 | 0.000015 |
| document-c40 | request_throughput | 0.000015 | 0.851127 | 0.851127 | 0.000015 |
| document-c40 | mean_ttft_ms | 0.012175 | 37850.851856 | 37846.243354 | 0.012175 |
| document-c40 | p99_tpot_ms | 0.011568 | 36.179601 | 36.175416 | 0.011568 |
| document-c40 | p99_e2e_latency_ms | 0.109603 | 90478.844106 | 90379.676256 | 0.109603 |
| longcontext-c80 | output_throughput | 0.061235 | 415.927811 | 416.182505 | 0.061235 |
| longcontext-c80 | request_throughput | 0.061235 | 0.406180 | 0.406428 | 0.061235 |
| longcontext-c80 | mean_ttft_ms | 0.101829 | 81838.221755 | 81754.886923 | 0.101829 |
| longcontext-c80 | p99_ttft_ms | 0.077081 | 163269.798147 | 163143.948570 | 0.077081 |
| longcontext-c80 | mean_tpot_ms | 0.017409 | 33.731109 | 33.725236 | 0.017409 |
| longcontext-c80 | p99_tpot_ms | 0.033754 | 37.925270 | 37.912469 | 0.033754 |
| longcontext-c80 | p99_e2e_latency_ms | 0.062736 | 194022.227531 | 193900.505513 | 0.062736 |
| translation-c6 | output_throughput | 0.012326 | 222.875462 | 222.902933 | 0.012326 |
| translation-c6 | request_throughput | 0.012326 | 0.435304 | 0.435357 | 0.012326 |
| translation-c6 | mean_ttft_ms | 0.009658 | 79878.485289 | 79870.770428 | 0.009658 |
| translation-c6 | p99_ttft_ms | 0.012301 | 167798.797881 | 167778.156893 | 0.012301 |
| translation-c6 | mean_tpot_ms | 0.001222 | 25.062408 | 25.062102 | 0.001222 |
| translation-c6 | p99_e2e_latency_ms | 0.012288 | 180271.286180 | 180249.133890 | 0.012288 |
| translation-c40 | mean_ttft_ms | 0.040852 | 28079.486469 | 28068.015340 | 0.040852 |
| translation-c80 | output_throughput | 0.027219 | 548.345215 | 548.494468 | 0.027219 |
| translation-c80 | request_throughput | 0.027219 | 1.070987 | 1.071278 | 0.027219 |
| translation-c80 | mean_ttft_ms | 0.039111 | 28278.575904 | 28267.515837 | 0.039111 |
| translation-c80 | p99_ttft_ms | 0.025082 | 56618.265394 | 56604.064543 | 0.025082 |
| translation-c80 | mean_tpot_ms | 0.030591 | 28.044433 | 28.035854 | 0.030591 |
| translation-c80 | p99_tpot_ms | 0.046189 | 28.900482 | 28.887134 | 0.046189 |
| translation-c80 | p99_e2e_latency_ms | 0.026989 | 70627.385743 | 70608.323952 | 0.026989 |
| text-generation-c6 | output_throughput | 0.000332 | 229.101234 | 229.101993 | 0.000332 |
| text-generation-c6 | request_throughput | 0.000332 | 0.223732 | 0.223732 | 0.000332 |
| text-generation-c6 | mean_ttft_ms | 0.013899 | 156413.987040 | 156392.246720 | 0.013899 |
| text-generation-c6 | p99_ttft_ms | 0.000239 | 328742.535032 | 328741.750322 | 0.000239 |
| text-generation-c6 | p99_e2e_latency_ms | 0.000326 | 353657.066712 | 353655.912325 | 0.000326 |

## run-L20-20261211T042702Z-hlnauwm1 / t016-kernel / ab

- 优化内容 chunk_fwd_kernel_o is launched with BK=128 while K=64 for Qwen3.5-9B GDN, so every tl.dot over the K axis uses an all-masked upper half (o_k in [64,128) always masked off), doubling the MMA/tile work in the hot loop and the b_h load footprint. Setting BK=64 to match K makes cdiv(K,BK)=1 and drops the fully-masked half-tile, cutting per-program dot and load work roughly in half for this 8.8us kernel without changing numerics; risk is only when K>64 (unused here). Kernel renamed with the trace marker to prove engagement.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.00%, worst -0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t016-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c80 | output_throughput | 0.030990 | 416.313734 | 416.442750 | 0.030990 |
| longcontext-c80 | request_throughput | 0.030990 | 0.406556 | 0.406682 | 0.030990 |
| longcontext-c80 | mean_ttft_ms | 0.022727 | 81728.467684 | 81709.893299 | 0.022727 |
| longcontext-c80 | p99_ttft_ms | 0.035684 | 163085.981514 | 163027.786693 | 0.035684 |
| longcontext-c80 | mean_tpot_ms | 0.019653 | 33.715088 | 33.708463 | 0.019653 |
| longcontext-c80 | p99_tpot_ms | 0.052843 | 37.900093 | 37.880065 | 0.052843 |
| longcontext-c80 | p99_e2e_latency_ms | 0.040934 | 193857.530301 | 193778.176012 | 0.040934 |
| text-generation-c40 | mean_ttft_ms | 0.003861 | 54187.136445 | 54185.044244 | 0.003861 |
| text-generation-c40 | p99_ttft_ms | 0.289224 | 108579.177961 | 108265.141016 | 0.289224 |
| text-generation-c40 | p99_e2e_latency_ms | 0.214068 | 136062.472889 | 135771.207346 | 0.214068 |
| qa-c80 | output_throughput | 0.013290 | 573.826680 | 573.902942 | 0.013290 |
| qa-c80 | request_throughput | 0.013290 | 2.241510 | 2.241808 | 0.013290 |
| translation-c40 | p99_ttft_ms | 0.144155 | 55949.754365 | 55869.099895 | 0.144155 |
| translation-c80 | output_throughput | 0.002713 | 548.380993 | 548.395870 | 0.002713 |
| translation-c80 | request_throughput | 0.002713 | 1.071057 | 1.071086 | 0.002713 |
| translation-c80 | mean_ttft_ms | 0.007935 | 28271.226785 | 28268.983401 | 0.007935 |
| translation-c80 | p99_ttft_ms | 0.001972 | 56613.395547 | 56612.279046 | 0.001972 |
| translation-c80 | p99_e2e_latency_ms | 0.003052 | 70623.472629 | 70621.317212 | 0.003052 |
| summarization-c40 | output_throughput | 0.013900 | 446.680892 | 446.742980 | 0.013900 |
| summarization-c40 | request_throughput | 0.013900 | 1.744847 | 1.745090 | 0.013900 |
| summarization-c40 | mean_ttft_ms | 0.024787 | 17951.890556 | 17947.440849 | 0.024787 |
| summarization-c40 | p99_ttft_ms | 0.124008 | 35712.546842 | 35668.260386 | 0.124008 |
| summarization-c40 | p99_e2e_latency_ms | 0.105749 | 43116.695851 | 43071.100330 | 0.105749 |
| summarization-c80 | mean_tpot_ms | 0.013855 | 30.914646 | 30.910362 | 0.013855 |
| document-c6 | output_throughput | 0.040509 | 201.294023 | 201.375564 | 0.040509 |
| document-c6 | request_throughput | 0.040509 | 0.393152 | 0.393312 | 0.040509 |
| document-c6 | mean_ttft_ms | 0.049228 | 89294.262923 | 89250.305054 | 0.049228 |
| document-c6 | p99_ttft_ms | 0.043087 | 186545.610959 | 186465.234013 | 0.043087 |
| document-c6 | mean_tpot_ms | 0.051912 | 26.610594 | 26.596780 | 0.051912 |
| document-c6 | p99_tpot_ms | 0.050830 | 28.036905 | 28.022654 | 0.050830 |
| document-c6 | p99_e2e_latency_ms | 0.041390 | 199078.383513 | 198995.984111 | 0.041390 |
| document-c40 | output_throughput | 0.021690 | 435.636875 | 435.731366 | 0.021690 |
| document-c40 | request_throughput | 0.021690 | 0.850853 | 0.851038 | 0.021690 |
| document-c40 | mean_ttft_ms | 0.025106 | 37864.649250 | 37855.142782 | 0.025106 |
| document-c40 | p99_ttft_ms | 0.067695 | 75533.382125 | 75482.249962 | 0.067695 |
| document-c40 | mean_tpot_ms | 0.016732 | 32.054843 | 32.049480 | 0.016732 |
| document-c40 | p99_tpot_ms | 0.002176 | 36.184106 | 36.183318 | 0.002176 |
| document-c40 | p99_e2e_latency_ms | 0.021143 | 90511.586526 | 90492.449429 | 0.021143 |
| longcontext-c6 | mean_tpot_ms | 0.010937 | 27.201046 | 27.198071 | 0.010937 |
| longcontext-c6 | p99_tpot_ms | 0.004955 | 28.640573 | 28.639154 | 0.004955 |
| longcontext-c40 | output_throughput | 0.111320 | 415.911073 | 416.374065 | 0.111320 |
| longcontext-c40 | request_throughput | 0.111320 | 0.406163 | 0.406615 | 0.111320 |
| longcontext-c40 | mean_ttft_ms | 0.116468 | 81320.272300 | 81225.560469 | 0.116468 |
| longcontext-c40 | p99_ttft_ms | 0.094639 | 162066.157008 | 161912.779676 | 0.094639 |
| longcontext-c40 | mean_tpot_ms | 0.061729 | 33.732057 | 33.711235 | 0.061729 |
| longcontext-c40 | p99_tpot_ms | 0.160717 | 37.936211 | 37.875241 | 0.160717 |
| longcontext-c40 | p99_e2e_latency_ms | 0.129145 | 193329.008687 | 193079.334399 | 0.129145 |
| text-generation-c6 | p99_tpot_ms | 0.116605 | 24.990051 | 24.960911 | 0.116605 |

## run-L20-20261211T042702Z-hlnauwm1 / t017-kernel / ab

- 优化内容 The fused QK RMSNorm+RoPE+gate kernel uses a 2D grid (T, num_q_heads+num_kv_heads) giving one CTA per (token,head) with HEAD_BLOCK=128 lanes handled by default num_warps, so each CTA is tiny (128-wide load/store only) and launch/scheduling bound at 8.3% of longcontext trace; packing more heads per program (processing multiple heads along a second axis inside one CTA) raises per-CTA work, amortizes the per-CTA position/cos/sin lookups across heads and cuts CTA count, predicted to lower this kernel's share without changing per-head numerics.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.01%, worst -0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t017-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c80 | mean_tpot_ms | 0.012381 | 27.132430 | 27.129070 | 0.012381 |
| qa-c80 | p99_tpot_ms | 0.027012 | 27.779405 | 27.771901 | 0.027012 |
| qa-c80 | p99_e2e_latency_ms | 0.000934 | 32631.122576 | 32630.817719 | 0.000934 |
| text-generation-c40 | output_throughput | 0.049028 | 589.512856 | 589.801883 | 0.049028 |
| text-generation-c40 | request_throughput | 0.049028 | 0.575696 | 0.575978 | 0.049028 |
| text-generation-c40 | mean_ttft_ms | 0.018616 | 54195.584682 | 54185.495512 | 0.018616 |
| text-generation-c40 | p99_ttft_ms | 0.017159 | 108270.095304 | 108251.517139 | 0.017159 |
| text-generation-c40 | mean_tpot_ms | 0.046103 | 26.927062 | 26.914648 | 0.046103 |
| text-generation-c40 | p99_e2e_latency_ms | 0.031060 | 135776.242949 | 135734.071316 | 0.031060 |
| text-generation-c80 | output_throughput | 0.027287 | 588.954775 | 589.115485 | 0.027287 |
| text-generation-c80 | request_throughput | 0.027287 | 0.575151 | 0.575308 | 0.027287 |
| text-generation-c80 | mean_ttft_ms | 0.020589 | 53934.601366 | 53923.496646 | 0.020589 |
| text-generation-c80 | mean_tpot_ms | 0.062876 | 26.978693 | 26.961730 | 0.062876 |
| text-generation-c80 | p99_tpot_ms | 0.055911 | 27.151392 | 27.136211 | 0.055911 |
| text-generation-c80 | p99_e2e_latency_ms | 0.008438 | 135641.288619 | 135629.843725 | 0.008438 |
| qa-c6 | p99_tpot_ms | 0.297630 | 25.172218 | 25.097298 | 0.297630 |
| translation-c6 | output_throughput | 0.002308 | 222.891211 | 222.896356 | 0.002308 |
| translation-c6 | request_throughput | 0.002308 | 0.435334 | 0.435344 | 0.002308 |
| translation-c6 | p99_ttft_ms | 0.002748 | 167786.532430 | 167781.921132 | 0.002748 |
| translation-c6 | mean_tpot_ms | 0.002093 | 25.066527 | 25.066002 | 0.002093 |
| translation-c6 | p99_tpot_ms | 0.013154 | 25.551892 | 25.548531 | 0.013154 |
| translation-c6 | p99_e2e_latency_ms | 0.001768 | 180257.356791 | 180254.170217 | 0.001768 |
| translation-c40 | output_throughput | 0.010295 | 551.481010 | 551.537783 | 0.010295 |
| translation-c40 | request_throughput | 0.010295 | 1.077111 | 1.077222 | 0.010295 |
| translation-c40 | mean_ttft_ms | 0.024253 | 28079.440459 | 28072.630409 | 0.024253 |
| translation-c40 | p99_tpot_ms | 0.031136 | 28.895468 | 28.886471 | 0.031136 |
| translation-c80 | mean_tpot_ms | 0.004545 | 28.040058 | 28.038784 | 0.004545 |
| translation-c80 | p99_tpot_ms | 0.013968 | 28.892649 | 28.888613 | 0.013968 |
| longcontext-c6 | output_throughput | 0.018472 | 196.910785 | 196.947159 | 0.018472 |
| longcontext-c6 | request_throughput | 0.018472 | 0.192296 | 0.192331 | 0.018472 |
| longcontext-c6 | mean_ttft_ms | 0.022994 | 184625.527893 | 184583.074431 | 0.022994 |
| longcontext-c6 | p99_ttft_ms | 0.013210 | 386092.481943 | 386041.480551 | 0.013210 |
| longcontext-c6 | mean_tpot_ms | 0.024843 | 27.204142 | 27.197383 | 0.024843 |
| longcontext-c6 | p99_tpot_ms | 0.049895 | 28.658767 | 28.644468 | 0.049895 |
| longcontext-c6 | p99_e2e_latency_ms | 0.018344 | 411437.704878 | 411362.231987 | 0.018344 |
| longcontext-c40 | p99_ttft_ms | 0.007844 | 162042.491870 | 162029.781418 | 0.007844 |
| longcontext-c80 | p99_tpot_ms | 0.025118 | 37.908872 | 37.899349 | 0.025118 |
| document-c6 | output_throughput | 0.038191 | 201.280186 | 201.357057 | 0.038191 |
| document-c6 | request_throughput | 0.038191 | 0.393125 | 0.393276 | 0.038191 |
| document-c6 | mean_ttft_ms | 0.037565 | 89295.273688 | 89261.729898 | 0.037565 |
| document-c6 | p99_ttft_ms | 0.041678 | 186561.537927 | 186483.781911 | 0.041678 |
| document-c6 | mean_tpot_ms | 0.053565 | 26.604411 | 26.590160 | 0.053565 |
| document-c6 | p99_tpot_ms | 0.017543 | 28.029326 | 28.024409 | 0.017543 |
| document-c6 | p99_e2e_latency_ms | 0.039010 | 199092.409346 | 199014.744034 | 0.039010 |
| document-c40 | output_throughput | 0.048626 | 435.531267 | 435.743050 | 0.048626 |
| document-c40 | request_throughput | 0.048626 | 0.850647 | 0.851061 | 0.048626 |
| document-c40 | mean_ttft_ms | 0.055352 | 37870.695601 | 37849.733250 | 0.055352 |
| document-c40 | p99_ttft_ms | 0.115835 | 75557.013938 | 75469.492281 | 0.115835 |
| document-c40 | mean_tpot_ms | 0.021028 | 32.058260 | 32.051519 | 0.021028 |
| document-c40 | p99_tpot_ms | 0.080020 | 36.202997 | 36.174027 | 0.080020 |
| document-c40 | p99_e2e_latency_ms | 0.162448 | 90530.083774 | 90383.019725 | 0.162448 |
| document-c80 | output_throughput | 0.074608 | 435.482431 | 435.807335 | 0.074608 |
| document-c80 | request_throughput | 0.074608 | 0.850552 | 0.851186 | 0.074608 |
| document-c80 | mean_ttft_ms | 0.083211 | 37788.549379 | 37757.105103 | 0.083211 |
| document-c80 | p99_ttft_ms | 0.092779 | 75408.604823 | 75338.641103 | 0.092779 |
| document-c80 | mean_tpot_ms | 0.043297 | 32.058731 | 32.044851 | 0.043297 |
| document-c80 | p99_tpot_ms | 0.068615 | 36.201617 | 36.176777 | 0.068615 |
| document-c80 | p99_e2e_latency_ms | 0.035230 | 90389.317941 | 90357.473437 | 0.035230 |
| summarization-c40 | output_throughput | 0.001882 | 446.743138 | 446.751548 | 0.001882 |
| summarization-c40 | request_throughput | 0.001882 | 1.745090 | 1.745123 | 0.001882 |
| summarization-c40 | mean_ttft_ms | 0.020675 | 17950.577444 | 17946.866194 | 0.020675 |
| summarization-c40 | mean_tpot_ms | 0.002379 | 30.916873 | 30.916137 | 0.002379 |
| text-generation-c6 | p99_tpot_ms | 0.010784 | 24.987429 | 24.984734 | 0.010784 |

## run-L20-20261211T042702Z-hlnauwm1 / t018-kernel / ab

- 优化内容 recompute_w_u_fwd_kernel launches grid=(NT, B*H) with num_warps=4 while each program does two small 16x64 tf32-free dots (BT=64 default? K=V=64 for Qwen3.5-9B GDN, BT=64), so per-CTA work is tiny and the kernel is launch/occupancy-bound at 8.1% of longcontext. Raising num_warps to 8 gives each of the two dot loops more warps to hide the b_A/b_v/b_k loads and the small MMA latency, cutting effective per-CTA time and total kernel share; numerics are unchanged since the dot shapes and mask predicates are identical. Risk: at BT=64/BK=BV=64 the 8-warp CTA may have few elements per warp in the final store, but the two independent V and K loops plus the per-chunk b_A/b_beta/b_g loads dominate so extra warps reduce stalls rather than increase overhead.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.03%, worst 0.03% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t018-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| summarization-c80 | output_throughput | 0.031787 | 446.554964 | 446.696910 | 0.031787 |
| summarization-c80 | request_throughput | 0.031787 | 1.744355 | 1.744910 | 0.031787 |
| summarization-c80 | mean_ttft_ms | 0.089085 | 17579.128328 | 17563.467890 | 0.089085 |
| summarization-c80 | p99_ttft_ms | 0.052972 | 34841.089470 | 34822.633397 | 0.052972 |
| summarization-c80 | p99_tpot_ms | 0.003405 | 35.309085 | 35.307882 | 0.003405 |
| summarization-c80 | p99_e2e_latency_ms | 0.040119 | 42576.951085 | 42559.869533 | 0.040119 |
| qa-c80 | mean_ttft_ms | 0.027133 | 12841.201839 | 12837.717663 | 0.027133 |
| longcontext-c6 | output_throughput | 0.029292 | 196.937632 | 196.995319 | 0.029292 |
| longcontext-c6 | request_throughput | 0.029292 | 0.192322 | 0.192378 | 0.029292 |
| longcontext-c6 | mean_ttft_ms | 0.049471 | 184611.673317 | 184520.344292 | 0.049471 |
| longcontext-c6 | p99_ttft_ms | 0.024822 | 386034.101343 | 385938.278846 | 0.024822 |
| longcontext-c6 | mean_tpot_ms | 0.017125 | 27.202791 | 27.198133 | 0.017125 |
| longcontext-c6 | p99_tpot_ms | 0.030402 | 28.649150 | 28.640440 | 0.030402 |
| longcontext-c6 | p99_e2e_latency_ms | 0.029269 | 411380.691275 | 411260.282243 | 0.029269 |
| qa-c6 | p99_tpot_ms | 0.027022 | 25.102908 | 25.096124 | 0.027022 |
| translation-c6 | output_throughput | 0.065213 | 222.813216 | 222.958520 | 0.065213 |
| translation-c6 | request_throughput | 0.065213 | 0.435182 | 0.435466 | 0.065213 |
| translation-c6 | mean_ttft_ms | 0.096192 | 79914.148655 | 79837.278022 | 0.096192 |
| translation-c6 | p99_ttft_ms | 0.069699 | 167850.067634 | 167733.077062 | 0.069699 |
| translation-c6 | mean_tpot_ms | 0.022208 | 25.058900 | 25.053334 | 0.022208 |
| translation-c6 | p99_tpot_ms | 0.023839 | 25.549139 | 25.543049 | 0.023839 |
| translation-c6 | p99_e2e_latency_ms | 0.066270 | 180321.444133 | 180201.944368 | 0.066270 |
| text-generation-c6 | output_throughput | 0.025689 | 229.102489 | 229.161344 | 0.025689 |
| text-generation-c6 | request_throughput | 0.025689 | 0.223733 | 0.223790 | 0.025689 |
| text-generation-c6 | mean_ttft_ms | 0.031704 | 156387.852723 | 156338.271870 | 0.031704 |
| text-generation-c6 | p99_ttft_ms | 0.027618 | 328742.367446 | 328651.575107 | 0.027618 |
| text-generation-c6 | mean_tpot_ms | 0.034220 | 24.858917 | 24.850410 | 0.034220 |
| text-generation-c6 | p99_tpot_ms | 0.052710 | 24.988489 | 24.975318 | 0.052710 |
| text-generation-c6 | p99_e2e_latency_ms | 0.026003 | 353655.215951 | 353563.255891 | 0.026003 |

## run-L20-20261211T042702Z-hlnauwm1 / t020-kernel / ab

- 优化内容 The kernel is state/accumulator-latency bound; raising num_warps from 4 to 8 gives more warps to hide the recurrent b_h accumulator dependency and the per-chunk b_w/b_v/b_k loads/MMAs, reducing the 115us mean without changing numerics or launch geometry.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.00%, worst 0.00% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t020-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c40 | mean_ttft_ms | 0.000960 | 54179.671803 | 54179.151636 | 0.000960 |
| text-generation-c80 | mean_tpot_ms | 0.066229 | 26.967307 | 26.949447 | 0.066229 |
| text-generation-c80 | p99_tpot_ms | 0.257769 | 27.174851 | 27.104802 | 0.257769 |
| document-c40 | p99_tpot_ms | 0.002819 | 36.228902 | 36.227880 | 0.002819 |
| qa-c80 | output_throughput | 0.041159 | 573.625974 | 573.862074 | 0.041159 |
| qa-c80 | request_throughput | 0.041159 | 2.240726 | 2.241649 | 0.041159 |
| qa-c80 | mean_tpot_ms | 0.052729 | 27.151855 | 27.137538 | 0.052729 |
| qa-c80 | p99_tpot_ms | 0.011511 | 27.776980 | 27.773783 | 0.011511 |
| qa-c40 | output_throughput | 0.223227 | 568.381382 | 569.650161 | 0.223227 |
| qa-c40 | request_throughput | 0.223227 | 2.220240 | 2.225196 | 0.223227 |
| qa-c40 | mean_ttft_ms | 0.176233 | 12567.207283 | 12545.059736 | 0.176233 |
| qa-c40 | p99_ttft_ms | 0.115197 | 25206.403265 | 25177.366296 | 0.115197 |
| qa-c40 | mean_tpot_ms | 0.261446 | 27.403552 | 27.331907 | 0.261446 |
| qa-c40 | p99_tpot_ms | 0.283026 | 27.909119 | 27.830129 | 0.283026 |
| qa-c40 | p99_e2e_latency_ms | 0.162143 | 32161.726771 | 32109.578896 | 0.162143 |
| translation-c80 | mean_tpot_ms | 0.005511 | 28.044180 | 28.042634 | 0.005511 |
| translation-c80 | p99_tpot_ms | 0.005858 | 28.900062 | 28.898370 | 0.005858 |
| translation-c40 | mean_ttft_ms | 0.048931 | 28075.730217 | 28061.992423 | 0.048931 |
| translation-c40 | p99_ttft_ms | 0.052500 | 55987.966608 | 55958.572837 | 0.052500 |
| translation-c40 | p99_e2e_latency_ms | 0.428820 | 70508.589670 | 70206.235005 | 0.428820 |
| summarization-c80 | mean_tpot_ms | 0.000347 | 30.908400 | 30.908293 | 0.000347 |
| summarization-c80 | p99_tpot_ms | 0.000794 | 35.311361 | 35.311081 | 0.000794 |
| summarization-c40 | output_throughput | 0.013226 | 446.526604 | 446.585663 | 0.013226 |
| summarization-c40 | request_throughput | 0.013226 | 1.744245 | 1.744475 | 0.013226 |
| summarization-c40 | mean_ttft_ms | 0.082184 | 17979.328144 | 17964.552074 | 0.082184 |
| summarization-c40 | p99_ttft_ms | 0.124714 | 35733.495437 | 35688.930711 | 0.124714 |
| text-generation-c6 | output_throughput | 0.001956 | 229.121591 | 229.126072 | 0.001956 |
| text-generation-c6 | request_throughput | 0.001956 | 0.223752 | 0.223756 | 0.001956 |
| text-generation-c6 | mean_ttft_ms | 0.000827 | 156369.808231 | 156368.515006 | 0.000827 |
| text-generation-c6 | p99_ttft_ms | 0.002030 | 328711.162247 | 328704.490697 | 0.002030 |
| text-generation-c6 | mean_tpot_ms | 0.009640 | 24.857515 | 24.855119 | 0.009640 |
| text-generation-c6 | p99_tpot_ms | 0.056043 | 24.987878 | 24.973874 | 0.056043 |
| text-generation-c6 | p99_e2e_latency_ms | 0.001990 | 353625.243962 | 353618.207952 | 0.001990 |

## run-L20-20261211T042702Z-hlnauwm1 / t023-kernel / ab

- 优化内容 The measured profile shows _layer_norm_fwd_1pass_kernel in text-generation runs 74064 calls at ~1.76us mean with share 0.16% while longcontext shows 19.4% of Triton kernel time; callers pass ROWS_PER_BLOCK computed as min(next_pow2(cdiv(M,2*sm)),4) which for decode M is 1 - a single row per program. The per-program tile [1, BLOCK_N] with BLOCK_N=4096 hidden size -> num_warps=8 with only one row means the reduce along axis 1 over 4096 floats is done by 8 warps but the load/store is one row of 16KB contiguous, already coalesced. Adding the tune marker alone cannot help; raising num_warps to 16 for BLOCK_N>=4096 amortizes the reduction tree across more warps and hides the weight load, without changing numerics or grid; risk: more warps reduce rows/SM occupancy when M is large but rows_per_block<=4 caps blocks anyway, so occupancy is bounded by programs not warps.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.04%, worst 0.04% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t023-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| document-c6 | p99_tpot_ms | 0.014036 | 28.024720 | 28.020786 | 0.014036 |
| text-generation-c80 | p99_tpot_ms | 0.053732 | 27.163019 | 27.148424 | 0.053732 |
| text-generation-c40 | p99_ttft_ms | 0.004709 | 108261.047242 | 108255.948830 | 0.004709 |
| text-generation-c40 | mean_tpot_ms | 0.028602 | 26.918677 | 26.910978 | 0.028602 |
| text-generation-c40 | p99_tpot_ms | 0.024007 | 27.122298 | 27.115787 | 0.024007 |
| text-generation-c6 | output_throughput | 0.037751 | 229.126352 | 229.212849 | 0.037751 |
| text-generation-c6 | request_throughput | 0.037751 | 0.223756 | 0.223841 | 0.037751 |
| text-generation-c6 | mean_ttft_ms | 0.012750 | 156354.012223 | 156334.077064 | 0.012750 |
| text-generation-c6 | p99_ttft_ms | 0.041344 | 328704.219336 | 328568.319745 | 0.041344 |
| text-generation-c6 | p99_e2e_latency_ms | 0.036029 | 353617.818814 | 353490.414929 | 0.036029 |
| qa-c80 | mean_ttft_ms | 0.303033 | 12869.644640 | 12830.645394 | 0.303033 |
| qa-c80 | p99_ttft_ms | 0.266935 | 25782.972494 | 25714.148695 | 0.266935 |
| qa-c80 | p99_e2e_latency_ms | 0.208230 | 32701.114772 | 32633.021094 | 0.208230 |
| qa-c6 | output_throughput | 0.045831 | 226.288824 | 226.392534 | 0.045831 |
| qa-c6 | request_throughput | 0.045831 | 0.883941 | 0.884346 | 0.045831 |
| qa-c6 | mean_ttft_ms | 0.055726 | 38186.110971 | 38164.831343 | 0.055726 |
| qa-c6 | p99_ttft_ms | 0.050683 | 80245.552847 | 80204.881920 | 0.050683 |
| qa-c6 | mean_tpot_ms | 0.052520 | 24.852548 | 24.839495 | 0.052520 |
| qa-c6 | p99_e2e_latency_ms | 0.048012 | 86443.663040 | 86402.160084 | 0.048012 |
| longcontext-c40 | p99_ttft_ms | 0.155246 | 162118.503565 | 161866.821604 | 0.155246 |
| longcontext-c40 | mean_tpot_ms | 0.006285 | 33.711693 | 33.709574 | 0.006285 |
| longcontext-c6 | output_throughput | 0.074337 | 196.848365 | 196.994697 | 0.074337 |
| longcontext-c6 | request_throughput | 0.074337 | 0.192235 | 0.192378 | 0.074337 |
| longcontext-c6 | mean_ttft_ms | 0.082326 | 184720.022186 | 184567.950112 | 0.082326 |
| longcontext-c6 | p99_ttft_ms | 0.086938 | 386246.617930 | 385910.821579 | 0.086938 |
| longcontext-c6 | mean_tpot_ms | 0.029302 | 27.202942 | 27.194971 | 0.029302 |
| longcontext-c6 | p99_tpot_ms | 0.217755 | 28.695684 | 28.633197 | 0.217755 |
| longcontext-c6 | p99_e2e_latency_ms | 0.075238 | 411569.935733 | 411260.280177 | 0.075238 |
| document-c80 | output_throughput | 0.012778 | 435.652036 | 435.707703 | 0.012778 |
| document-c80 | request_throughput | 0.012778 | 0.850883 | 0.850992 | 0.012778 |
| document-c80 | mean_ttft_ms | 0.018647 | 37767.442212 | 37760.399631 | 0.018647 |
| document-c80 | p99_ttft_ms | 0.016173 | 75371.332476 | 75359.142730 | 0.016173 |
| document-c80 | mean_tpot_ms | 0.018285 | 32.053526 | 32.047665 | 0.018285 |
| document-c80 | p99_tpot_ms | 0.000973 | 36.194179 | 36.193827 | 0.000973 |
| document-c80 | p99_e2e_latency_ms | 0.024605 | 90361.304540 | 90339.070786 | 0.024605 |
| summarization-c40 | output_throughput | 0.013334 | 446.907797 | 446.967387 | 0.013334 |
| summarization-c40 | request_throughput | 0.013334 | 1.745734 | 1.745966 | 0.013334 |
| summarization-c40 | mean_ttft_ms | 0.093316 | 17945.675726 | 17928.929569 | 0.093316 |
| summarization-c40 | p99_ttft_ms | 0.062854 | 35670.109425 | 35647.689290 | 0.062854 |
| summarization-c6 | p99_ttft_ms | 0.000937 | 90998.548346 | 90997.695779 | 0.000937 |
| summarization-c6 | mean_tpot_ms | 0.009955 | 26.128956 | 26.126355 | 0.009955 |
| translation-c80 | output_throughput | 0.002735 | 548.495790 | 548.510792 | 0.002735 |
| translation-c80 | request_throughput | 0.002735 | 1.071281 | 1.071310 | 0.002735 |
| translation-c80 | mean_ttft_ms | 0.014727 | 28265.644541 | 28261.481912 | 0.014727 |
| translation-c80 | mean_tpot_ms | 0.010306 | 28.037102 | 28.034212 | 0.010306 |
| translation-c80 | p99_tpot_ms | 0.028244 | 28.890877 | 28.882717 | 0.028244 |
| translation-c80 | p99_e2e_latency_ms | 0.003162 | 70608.156828 | 70605.924303 | 0.003162 |
| translation-c40 | mean_tpot_ms | 0.033392 | 27.661246 | 27.652010 | 0.033392 |
| translation-c40 | p99_tpot_ms | 0.126721 | 28.920417 | 28.883769 | 0.126721 |
| translation-c6 | mean_tpot_ms | 0.006525 | 25.063823 | 25.062188 | 0.006525 |
| translation-c6 | p99_tpot_ms | 0.003909 | 25.545738 | 25.544740 | 0.003909 |

## run-L20-20261211T042702Z-hlnauwm1 / t029-kernel / ab

- 优化内容 The forward layer-norm kernel's 4096-wide row (N=4096, BLOCK_N=4096) with ROWS_PER_BLOCK up to 4 makes each program load/store a 4x4096 bf16 tile; the default tl.arange contiguous pattern with num_warps=8 leaves per-thread elements poorly vectorized across the strided row dimension. Marking the 2D tile loads/stores with explicit contiguous (narrow) layout via tl.max_contiguous/multiple_of hints on the column offsets is not allowed to change semantics, but lowering BLOCK_N per program to 1024 with a column-group loop keeps 128-byte alignment per vector and reduces register pressure across 4096 columns. Actually the safest measurable change: raise num_warps for BLOCK_N=4096 from 8 to 16 to lift achieved occupancy for the wide-row traffic-bound pass without changing tile math.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain -0.08%, worst -0.08% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t029-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| text-generation-c6 | mean_tpot_ms | 0.041786 | 24.867887 | 24.857496 | 0.041786 |
| qa-c40 | p99_ttft_ms | 0.000460 | 25216.541389 | 25216.425419 | 0.000460 |
| qa-c40 | p99_tpot_ms | 0.048675 | 27.929021 | 27.915426 | 0.048675 |
| qa-c80 | output_throughput | 0.027048 | 573.631629 | 573.786784 | 0.027048 |
| qa-c80 | request_throughput | 0.027048 | 2.240749 | 2.241355 | 0.027048 |
| qa-c80 | mean_ttft_ms | 0.061355 | 12829.165577 | 12821.294193 | 0.061355 |
| qa-c80 | p99_ttft_ms | 0.030982 | 25712.733395 | 25704.767002 | 0.030982 |
| qa-c80 | mean_tpot_ms | 0.013489 | 27.132081 | 27.128421 | 0.013489 |
| qa-c80 | p99_tpot_ms | 0.037914 | 27.772818 | 27.762288 | 0.037914 |
| qa-c80 | p99_e2e_latency_ms | 0.023013 | 32630.819120 | 32623.309851 | 0.023013 |
| translation-c6 | p99_tpot_ms | 0.005346 | 25.551888 | 25.550522 | 0.005346 |
| translation-c40 | output_throughput | 0.000866 | 551.548506 | 551.553283 | 0.000866 |
| translation-c40 | request_throughput | 0.000866 | 1.077243 | 1.077253 | 0.000866 |
| translation-c40 | mean_ttft_ms | 0.056175 | 28073.666651 | 28057.896172 | 0.056175 |
| translation-c40 | p99_ttft_ms | 0.007674 | 55951.400068 | 55947.106561 | 0.007674 |
| translation-c40 | p99_e2e_latency_ms | 0.253226 | 70369.760057 | 70191.565728 | 0.253226 |
| translation-c80 | output_throughput | 0.014698 | 548.321193 | 548.401784 | 0.014698 |
| translation-c80 | request_throughput | 0.014698 | 1.070940 | 1.071097 | 0.014698 |
| translation-c80 | mean_ttft_ms | 0.038313 | 28280.852725 | 28270.017366 | 0.038313 |
| translation-c80 | p99_ttft_ms | 0.019454 | 56621.255822 | 56610.240484 | 0.019454 |
| translation-c80 | mean_tpot_ms | 0.015413 | 28.043853 | 28.039530 | 0.015413 |
| translation-c80 | p99_tpot_ms | 0.058003 | 28.906577 | 28.889810 | 0.058003 |
| translation-c80 | p99_e2e_latency_ms | 0.015225 | 70631.008198 | 70620.254904 | 0.015225 |
| document-c6 | output_throughput | 0.022166 | 201.293025 | 201.337644 | 0.022166 |
| document-c6 | request_throughput | 0.022166 | 0.393150 | 0.393238 | 0.022166 |
| document-c6 | mean_ttft_ms | 0.027577 | 89296.848265 | 89272.222972 | 0.027577 |
| document-c6 | p99_ttft_ms | 0.024710 | 186550.316785 | 186504.219845 | 0.024710 |
| document-c6 | p99_tpot_ms | 0.033236 | 28.031069 | 28.021752 | 0.033236 |
| document-c6 | p99_e2e_latency_ms | 0.022719 | 199079.541506 | 199034.312934 | 0.022719 |
| document-c40 | output_throughput | 0.014792 | 435.641813 | 435.706254 | 0.014792 |
| document-c40 | request_throughput | 0.014792 | 0.850863 | 0.850989 | 0.014792 |
| document-c40 | mean_ttft_ms | 0.015664 | 37863.612022 | 37857.680958 | 0.015664 |
| document-c40 | p99_ttft_ms | 0.035662 | 75495.326953 | 75468.404181 | 0.035662 |
| document-c40 | p99_tpot_ms | 0.018832 | 36.183874 | 36.177060 | 0.018832 |
| document-c40 | p99_e2e_latency_ms | 0.016706 | 90508.729218 | 90493.609156 | 0.016706 |
| document-c80 | output_throughput | 0.024996 | 435.723165 | 435.832080 | 0.024996 |
| document-c80 | request_throughput | 0.024996 | 0.851022 | 0.851235 | 0.024996 |
| document-c80 | mean_ttft_ms | 0.026291 | 37766.493755 | 37756.564393 | 0.026291 |
| document-c80 | p99_ttft_ms | 0.038256 | 75362.183983 | 75333.353342 | 0.038256 |
| document-c80 | mean_tpot_ms | 0.015189 | 32.047356 | 32.042488 | 0.015189 |
| document-c80 | p99_tpot_ms | 0.035720 | 36.189300 | 36.176373 | 0.035720 |
| document-c80 | p99_e2e_latency_ms | 0.029734 | 90338.858571 | 90311.996982 | 0.029734 |
| summarization-c6 | p99_tpot_ms | 0.007458 | 27.688618 | 27.686553 | 0.007458 |
| summarization-c80 | p99_tpot_ms | 0.007525 | 35.296914 | 35.294258 | 0.007525 |

## run-L20-20261211T042702Z-hlnauwm1 / t034-kernel / ab

- 优化内容 The layer-norm forward kernel with a 4096-wide row recomputes the per-column weight/bias tile offsets with full 2D broadcasting, and because the rejected num_warps change did not help, the pass is likely memory/register bound. Hoisting the weight/bias load out of the row loop is already done, but the 1-row (ROWS_PER_BLOCK reduced for 4096-col) path still issues a redundant weight load per program. Marking the kernel with the trace marker to prove engagement and adding contiguity hints (tl.max_contiguous/multiple_of) on the column offsets to enable vectorized 128-bit loads/stores of the strided rows should reduce memory traffic per program without changing tile math or dtype.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t034-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| longcontext-c6 | output_throughput | 0.046440 | 196.871327 | 196.962755 | 0.046440 |
| longcontext-c6 | request_throughput | 0.046440 | 0.192257 | 0.192346 | 0.046440 |
| longcontext-c6 | mean_ttft_ms | 0.028853 | 184639.173321 | 184585.899031 | 0.028853 |
| longcontext-c6 | p99_ttft_ms | 0.043104 | 386174.354555 | 386007.898193 | 0.043104 |
| longcontext-c6 | mean_tpot_ms | 0.004641 | 27.198383 | 27.197121 | 0.004641 |
| longcontext-c6 | p99_tpot_ms | 0.006389 | 28.638557 | 28.636727 | 0.006389 |
| longcontext-c6 | p99_e2e_latency_ms | 0.046544 | 411520.527890 | 411328.989474 | 0.046544 |
| text-generation-c40 | output_throughput | 0.020261 | 589.683170 | 589.802645 | 0.020261 |
| text-generation-c40 | request_throughput | 0.020261 | 0.575862 | 0.575979 | 0.020261 |
| text-generation-c40 | mean_ttft_ms | 0.034318 | 54194.290405 | 54175.691797 | 0.034318 |
| text-generation-c40 | p99_ttft_ms | 0.064170 | 108310.601855 | 108241.098976 | 0.064170 |
| text-generation-c40 | mean_tpot_ms | 0.071793 | 26.934935 | 26.915597 | 0.071793 |
| text-generation-c40 | p99_tpot_ms | 0.285276 | 27.158618 | 27.081141 | 0.285276 |
| text-generation-c40 | p99_e2e_latency_ms | 0.053124 | 135806.676492 | 135734.530916 | 0.053124 |
| text-generation-c80 | mean_tpot_ms | 0.032966 | 26.965551 | 26.956662 | 0.032966 |
| qa-c40 | output_throughput | 0.170882 | 568.830439 | 569.802467 | 0.170882 |
| qa-c40 | request_throughput | 0.170882 | 2.221994 | 2.225791 | 0.170882 |
| qa-c40 | mean_ttft_ms | 0.345960 | 12575.555671 | 12532.049313 | 0.345960 |
| qa-c40 | p99_ttft_ms | 0.234557 | 25197.171176 | 25138.069404 | 0.234557 |
| qa-c40 | mean_tpot_ms | 0.138124 | 27.364236 | 27.326439 | 0.138124 |
| qa-c40 | p99_tpot_ms | 0.391720 | 28.054650 | 27.944754 | 0.391720 |
| qa-c40 | p99_e2e_latency_ms | 0.190303 | 32132.308267 | 32071.159624 | 0.190303 |
| qa-c80 | output_throughput | 0.018042 | 573.850500 | 573.954032 | 0.018042 |
| qa-c80 | request_throughput | 0.018042 | 2.241604 | 2.242008 | 0.018042 |
| qa-c80 | mean_ttft_ms | 0.057632 | 12838.871493 | 12831.472210 | 0.057632 |
| qa-c80 | p99_ttft_ms | 0.025420 | 25723.360049 | 25716.821110 | 0.025420 |
| qa-c80 | p99_tpot_ms | 0.022256 | 27.768142 | 27.761962 | 0.022256 |
| qa-c80 | p99_e2e_latency_ms | 0.018112 | 32640.264606 | 32634.352859 | 0.018112 |
| translation-c40 | mean_ttft_ms | 0.004172 | 28075.430989 | 28074.259690 | 0.004172 |
| translation-c40 | mean_tpot_ms | 0.005732 | 27.654850 | 27.653265 | 0.005732 |
| translation-c40 | p99_tpot_ms | 0.015681 | 28.885079 | 28.880550 | 0.015681 |
| translation-c80 | output_throughput | 0.008627 | 548.381222 | 548.428531 | 0.008627 |
| translation-c80 | request_throughput | 0.008627 | 1.071057 | 1.071149 | 0.008627 |
| translation-c80 | mean_ttft_ms | 0.052972 | 28279.675399 | 28264.695167 | 0.052972 |
| translation-c80 | p99_ttft_ms | 0.007263 | 56614.394723 | 56610.282540 | 0.007263 |
| translation-c80 | mean_tpot_ms | 0.020802 | 28.046496 | 28.040662 | 0.020802 |
| translation-c80 | p99_tpot_ms | 0.020271 | 28.899638 | 28.893780 | 0.020271 |
| translation-c80 | p99_e2e_latency_ms | 0.008755 | 70623.378268 | 70617.195422 | 0.008755 |
| summarization-c40 | mean_tpot_ms | 0.021859 | 30.906685 | 30.899929 | 0.021859 |
| summarization-c80 | p99_tpot_ms | 0.002998 | 35.303812 | 35.302754 | 0.002998 |
| document-c80 | output_throughput | 0.003905 | 435.600159 | 435.617169 | 0.003905 |
| document-c80 | request_throughput | 0.003905 | 0.850782 | 0.850815 | 0.003905 |
| document-c80 | mean_ttft_ms | 0.003498 | 37776.320497 | 37774.998939 | 0.003498 |
| document-c80 | p99_ttft_ms | 0.006213 | 75382.484786 | 75377.800992 | 0.006213 |
| document-c80 | p99_tpot_ms | 0.012050 | 36.200206 | 36.195844 | 0.012050 |
| longcontext-c40 | output_throughput | 0.000053 | 416.126677 | 416.126897 | 0.000053 |
| longcontext-c40 | request_throughput | 0.000053 | 0.406374 | 0.406374 | 0.000053 |
| longcontext-c40 | mean_ttft_ms | 0.004606 | 81282.956280 | 81279.212523 | 0.004606 |
| longcontext-c40 | mean_tpot_ms | 0.001588 | 33.722957 | 33.722422 | 0.001588 |
| longcontext-c80 | output_throughput | 0.014810 | 416.492313 | 416.553994 | 0.014810 |
| longcontext-c80 | request_throughput | 0.014810 | 0.406731 | 0.406791 | 0.014810 |
| longcontext-c80 | mean_ttft_ms | 0.013331 | 81698.530212 | 81687.638921 | 0.013331 |
| longcontext-c80 | p99_ttft_ms | 0.015610 | 163002.507260 | 162977.062071 | 0.015610 |
| longcontext-c80 | mean_tpot_ms | 0.005083 | 33.704994 | 33.703281 | 0.005083 |
| longcontext-c80 | p99_tpot_ms | 0.020928 | 37.876580 | 37.868653 | 0.020928 |
| longcontext-c80 | p99_e2e_latency_ms | 0.014420 | 193753.945822 | 193726.005889 | 0.014420 |
| qa-c6 | output_throughput | 0.030525 | 226.404281 | 226.473391 | 0.030525 |
| qa-c6 | request_throughput | 0.030525 | 0.884392 | 0.884662 | 0.030525 |
| qa-c6 | mean_ttft_ms | 0.010478 | 38159.176564 | 38155.178102 | 0.010478 |
| qa-c6 | p99_ttft_ms | 0.036849 | 80200.005816 | 80170.452518 | 0.036849 |
| qa-c6 | mean_tpot_ms | 0.030814 | 24.839259 | 24.831605 | 0.030814 |
| qa-c6 | p99_tpot_ms | 0.339965 | 25.175420 | 25.089832 | 0.339965 |
| qa-c6 | p99_e2e_latency_ms | 0.031937 | 86397.464780 | 86369.872268 | 0.031937 |
| translation-c6 | mean_ttft_ms | 0.014017 | 79865.207939 | 79854.013100 | 0.014017 |
| translation-c6 | mean_tpot_ms | 0.037671 | 25.058824 | 25.049384 | 0.037671 |
| translation-c6 | p99_tpot_ms | 0.018004 | 25.546955 | 25.542355 | 0.018004 |
| summarization-c6 | output_throughput | 0.022103 | 203.552084 | 203.597074 | 0.022103 |
| summarization-c6 | request_throughput | 0.022103 | 0.795125 | 0.795301 | 0.022103 |
| summarization-c6 | mean_ttft_ms | 0.014336 | 43649.270714 | 43643.013138 | 0.014336 |
| summarization-c6 | p99_ttft_ms | 0.024651 | 91048.125535 | 91025.681365 | 0.024651 |
| summarization-c6 | mean_tpot_ms | 0.019880 | 26.127493 | 26.122299 | 0.019880 |
| summarization-c6 | p99_tpot_ms | 0.007160 | 27.695998 | 27.694015 | 0.007160 |
| summarization-c6 | p99_e2e_latency_ms | 0.021127 | 97290.133486 | 97269.579066 | 0.021127 |
| text-generation-c6 | output_throughput | 0.013661 | 229.071526 | 229.102820 | 0.013661 |
| text-generation-c6 | request_throughput | 0.013661 | 0.223703 | 0.223733 | 0.013661 |
| text-generation-c6 | mean_ttft_ms | 0.037264 | 156425.941749 | 156367.651577 | 0.037264 |
| text-generation-c6 | p99_ttft_ms | 0.014524 | 328786.884442 | 328739.132237 | 0.014524 |
| text-generation-c6 | mean_tpot_ms | 0.002154 | 24.856134 | 24.855599 | 0.002154 |
| text-generation-c6 | p99_tpot_ms | 0.001584 | 24.993650 | 24.993254 | 0.001584 |
| text-generation-c6 | p99_e2e_latency_ms | 0.013815 | 353703.448130 | 353654.582782 | 0.013815 |

## run-L20-20261211T042702Z-hlnauwm1 / t035-kernel / ab

- 优化内容 The conv-state ring shift (KERNEL_WIDTH-2 loads+stores) and the conv-window loads each re-read the same state lines; loading the state window once into registers/vectors per program and reusing it for both the conv accumulation and the shift eliminates redundant global traffic, cutting per-call time for the launch-bound packed-decode conv update (19.4% longcontext share) while preserving exact numerics.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.05%, worst 0.05% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t035-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | output_throughput | 0.010460 | 226.419222 | 226.442906 | 0.010460 |
| qa-c6 | request_throughput | 0.010460 | 0.884450 | 0.884543 | 0.010460 |
| qa-c6 | mean_ttft_ms | 0.002432 | 38153.618060 | 38152.690289 | 0.002432 |
| qa-c6 | p99_ttft_ms | 0.011055 | 80193.698965 | 80184.833337 | 0.011055 |
| qa-c6 | p99_e2e_latency_ms | 0.010998 | 86391.528601 | 86382.027205 | 0.010998 |
| text-generation-c80 | output_throughput | 0.003574 | 589.013563 | 589.034616 | 0.003574 |
| text-generation-c80 | request_throughput | 0.003574 | 0.575209 | 0.575229 | 0.003574 |
| text-generation-c80 | mean_tpot_ms | 0.001269 | 26.966045 | 26.965702 | 0.001269 |
| text-generation-c80 | p99_e2e_latency_ms | 0.008560 | 135633.767512 | 135622.157561 | 0.008560 |
| document-c40 | output_throughput | 0.043576 | 435.546650 | 435.736446 | 0.043576 |
| document-c40 | request_throughput | 0.043576 | 0.850677 | 0.851048 | 0.043576 |
| document-c40 | mean_ttft_ms | 0.060890 | 37875.469842 | 37852.407518 | 0.060890 |
| document-c40 | p99_ttft_ms | 0.057963 | 75502.103783 | 75458.340632 | 0.057963 |
| document-c40 | mean_tpot_ms | 0.019056 | 32.057939 | 32.051830 | 0.019056 |
| document-c40 | p99_tpot_ms | 0.032749 | 36.191481 | 36.179628 | 0.032749 |
| document-c40 | p99_e2e_latency_ms | 0.100667 | 90530.332897 | 90439.198980 | 0.100667 |
| text-generation-c6 | output_throughput | 0.054571 | 229.086198 | 229.211213 | 0.054571 |
| text-generation-c6 | request_throughput | 0.054571 | 0.223717 | 0.223839 | 0.054571 |
| text-generation-c6 | mean_ttft_ms | 0.049676 | 156397.431270 | 156319.739836 | 0.049676 |
| text-generation-c6 | p99_ttft_ms | 0.059627 | 328767.812312 | 328571.776381 | 0.059627 |
| text-generation-c6 | p99_tpot_ms | 0.046984 | 24.987007 | 24.975267 | 0.046984 |
| text-generation-c6 | p99_e2e_latency_ms | 0.052936 | 353680.552760 | 353493.329473 | 0.052936 |

## run-L20-20261211T042702Z-hlnauwm1 / t037-kernel / ab

- 优化内容 For the decode/hot path with BLOCK_N=4096 and ROWS_PER_BLOCK=1, the per-program weight and bias loads are re-issued as scalar fp32 sees a broadcast along a trivial 1-row axis; loading w/b as 2D [1, BLOCK_N] tiles aligned to the column tile and hoisting them before the reduction keeps them resident and removes the extra per-row broadcast instruction, reducing per-program memory/issue cost on the top-share kernel.
- 阶段通过 False。候选状态 rejected。text-generation-c6/output_throughput: gain 0.01%, worst 0.01% (required 2.00%)
- [原始测量](../runs/run-L20-20261211T042702Z-hlnauwm1/trials/t037-kernel/ab/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| qa-c6 | p99_tpot_ms | 0.167050 | 25.089477 | 25.047565 | 0.167050 |
| text-generation-c80 | mean_ttft_ms | 0.015990 | 53937.961947 | 53929.337223 | 0.015990 |
| qa-c40 | output_throughput | 0.021182 | 568.239928 | 568.360295 | 0.021182 |
| qa-c40 | request_throughput | 0.021182 | 2.219687 | 2.220157 | 0.021182 |
| qa-c40 | mean_ttft_ms | 0.029476 | 12571.547644 | 12567.842076 | 0.029476 |
| qa-c40 | mean_tpot_ms | 0.034986 | 27.409419 | 27.399829 | 0.034986 |
| qa-c40 | p99_tpot_ms | 0.028076 | 27.922381 | 27.914541 | 0.028076 |
| qa-c40 | p99_e2e_latency_ms | 0.027564 | 32170.613835 | 32161.746483 | 0.027564 |
| longcontext-c80 | mean_tpot_ms | 0.010134 | 33.702299 | 33.698883 | 0.010134 |
| longcontext-c80 | p99_tpot_ms | 0.022684 | 37.868019 | 37.859429 | 0.022684 |
| longcontext-c80 | p99_e2e_latency_ms | 0.051708 | 193823.640525 | 193723.417882 | 0.051708 |
| longcontext-c40 | p99_e2e_latency_ms | 0.049646 | 193151.551018 | 193055.658268 | 0.049646 |
| longcontext-c6 | output_throughput | 0.106678 | 196.830544 | 197.040519 | 0.106678 |
| longcontext-c6 | request_throughput | 0.106678 | 0.192217 | 0.192422 | 0.106678 |
| longcontext-c6 | mean_ttft_ms | 0.112419 | 184701.701295 | 184494.061320 | 0.112419 |
| longcontext-c6 | p99_ttft_ms | 0.115053 | 386262.992313 | 385818.587055 | 0.115053 |
| longcontext-c6 | p99_e2e_latency_ms | 0.107867 | 411606.796170 | 411162.810273 | 0.107867 |
| document-c80 | p99_e2e_latency_ms | 0.035175 | 90369.416295 | 90337.629011 | 0.035175 |
| document-c40 | p99_ttft_ms | 0.017856 | 75491.410695 | 75477.931274 | 0.017856 |
| document-c6 | mean_tpot_ms | 0.052241 | 26.599580 | 26.585685 | 0.052241 |
| document-c6 | p99_tpot_ms | 0.003166 | 28.022502 | 28.021615 | 0.003166 |
| summarization-c80 | output_throughput | 0.099620 | 446.365897 | 446.810566 | 0.099620 |
| summarization-c80 | request_throughput | 0.099620 | 1.743617 | 1.745354 | 0.099620 |
| summarization-c80 | mean_ttft_ms | 0.114417 | 17573.713974 | 17553.606698 | 0.114417 |
| summarization-c80 | p99_ttft_ms | 0.132982 | 34858.744044 | 34812.388236 | 0.132982 |
| summarization-c80 | mean_tpot_ms | 0.043239 | 30.919021 | 30.905652 | 0.043239 |
| summarization-c80 | p99_tpot_ms | 0.114690 | 35.316697 | 35.276192 | 0.114690 |
| summarization-c80 | p99_e2e_latency_ms | 0.107407 | 42595.540211 | 42549.789432 | 0.107407 |
| summarization-c40 | output_throughput | 0.000484 | 446.775525 | 446.777688 | 0.000484 |
| summarization-c40 | request_throughput | 0.000484 | 1.745217 | 1.745225 | 0.000484 |
| summarization-c40 | mean_tpot_ms | 0.029565 | 30.922714 | 30.913571 | 0.029565 |
| summarization-c40 | p99_tpot_ms | 0.076693 | 35.325602 | 35.298510 | 0.076693 |
| summarization-c6 | output_throughput | 0.090127 | 203.517371 | 203.700796 | 0.090127 |
| summarization-c6 | request_throughput | 0.090127 | 0.794990 | 0.795706 | 0.090127 |
| summarization-c6 | mean_ttft_ms | 0.211995 | 43685.532225 | 43592.921285 | 0.211995 |
| summarization-c6 | p99_ttft_ms | 0.099888 | 91064.712493 | 90973.749891 | 0.099888 |
| summarization-c6 | mean_tpot_ms | 0.027406 | 26.132624 | 26.125463 | 0.027406 |
| summarization-c6 | p99_tpot_ms | 0.001228 | 27.689280 | 27.688940 | 0.001228 |
| summarization-c6 | p99_e2e_latency_ms | 0.092317 | 97308.324592 | 97218.492618 | 0.092317 |
| translation-c80 | output_throughput | 0.017427 | 548.341984 | 548.437545 | 0.017427 |
| translation-c80 | request_throughput | 0.017427 | 1.070980 | 1.071167 | 0.017427 |
| translation-c80 | mean_ttft_ms | 0.014144 | 28276.156860 | 28272.157513 | 0.014144 |
| translation-c80 | p99_ttft_ms | 0.001931 | 56621.412793 | 56620.319650 | 0.001931 |
| translation-c80 | mean_tpot_ms | 0.004841 | 28.042518 | 28.041161 | 0.004841 |
| translation-c80 | p99_tpot_ms | 0.001963 | 28.901895 | 28.901328 | 0.001963 |
| translation-c80 | p99_e2e_latency_ms | 0.017726 | 70628.419766 | 70615.900453 | 0.017726 |
| translation-c40 | p99_ttft_ms | 0.199684 | 56137.976244 | 56025.877710 | 0.199684 |
| translation-c40 | mean_tpot_ms | 0.003186 | 27.656277 | 27.655395 | 0.003186 |
| text-generation-c40 | output_throughput | 0.013237 | 589.744146 | 589.822209 | 0.013237 |
| text-generation-c40 | request_throughput | 0.013237 | 0.575922 | 0.575998 | 0.013237 |
| text-generation-c40 | mean_tpot_ms | 0.011628 | 26.919824 | 26.916694 | 0.011628 |
| text-generation-c6 | output_throughput | 0.012536 | 229.119956 | 229.148679 | 0.012536 |
| text-generation-c6 | request_throughput | 0.012536 | 0.223750 | 0.223778 | 0.012536 |
| text-generation-c6 | mean_ttft_ms | 0.017406 | 156368.999123 | 156341.781520 | 0.017406 |
| text-generation-c6 | p99_ttft_ms | 0.013900 | 328714.527715 | 328668.836519 | 0.013900 |
| text-generation-c6 | mean_tpot_ms | 0.020352 | 24.855922 | 24.850864 | 0.020352 |
| text-generation-c6 | p99_tpot_ms | 0.011004 | 24.987422 | 24.984673 | 0.011004 |
| text-generation-c6 | p99_e2e_latency_ms | 0.012663 | 353627.812263 | 353583.032727 | 0.012663 |

## run-L20-20261214T041752Z-259j9062 / t001-kernel / kernel

- 优化内容 The dominant 92.45% gemm.linear@1 path is F.linear(x, weight, bias) in engine/kernels/reference/ops.py; routing it through a custom autograd-free function named after the required marker with a torch.mm fast path for 2D BF16 inputs preserves numerics while enabling the trace to attribute the launch to this unit (weighted shapes unchanged).
- 阶段通过 False。候选状态 rejected。small_with_bias: kernel regression -9.42% weighted operator latency gain -0.74% < 3.00%
- [原始测量](../runs/run-L20-20261214T041752Z-259j9062/trials/t001-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| decode_mlp_down | 算子延迟 µs | 0.027851 | 76.602001 | 76.580666 | -0.064604 |
| prefill_mlp_up | 算子延迟 µs | 0.979884 | 135.593998 | 134.265333 | 0.693386 |

## run-L20-20261214T144235Z-obvx5kij / t002-kernel / kernel

- 优化内容 The decode GEMMs are dominated by a 16x16_128x2 CUTLASS wmma kernel; forcing F.linear through a Triton matmul kernel named with the trace marker for 2D BF16 decode-sized inputs (M<=32) preserves BF16 numerics via fp32 accumulation and can be tuned to beat the alignment-limited cuBLAS heuristic on small M, while routing all other shapes to the original F.linear fallback.
- 阶段通过 False。候选状态 rejected。decode_attention: kernel regression -26.70% decode_mlp_down: kernel regression -11.01% small_with_bias: kernel regression -45.54%
- [原始测量](../runs/run-L20-20261214T144235Z-obvx5kij/trials/t002-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| decode_mlp_up | 算子延迟 µs | 2.371260 | 56.341333 | 55.005333 | 2.278209 |
| prefill_mlp_up | 算子延迟 µs | 3.077502 | 134.524666 | 130.384666 | 2.499801 |

## run-L20-20261215T061141Z-6u5b5g_d / t001-kernel / kernel

- 优化内容 Forcing 2D BF16 decode-sized linear layers through cuBLASLt with a transposed weight layout (weight.t() view, no copy) can select a better-suited GEMM kernel than the default F.linear heuristic for small M, without changing numerics; other shapes fall back.
- 阶段通过 False。候选状态 rejected。weighted operator latency gain -0.05% < 3.00%
- [原始测量](../runs/run-L20-20261215T061141Z-6u5b5g_d/trials/t001-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| decode_mlp_up | 算子延迟 µs | 0.230624 | 56.946666 | 56.815334 | -1.488976 |
| decode_mlp_down | 算子延迟 µs | 0.203821 | 76.538667 | 76.382666 | -0.344609 |
| prefill_mlp_up | 算子延迟 µs | 0.061484 | 134.447331 | 134.364667 | 0.036653 |

## run-L20-20261215T061141Z-6u5b5g_d / t003-kernel / kernel

- 优化内容 For decode-sized BF16 2D projections (rows<=32) the default F.linear dispatches to the small-M cuBLAS heuristic; pre-transposing the weight once and reusing the transposed matrix so torch.matmul sees a K-major (row-major-contiguous B) layout lets cublas pick a better-suited GEMM kernel for small M without per-call transpose cost, improving decode_mlp_up/down/attention while leaving small_with_bias and prefill to the original F.linear path.
- 阶段通过 False。候选状态 rejected。decode_attention: kernel regression -1053.89% decode_mlp_up: kernel regression -1442.70% decode_mlp_down: kernel regression -1068.23%
- [原始测量](../runs/run-L20-20261215T061141Z-6u5b5g_d/trials/t003-kernel/kernel/comparison.json)

| 场景或形状 | 指标 | 收益 % | A | B | 最差配对 % |
|---|---|---:|---:|---:|---:|
| small_with_bias | 算子延迟 µs | 4.226183 | 15.869333 | 15.198666 | 3.919122 |
