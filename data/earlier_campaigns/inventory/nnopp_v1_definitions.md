# NNoPP (ApPLIED '25) definitions, read from the published PDF

Source: the published paper (<author> & Ahmad, "Invited Paper: Rethinking Benchmarks for Parallel Machine Learning Techniques", ApPLIED '25, DOI 10.1145/3743642.3743649).

Seven criteria, grouped in Fig. 1: quantitative (performance, scalability), qualitative (portability, complexity, sustainability), scope-related (novelty, usefulness). Each maps to a 1-to-5 score.

| Criterion | Section | v1 operationalization |
|---|---|---|
| Novelty | 4.1 | five yes/no expert questions (algorithmic, paradigm shift, design, field impact, unmet needs) |
| Portability | 4.2 | Portability_index = PlatformCoverage + PerformanceConsistency (eq. 5, written as a sum but called a weighted average; Fig. 2 divides by 2 then scales by 5). SupportScore(j,p) is ALREADY graded: 1.0 native, 0.5 partial (extensive config/custom compile/code changes), 0.0 none. Coverage = mean SupportScore over a versioned platform set (eq. 2). VR = 1 - avg/best performance over functioning platforms (eq. 3); Consistency = 1 - VR (eq. 4). |
| Performance | 4.3 | speedup S = T_baseline / T_solution; strong-scaling E = T1/(p*Tp) (eq. 6); mapped to 1-5. Baseline may be sequential. No statement of WHICH time (timing boundary) is measured. |
| Scalability | 4.4 | ScaleLevels e.g. {1,2,4,8,16,32}; E_strong at each level; ET_slope = linear-regression slope of efficiency vs scale level; Scalability_index = w_range*ScaleCoverage + w_trend*EfficiencyTrend (eq. 7). |
| Complexity | 4.5 | rubric 0-5: C_algo (0-1), C_impl (code intrusiveness 1 + dependency burden 1), C_oper (configuration overhead 1 + debuggability 1). Higher = simpler. |
| Usefulness | 4.6 | five yes/no questions: breadth, generalizability, real-world relevance, ease of adoption, community impact. |
| Sustainability | 4.7 | RUE_compute = achieved/peak TFLOPs in a mandated partition (eq. 8); RUE_memory = peak mem / partition mem (eq. 9); PPSE_P = S_P / PIR_P, PIR_P = Power_P/Power_1 (eq. 10-12); MBEPR_P = MBW ratio / PIR (eq. 12-13). |

Case study (Sec. 5): DDP via accelerate, distilbert-base-uncased, 1/2/4 NVIDIA T4. Table 1: times 94.74/45.91/24.93 s; power 64.99/131.63/264.01 W. Table 2: speedup 2.06x/3.60x, E 103%/95%, MBEPR 0.5/0.25, PPSE 1.02/0.91. Qualitative: Complexity 5.0, Portability 3.33, Novelty 1.0, Usefulness 5.0.

Future directions (Sec. 6.1) explicitly call for: cost efficiency metrics (cost-performance, cloud run costs), deployment-ease proxies ("time to deploy on new platform", configuration-complexity rubric), energy-to-solution.

## Gaps in v1 that the two later studies speak to

1. Performance/Scalability never say which interval is timed. The CPU study shows the boundary (resident batches vs complete session) can reverse rankings.
2. Performance assumes the measured run is valid. Neither correctness of outputs nor validity of the execution state (worker preparation, transport actually used, rank semantics) is a precondition. BenchGuard shows silent fallbacks and rank-unit changes; the CPU study shows unprepared replacement workers with correct predictions.
3. Portability SupportScore is graded (1/0.5/0) but by deployment effort; it has no state for "ran, but on a fallback path" or "ran, but only after a site-specific change", and does not say how the state is established (claimed vs observed).
4. Usefulness and Sec. 6.1 cost-efficiency are not tied to the cost of obtaining the benchmark result itself (profiling/calibration cost, reuse horizon).
5. Sustainability's PPSE needs power at two scales; RUE needs a mandated partition.

NOTE: v1 eq. 2 already uses a graded 1.0/0.5/0.0 SupportScore (Fig. 2 illustration uses check/cross only).
