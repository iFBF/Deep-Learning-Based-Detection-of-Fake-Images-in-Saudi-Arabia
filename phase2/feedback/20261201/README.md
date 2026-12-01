# Our Phase 2 feedback corrections - 1 December 2026

We completed a signed human mask review, measured a second inference backend and added explicitly dated Phase 2 engineering criteria after the original evaluation. Our instructor's earlier assessment was43/45; reassessment is pending.

## Human annotation review

One team member personally inspected30 training image/mask/overlay cases from30 distinct families:28 with no problem found,0 confirmed problems and2 uncertain boundaries. The private source retains the typed-name attestation, case notes and pixel hashes. This retrospective audit changed no mask or original test result. Public files retain aggregate counts only.

## Paired CPU inference backends

Same126 validation images/21 families,252 timed requests/backend,10 warmups/fresh process,two counterbalanced repeats. Intel Xeon2.20GHz,four logical CPUs,FP32,batch/concurrency1,two model/preprocessing threads,one OpenVINO stream. C224/D,S640. C0.5,D>0.35/NMS0.45/max50,S0.5/no morphology,review area0.005. Timer includes real HTTP and client JSON parsing and excludes startup/compilation, warmups and source disk/GT reads. RSS samples the separate server every50ms.

| Backend | p50 ms | p95 ms | p99 ms | img/s | Peak server MiB |
|---|---:|---:|---:|---:|---:|
| ONNX Runtime1.31.1 |986.54|1031.15|1046.77|1.009|1438.29|
| OpenVINO2026.4.1 |930.94|976.31|991.71|1.070|1748.84|

OpenVINO reduces p95 by5.32% and uses21.59% more sampled peak RSS. All five predeclared output-agreement gates pass on the first repeat's126 cases. Labels/decisions/matched boxes agree100%; mask pixels99.999989%,four differences of36,679,680. The original service remains ORT. Historical963.71ms ORT p95 is a separate run. These are validation implementation/latency checks, not a correctness or production-load claim.

## Criteria added after original Phase 2 evaluation

We set these provisional engineering targets on1 December2026 following feedback. They were not pre-registered and did not drive original model/threshold selection.

| Criterion | Target | Measured | Verdict |
|---|---:|---:|---|
| Original detector recall, matchIoU0.50 |>=80%|50.53% (48/95)|FAIL|
| Pooled foreground Dice |>=90%|97.01%|PASS|
| Original ORT HTTP p95 |<=1000ms|1031.15ms|FAIL|

Detection/Dice reuse the closed114-image/19-family test at local640, detector>0.35/NMS0.45 and mask0.5/no morphology. Latency uses the new paired validation run. OpenVINO separately meets the latency goal at976.31ms but does not replace the original service in this criterion. Our original Phase1 targets and NO-GO for automatic authenticity decisions remain.

## Validation development comparison

We compared fixed detector boxes with one union box from predicted mask foreground and the existing area0.005 gate. Val126,105 edited/21 pristine,local640,matchIoU0.50,D>0.35/NMS0.45,S0.5/no morphology. DetectorTP/FP/FN=55/8/50,P/R/F1=87.30/52.38/65.48%. Gated union=85/10/20,89.47/80.95/85.00%. This raises validation recall28.57pp with two extra FP. No new test evaluation, threshold fitting or release change occurred.

Our QC cohort has132 complete CSI families after336 rejected pairs, with19 test families. Scores are not directly comparable with full published CSI benchmarks. V3.1 remains a development extension outside the graded M4/M5/M8 evidence. **Our project held out DFGAN from GALIP training/validation; broader generator coverage still requires a fresh frozen-policy evaluation.** External pretraining overlap remains unknown.

Verify these aggregate records with `python phase2/feedback/20261201/verify_feedback_summary.py`. Raw images, masks, weights, personal signatures, student IDs and private per-image timing/prediction caches are excluded. The source submission retains the exact feedback notebook and source/protocol hashes. These public checks do not independently recompute latency percentiles from private timings.
