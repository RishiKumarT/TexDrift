# P4 technical plan

Use the existing 117 stable, versioned development observations. Retain separate encoder, YOLO deployment and released-label reference evidence. Verify the stored centroid, class-count totals and confidence histogram against those events. Fit robust centers and scales only from reference observations. Clip normalized inputs and keep unscaled departures for explanation. Use explicit minimum scales for constant signals.

Monitor embedding distance and luminance as input channels, predicted-positive frequency and class/confidence distribution distances as output channels, and missed-box fraction as the delayed-label channel. Show contrast, RGB, detection counts, confidence, TP/FP/FN, precision, recall and latency as diagnostics. The class and confidence channels need enough retained boxes. Missing observations never enter River as zero. No embedding PCA is needed for this scope.

Use genuine River ADWIN and two-sided Page-Hinkley on identical eligible scalar inputs, with one-sided interpretations for performance loss and distances. Read flags and ADWIN statistics immediately after update and let River perform its native reset on the next update. Compare two fixed profiles on genuine stable and brightness traces generated separately on calibration capture groups. Choose one operational algorithm/profile by fewest stable confirmations, then brightness detection and delay, with fixed tie-breaking. Use a separate group-disjoint development subset for all six checks. These are small controlled experiments with correlated observations and reused images across scenarios.

A confirmed family episode requires a recent algorithm flag and a same-direction departure above a practical reference floor on at least two of three checks on the same channel. Coalesce correlated channels by family, and require three supported in-band checks to resolve. Severity uses the peak raw departure relative to its floor and persistence, with no failure probability. Performance episodes additionally require adequate released-count support and lower aggregate recall. Raw alerts and operational episodes remain separate.

Store immutable analysis config/reference identity and rebuild deterministically from committed observations whenever the frontier advances, using per-session PostgreSQL locking and version-specific channels. Use chronological release ordering and eligibility at each processed sequence. The detector has no scenario configuration input. The evaluator alone joins predefined onset after scoring.

Acceptance requires numeric correctness tests, independent reference checks, calibration/assessment on actual development traces, a genuine persisted live-session analysis, deprecation-free handling of missing evidence, a working dashboard and all regressions. Keep final cohorts sealed and leave adaptation out of scope.

Sources: [River ADWIN](https://riverml.xyz/0.22.0/api/drift/ADWIN/) and [River Page-Hinkley](https://riverml.xyz/latest/api/drift/PageHinkley/).

