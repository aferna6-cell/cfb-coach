"""CFB 27 hierarchical Bayesian play-calling engine (Phase 2, t574u).

Shadow-first: nothing in this package changes a live call unless the session was started with
`--bayes-policy cpu-lab` (CPU games) or `--bayes-policy human-compete` (human games).
Pure standard library, like the rest of the core coach.

Modules
  kb          the 267 ebook setups from the committed JSON books (never the PDF)
  outcomes    outcome buckets, success rule, provisional expected points
  context     situation keys (down/distance band, field zone, late-game state)
  hier        empirical-Bayes shrinkage primitives (method of moments, Dirichlet EB)
  data        read-only snap loader + split-session game reconciliation
  engine      HierarchicalBayesEngine: fit / update / predict / rank
  controls    benchmark predictors (global, down-distance, raw mean, EB M4, L2 logistic, live coach)
  policy      CpuLabPolicy (top-two Thompson) and HumanCompetePolicy (mixed strategy, adaptation detector)
  experiments CPU experiment queue with progress and stopping rules
  telemetry   additive decision table: recommended vs executed, candidates, propensities, outcomes
  shadow      BayesSidecar: runs next to the live coach; never fatal; only overrides in an active mode
  validate    chronological game-level backtest + off-policy diagnostics (python3 -m cfb_coach.cfb_bayes.validate)
"""
ENGINE_VERSION = "cfb_bayes-2.0.0"
