# Deep-Flow HR Zero-shot Transfer — Development Plan

**Status:** Design / implementation plan  
**Target branch:** \`feat/hr-zero-shot-inference\`  
**Base branch:** \`main\`  
**Base commit:** \`9f4b16c2ce486c80fcaa16ee5d387d507eb8dedb\`  
**Upstream:** \`AntonioAlgaida/FlowMatchingTrajectoryAnomaly\`  
**Working fork:** \`Claude-Samson/FlowMatchingTrajectoryAnomaly\`

---

## 1. Objective

Build an HR-data inference adapter for the existing pretrained Deep-Flow model and evaluate whether the behavior distribution learned from Waymo Open Motion Dataset (WOMD) assigns sensible conditional likelihood to real human-driving trajectories collected by HR.

The first objective is **zero-shot cross-dataset evaluation**, not model redevelopment.

The intended experiment is:

\[
\text{Frozen Deep-Flow}_{\text{Waymo}}
\quad+\quad
\text{HR scene context}
\quad+\quad
\text{HR Human-GT trajectory}
\longrightarrow
\log p_{\text{Waymo}}(\tau_{\text{HR}}\mid S_{\text{HR}},g)
\]

The experiment asks whether a behavior-density model learned on WOMD can explain human driving behavior in HR scenarios without retraining or fine-tuning.

A successful result would provide evidence of cross-dataset behavioral-distribution transfer. It would **not**, by itself, prove that the model is a safety oracle, a normative driving model, or an independent ground-truth evaluator of an E2E planner.

### 1.1 Primary research question

> Does the frozen Waymo-trained conditional flow assign a stable and interpretable likelihood distribution to HR human-driving trajectories under a semantically and numerically compatible scene representation?

### 1.2 Secondary questions

1. Which HR scene categories are covered by the pretrained Waymo behavior distribution?
2. Which low-likelihood samples are caused by actual behavioral novelty, and which are caused by domain shift or adapter mismatch?
3. After Human-GT transfer is established, how do HR E2E planner outputs distribute under the same frozen model and equivalent task conditioning?
4. Does the likelihood signal add useful offline discovery information beyond existing physical KPIs and deterministic safety operators?

### 1.3 Explicit non-goals

This branch must not:

- Retrain Deep-Flow on HR data.
- Fine-tune any pretrained parameter.
- Recompute PCA on HR data for the primary zero-shot experiment.
- Replace the pretrained checkpoint with an HR checkpoint.
- Change the SceneEncoder, FlowHead, latent dimension, or ODE formulation.
- Treat low likelihood as equivalent to unsafe, incorrect, or incompetent.
- Introduce Deep-Flow as an online safety gate or as a replacement for DA-ACS / deterministic safety operators.
- Upload HR raw data, processed trajectories, private map data, or proprietary KPI records to this public repository.

The first deliverable is an auditable, reproducible inference path. Model changes, adaptation training, and alternative latent representations are out of scope until the zero-shot experiment has been completed and reviewed.

---

## 2. Repository and artifact audit

The working fork's \`main\` branch is aligned with upstream commit:

- \`9f4b16c2ce486c80fcaa16ee5d387d507eb8dedb\`

The fork contains the model implementation and pretrained checkpoint files. The current tree does not contain the original PCA basis or the generated normalization-statistics file.

### 2.1 Existing model and inference assets

| Asset | Repository path | Current status | Use |
|---|---|---|---|
| DeepFlow wrapper | \`src/models/deep_flow.py\` | Present | Model composition |
| Scene encoder | \`src/models/encoder.py\` | Present | Agent / map / goal encoding |
| Flow head | \`src/models/flow_head.py\` | Present | 12D conditional vector field |
| Neural-network layers | \`src/models/layers.py\` | Present | MLP / residual / time embedding |
| ODE likelihood evaluator | \`src/engine/ode_solver.py\` | Present | Reverse integration and divergence |
| Evaluation entry point | \`scripts/run_evaluation.py\` | Present | Reference inference flow |
| Main configuration | \`configs/main_config.yaml\` | Present | Sampling and model configuration |
| Best checkpoint | \`checkpoints/best_model.pth\` | Present, 74,059,105 bytes | Primary frozen checkpoint |
| Latest checkpoint | \`checkpoints/latest.pth\` | Present, 74,050,377 bytes | Secondary checkpoint / comparison |
| Original Waymo parser | \`src/data_processing/parser.py\` | Present | Reference feature semantics |
| Original dataset loader | \`src/dataset/waymo_dataset.py\` | Present | Reference preprocessing |
| PCA generator | \`src/data_processing/compute_pca.py\` | Present | Explains PCA construction |
| Statistics generator | \`src/data_processing/compute_stats.py\` | Present | Explains generated statistics |

Checkpoint Git blob identifiers at the audited base commit:

- \`best_model.pth\`: \`4c42eaaad17073f226df28c0f6b709579863289d\`
- \`latest.pth\`: \`0113a5130483075f5847e762b40efabe2729318a\`

The checkpoint files are present, but the checkpoint payload has not yet been loaded in this planning-only change. P0 must verify the checkpoint dictionary keys, tensor shapes, and strict state-dict compatibility against the checked-in model implementation.

### 2.2 Missing preprocessing artifacts — P0 blocker

The current repository tree does **not** contain:

- \`pca_basis.json\`
- \`stats.json\`

The current \`.gitignore\` ignores data artifacts. The apparent exception lines for these JSON files are commented out and therefore do not unignore them.

The original \`WaymoDataset\` constructor unconditionally opens both files. The \`stats\` object is passed to the worker but the active normalization path uses fixed physical scales; the Z-score normalization helper is commented out. Therefore:

- A custom HR inference adapter should not require HR-generated \`stats.json\`.
- The original Waymo statistics must not be silently replaced by HR statistics.
- The original Waymo PCA basis is essential and must be recovered from the exact training run or original artifact archive.
- If the original PCA basis cannot be recovered, the strict zero-shot experiment is blocked. Recomputing PCA from HR data would change the latent coordinate system and would no longer be inference with the original pretrained model.

Required PCA artifact fields, as written by \`compute_pca.py\`:

| Field | Expected shape | Meaning |
|---|---:|---|
| \`components\` | [12, 160] | PCA projection basis |
| \`mean\` | [160] | Training-set PCA mean |
| \`stds\` | [12] | PCA coefficient standard deviations; loaded by the dataset but not applied in the active projection |
| \`explained_variance\` | [12] | Explained-variance ratios |
| \`scale_pos\` | scalar | Expected position scale, 50.0 |

The PCA script has stale comments referring to six components, while the actual configured and implemented latent dimension is 12. The executable code and checkpoint compatibility must be treated as authoritative; the comments must not be used to infer a 6D model.

### 2.3 Source-code inconsistencies to preserve and verify

The source contains several inconsistencies that must be recorded rather than silently “cleaned up” during adapter development:

1. \`DeepFlow.forward\` has a stale docstring referring to a 6D latent input, while \`FlowHead\`, \`FlowEvaluator\`, the PCA script, and the main configuration use 12 dimensions.
2. \`main_config.yaml\` declares \`head_hidden_dim: 1024\`, while \`FlowHead\` hardcodes a hidden dimension of 512. The checkpoint's strict load against the actual class is the compatibility test.
3. \`waymo_dataset.py\` describes the target projection as whitened PCA, but the active code does not divide by \`pca_stds\`. The active computation is centered PCA projection without whitening.
4. \`stats.json\` is loaded by the original dataset class even though its Z-score normalization code is commented out.
5. The evaluation script uses 20 Euler steps. The Jacobian trace is computed explicitly over the 12 latent dimensions, but the ODE integral is numerically approximated. The resulting likelihood must not be described as a mathematically exact numerical integral.

No adapter implementation may alter these semantics without a separate, explicitly versioned experiment.

---

## 3. Frozen model contract

### 3.1 Architecture

The implemented model is:

\[
S \xrightarrow{\text{SceneEncoder}} (h_S,h_g)
\]

\[
(z_t,t,h_S,h_g)\xrightarrow{\text{FlowHead}}v_\theta(z_t,t,S,g)
\]

The model has:

- Agent local encoder: 11 history steps × 10 features, projected to 256 dimensions.
- Map local encoder: 7 features per point, pointwise embedding and max pooling.
- Goal encoder: 2D goal position + 20 × 2D goal-lane polyline, projected to 256 dimensions.
- Global Transformer: 4 layers, 8 attention heads, 256-dimensional model representation.
- Ego-centric cross-attention: ego token queries the fused scene.
- Flow head: 12D latent input, 64D time embedding, 256D scene context, 256D goal embedding; 512 hidden width in the implementation.

The model is a conditional density estimator in the PCA trajectory space. It is not an autoregressive trajectory predictor that must be rolled forward frame by frame.

### 3.2 Required batch dictionary

The evaluator consumes a dictionary with the following fields:

| Key | Shape | Type / semantics |
|---|---|---|
| \`agent_context\` | [B, 32, 11, 10] | Normalized agent history |
| \`agent_mask\` | [B, 32, 11] | Boolean validity mask |
| \`map_context\` | [B, 256, 20, 7] | Normalized vector map |
| \`map_mask\` | [B, 256] | Boolean polyline validity mask |
| \`goal_pos\` | [B, 2] | Normalized goal position |
| \`goal_lane\` | [B, 20, 2] | Normalized goal-lane polyline |
| \`target_action\` | [B, 12] | PCA coefficients of the trajectory being scored |

\`scenario_id\` may be carried as metadata for result association; it is not consumed by the neural network.

### 3.3 Agent feature contract

The 10 channels, in order, are:

1. Local x position.
2. Local y position.
3. Local x velocity.
4. Local y velocity.
5. Relative yaw.
6. Length.
7. Width.
8. Vehicle one-hot.
9. Pedestrian one-hot.
10. Cyclist one-hot.

The original loader uses fixed scales:

- Position x/y: divide by 50.0.
- Velocity vx/vy: divide by 20.0.
- Yaw: divide by \(\pi\).
- Length/width: divide by 5.0.
- Type indicators: unchanged.

The first agent is the ego vehicle. The original parser selects up to 32 agents, including ego, ordered by distance from the ego at the current anchor time. The history tensor contains 11 steps ending at the anchor.

The adapter must preserve the original feature order, scale, mask meaning, and ego-at-index-zero convention. It must not silently substitute zero-filled agent history when perception data is unavailable.

### 3.4 Map feature contract

The 7 channels, in order, are:

1. Local x.
2. Local y.
3. z.
4. Map feature type ID.
5. Red traffic-light indicator.
6. Yellow traffic-light indicator.
7. Green traffic-light indicator.

The original parser uses the following type families:

| Feature family | Original type encoding |
|---|---|
| Lane center | Waymo lane enum values, including 1–3 |
| Road line | Road-line enum value + 10 |
| Road edge | Road-edge enum value + 20 |
| Stop sign | 31 |
| Crosswalk | 41 |
| Speed bump | 51 |
| Driveway | 61 |

Map x/y/z are divided by 50.0; type and traffic-light channels are not scaled.

The original parser sorts map elements by the distance from the ego to the feature's first point, keeps up to 256 elements, and resamples each polyline to 20 points. The resampling is along the source polyline's cumulative geometric distance.

The HR adapter must define and test an explicit HR-to-Waymo semantic mapping. A lane boundary, lane centerline, road edge, stop line, and crosswalk must not be conflated merely because their geometry is available. If a Waymo feature class has no valid HR equivalent, it must be marked unavailable or handled by a documented mapping rule; inventing a type ID is prohibited.

Traffic-light channels must represent observed state only when HR provides a time-aligned signal state. Otherwise the adapter must record that signal context is unavailable; it must not infer a signal color from the ego trajectory.

### 3.5 Goal-conditioning contract

The original dataset loader derives:

- \`goal_pos\`: ego future endpoint at index 90, divided by 50.
- \`goal_lane\`: among map features with type ID 1–3, select the lane whose **first polyline point** is closest to the future endpoint; use its 20 XY points divided by 50.
- If no qualifying lane exists, the original code repeats the goal point 20 times as a fallback.

This is the training-time conditioning convention visible in the repository. It is not equivalent to a route planner's mission goal or route corridor.

Two protocols must be kept separate:

**Protocol H — Human-GT transfer reproduction**

For the first zero-shot transfer experiment, reproduce the original goal extraction exactly from the HR Human-GT future endpoint and HR map. This tests whether the frozen model can score HR human trajectories under the same target-derived goal convention used by the original data pipeline.

This protocol has a known limitation: the goal is derived from the trajectory being scored. It is a controlled cross-dataset reproduction protocol, not an independent route-compliance test.

**Protocol R — Externally conditioned paired evaluation**

For later Human-GT versus E2E comparisons, use an independently supplied route/mission goal for both trajectories in the same scene. This is the more meaningful paired comparison because both trajectories are conditioned on the same task.

However, the pretrained model was visibly trained with endpoint-derived goal extraction. Protocol R therefore introduces a conditioning-distribution change and must be reported separately. It cannot be silently mixed with Protocol H or used to claim validated route-conditioned likelihood until the compatibility is demonstrated.

The adapter must persist the goal source in every result row.

### 3.6 Target trajectory and PCA projection

The original target is the ego future trajectory:

\[
\tau = [x_1,y_1,\ldots,x_{80},y_{80}]\in\mathbb{R}^{160}
\]

The active preprocessing is:

\[
u=\operatorname{flatten}(\tau/50)
\]

\[
z=(u-\mu_{\mathrm{Waymo}})C_{\mathrm{Waymo}}^\top
\in\mathbb{R}^{12}
\]

where \(C_{\mathrm{Waymo}}\) is the original [12,160] PCA component matrix and \(\mu_{\mathrm{Waymo}}\) is the original [160] PCA mean.

The active code does **not** divide the coefficients by the stored PCA standard deviations. The adapter must reproduce this exactly for the primary zero-shot result.

The trajectory source is selected by the evaluation protocol:

- Protocol H: HR Actual Motion / Human-GT future trajectory.
- Protocol R Human-GT arm: HR Actual Motion / Human-GT future trajectory.
- Protocol R E2E arm: HR E2E planner output, resampled to the same future horizon.

The two arms of Protocol R must share the same scene context, anchor timestamp, map, agent history, goal source, checkpoint, PCA basis, and ODE settings.

---

## 4. HR data readiness and source mapping

### 4.1 Known HR sources

The current HR validation workflow has the following known sources:

- Dataset root: \`/data/datasets/AD_Datasets/HR\`
- Actual Motion: \`/hirain/localization/global_pose\`
- Shadow Plan: \`/hirain/planning/processed_trajectory\`

These sources are sufficient to identify the ego-motion and shadow-plan alignment path, but they do not by themselves establish that the complete Deep-Flow scene context is available.

Before adapter coding, audit the selected HR records for:

1. Time-aligned tracked agents with position, velocity, heading, object class, and dimensions.
2. A map representation with lane centerlines / boundaries and feature semantics.
3. A stable ego pose at each anchor.
4. Human-GT future motion for the full 8-second horizon.
5. Route or mission-goal information for Protocol R.
6. Traffic-light state, if available and required by the mapped feature set.

**Hard gate:** if the selected HR data only contains ego localization and planner output, it is insufficient to reproduce the pretrained model's full conditional input. Do not fabricate agent or map tensors to make the model run. Locate the perception tracking and map sources, or explicitly downgrade the experiment to a separately named incomplete-context ablation.

### 4.2 Data readiness matrix

| Required input | Candidate HR source | Readiness |
|---|---|---|
| Ego anchor pose | Actual Motion / global pose | Known source; timestamp and frame audit required |
| Human-GT future | Actual Motion sequence | Candidate source; 8-second coverage and continuity audit required |
| E2E future | Shadow Plan / processed trajectory | Known source; plan timestamp and horizon audit required |
| Agent history | Perception tracking output | Must be located and schema-audited |
| Static map | HR HD Map / lane graph | Must be located and semantically mapped |
| Traffic-light state | Perception / map signal stream | Optional only if represented; availability must be recorded |
| Route goal | Mission / route planner | Required for Protocol R; must be independent of target trajectory |
| Existing KPI | DA-ACS / KPI export | Result join only; not a substitute for raw model inputs |

### 4.3 Initial pilot dataset

The existing HR Golden Route material contains 62 records and 1,399 anchors. It is appropriate for:

- Adapter smoke tests.
- Temporal alignment checks.
- Tensor-shape and mask checks.
- Numerical inference stability.
- Initial likelihood-distribution visualization.

It is not sufficient by itself to establish broad cross-ODD generalization. The later evaluation must expand across independent routes, collection sessions, road types, speeds, traffic densities, and interaction categories.

### 4.4 Time alignment and resampling

The reference model expects 10 Hz data:

- 11 history steps, including the anchor.
- 80 future steps after the anchor.
- A fixed 8-second future trajectory.

The HR adapter must:

1. Establish a single anchor timestamp and a documented timestamp convention.
2. Resample all scene sources onto the same 10 Hz timeline.
3. Use interpolation only within valid, bounded gaps.
4. Unwrap yaw before interpolation and wrap the final relative yaw consistently.
5. Reject or flag samples that require long-gap interpolation or extrapolation.
6. Keep Human-GT future and E2E future on the same timestamp grid.
7. Preserve source timestamps and interpolation provenance in the result metadata.

Do not assume the HR source frequency equals 10 Hz. Measure it from timestamps and resample explicitly.

### 4.5 Coordinate frame

The original parser expresses all agent and map geometry in an ego-centric frame anchored at the current time. The HR adapter must:

- Use the ego pose at the anchor as the origin and heading reference.
- Apply the same rotation convention to agent positions, velocities, map points, and future ego positions.
- Express agent yaw relative to the anchor ego yaw.
- Keep the future trajectory in the same fixed anchor frame; do not re-center each future point on its own pose.
- Preserve the exact row-vector / matrix-transpose convention used by the original parser.

Implement unit tests for at least 0°, +90°, -90°, and angle-wrap boundary cases. Do not replace the reference transform with a “more standard” transform without proving numerical equivalence.

---

## 5. Proposed implementation architecture

The HR adapter should be independent of the Waymo parser and should produce the same batch dictionary consumed by the existing \`FlowEvaluator\`.

Suggested additions:

| Path | Responsibility |
|---|---|
| \`src/hr_adapter/__init__.py\` | HR adapter package |
| \`src/hr_adapter/schema.py\` | Typed raw-record and anchor contracts |
| \`src/hr_adapter/time_alignment.py\` | 10 Hz resampling and gap validation |
| \`src/hr_adapter/coordinate_frame.py\` | Ego-centric coordinate transforms |
| \`src/hr_adapter/agent_builder.py\` | Agent selection, ordering, features, masks |
| \`src/hr_adapter/map_builder.py\` | Map semantic mapping, polyline resampling, masks |
| \`src/hr_adapter/goal_builder.py\` | Protocol H and Protocol R goal construction |
| \`src/hr_adapter/pca_projection.py\` | Frozen Waymo PCA projection |
| \`src/hr_adapter/dataset.py\` | Deterministic HR anchor dataset |
| \`configs/hr_zero_shot.yaml\` | Paths and inference-only settings |
| \`scripts/run_hr_zero_shot.py\` | HR likelihood inference entry point |
| \`scripts/validate_hr_adapter.py\` | Contract and numerical validation |
| \`tests/hr_adapter/\` | Unit and integration tests |

This is a proposed layout, not a mandate to create all files in the documentation-only commit.

### 5.1 Adapter boundary

The adapter's output must satisfy the existing evaluator contract:

\[
\operatorname{HRAdapter}(record,anchor,protocol)
\rightarrow
\{agent\_context,agent\_mask,map\_context,map\_mask,
goal\_pos,goal\_lane,target\_action,metadata\}
\]

The adapter must not import or invoke the training pipeline. It may reuse pure model definitions and the existing \`FlowEvaluator\`.

### 5.2 Inference entry point

The HR inference script should:

1. Load the inference-only HR configuration.
2. Load the frozen checkpoint and verify its file hash.
3. Load the recovered Waymo PCA artifact and verify its hash and dimensions.
4. Instantiate \`DeepFlow\` with the original compatible model configuration.
5. Load \`checkpoint['model']\` using strict state-dict loading.
6. Set evaluation mode and disable parameter gradients.
7. Build deterministic HR batches.
8. Run \`FlowEvaluator.compute_log_likelihood\`.
9. Write a result table outside the repository by default.
10. Emit a machine-readable run manifest containing all artifact and preprocessing versions.

Do not call \`run_train.py\`, \`compute_pca.py\`, or \`compute_stats.py\` as part of the HR inference command.

### 5.3 Reproducibility manifest

Every run must record:

- Repository commit and branch.
- Checkpoint path, file size, and SHA-256.
- PCA basis path and SHA-256.
- Configuration file hash.
- Python, PyTorch, CUDA, and device versions.
- ODE integration method and number of steps.
- HR record IDs and anchor timestamp range.
- Adapter version / commit.
- Goal-conditioning protocol.
- Number of accepted and rejected anchors, with rejection reasons.
- Input completeness counts for agents, map, route, and signal state.

No private raw trajectory, personal identifier, or proprietary map data should be stored in the public repository.

---

## 6. Inference semantics and result schema

### 6.1 Likelihood calculation

The existing \`FlowEvaluator\`:

1. Encodes the scene and goal once.
2. Starts from the observed 12D PCA target at flow time \(t=1\).
3. Integrates the learned vector field backward to \(t=0\).
4. Computes the divergence by summing the 12 diagonal Jacobian terms.
5. Evaluates the standard-normal base density.
6. Combines the base density and accumulated divergence to obtain the log-likelihood.

The default evaluation script uses 20 Euler steps. The implementation computes the 12D Jacobian trace explicitly, but the ODE integration is still a finite-step numerical approximation.

For the first reproduction run, retain 20 steps. Then run a numerical sensitivity check at 40, 80, and, if practical, 160 steps on a fixed sample. Report both score differences and rank-order stability. Do not change the default silently.

### 6.2 Result schema

Each scored anchor should produce one row with at least:

| Field | Description |
|---|---|
| \`record_id\` | HR record identifier |
| \`anchor_id\` | Stable anchor key |
| \`anchor_timestamp\` | Anchor timestamp |
| \`target_kind\` | \`human_gt\` or \`e2e_plan\` |
| \`target_source\` | Actual Motion or planner source identifier |
| \`goal_protocol\` | \`protocol_h_gt_endpoint\` or \`protocol_r_external_route\` |
| \`log_likelihood\` | Frozen-model conditional log-likelihood |
| \`anomaly_score\` | \`-log_likelihood\`, for ranking only |
| \`agent_count\` | Number of valid agents including ego |
| \`map_element_count\` | Number of valid map elements |
| \`agent_context_valid\` | Input contract status |
| \`map_context_valid\` | Input contract status |
| \`future_valid\` | Full target horizon validity |
| \`pca_reconstruction_error\` | Optional diagnostic, not a replacement score |
| \`checkpoint_sha256\` | Frozen checkpoint identity |
| \`pca_basis_sha256\` | Frozen PCA artifact identity |
| \`ode_steps\` | Integration step count |
| \`adapter_version\` | Adapter commit or version |
| \`reject_reason\` | Explicit reason for rejected anchors, if any |

The result must retain raw log-likelihood. Do not normalize scores across different protocols or scene groups without a separately specified calibration procedure.

### 6.3 KPI integration

The KPI dataset is a **join target and analysis layer**, not the neural-network input.

The adapter must read raw synchronized scene and trajectory data, compute likelihood, and then associate the result with the KPI row using a stable key such as:

\[
(record\_id, anchor\_timestamp)
\]

The joined analysis can compare likelihood with TTC, dynamic safety distance, drivable-boundary intrusion, Corridor-RFS status, and other existing metrics.

Do not feed KPI scalars into the original Deep-Flow encoder; the pretrained model was not trained with that input contract.

---

## 7. Experimental protocol

### E0 — Original Waymo inference reproduction

**Purpose:** verify that the checked-in model, checkpoint, PCA artifact, and evaluator can run together before introducing HR data.

Tasks:

- Recover the exact original PCA basis.
- Strict-load \`best_model.pth\`.
- Reproduce a small deterministic Waymo validation subset with the original preprocessing.
- Compare scores with any retained reference outputs, if available.
- Verify finite outputs and repeatability.
- Run the 20/40/80-step numerical sensitivity check.

**Exit criteria:**

- No missing or unexpected state-dict keys.
- All required PCA dimensions match.
- All likelihoods are finite.
- Same input and same runtime produce repeatable scores within the documented numerical tolerance.
- Any score discrepancy against reference outputs is explained.

If the original PCA basis cannot be recovered, E0 and the strict zero-shot experiment remain blocked.

### E1 — HR data and adapter contract validation

**Purpose:** establish that HR can provide the full scene context expected by the pretrained model.

Tasks:

- Locate perception tracks and map data.
- Confirm the actual HR sampling frequency.
- Verify timestamp alignment and 10 Hz resampling.
- Verify ego-first agent ordering.
- Verify all feature dimensions and masks.
- Validate map semantic mapping and lane extraction.
- Validate the coordinate transform with synthetic unit tests.
- Audit the availability of a complete 8-second Human-GT future.

**Exit criteria:**

- Every required input has a traceable HR source.
- No fabricated agent or map data.
- Rejected samples have explicit reasons.
- Accepted samples satisfy all shape, finite-value, mask, and time-horizon checks.

### E2 — HR Human-GT zero-shot transfer (primary experiment)

**Purpose:** measure whether the frozen Waymo model covers HR human-driving behavior.

Use Protocol H first, reproducing the original endpoint-derived goal convention.

Report:

- Overall log-likelihood distribution.
- Median, 5th, 1st, and 0.1th percentiles where sample size supports them.
- Fraction of samples below predeclared reference quantiles.
- Per-route and per-record distributions.
- Per-scene-category distributions.
- Distribution stability across collection sessions.
- Rejection rate and reason distribution.
- Sensitivity to ODE step count.

Do not declare transfer successful merely because the mean likelihood is high. Evaluate the lower tail and scene-level consistency, and compare only scores generated in the same coordinate, PCA, and conditioning conventions.

**Exit criteria:**

- Stable inference on the accepted HR subset.
- No systematic adapter-induced invalidity.
- Results are interpretable by route and scene category.
- Domain-shift cases are distinguishable from data-contract failures.

### E3 — Paired HR Human-GT versus E2E analysis (secondary)

**Purpose:** inspect where E2E planner outputs sit relative to the frozen Waymo behavior distribution.

Only start after E2 has passed its data and inference gates.

For each paired anchor:

- Reuse exactly the same scene context.
- Reuse the same independent external route goal under Protocol R.
- Score Human-GT and E2E trajectories separately.
- Keep target source and goal source explicit.
- Compare paired likelihood differences and distributions.
- Stratify by maneuver and scene type.

Because the original model appears to have been trained with endpoint-derived goals, Protocol R is a conditioning shift. Its validity must be evaluated rather than assumed. Retain Protocol H as the historical preprocessing reproduction and report the two protocols separately.

Interpretation constraints:

- Lower E2E likelihood means less typical under the learned Waymo-conditioned distribution; it does not establish that the E2E trajectory is wrong.
- Higher Human-GT likelihood does not establish that Human-GT is safe or optimal.
- A valid E2E maneuver may be novel relative to Waymo data.
- A high-likelihood E2E trajectory may still violate physical safety constraints.

### E4 — Known-issue and KPI correlation (discovery analysis)

**Purpose:** test whether likelihood can help surface cases already identified by independent validation evidence.

Join the scores with existing HR issue/KPI labels only after inference. Evaluate whether low-likelihood cases are enriched for independently confirmed anomalies, and whether some low-likelihood cases are valid but novel human or E2E behaviors.

Use existing deterministic evidence as independent labels where appropriate. Do not use the same heuristic to both create the anomaly label and claim independent confirmation of the model.

Metrics may include:

- Precision@K for human-reviewed candidate discovery.
- Recall at a fixed review budget.
- Enrichment over random selection.
- Stratified results by issue type.
- Overlap and complementarity with deterministic KPI triggers.
- Human-review disposition: unsafe / rule violation / valid novelty / domain shift / data defect / inconclusive.

AUC may be reported only when an independently defined and sufficiently reliable label set exists. AUC against labels generated from the same simple heuristic used in the original repository is not evidence of general semantic-anomaly detection.

---

## 8. Sampling, leakage, and statistical analysis

HR anchors from the same record or adjacent timestamps are highly correlated. Randomly splitting anchors would overstate the effective sample size and risk temporal leakage.

Requirements:

1. Keep all anchors from a record in the same partition.
2. Prefer route/session-level separation for any held-out transfer claim.
3. Bootstrap confidence intervals by record or collection session, not by individual anchor.
4. Report both per-anchor and per-record aggregation.
5. Report coverage and rejection rates alongside likelihood.
6. Stratify by route, maneuver, speed band, traffic density, and interaction category where available.
7. Keep the initial 62-record / 1,399-anchor set as a pilot cohort, not as a complete ODD benchmark.
8. Do not tune a likelihood threshold on the same records used for final reporting.

The raw likelihood scale is model- and representation-dependent. Do not compare absolute log-likelihood values across different model versions, PCA bases, goal protocols, or feature-normalization conventions as if they were calibrated probabilities on a common scale.

---

## 9. Validation and test requirements

### 9.1 Unit tests

- Ego-centric transform at 0°, +90°, -90°, and wrap boundaries.
- Position and velocity rotation consistency.
- Yaw relative-angle wrap.
- Agent feature order and scaling.
- Ego-first ordering and deterministic nearest-agent selection.
- Agent truncation and mask semantics.
- Map semantic mapping.
- Polyline arc-length resampling.
- Map sorting and truncation.
- Traffic-light one-hot semantics.
- Goal position normalization.
- Goal-lane selection parity with original logic.
- PCA shape, mean subtraction, projection, and no-whitening behavior.
- Rejection of incomplete future horizons.
- Rejection of invalid / non-finite required inputs.

### 9.2 Integration tests

- Strict checkpoint loading.
- Frozen parameters: all model parameters have \`requires_grad=False\` during inference.
- Correct device placement.
- Batch size 1 and batch size greater than 1.
- CPU smoke test and CUDA test where available.
- Finite likelihood and divergence values.
- Deterministic repeated inference.
- ODE step-count sensitivity.
- Result-row / anchor-key one-to-one association.
- Explicit count reconciliation: accepted + rejected = candidate anchors.

### 9.3 Regression guardrails

- The original Waymo code path must remain unchanged in the initial adapter PR.
- The pretrained checkpoint files must remain unchanged.
- The recovered PCA artifact must be stored in a controlled local artifact location or an approved private artifact store; do not commit proprietary or unlicensed artifacts without authorization.
- HR raw data and derived private samples must remain outside Git.
- Every result must identify the exact checkpoint, PCA basis, configuration, adapter version, and ODE step count.

---

## 10. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| PCA basis unavailable | The checkpoint's latent coordinates cannot be reconstructed faithfully | Recover the original training artifact; otherwise block strict zero-shot |
| HR agent tracks unavailable | The encoder expects dynamic scene context | Locate tracking source; do not fabricate zero tensors |
| HR map semantics differ | The encoder may receive semantically mismatched map tokens | Explicit semantic mapping and coverage report |
| Coordinate convention mismatch | A systematic transform error can dominate likelihood | Reproduce original matrix convention and unit-test |
| Different sampling rate | History and future dynamics become inconsistent | Timestamp-based 10 Hz resampling with gap rejection |
| Goal leakage | GT-derived goal may make the evaluation target-dependent | Separate Protocol H from externally conditioned Protocol R |
| Domain shift | Low likelihood may reflect geography, style, or feature shift | Stratify by route / scene and manually inspect lower-tail cases |
| Likelihood overinterpretation | Likelihood is not a safety proof | Keep it as offline discovery evidence only |
| Numerical integration error | 20-step Euler may affect score ordering | 20/40/80/160-step sensitivity analysis |
| Anchor correlation | Random anchor splits inflate confidence | Split and bootstrap by record / route / session |

---

## 11. Milestones and deliverables

| Milestone | Deliverable | Gate |
|---|---|---|
| P0. Artifact recovery | Original PCA basis, checkpoint metadata, strict model-load report | Blocker closure |
| P1. HR source audit | Data inventory, topic/schema map, frequency and completeness report | Full-context availability |
| P2. Adapter implementation | Deterministic HR-to-model batch adapter and unit tests | Contract parity |
| P3. Waymo smoke reproduction | Frozen model inference report | Reference path verified |
| P4. HR Human-GT inference | Per-anchor likelihood output and distribution report | Zero-shot transfer evidence |
| P5. Paired E2E analysis | Protocol-R paired report | Goal-condition compatibility |
| P6. KPI / issue correlation | Offline discovery analysis and human-review report | Incremental value assessment |

### P0 is the first implementation task

Do not start with the HR parser. First recover the exact PCA basis and verify the checkpoint/model compatibility. This avoids spending time building an adapter around an unusable latent representation.

### Definition of done for this documentation branch

This branch is complete when:

- The plan is committed.
- The original \`main\` branch and model artifacts remain unchanged.
- No HR data or model-training changes are introduced.
- The implementation sequence and blockers are explicit.

This documentation commit does not claim that HR inference has already been implemented or executed.

---

## 12. Reference source files

The implementation must be checked against these original files:

- \`configs/main_config.yaml\`
- \`src/models/deep_flow.py\`
- \`src/models/encoder.py\`
- \`src/models/flow_head.py\`
- \`src/dataset/waymo_dataset.py\`
- \`src/data_processing/parser.py\`
- \`src/data_processing/compute_pca.py\`
- \`src/data_processing/compute_stats.py\`
- \`src/engine/ode_solver.py\`
- \`scripts/run_evaluation.py\`
- \`.gitignore\`

Upstream repository: https://github.com/AntonioAlgaida/FlowMatchingTrajectoryAnomaly

Paper: https://arxiv.org/abs/2602.17586

---

## 13. Final technical position

The intended system is not “another imitation-learning planner” and it does not need to generate a competing trajectory for pointwise comparison.

It is a frozen conditional density model:

\[
(S,\tau)\mapsto \log p_\theta(\tau\mid S,g)
\]

The first experiment uses HR Human-GT as the scored trajectory and the frozen Waymo model as the reference distribution. Only after this cross-dataset transfer is shown to be numerically valid and behaviorally interpretable should E2E planner outputs be analyzed under the same model.

The result is an **offline behavioral-distribution reference and novelty-discovery signal**. It complements, but does not replace:

- Human-GT trajectory analysis.
- Corridor-RFS and vehicle-envelope checks.
- TTC and dynamic safety-distance metrics.
- DA-ACS deterministic issue scoring.
- Issue Regression and Driving Competence evaluation.

The core acceptance question is not whether HR receives a high average score. It is whether the frozen model's likelihood ranking remains stable, explainable, and useful across HR records and scene categories after all representation and conditioning differences have been controlled.
