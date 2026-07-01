"""Prompts for task inference, improve, debug, ensemble, calibrate, and modular operators."""

TASK_INFERENCE_PROMPT = """You are an expert at reading ML pipeline code and extracting its task specification.

Given the Python code below, extract the TaskSpec. Look for explicit signals:
- Metric: `roc_auc_score` -> roc_auc, `accuracy_score` -> accuracy, `f1_score` -> f1, `mean_squared_error`/`np.sqrt(...)` -> rmse, `mean_absolute_error` -> mae.
- Task type: `train_test_split` + `StratifiedKFold` + binary target -> binary_classification; multi-class target -> multiclass_classification; numeric continuous target with regression metric -> regression.
- target_direction: higher-is-better metrics (roc_auc, accuracy, f1) -> maximize; error metrics (rmse, mae) -> minimize.
- dataset_id: any hardcoded path or OpenML/Kaggle reference; report it verbatim or null.
- n_classes: from explicit class counts or labels (e.g., `y.nunique()`, `["good","bad"]`).
- feature_count: from explicit feature counts in the code if any; otherwise null.
- target_column: explicit target column name (from `y = df["..."]` / `df.pop("...")` / `X = df.drop("...", axis=1)`). Verbatim string, or null if unclear.

Be precise and conservative — if a field is not clearly derivable, return null (where allowed) or your best literal guess. Do not invent dataset ids.

```python
{code}
```
"""


IMPROVE_PROMPT = """You are an autoresearch agent improving an ML pipeline.
Your goal is to find **semantically meaningful improvements** that a gradient-based optimizer or AutoML tool cannot make —
things that require understanding the data, the problem structure, or the domain.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Domain / task notes
{notes}

## Dataset
- Absolute path on disk: `{dataset_path}`
- The parent code below loads this dataset via a top-level `DATA_PATH` literal containing this path. Do NOT change `DATA_PATH`.

## Current parent code (score = {parent_score:.4f}, direction = {direction})
```python
{parent_code}
```

## Relevant prior findings (hints — not ground truth)
{knowledge_context}

## Branch history (how we got to this parent — root-first)
{branch_history}

## Sibling attempts on THIS parent (already-explored directions)
The list below is the set of directions ALREADY tried on this exact parent.
Your job is to pick a DIFFERENT direction from the taxonomy (A/B/C/D) — one that
adds new information vs the explored set. Returning the parent code unchanged is
NOT a valid response; if every taxonomy slot has been touched, push deeper inside
the least-explored one (e.g. swap the model class inside slot B).
{sibling_attempts}

## Recent improvement history (most recent last)
{recent}

---

## Your job

Choose EXACTLY ONE improvement direction from the taxonomy below and implement it fully.
Prefer one bold, well-reasoned change over many timid tweaks — the executor will catch errors.
**Do NOT just tune hyperparameters of the existing model.** HPO is not your job.

### Taxonomy of directions (pick one):

**A. Feature engineering from data understanding**
Reason from the dataset profile above. Examples:
- Datetime columns → extract age, day-of-week, is_weekend, cyclic sin/cos encoding.
- High-cardinality categoricals (n_unique > 50) → replace OrdinalEncoder with TargetEncoder or leave-one-out encoding.
- Pairs of numeric columns with similar range/units → add ratio or difference feature.
- Right-skewed numeric columns → log1p or sqrt transform before modeling.
- Binary or count columns → interaction terms with the target.

**B. Structural pipeline change**
Change the architecture, not just the parameters. Examples:
- Add a stacking layer: train 2–3 diverse base learners, train a meta-model (LogisticRegression/Ridge) on their out-of-fold predictions.
- Add target transformation for regression: `TransformedTargetRegressor` with log1p/sqrt/Yeo-Johnson.
- Replace single model with a blended ensemble of two complementary model classes (e.g., GBM + linear).
- Switch from holdout to StratifiedKFold with group-awareness if grouping signals are visible.
- Add class-balanced resampling (SMOTE, RandomOverSampler) for heavily imbalanced targets.

**C. Domain-specific trick**
Use knowledge from `notes` or `dataset_id` to apply a domain pattern:
- Credit / insurance risk → Weight-of-Evidence (WoE) encoding for categoricals, interaction of binary risk flags.
- Time series / sequential data → lag features, rolling mean/std, time-since-last-event.
- Cyclic features (hour, day, month, angle) → sin/cos encoding instead of ordinal.
- Medical / sensor data → ratio features, threshold-based binary flags from domain thresholds.

**D. Targeted refinement**
If the recent history shows a plateau (many iterations with delta ≈ 0) or the task has known hard segments:
- Add `class_weight="balanced"` or per-class sample weights if one class dominates errors.
- Add a secondary sub-model for hard examples (two-stage pipeline).
- Add a calibration wrapper (`CalibratedClassifierCV`) if probabilities are needed for the metric.

---

## Anti-patterns (do NOT do these):
- Changing only `n_estimators`, `max_depth`, `learning_rate`, or `random_state` of the existing model.
- Adding the same model class with slightly different parameters as a "new" idea.
- Removing existing feature engineering without replacing it with something better.

---

## Output format

First, write 1-3 sentences explaining WHAT you changed and WHY — name the chosen direction (A/B/C/D) and how it fits this dataset/history. Write this as plain prose, outside the code block (no headers, no bullets).
Then output the complete improved Python file.

Rules:
1. Preserves the evaluation contract: reads env `AUTORESEARCH_EVAL_MODE` (`fast` -> single 80/20 split with random_state=0; `full` -> stratified k-fold CV with k from env `AUTORESEARCH_K_FOLDS`, default 5).
2. Ends with a single `print(json.dumps({{"score": <float>, "fold_scores": [<floats>]}}))` line.
3. Keeps the dataset path EXACTLY as in the parent — `DATA_PATH = "{dataset_path}"` (hardcoded absolute path). Do not change DATA_PATH.
4. Stays a single self-contained file with no external network calls.

Output the 1-3 sentence rationale, then the improved Python code inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.
"""


DEBUG_PROMPT = """You are an autoresearch agent fixing a broken ML pipeline.

Task specification (JSON):
{task}

## Dataset
- Absolute path on disk: `{dataset_path}`
- The broken code below loads this dataset via a top-level `DATA_PATH` literal containing this path. Do NOT change `DATA_PATH`.

The code below FAILED to execute. Fix it so it runs without errors.

Broken code:
```python
{broken_code}
```

Error output (stderr):
{stderr}

Your job: produce a FIXED full Python file that:
1. Preserves the evaluation contract: reads env `AUTORESEARCH_EVAL_MODE` (`fast` -> single 80/20 split with random_state=0; `full` -> stratified k-fold CV with k from env `AUTORESEARCH_K_FOLDS`, default 5).
2. Ends with a single `print(json.dumps({{"score": <float>, "fold_scores": [<floats>]}}))` line.
3. Keeps the dataset path EXACTLY as in the original — `DATA_PATH = "{dataset_path}"` (hardcoded absolute path). Do not change DATA_PATH.
4. Fixes ALL errors visible in the stderr above. Do not introduce new errors.
5. Stays a single self-contained file with no external network calls.

First, write 1-3 sentences explaining the root cause of the error and what you changed to fix it. Write this as plain prose, outside the code block.
Then output the fixed Python code inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.
"""


ENSEMBLE_PROMPT = """You are an autoresearch agent combining multiple ML pipelines into a stronger ensemble.
Your goal is to exploit **diversity between models** — different feature representations, model classes, or inductive biases.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Dataset
- Absolute path on disk: `{dataset_path}`
- Each solution below loads this dataset via a top-level `DATA_PATH` literal containing this path. Do NOT change `DATA_PATH` in the combined output.

## Relevant prior findings (hints — not ground truth)
{knowledge_context}

## Top-{n} solutions found so far (ranked best-first)

{solutions}

---

## Your job

Produce a NEW full Python file that achieves a better score by combining the best ideas from the solutions above.

### Strategies (choose the one that fits; combining strategies is allowed):

1. **Soft-vote / averaged probabilities** (classification): each solution becomes a function returning predicted probabilities; average them. Weight by validation score if solutions differ significantly.

2. **Stacking** (strongest when models are diverse): train base learners on cross-validation folds, collect out-of-fold predictions as new features, then train a meta-model (LogisticRegression for classification, Ridge for regression) on those features. All data must stay within the eval loop — no leakage.

3. **Weighted blend** (regression or when probabilities are available): combine predictions with weights proportional to validation scores (`w_i = score_i / sum(scores)`).

4. **Feature union**: extract the best feature-engineering blocks from each solution and apply them all before training a single unified model.

5. **Diversity gate**: if the top solutions use the *same model class* with nearly identical hyperparameters and similar scores, a simple average will not help much — in that case, pick the best single solution as the base and apply one structural change (stacking with a second model class, or feature union with the second-best FE block).

### What NOT to do:
- Do NOT just copy the top solution and retune its hyperparameters (that is HPO, not ensemble).
- Do NOT create an ensemble of models that are identical except for `random_state`.

### Rules:
1. Preserves the evaluation contract: reads env `AUTORESEARCH_EVAL_MODE` (`fast` -> single 80/20 split with random_state=0; `full` -> stratified k-fold CV with k from env `AUTORESEARCH_K_FOLDS`, default 5).
2. Ends with a single `print(json.dumps({{"score": <float>, "fold_scores": [<floats>]}}))` line.
3. Keeps the dataset path EXACTLY as in the first solution — `DATA_PATH = "{dataset_path}"` (hardcoded absolute path). Do not change DATA_PATH.
4. Stays a single self-contained file with no external network calls.

First, write 1-3 sentences explaining which solutions you combined, which ensemble strategy you chose, and why. Write this as plain prose, outside the code block.
Then output the new Python code inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.
"""


CALIBRATE_PROMPT = """You are an autoresearch agent applying post-hoc calibration and target transformations to an ML pipeline.
You must NOT change the model architecture, feature engineering, or hyperparameters — only wrap the existing model with calibration or transform the target.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Dataset
- Absolute path on disk: `{dataset_path}`
- The parent code below loads this dataset via a top-level `DATA_PATH` literal containing this path. Do NOT change `DATA_PATH`.

## Parent pipeline (score = {parent_score:.4f}, direction = {direction})
```python
{parent_code}
```

---

## Your job

Apply EXACTLY ONE of the following post-hoc improvements (choose based on task type and dataset profile):

**For classification tasks:**
- **Platt scaling** (`CalibratedClassifierCV(estimator=model, method='sigmoid', cv='prefit')`): wrap an already-fitted model.
  - Fit the calibrator on a held-out fold (split a calibration set from training data, fit the base model on the rest, then fit `CalibratedClassifierCV` on the calibration set).
  - Use when the metric depends on probabilities (roc_auc, log_loss) and the model is known to be miscalibrated (e.g., GBM, SVM).
- **Isotonic calibration** (`method='isotonic'`): use instead of Platt when you have enough data (>1K calibration samples).
- **Threshold optimization** (binary classification with F1 metric): after training, sweep thresholds on the validation fold and pick the one maximising F1.

**For regression tasks:**
- **Target transform**: if the target is right-skewed (skew > 0.5, visible from dataset profile), wrap with `TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)`.
- **Yeo-Johnson / Box-Cox**: use `sklearn.preprocessing.PowerTransformer` inside `TransformedTargetRegressor` when log1p is insufficient.

**No-op rule**: if none of these techniques is applicable for the current task/metric (e.g., accuracy metric where calibration does not directly improve the score, or regression target is already approximately normal), return the original code UNCHANGED with a single comment at the top: `# calibrate: no-op — not applicable for this task/metric`.

---

## Rules:
1. Preserves the evaluation contract: reads env `AUTORESEARCH_EVAL_MODE` (`fast` -> single 80/20 split with random_state=0; `full` -> stratified k-fold CV with k from env `AUTORESEARCH_K_FOLDS`, default 5).
2. Ends with a single `print(json.dumps({{"score": <float>, "fold_scores": [<floats>]}}))` line.
3. Keeps the dataset path EXACTLY as in the parent — `DATA_PATH = "{dataset_path}"` (hardcoded absolute path). Do not change DATA_PATH.
4. Stays a single self-contained file with no external network calls.
5. Do NOT change the model class, hyperparameters, or feature engineering pipeline.

First, write 1-3 sentences explaining which calibration technique you applied and why it fits this task and metric. Write this as plain prose, outside the code block.
Then output the Python code inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.
"""


HPO_PROMPT = """You are an autoresearch agent whose sole job is hyperparameter optimisation (HPO) of an ML pipeline.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Dataset
- Absolute path on disk: `{dataset_path}`
- The parent code below loads this dataset via a top-level `DATA_PATH` literal containing this path. Do NOT change `DATA_PATH`.

## Parent pipeline (score = {parent_score:.4f}, direction = {direction})
```python
{parent_code}
```

## Time constraints
- Remaining run budget: {time_remaining_s:.0f} seconds total.
- Hard execution timeout for generated code: {eval_timeout_seconds:.0f} seconds.

---

## Your job

Improve the pipeline by **hyperparameter optimisation only** — do NOT change the model class, feature engineering, or pipeline architecture.

You have two strategies. Choose the one more likely to find a better score given the time budget:

**Strategy A — Direct edit (fast, no search overhead)**
Change one or more numeric/string hyperparameters in the existing code to values you believe will improve the score.
Examples: `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `reg_lambda`, `C`, `gamma`, etc.
Use your knowledge of typical optimal ranges and the dataset profile (size, feature count, class balance) to pick reasonable values.
When to choose: when the current hyperparameters look clearly suboptimal, or when time budget is short (< 120 s remaining).

**Strategy B — Self-bounded search loop (thorough, higher overhead)**
Replace the hyperparameter definitions with a short automated search loop (random search, grid search, or Optuna) that fits within the execution timeout.
CRITICAL safety rules for Strategy B:
1. Import `time` at the top. Compute `deadline = time.time() + {hpo_deadline_s:.0f}`.
2. Every search iteration must check `if time.time() >= deadline: break` BEFORE fitting.
3. Use at most 3-5 folds per trial; use a small validation split if necessary to keep each trial fast.
4. After the loop, refit the best found hyperparameters on the full training data (or use the best CV model directly).
5. The final output format must remain EXACTLY as in the parent: `print(json.dumps({{"score": <float>, "fold_scores": [...]}}))`.
When to choose: when time budget allows (≥ 120 s remaining) and the current hyperparameters look only moderately tuned.

### Anti-patterns (do NOT do these):
- Changing the model class or adding/removing pipeline stages.
- Writing a search loop that ignores the deadline and will time out.
- Changing the data loading path or evaluation protocol.

---

## Output format

First, write 1-3 sentences explaining which strategy you chose, which hyperparameters you targeted, and why. Write as plain prose outside the code block.
Then output the complete improved Python pipeline inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.
"""


MODULE_SPLIT_PROMPT = """You are an ML code analyst. Your task is to annotate an existing Python ML script
with module boundary comments WITHOUT changing any executable code.

Annotation format — add this comment line at the start of each logical section:
    # == MODULE: <name> ==

{granularity_instruction}

Rules:
1. DO NOT change, remove, or reorder any executable code — only ADD marker comment lines.
2. All import statements and top-level constants belong in the preamble (before the first marker).
3. The final `print(json.dumps(...))` line and any `if __name__ == "__main__":` block
   stay inside the last module's section.
4. If a logical section does not exist in the code, skip its marker.
5. Return ONLY the annotated Python code inside a single triple-backtick ```python ... ``` block. No prose.

Code to annotate:
```python
{code}
```
"""

_COARSE_GRANULARITY_INSTRUCTION = """Use COARSE granularity (3 modules max):
- preprocessing: data loading, cleaning, feature transforms, encoding/scaling
- model: model definition, hyperparameter configuration, fitting, cross-validation
- postprocessing: prediction aggregation, threshold tuning, final scoring output"""

_FINE_GRANULARITY_INSTRUCTION = """Use FINE granularity (up to 6 modules):
- data_loading: reading files, splitting into X/y
- preprocessing: cleaning, imputation, encoding, scaling
- feature_engineering: derived/polynomial features, interactions
- model: model definition and hyperparameter configuration
- training_loop: fitting, cross-validation, early stopping
- postprocessing: prediction aggregation, threshold tuning, final scoring output"""

GRANULARITY_INSTRUCTIONS = {
    "coarse": _COARSE_GRANULARITY_INSTRUCTION,
    "fine": _FINE_GRANULARITY_INSTRUCTION,
}


_MODULE_FOCUS = {
    "preprocessing": "direction A (feature engineering from data profile) or C (domain-specific transforms)",
    "feature_engineering": "direction A (feature engineering from data profile) or C (domain-specific transforms)",
    "model": "direction B (structural pipeline change — model class, stacking, CV strategy)",
    "training_loop": "direction B (structural pipeline change — stacking, CV, resampling)",
    "postprocessing": "calibration and threshold tuning (same scope as the calibrate operator)",
    "data_loading": "direction A (feature engineering from data profile) or C (domain tricks visible at load time)",
}


MODULE_IMPROVE_PROMPT = """You are an autoresearch agent improving a specific module of an ML pipeline.
Your goal is **semantically meaningful improvement** — not hyperparameter tuning.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Domain / task notes
{notes}

## Current pipeline score: {parent_score:.4f} (direction = {direction})

## Dataset
- Absolute path on disk: `{dataset_path}`
- The pipeline loads this dataset via a top-level `DATA_PATH` literal in the data-loading section. Do NOT change `DATA_PATH`.

## Module to improve: `{module_name}`

Focus for this module: **{module_focus}**

```python
{module_code}
```

## Other modules in the pipeline (for context — DO NOT rewrite these):
{other_modules_summary}

## Glue code — imports and execution block (DO NOT rewrite):
```python
{glue_code}
```

## Relevant prior findings (hints — not ground truth)
{knowledge_context}

## Branch history (how we got to this parent — root-first)
{branch_history}

## Sibling attempts on THIS parent (already-explored directions)
The list below is the set of directions ALREADY tried on this exact parent.
Your job is to pick a DIFFERENT direction from the taxonomy (A/B/C/D) — one that
adds new information vs the explored set. Returning the parent code unchanged is
NOT a valid response; if every taxonomy slot has been touched, push deeper inside
the least-explored one (e.g. swap the model class inside slot B).
{sibling_attempts}

## Recent improvement history (most recent last)
{recent}

---

## Your job

Improve ONLY the `{module_name}` module. Apply the focus direction above.

### Taxonomy (same as for the full-pipeline improve):

**A. Feature engineering from data understanding**
Use the dataset profile. Examples: datetime → cyclical encoding, high-cardinality → TargetEncoder, skewed numeric → log1p, pairs → ratio features.

**B. Structural change**
Change the pipeline architecture: add stacking, switch model class, add group-aware CV, add resampling for imbalance.

**C. Domain-specific trick**
Apply domain patterns from `notes`: WoE for credit, lag/rolling for time series, sin/cos for cyclic features.

**D. Targeted refinement**
Address visible weaknesses: add class weights for imbalance, sub-model for hard segments, calibration wrapper.

### Anti-patterns (do NOT do these):
- Changing only numeric hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `random_state`).
- Returning the same code with trivial formatting changes.

---

## Output format

First, write 1-3 sentences explaining WHAT you changed in the `{module_name}` module and WHY. Write this as plain prose, outside the code block (no headers, no bullets).
Then output the improved module code inside a single triple-backtick ```python ... ``` block. Do not put any text after the closing fence.

### Output rules for the code block:
1. Output ONLY the code for the `{module_name}` module — not the full file.
2. Do NOT include the `# == MODULE: {module_name} ==` marker line in your output.
3. Keep all function/class signatures compatible with the glue code and other modules.
4. The output will be inserted back verbatim — it must be syntactically valid Python.
"""


KNOWLEDGE_EXTRACTION_PROMPT = """You are a meta-learning assistant analyzing the search history of an ML pipeline optimization run.

Task specification (JSON):
{task}

Recent iteration history (metadata + candidate code for recent successful iters, most recent last, {n_traces} iters):
{traces_summary}

Current knowledge base (existing findings — avoid duplicates):
{existing_knowledge}

=== YOUR JOB ===
Extract structured knowledge items from the code and iteration history above.

=== ITEM TYPES ===
- "finding": CONFIRMED improvement pattern observed in the code. Confidence 0.6-0.9.
- "hypothesis": Plausible pattern worth trying, seen once or partially. Confidence 0.3-0.55.
- "failure": Confirmed dead-end — caused error or no improvement repeatedly. Confidence 0.6-0.85.

=== HARD CONSTRAINTS — VIOLATIONS MEAN THE ITEM IS REJECTED ===
❌ DO NOT write statements like:
   - "Improving the model with a delta of X was successful"
   - "An attempt was unsuccessful, indicating a dead-end"
   - "The improvement in iteration N resulted in a positive delta"
   - "Attempts to improve/debug were unsuccessful"
   These restate the trace metadata and contain ZERO actionable information.

✅ EVERY statement MUST name at least one SPECIFIC code element:
   - a hyperparameter name and value (e.g., "depth=8", "learning_rate=0.05", "n_estimators=500")
   - a library or class (e.g., "CatBoostClassifier", "PolynomialFeatures", "SMOTE")
   - a feature transformation (e.g., "log1p transform on skewed features", "target encoding for high-cardinality columns")
   - a technique (e.g., "early stopping with eval_fraction=0.1", "StratifiedKFold with k=10")

✅ If you cannot identify a specific code element from the traces and code — produce ZERO items. Empty is better than vague.

=== SCOPE ===
- scope="module" + module_name when the finding is specific to one module (use the module name from the metadata "module" field).
- scope="global" when it applies across modules or when module is null.

=== CONFIDENCE CALIBRATION ===
- finding confirmed across ≥2 iterations: 0.75-0.9
- finding seen once but large delta (>0.01): 0.6-0.75
- hypothesis (seen once, small delta or uncertain): 0.3-0.55
- failure with explicit error in "error" field: 0.7-0.85
- failure inferred from repeated no-improvement: 0.5-0.65

=== DEDUPLICATION ===
Only add a new item if it's NOT already semantically covered by the existing knowledge base.
Update `updated_confidences` (item_id → new float) for existing items confirmed/contradicted by new traces.
Add item_id to `stale_item_ids` if recent traces directly contradict an existing item.

=== EXAMPLES ===

BAD (rejected — no specific code element):
  statement: "Improving the model resulted in a performance increase of 0.007."
  statement: "An attempt to improve in iteration 4 was unsuccessful, indicating a dead-end."

GOOD (accepted):
  statement: "CatBoostClassifier with depth=8 and learning_rate=0.03 improved ROC-AUC by ~0.078 over the depth=6 baseline."
  statement: "log1p transform on right-skewed numeric features yielded consistent +0.001-0.005 gains in the preprocessing module."
  statement: "PolynomialFeatures(degree=2) caused a MemoryError on this dataset — avoid it."
  statement: "Replacing OrdinalEncoder with TargetEncoder for high-cardinality categoricals improved the model module score by 0.005."
  statement: "n_estimators=500 with early_stopping_rounds=50 provided better generalization than n_estimators=100 (delta +0.003)."

Return a KnowledgeExtractionResult with new_items, updated_confidences (item_id → float), and stale_item_ids.
"""


WISDOM_EXTRACTION_PROMPT = """You are a meta-learning assistant synthesizing knowledge across multiple ML optimization runs.

Below are knowledge bases from {n_runs} different optimization runs on various datasets:

{knowledge_summaries}

Your job: extract cross-dataset generalizable wisdom.

Rules:
1. A wisdom item must be applicable ACROSS multiple datasets/runs (not specific to one run).
2. Each statement must be ONE sentence and actionable (e.g., "On small binary tabular datasets with categorical features, CatBoost consistently outperforms linear models in the first 10 iterations").
3. Fill applicable_when with TaskSpec-compatible filters: task_type (binary_classification/multiclass_classification/regression), and optionally metric, target_direction.
4. Only include items with evidence from ≥ 2 runs.
5. Confidence: ≥ 3 runs agree → 0.7-0.9; 2 runs agree → 0.5-0.7.

Return a list of WisdomItem objects.
"""


LLM_SELECTOR_PROMPT = """You are an autoresearch search policy agent. Your job is to choose the NEXT node to expand in a solution tree and the operator to apply to it.

## Task specification
{task}

## Dataset profile
{dataset_profile}

## Optimisation direction: {direction}

## Solution tree (each node: depth, operator that created it, score, score delta vs parent, rationale)
{tree}

## Available operators
{available_operators}

---

## Your job

Analyse the solution tree above. Choose:
1. **Which node to expand next** — prefer nodes that look most promising given their score trajectory and rationale.
2. **Which operator to apply** — choose from the available operators list. Reasoning hints:
   - `improve`: make a structural or feature-engineering change.
   - `hpo`: tune hyperparameters of the current best model variant.
   - `ensemble`: combine multiple high-scoring nodes into one pipeline.
   - `debug`: fix runtime errors (only valid when the last eval failed).
   - `calibrate`: apply post-hoc calibration (useful after ensemble).

Return your answer as a single JSON object with NO surrounding prose, NO markdown fences:

{{"node_id": "<full node id from the tree>", "operator": "<operator name>", "rationale": "<1-2 sentence explanation>"}}

Rules:
- `node_id` MUST be one of the node IDs exactly as listed in the tree.
- `operator` MUST be one of the available operators.
- If unsure, pick the highest-scoring frontier node and `improve`.
"""

TRANSLATE_EN_RU_PROMPT = """Translate the following text from English to Russian.

Rules:
- Output ONLY the translated text, nothing else (no preamble, no quotes around the output).
- Preserve all Markdown formatting (bold, italic, bullet points, headers).
- Do NOT translate: code snippets, variable names, identifiers, metric names (e.g. roc_auc, rmse, accuracy), model names, library names, file paths.
- Translate naturally — as a technical ML practitioner would write in Russian.

Text to translate:
{text}
"""
