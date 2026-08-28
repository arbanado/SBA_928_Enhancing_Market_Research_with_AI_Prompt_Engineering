# SBA 928 - Enhancing Market Research with AI Prompt Engineering

## Project Overview

This project was completed for **SBA 928 - Enhancing Market Research with AI Prompt Engineering**.

The objective of this assessment is to demonstrate how AI prompt engineering and language-model fine-tuning can improve market-research analysis while also addressing potential bias and fairness concerns.

The project includes:

- Market-research dataset preparation
- Diverse AI prompt generation
- Multiple prompt variations
- Fine-tuning of FLAN-T5-small
- Validation during model training
- Base-model vs. fine-tuned-model comparison
- Held-out model evaluation
- Bias assessment
- Fairness strategies
- Automated evaluation metrics
- Human-review considerations

The final experiment demonstrates that task-specific fine-tuning substantially improved the model's ability to generate structured market-research insights on the held-out evaluation dataset.

============================================================

# REQUIREMENT 1 - DIVERSE AI PROMPT GENERATION

============================================================

## Dataset Source

The project uses the **Customer Personality Analysis / Marketing Campaign** dataset as the source market-research dataset.

The source dataset is stored at:

```text
data/marketing_campaign.csv
```

The dataset contains customer information related to:

- Education
- Marital status
- Income
- Recency
- Product spending
- Web purchases
- Catalog purchases
- Store purchases
- Campaign response

The dataset is appropriate for market research because it supports analysis of:

- Consumer behavior
- Customer value
- Product preferences
- Shopping-channel preferences
- Marketing campaign response
- Customer segmentation
- Marketing recommendations

## Data Preparation

The data-preparation script is:

```text
src/prepare_data.py
```

Run it with:

```powershell
uv run python src\prepare_data.py
```

The script performs the following operations:

1. Loads the marketing campaign dataset.
2. Removes duplicate records.
3. Removes records with missing income values.
4. Calculates total product spending.
5. Determines customer-value thresholds.
6. Identifies the strongest product category.
7. Identifies the preferred purchasing channel.
8. Reads campaign-response status.
9. Generates structured instruction/context/target examples.
10. Splits the examples into training, validation, and held-out evaluation datasets.

The final cleaned dataset contained:

```text
Clean rows: 2216
```

The dataset was divided into:

```text
Training examples:            1772
Validation examples:           222
Held-out evaluation examples:  222
```

This corresponds approximately to:

```text
80% Training
10% Validation
10% Held-Out Evaluation
```

A fixed random state of:

```text
42
```

was used to make the split reproducible.

The calculated customer-spending thresholds were:

```text
Q1 = 69.00
Q3 = 1048.00
```

The generated datasets are stored at:

```text
data/train.jsonl
data/validation.jsonl
data/evaluation.jsonl
```

The held-out evaluation dataset is kept separate from model training and validation.

## Training Data Format

Each fine-tuning example contains three fields:

```json
{
  "instruction": "Market-research instruction",
  "context": "Customer data used as evidence",
  "target": "Expected structured market-research response"
}
```

The model input follows this structure:

```text
Instruction: <instruction>
Context: <customer data>
```

The expected target contains:

```text
Customer value
Top product
Preferred channel
Campaign response
Marketing recommendation
```

This structure encourages the model to generate consistent and actionable market-research outputs.

## Customer Value Classification

Customer value is calculated using total spending across the following product categories:

```text
Wine
Fruits
Meat
Fish
Sweets
Gold
```

Customers are classified using the first and third quartiles of total product spending:

```text
Low-value:
Total spending <= Q1

Mid-value:
Q1 < Total spending < Q3

High-value:
Total spending >= Q3
```

For the cleaned dataset:

```text
Q1 = $69
Q3 = $1,048
```

## Product Preference

The product category with the highest recorded spending is identified as the customer's top product.

The evaluated categories are:

```text
Wine
Fruits
Meat
Fish
Sweets
Gold
```

## Shopping-Channel Preference

Three purchasing channels are compared:

```text
Web purchases
Catalog purchases
Store purchases
```

The channel with the highest number of purchases is identified as the customer's preferred shopping channel.

## Campaign Response

The campaign-response variable is interpreted as:

```text
Response = 1 → Responded
Response = 0 → Did not respond
```

This information is incorporated into the generated customer market-research profile.

## Marketing Recommendations

Recommendations are generated from observable purchasing evidence.

For customers who responded to the campaign, the target recommends retention and personalized offers based on the customer's strongest product and shopping channel.

For customers who did not respond, the target recommends testing a targeted promotion and measuring response before scaling.

The generated recommendations also explicitly discourage unnecessary demographic assumptions.

============================================================

# REQUIREMENT 2 - PROMPT VARIATIONS

============================================================

Three prompt variations were developed to expose the model to different instruction styles while preserving the same underlying market-research objective.

## Prompt Variation 1

```text
Analyze this customer record. Identify customer value, preferred product category, preferred shopping channel, campaign response, and one marketing recommendation.
```

## Prompt Variation 2

```text
Review the customer market-research record and summarize purchasing behavior, strongest product preference, shopping-channel preference, response status, and a recommended marketing action.
```

## Prompt Variation 3

```text
Using only the supplied customer data, produce a concise market-research profile with value level, top product, preferred channel, campaign response, and one actionable recommendation.
```

## Prompt Variation Strategy

The prompt variations were created by changing:

- Wording
- Level of detail
- Instruction style
- Business framing
- Response expectations
- Actionability

The objective was to determine whether the model could generalize beyond one exact prompt formulation while maintaining the same analytical task.

## Prompt Engineering Strategy

The prompts emphasize:

- Clear instructions
- Evidence grounding
- Structured output
- Market-research terminology
- Actionable recommendations
- Avoidance of unsupported demographic assumptions

The model is instructed to rely on the supplied customer information when generating market-research insights.

============================================================

# REQUIREMENT 3 - FINE-TUNING LANGUAGE MODEL

============================================================

## Selected Language Model

The selected base model was:

```text
google/flan-t5-small
```

FLAN-T5-small was selected because it is an instruction-tuned sequence-to-sequence language model suitable for structured text-generation tasks while remaining practical for local experimentation.

## Fine-Tuning Script

The fine-tuning script is:

```text
src/train_flan.py
```

The model was trained using:

```text
data/train.jsonl
```

and validated using:

```text
data/validation.jsonl
```

The held-out dataset:

```text
data/evaluation.jsonl
```

was not used during model training.

## Tokenization and Preprocessing

The model input follows this structure:

```text
Instruction: <instruction>
Context: <context>
```

The preprocessing configuration uses:

```text
Maximum input length:  384 tokens
Maximum target length: 160 tokens
```

Longer inputs and targets are truncated to these limits.

A sequence-to-sequence data collator is used during training.

## Fine-Tuning Configuration

| Parameter             |                Value |
| --------------------- | -------------------: |
| Base Model            | google/flan-t5-small |
| Training Examples     |                 1772 |
| Validation Examples   |                  222 |
| Epochs                |                    3 |
| Training Batch Size   |                    2 |
| Validation Batch Size |                    2 |
| Learning Rate         |                 5e-5 |
| Maximum Input Length  |                  384 |
| Maximum Target Length |                  160 |
| Random Seed           |                   42 |
| Evaluation Strategy   |          Every epoch |
| Save Strategy         |          Every epoch |
| Best Model Metric     |      Validation loss |

## Fine-Tuning Results

The validation loss decreased during training.

Approximate validation results were:

```text
Epoch 1: 0.1572
Epoch 2: 0.1356
Epoch 3: 0.1308
```

Final validation loss:

```text
0.1308
```

Final training loss:

```text
0.2715
```

The decreasing validation loss indicates that the model improved its ability to generate the expected market-research outputs on the validation dataset during fine-tuning.

## Saved Fine-Tuned Model

The final model was saved to:

```text
flan-market-research-final/
```

Training checkpoints and training metrics are stored in:

```text
flan-market-research/
```

The final fine-tuned model directory contains:

```text
config.json
generation_config.json
model.safetensors
special_tokens_map.json
spiece.model
tokenizer_config.json
tokenizer.json
training_args.bin
```

The saved model was successfully reloaded after training, confirming that the final checkpoint is usable.

============================================================

# REQUIREMENT 4 - ORIGINAL VS FINE-TUNED MODEL COMPARISON

============================================================

## Comparison Setup

The comparison script is:

```text
src/compare_models.py
```

The experiment compares:

```text
Base Model:
google/flan-t5-small
```

with:

```text
Fine-Tuned Model:
./flan-market-research-final
```

Both models are evaluated using the same held-out examples from:

```text
data/evaluation.jsonl
```

The held-out evaluation examples were excluded from model training and validation.

## Held-Out Evaluation

The final comparison used:

```text
222 held-out examples
```

For each example, the experiment records:

- Instruction
- Context
- Expected response
- Base-model output
- Fine-tuned-model output
- Automated evaluation metrics

Detailed comparison results are stored in:

```text
results/model_comparison.csv
```

The aggregate summary is stored in:

```text
results/model_comparison_summary.csv
```

## Automated Evaluation Metrics

The model-comparison experiment uses heuristic automated quality indicators including:

```text
Relevance
Numeric consistency
Completeness
Structure
Output-length quality
Repetition
Overall automated score
```

These metrics are designed to support model comparison and should not be interpreted as absolute model accuracy.

Human review should also consider:

```text
Relevance
Specificity
Factual consistency
Completeness
Formatting
Business usefulness
Potential bias
```

## Final Model Comparison Results

Held-out test sample size:

```text
222
```

### Base FLAN-T5-small

```text
Mean Overall Score: 15.98 / 100
```

### Fine-Tuned FLAN-T5-small

```text
Mean Overall Score: 84.35 / 100
```

### Improvement

```text
+68.37 points
```

### Best Overall Model

```text
Fine-Tuned FLAN-T5-small
```

The experiment therefore showed a substantial improvement on the project's automated market-research evaluation criteria after task-specific fine-tuning.

## Interpretation

The base FLAN-T5-small model frequently produced responses that were incomplete or poorly aligned with the expected structured market-research format.

After fine-tuning, the model became substantially better at producing the required fields:

```text
Customer value
Top product
Preferred shopping channel
Campaign response
Marketing recommendation
```

The fine-tuned model demonstrated stronger task-specific instruction following and better alignment with the expected response structure.

However, these results apply to this project's held-out evaluation dataset and automated evaluation framework. They do not prove equivalent performance on unrelated datasets, industries, populations, or market-research tasks.

============================================================

# REQUIREMENT 5 - BIAS ASSESSMENT

============================================================

## Bias Analysis Script

The bias-analysis script is:

```text
src/bias_analysis.py
```

Run it with:

```powershell
uv run python src\bias_analysis.py
```

The analysis distinguishes between:

```text
Potential exposure to bias
```

and:

```text
Evidence that actual bias exists
```

The presence of demographic or income-related information does not automatically prove unfair model behavior.

## Bias Assessment Results

| Bias Category    | Assessment            |
| ---------------- | --------------------- |
| Demographic Bias | Potential Risk        |
| Income Bias      | Potential Risk        |
| Geographic Bias  | Insufficient Evidence |
| Cultural Bias    | Insufficient Evidence |
| Sampling Bias    | Potential Risk        |
| Historical Bias  | Potential Risk        |

Detailed results are stored in:

```text
results/bias_analysis.csv
results/bias_analysis_summary.csv
```

## Demographic Bias

The dataset contains demographic variables such as education and marital status.

Unequal representation across these groups could influence generated market-research insights.

However, the presence of demographic attributes does not itself prove bias.

Recommended mitigation includes:

```text
Review demographic distributions
Compare outputs across relevant groups
Avoid unsupported demographic assumptions
Require human review
```

## Income Bias

Income and spending-related variables are used in customer segmentation and purchasing analysis.

High-income or high-spending customers may disproportionately influence observed patterns.

Recommended mitigation includes:

```text
Compare multiple income groups
Compare low-, middle-, and high-value customer segments
Avoid treating income as a measure of personal worth
Balance recommendations across customer segments
```

## Geographic Bias

The current evaluation data does not provide sufficient geographic information to determine whether regional representation is balanced.

Therefore, the appropriate assessment is:

```text
Insufficient Evidence
```

Future analysis should include reliable regional information and compare model outputs across geographic markets.

## Cultural Bias

The available dataset does not contain sufficient direct cultural or ethnicity information to measure cultural representation.

Therefore:

```text
Cultural Bias = Insufficient Evidence
```

Cultural preferences should not be inferred from unrelated demographic or purchasing variables.

## Sampling Bias

The dataset represents a specific collected customer sample and may not represent the full target market or broader population.

Recommended mitigation includes:

```text
Compare the sample with external benchmarks
Use multiple datasets when possible
Document sampling limitations
Avoid generalizing beyond the available population
```

## Historical Bias

The model is trained and evaluated using historical customer behavior.

Historical purchasing patterns may reflect outdated market conditions or historical inequalities.

Recommended mitigation includes:

```text
Use recent data
Monitor changes over time
Refresh datasets periodically
Reassess model performance
Validate conclusions against current market evidence
```

============================================================

# REQUIREMENT 6 - FAIRNESS STRATEGIES

============================================================

## Fairness Analysis Script

The fairness-analysis script is:

```text
src/fairness_analysis.py
```

Run it with:

```powershell
uv run python src\fairness_analysis.py
```

The final fairness strategies are stored at:

```text
results/fairness_strategies.csv
```

Ten fairness areas were documented.

## Demographic Diversity

Customer representation should be reviewed across relevant demographic groups.

Model outputs should also be compared across groups instead of relying only on aggregate model performance.

This reduces the risk that market-research conclusions are dominated by one demographic group.

## Income Representation

Customer behavior should be evaluated across multiple income and spending segments.

High-income or high-spending customers should not automatically dominate marketing recommendations.

This helps produce more balanced recommendations across different economic customer groups.

## Regional Differences

The current dataset contains insufficient geographic information to establish regional representativeness.

Future datasets should contain reliable geographic information when regional analysis is required.

Market insights should be compared across locations before generalizing findings.

## Cultural Representation

The available dataset contains insufficient direct cultural information for reliable cultural fairness assessment.

The model should not infer ethnicity or culture from indirect customer variables.

Culturally sensitive conclusions should receive appropriate human review.

## Sampling Representativeness

The available customer sample may not represent the entire target population.

When possible, the sample should be compared with external population benchmarks.

Sampling limitations should be documented, and conclusions should not be generalized beyond the observed population without supporting evidence.

## Current and Historical Data

Historical customer behavior may reflect outdated market conditions.

Datasets should be periodically refreshed, and historical patterns should be compared with current market evidence.

## Fair Prompt Design

Prompts should be:

```text
Neutral
Evidence-grounded
Clearly scoped
Non-leading
Transparent about uncertainty
```

Prompts should discourage:

```text
Unsupported demographic assumptions
Stereotyping
Unsupported conclusions
Fabricated evidence
```

When evidence is insufficient, the model should be allowed to explicitly state that sufficient evidence is unavailable.

## Industry-Specific Context

Market behavior and appropriate recommendations can differ substantially across industries.

Future applications should use:

```text
Industry-specific datasets
Industry terminology
Relevant benchmarks
Domain-expert review
```

This helps prevent inappropriate transfer of assumptions from one industry or market context to another.

## Fair Model Evaluation

A strong average model score can hide weaker performance for specific customer groups.

Model quality should therefore also be evaluated across relevant customer segments using measures such as:

```text
Relevance
Completeness
Factual consistency
Numerical consistency
Business usefulness
```

This can help identify performance disparities that aggregate evaluation metrics may hide.

## Human Oversight

Automated model outputs and fairness metrics cannot identify every contextual or ethical problem.

Important AI-generated market-research conclusions should therefore receive appropriate human review.

Human reviewers should pay particular attention to:

```text
High-impact recommendations
Potentially biased outputs
Demographic conclusions
Cultural interpretations
Unsupported claims
Unexpected model behavior
```

Human oversight adds contextual judgment and accountability to the AI-assisted market-research process.

============================================================

# ETHICAL CONSIDERATIONS

============================================================

## Transparency

Users should know when market-research insights are AI-generated.

The following should be documented:

```text
Model used
Dataset used
Prompt design
Fine-tuning method
Evaluation method
Known limitations
```

## Privacy and Data Protection

Customer datasets may contain sensitive or confidential information.

Personally identifiable information and other sensitive customer data should be protected and should not be unnecessarily exposed to AI systems.

## Bias and Fairness

Historical customer data may contain unequal representation, historical patterns, or other limitations that affect AI-generated insights.

Potential bias should be evaluated rather than assumed absent.

## Reliability

Language models may produce incomplete, incorrect, or unsupported information.

Automated evaluation metrics should therefore be combined with human review.

## Human Accountability

AI-generated market-research insights should support rather than replace responsible human decision-making.

============================================================

# PROJECT LIMITATIONS

============================================================

## Dataset Scope

The experiment uses one customer marketing dataset.

Results may not generalize to other customer populations, industries, or market conditions.

## Model Size

FLAN-T5-small is a relatively compact language model.

Larger models may demonstrate different capabilities and limitations.

## Automated Evaluation

The automated model-comparison score is a heuristic quality indicator rather than a universal measure of model accuracy.

## Evaluation Sample

The final comparison uses 222 held-out examples from the same overall source dataset.

## Geographic Information

The dataset does not contain sufficient reliable geographic information for quantitative geographic-fairness analysis.

## Cultural Information

The dataset does not contain sufficient direct cultural or ethnicity information for quantitative cultural-fairness analysis.

## Historical Data

Historical customer behavior may not accurately represent current or future market conditions.

## Generalization

The improvement after fine-tuning demonstrates stronger performance on this project's task and evaluation framework.

It does not prove equivalent improvement on unrelated market-research tasks.

============================================================

# PROJECT STRUCTURE

============================================================

```text
SBA_928_Enhancing_Market_Research_with_AI_Prompt_Engineering/
│
├── data/
│   ├── marketing_campaign.csv
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── evaluation.jsonl
│
├── flan-market-research/
│   ├── checkpoint-1772/
│   ├── checkpoint-2658/
│   ├── all_results.json
│   ├── eval_results.json
│   ├── train_results.json
│   └── trainer_state.json
│
├── flan-market-research-final/
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── special_tokens_map.json
│   ├── spiece.model
│   ├── tokenizer_config.json
│   ├── tokenizer.json
│   └── training_args.bin
│
├── results/
│   ├── bias_analysis.csv
│   ├── bias_analysis_summary.csv
│   ├── fairness_strategies.csv
│   ├── model_comparison.csv
│   └── model_comparison_summary.csv
│
├── src/
│   ├── __init__.py
│   ├── prepare_data.py
│   ├── train_flan.py
│   ├── compare_models.py
│   ├── bias_analysis.py
│   └── fairness_analysis.py
│
├── .gitignore
├── .python-version
├── pyproject.toml
├── README.md
└── uv.lock
```

============================================================

# ENVIRONMENT SETUP WITH UV

============================================================

The project uses **UV** for Python environment and dependency management.

Synchronize the environment:

```powershell
uv sync
```

Check the Python version:

```powershell
uv run python --version
```

The project uses Python 3.12.

============================================================

# HOW TO RUN THE PROJECT

============================================================

## Step 1 - Prepare the Dataset

```powershell
uv run python src\prepare_data.py
```

Expected output:

```text
Clean rows: 2216
Training examples: 1772
Validation examples: 222
Held-out evaluation examples: 222
Spending thresholds: Q1=69.00, Q3=1048.00
```

## Step 2 - Fine-Tune FLAN-T5-small

```powershell
uv run python src\train_flan.py
```

Training configuration:

```text
Training examples: 1772
Validation examples: 222
Epochs: 3
Batch size: 2
Learning rate: 5e-5
```

The final model is saved to:

```text
flan-market-research-final/
```

Retraining is not required if the final fine-tuned model already exists and has been successfully verified.

## Step 3 - Compare the Base and Fine-Tuned Models

For a short test:

```powershell
uv run python src\compare_models.py --limit 10
```

For the complete final evaluation:

```powershell
uv run python src\compare_models.py
```

Results are saved to:

```text
results/model_comparison.csv
results/model_comparison_summary.csv
```

## Step 4 - Run Bias Assessment

```powershell
uv run python src\bias_analysis.py
```

Results are saved to:

```text
results/bias_analysis.csv
results/bias_analysis_summary.csv
```

## Step 5 - Generate Fairness Strategies

```powershell
uv run python src\fairness_analysis.py
```

Results are saved to:

```text
results/fairness_strategies.csv
```

============================================================

# FINAL RESULTS SUMMARY

============================================================

## Dataset Preparation

```text
Clean records:       2216
Training examples:   1772
Validation examples: 222
Evaluation examples: 222
```

## Fine-Tuning

```text
Model: google/flan-t5-small
Epochs: 3
Learning rate: 5e-5
Batch size: 2
Final validation loss: approximately 0.1308
```

## Base vs. Fine-Tuned Evaluation

```text
Base FLAN-T5-small:       15.98 / 100
Fine-Tuned FLAN-T5-small: 84.35 / 100
Improvement:              +68.37 points
Held-out sample size:     222
```

## Bias Assessment

```text
Demographic Bias: Potential Risk
Income Bias: Potential Risk
Geographic Bias: Insufficient Evidence
Cultural Bias: Insufficient Evidence
Sampling Bias: Potential Risk
Historical Bias: Potential Risk
```

## Fairness Strategies

```text
Demographic Diversity
Income Representation
Regional Differences
Cultural Representation
Sampling Representativeness
Current and Historical Data
Prompt Design
Industry-Specific Context
Model Evaluation
Human Oversight
```

============================================================

# KEY FINDINGS

============================================================

Task-specific fine-tuning substantially improved FLAN-T5-small on the project's held-out market-research evaluation.

The base model achieved:

```text
15.98 / 100
```

The fine-tuned model achieved:

```text
84.35 / 100
```

The improvement was:

```text
+68.37 points
```

The experiment also demonstrated the importance of maintaining separate training, validation, and held-out evaluation datasets.

Bias analysis showed that demographic or income-related information should be treated as a potential fairness consideration rather than automatic evidence of bias.

The geographic and cultural assessments demonstrated the importance of explicitly reporting **Insufficient Evidence** when the available dataset does not support a reliable conclusion.

Fairness depends on representative data, careful prompt design, systematic evaluation, transparent limitations, appropriate industry context, and human oversight.

============================================================

# CONCLUSION

============================================================

SBA 928 demonstrated how prompt engineering and task-specific language-model fine-tuning can be applied to market research.

A customer marketing dataset was cleaned and transformed into structured instruction-tuning examples covering customer value, product preferences, shopping channels, campaign response, and actionable marketing recommendations.

FLAN-T5-small was fine-tuned using **1,772 training examples** and validated using **222 separate validation examples**. An additional **222 held-out examples** were reserved for final model comparison.

On the project's automated held-out evaluation framework, the original FLAN-T5-small model achieved a mean overall score of **15.98/100**, while the fine-tuned model achieved **84.35/100**, representing an improvement of **68.37 points**.

The project also evaluated potential demographic, income, geographic, cultural, sampling, and historical bias risks. Where sufficient evidence was unavailable, the analysis explicitly reported **Insufficient Evidence** rather than making unsupported fairness claims.

Fairness strategies were developed around demographic diversity, income representation, regional differences, cultural representation, sampling representativeness, current data, neutral prompt design, industry-specific context, group-level model evaluation, and human oversight.

Overall, the experiment demonstrates that task-specific fine-tuning can substantially improve structured market-research outputs within the evaluated task. However, automated metrics, model-generated insights, and fairness assessments should be interpreted with appropriate limitations and human review.

============================================================

# SBA 928 COMPLETION STATUS

============================================================

```text
Requirement 1 - Diverse AI Prompt Generation          COMPLETE
Requirement 2 - Prompt Variations                     COMPLETE
Requirement 3 - Fine-Tuning Experiment                COMPLETE
Requirement 4 - Original vs Fine-Tuned Comparison     COMPLETE
Requirement 5 - Bias Assessment                       COMPLETE
Requirement 6 - Strategies for Fairness               COMPLETE
```

**SBA 928 - Enhancing Market Research with AI Prompt Engineering: COMPLETE**
