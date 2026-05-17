# AI Solution Design Report
## Medical Image Triage - Healthcare Domain

**Student Role:** Business Analyst (Beginner to Intermediate)
**Reference Catalog:** `ai_usecase_reference_catalog.csv`
**Date:** May 2026

---

## Task 1: Choose a Business Domain

**Selected Domain: Healthcare**

### Why Healthcare?

After reviewing all ten domains listed in the `ai_usecase_reference_catalog.csv`, I selected **Healthcare** for the following reasons:

- **High impact on human lives** errors or delays in reading medical scans directly affect patient outcomes. An AI solution here has one of the highest real-world stakes, which makes it an important domain to analyse responsibly.
- **Clear bottleneck in the current process** radiologists are in short supply globally. There is a well-documented backlog in reviewing X-rays and CT scans, making this a strong business case.
- **Clean AI task mapping** the catalog clearly maps Healthcare to *Image Classification* and the CNN / Transfer Learning model family, giving a solid technical direction even from a business analyst perspective.
- **Rich responsible AI concerns** privacy, misdiagnosis risk, and the need for human oversight make this domain excellent for practising ethical AI thinking.

---

## Task 2: Define the Business Problem

### Problem Statement

Hospitals and diagnostic centres receive **hundreds to thousands of medical images** (X-rays, CT scans, MRIs) every day. Currently, a radiologist manually reviews each image in the order it arrives — a largely **first-come, first-served** queue. This creates three serious problems:

| Issue | Impact |
|---|---|
| Critical cases (e.g. suspected pneumothorax, tumour) sit in a long queue | Delayed diagnosis → worse patient outcome |
| Radiologist workload is unsustainable | Fatigue → increased human error rate |
| No intelligent prioritisation of urgent scans | Resources are not allocated where they are needed most |

### Who Are the Users and Stakeholders?

| Stakeholder | Role |
|---|---|
| Radiologist | Primary user reviews AI-flagged scans, confirms or overrides |
| Hospital/Clinic Admin | Wants reduced operational cost and faster patient throughput |
| Patient | Needs timely and accurate diagnosis |
| Healthcare Regulator | Requires clinical validation, audit trails, privacy compliance |

### Current Manual Process

1. Scan arrives from imaging device to PACS (Picture Archiving and Communication System).
2. Scan is added to a queue.
3. Radiologist reviews scans in order.
4. Report is written manually.
5. Report sent to referring doctor.

### Limitations of the Current Process

- **No urgency prioritisation** a scan showing a possible collapsed lung waits alongside a routine follow-up.
- **Purely manual effort** review is slow and does not scale with growing scan volumes.
- **Fatigue and variability** human review quality drops after long shifts.
- **No feedback loop** missed diagnoses are not systematically analysed to improve future performance.

---

## Task 3: Identify the AI Task Type

**Selected AI Task Type: Image Classification**

### What Is Image Classification?

Image classification is the task of assigning a predefined label to an input image. In this case, the model looks at a medical scan and classifies it into one of several categories, for example:

- `URGENT` (pneumothorax, large tumour, fracture, fluid in lungs)
- `REVIEW_SOON` (borderline finding)
- `ROUTINE` (no obvious abnormality)

### Why Is Image Classification Suitable Here?

The reference catalog (`ai_usecase_reference_catalog.csv`) maps the Healthcare medical image triage problem directly to **Image Classification**. This is appropriate because:

1. **Input is a fixed-format image** every X-ray or scan is a 2D image file. The model reads pixels and makes a label prediction.
2. **Output is a category** we want the model to say "this is urgent" or "this is routine", which is a classification output.
3. **Large labelled datasets exist** datasets like CheXNet (112,120 frontal chest X-rays) have been published and can be used for transfer learning.
4. **It directly solves the triage problem** classifying urgency level is exactly what enables intelligent queue prioritisation.

Other task types considered and why they were not chosen:

| Task Type | Reason Not Selected |
|---|---|
| Regression | Would predict a continuous score, harder for clinical staff to act on |
| Object Detection | Identifies *where* something is, not just *what* useful but secondary to triage |
| Anomaly Detection | Better suited to fraud or manufacturing where classes are highly imbalanced; classification is more interpretable here |

---

## Task 4: Data Requirement Plan

### What Data Is Needed?

To train and operate this AI solution, we need two types of data:

**A. Primary Data - Medical Images (Unstructured)**

| Attribute | Detail |
|---|---|
| Type | Chest X-rays, CT scan slices, MRI images |
| Format | DICOM files (standard medical imaging format) |
| Volume required | Minimum 50,000 labelled images to fine-tune a transfer learning model |
| Label (target variable) | Radiologist-confirmed classification: `URGENT`, `REVIEW_SOON`, `ROUTINE` |
| Source | Hospital PACS system, public datasets (CheXNet, NIH Chest X-ray dataset) |

**B. Supporting Data — Structured Patient Records**

| Attribute | Detail |
|---|---|
| Type | Structured tabular data |
| Fields | Patient age, sex, reason for scan, referring doctor's notes, scan date/time |
| Target variable | Same urgency label (links to the image record) |
| Source | Hospital EHR (Electronic Health Record) system |

### Input Features

- Pixel values of the image after normalisation
- Patient age and sex (contextual features)
- Scan type (X-ray vs CT vs MRI)
- Body region scanned (chest, abdomen, etc.)
- Clinical notes keywords (text feature optional)

### Data Collection Method

1. Extract historical scans from PACS system with corresponding radiologist reports.
2. Map radiologist report conclusions to urgency labels (requires a clinical team's input).
3. Anonymise all patient-identifiable information before data enters the AI pipeline (GDPR / HIPAA requirement).
4. Split data: **70% training, 15% validation, 15% test**.

### Data Quality Risks

| Risk | Mitigation |
|---|---|
| Label inconsistency (different radiologists, different labels for similar scans) | Use consensus labelling require 2–3 radiologists to agree on label |
| Class imbalance (`ROUTINE` cases far outnumber `URGENT`) | Apply oversampling (SMOTE) or class-weighted loss function |
| Poor image quality (low-resolution, blurry, incorrectly positioned patient) | Filter or flag low-quality scans; apply augmentation |
| Outdated scans (older equipment with different resolution) | Stratify by equipment type, retrain periodically |
| Missing patient metadata | Use image alone as primary input; treat metadata as optional feature |

---

## Task 5: Model Recommendation

**Recommended Model: ResNet-50 (Transfer Learning)**

### What Is Transfer Learning?

Transfer learning means we take a model that has already been trained on a very large general dataset (ImageNet - 1.2 million images, 1,000 categories) and then *fine-tune* it on our specific healthcare dataset. The model already knows how to detect edges, textures, and shapes - we teach it to apply that knowledge to medical images.

The reference catalog recommends **CNN or transfer learning model** for Healthcare image classification. ResNet-50 is a well-established CNN architecture within this family.

### Why ResNet-50 Specifically?

| Property | Benefit |
|---|---|
| 50-layer deep residual network | Deep enough to learn complex medical patterns; residual connections prevent vanishing gradient |
| Pre-trained on ImageNet | Already has strong general visual understanding; requires less medical training data |
| Widely validated in medical imaging | CheXNet (Stanford) used a similar architecture; strong baseline results available |
| Interpretable with Grad-CAM | Can highlight which pixels drove the classification critical for clinical trust |

### Architecture Summary

```
Input: X-ray image (224 x 224 pixels, normalised)
   |
   v
ResNet-50 Backbone (frozen or partially frozen weights)
   |
   v
Global Average Pooling
   |
   v
Dense Layer (512 units, ReLU activation)
   |
   v
Dropout (rate = 0.3, for regularisation)
   |
   v
Output Layer: Softmax (3 classes: URGENT / REVIEW_SOON / ROUTINE)
```

### Training Approach

- **Phase 1** — Freeze ResNet-50 backbone, train only the new dense output layers for 10 epochs.
- **Phase 2** — Unfreeze the last 20 ResNet layers and fine-tune with a lower learning rate (1e-5) for 20 more epochs.
- **Optimiser:** Adam
- **Loss function:** Categorical cross-entropy with class weights to handle imbalance
- **Data augmentation:** Random horizontal flip, rotation (±10°), brightness adjustment

### Alternatives Considered

| Model | Why Not Selected |
|---|---|
| Feed-forward neural network | Cannot process raw image pixels efficiently; requires manual feature extraction |
| LSTM / RNN | Designed for sequences (text, time series), not images |
| CNN from scratch | Requires far more training data and compute; transfer learning is more practical |

---

## Task 6: Evaluation Plan

### How Will We Know If the Solution Is Working?

We evaluate the model from two angles: **technical accuracy** and **business impact**.

### A. Technical Metrics

| Metric | Target | Why This Metric? |
|---|---|---|
| **Recall (Sensitivity)** for URGENT class | >= 90% | Missing an urgent case is a critical error — we must catch as many as possible |
| **Specificity** for URGENT class | >= 80% | Avoid flagging too many routine cases as urgent (alert fatigue) |
| **AUC (Area Under ROC Curve)** | >= 0.95 | Overall measure of classification quality across all thresholds |
| **F1-Score** (macro average) | >= 0.85 | Balances precision and recall across all three classes |
| **Top-1 Accuracy** | >= 88% | General correctness of all predictions |

> **Note on Recall vs Precision trade-off:** In this medical context, **recall** is more important than **precision**. A false negative (missing an urgent case) is far more dangerous than a false positive (flagging a routine case as urgent). The radiologist can catch false positives during review they cannot recover a missed critical diagnosis.

### B. Business Metrics

| Metric | Baseline (Before AI) | Target (After AI) |
|---|---|---|
| Average triage time per scan | 45–60 minutes | < 5 minutes (automated pre-triage) |
| Time to first review for URGENT cases | Same as routine (queue order) | < 15 minutes from scan arrival |
| Radiologist reviews per day | 80–100 scans | 120–150 scans (via prioritisation efficiency) |
| Radiologist re-read rate (quality check) | 12% | < 5% |

### C. Possible Failure Cases

| Failure | Detection Method |
|---|---|
| Model classifies rare scan type it was not trained on | Monitor confidence scores; low-confidence outputs flagged for mandatory human review |
| Model degrades over time (data drift) | Monthly retraining on new labelled scans; track AUC monthly |
| Bias toward specific patient demographics | Evaluate recall broken down by age, sex, and hospital site |
| PACS integration failure | Fallback to manual queue if AI service is unavailable |

### D. Human Review and Validation Process

- **All URGENT flags** are reviewed by a radiologist immediately. AI decision is shown alongside a Grad-CAM heatmap explaining which region drove the classification.
- **Radiologist can override** any AI decision. Overrides are logged and used in the next retraining cycle.
- **Monthly clinical audit** a random sample of ROUTINE decisions is reviewed to detect false negatives.
- **Regulatory sign-off** the model must pass clinical validation as a medical device before live deployment (CE marking in EU, FDA clearance in USA).

---

## Task 7: Responsible AI Considerations

### Why This Matters

In healthcare, AI errors have direct consequences on human health. A business analyst must think about these risks *before* deployment, not after.

The reference catalog explicitly flags three risks for this domain: **incorrect diagnosis**, **privacy risk**, and the **need for human doctor review**. We expand on all three below.

### Risk Register

| Risk | Description | Likelihood | Severity | Mitigation |
|---|---|---|---|---|
| **Incorrect classification (false negative)** | AI misses an urgent case and it falls into the routine queue | Medium | Critical | Mandatory radiologist review of ALL scans; AI is an assistant, not a decision-maker |
| **Incorrect classification (false positive)** | AI flags too many routine scans as urgent, causing alert fatigue | Medium | High | Tune confidence threshold; monitor false positive rate weekly |
| **Bias in training data** | Model trained mostly on scans from one demographic, hospital, or equipment type — performs worse on others | Medium | High | Audit model recall by subgroup (age, sex, equipment); include diverse training data |
| **Patient privacy risk** | Medical images are highly sensitive personal data | High | Critical | Anonymise all images before AI pipeline; comply with HIPAA/GDPR; no data leaves hospital network |
| **Over-reliance on AI** | Radiologist trusts the AI flag without critical review | Medium | Critical | Training programme for clinical staff; always display confidence score; keep human override mandatory |
| **Model opaqueness** | Radiologist does not understand *why* the AI flagged something | Medium | High | Use Grad-CAM visual explanations; provide confidence percentage |
| **Model staleness** | AI model was trained on older scan data; new diseases or scan equipment not represented | Low-Medium | High | Schedule retraining every 6 months; monitor AUC monthly |
| **Impact on employment** | Staff concerned that AI will replace radiologists | Low | Medium | Position AI as a triage assistant that reduces administrative burden, not a replacement |

### Ethical Principles Applied

- **Transparency** Every AI decision comes with an explanation (Grad-CAM heatmap + confidence score).
- **Accountability** Radiologist is always responsible for the final clinical decision. AI is advisory.
- **Fairness** Regular subgroup performance audits to detect demographic bias.
- **Privacy by design** Data anonymised at source; no patient identifiers enter the model training pipeline.
- **Human oversight** Mandatory human review; no autonomous AI decision-making for clinical outcomes.

---

## Task 8: Final Solution Summary

### One-Page Summary

| Section | Detail |
|---|---|
| **Domain** | Healthcare |
| **Business Problem** | Hospitals receive large volumes of medical scans daily. The current manual, first-come-first-served review process causes critical cases to wait in queue alongside routine ones, risking delayed diagnosis and patient harm. |
| **Proposed AI Solution** | An AI-powered medical image triage system that classifies incoming X-ray and CT scan images into URGENT, REVIEW_SOON, or ROUTINE and automatically reorders the radiologist's queue so critical cases are reviewed first. |
| **AI Task Type** | Image Classification |
| **Required Data** | Labelled medical images from PACS (min. 50,000 scans), patient EHR metadata, historical radiologist reports as labels. Data must be anonymised before entering the AI pipeline. |
| **Model Recommendation** | ResNet-50 fine-tuned via transfer learning on a labelled chest X-ray dataset. Grad-CAM used to provide visual explanations of predictions. |
| **Expected Business Impact** | Triage time reduced from ~45 min to < 5 min per scan; urgent cases reviewed within 15 minutes of arrival; radiologist throughput increased by ~40%. |
| **Key Technical Metrics** | Recall >= 90% for URGENT class, AUC >= 0.95, F1-Score >= 0.85 |
| **Risks** | Misclassification, patient privacy, over-reliance on AI, demographic bias |
| **Mitigation Plan** | Mandatory radiologist review of all AI decisions; Grad-CAM explanations; monthly retraining; HIPAA/GDPR-compliant anonymisation; subgroup bias audits; clinical validation before go-live |


