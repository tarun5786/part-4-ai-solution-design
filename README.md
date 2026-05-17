# AI Solution Design

## Medical Image Triage - Healthcare Domain

---

## What This Repository Contains

```
part-4-ai-solution-design/
├── README.md                        ← You are here (approach, steps, results)
├── solution_report.md               ← Full 8-task analysis report
└── diagrams/
    └── solution_architecture.png    ← End-to-end system architecture diagram
```

---

## My Approach: How I Thought About This Problem

I approached this assignment as a **beginner-to-intermediate business analyst** someone who understands business problems and can describe AI solutions clearly, without necessarily being a deep technical expert.

My thinking process followed three stages:

**Stage 1, Understand the reference catalog first**

Before picking a domain, I read all rows of `ai_usecase_reference_catalog.csv`. The catalog gives:
- A mapped AI task type for each domain
- A candidate model family
- Known evaluation metrics
- A named responsible AI risk

This was my anchor. It meant I did not have to guess I had a structured reference to validate my choices against.

**Stage 2, Choose a domain that tells a real story**

I chose **Healthcare** because:
- The business problem is real and urgent (radiology backlog is a global issue)
- The AI task type (Image Classification) is one of the clearest mappings in the catalog
- It has strong ethical dimensions, which makes for a more complete analysis
- The data requirements are concrete and easy to describe

**Stage 3, Build the solution top-down, business first**

I defined the business problem and stakeholders before thinking about the model. This is the correct business analyst approach the model choice should *follow from* the problem, not the other way around.

---

## Steps Taken (Task by Task)

| Task | What I Did | Key Decision |
|---|---|---|
| **Task 1** | Reviewed all 10 domains in the CSV | Selected Healthcare strongest business case + clear AI mapping |
| **Task 2** | Defined the problem, users, current process, and its limitations | Framed around the radiology queue backlog, not just "detect disease" |
| **Task 3** | Identified Image Classification as the AI task | Justified why regression/anomaly detection are less suitable here |
| **Task 4** | Built a full data plan including input features, data types, collection method, quality risks | Identified DICOM image format + patient EHR as two data sources |
| **Task 5** | Recommended ResNet-50 with transfer learning | Explained why a CNN pre-trained on ImageNet is the right starting point; described the two-phase fine-tuning strategy |
| **Task 6** | Defined both technical and business metrics | Prioritised Recall over Precision a critical distinction in healthcare |
| **Task 7** | Created a full risk register (8 risks) with mitigation strategies | Identified privacy, misclassification, over-reliance, and bias as the top four concerns |
| **Task 8** | Wrote a one-page summary table | All key information at a glance for a non-technical stakeholder |

---

## Results: What the Solution Looks Like

### The Core Idea (in plain English)

> When a scan arrives at the hospital, the AI system looks at it instantly, assigns an urgency label (URGENT / REVIEW SOON / ROUTINE), and reorders the radiologist's queue so the most critical patients are seen first.

### System Architecture

See `diagrams/solution_architecture.png` for the full end-to-end flow. In summary:

```
Hospital PACS (scans) + EHR (patient data) + Radiologist Labels (history)
        |
        v
  Pre-processing: image normalisation, feature engineering, train/test split
        |
        v
  ResNet-50 Transfer Learning Model
  (fine-tuned on labelled chest X-ray dataset)
        |
        v
  Output: URGENT FLAG | Confidence Score | Routine Review
        |
        v
  Action: Radiologist Alert | Human Override | KPI Dashboard
```

### Expected Business Impact

| Metric | Before AI | After AI |
|---|---|---|
| Triage time per scan | 45–60 minutes | < 5 minutes |
| Time to review URGENT cases | Same as routine (queue order) | < 15 minutes from scan arrival |
| Radiologist throughput (scans/day) | 80–100 | 120–150 |
| Missed critical cases (false negatives) | Unknown / undertracked | Tracked; recall target >= 90% |

### Model Choice Summary

| Property | Value |
|---|---|
| Model | ResNet-50 |
| Training strategy | Transfer learning (ImageNet pre-training + domain fine-tuning) |
| Target recall for URGENT class | >= 90% |
| Target AUC | >= 0.95 |
| Explainability method | Grad-CAM heatmaps |

---

## Key Observations and Learnings

### 1. The Reference Catalog Is a Shortcut Use It

The `ai_usecase_reference_catalog.csv` is not just background reading. Every column (ai_task_type, candidate_model, evaluation_metrics, responsible_ai_risk) directly answers one of the 8 tasks. Reading it carefully cut down ambiguity significantly.

### 2. Healthcare Demands a "Recall First" Mindset

In most classification problems, you try to balance precision and recall. In healthcare triage, the cost of a **false negative** (missing an urgent case) is vastly higher than a **false positive** (over-flagging a routine case). A radiologist can catch a false positive in seconds — they cannot recover from a delayed diagnosis. This asymmetry changes how you set your evaluation targets.

### 3. Transfer Learning Is the Realistic Starting Point — Not Training from Scratch

A beginner analyst might think "we need to build our own model from scratch." In practice, medical AI teams almost always start with a pre-trained CNN (like ResNet or DenseNet) and fine-tune it on their specific dataset. The catalog's recommendation of "CNN or transfer learning model" reflects real industry practice.

### 4. Responsible AI Is Not Just a Checklist

It is easy to list "bias" and "privacy" as generic risks. The more useful exercise is to think through *how* bias could appear (e.g. the model was trained mostly on scans from Western hospitals and performs worse on South Asian patient demographics) and *what specifically* you would do about it (subgroup recall audits, diverse training data sourcing). This specificity is what separates a serious responsible AI plan from a surface-level one.

### 5. The Radiologist Is a Partner, Not a Gatekeeper

The best framing for this solution is that the AI is an intelligent assistant that triages the queue — it never makes a final clinical decision. Every AI output requires a radiologist to confirm or override. This human-in-the-loop design is both ethically correct and practically important for regulatory approval (FDA, CE marking require this for medical AI).

### 6. Business Metrics Matter as Much as Technical Ones

Accuracy of 92% sounds impressive in isolation. But the business stakeholder wants to know: *How much faster are we treating patients? How many radiologist hours are saved? What is the cost reduction?* Defining business metrics (triage time, throughput, radiologist fatigue) alongside technical ones (recall, AUC) is essential for a business analyst.

---

## Reference

- **Data source used:** https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing  
-  `ai_usecase_reference_catalog.csv` — Healthcare row
  - AI Task: Image Classification
  - Model: CNN or transfer learning model
  - Metrics: Recall, sensitivity, review time reduction
  - Risk: Incorrect diagnosis, privacy risk, need human doctor review

- **Architecture in diagram:** `diagrams/solution_architecture.png`

- **Full task analysis:** `solution_report.md`

