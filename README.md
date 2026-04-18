# LegalBERT Contract Clause Classifier

Fine-tuning LegalBERT on the CUAD dataset for multi-class
contract clause classification using LoRA (Parameter-Efficient
Fine-Tuning). This project is the Module 1 Capstone for the
LLMED (LLM Engineering & Deployment) Certification Program
by Ready Tensor.

---

## 🎯 Project Overview

Contract clause classification is a critical task in legal
NLP — automatically identifying the type of clause in a
contract can save lawyers hours of manual review.

This project fine-tunes
[`nlpaueb/legal-bert-base-uncased`](https://huggingface.co/nlpaueb/legal-bert-base-uncased)
using LoRA adapters on the
[CUAD dataset](https://huggingface.co/datasets/theatticusproject/cuad-qa),
which contains 41 expert-labelled clause types across
hundreds of commercial contracts.

### Key Results

| Metric | Baseline (untrained) | Fine-Tuned |
|---|---|---|
| Accuracy | 3.28% | **71.46%** |
| Weighted F1 | 0.0082 | **0.6771** |
| Macro F1 | 0.0053 | **0.5016** |

---

## 📁 Repository Structure

```
├── finetuning.ipynb          # Main training notebook
├── requirements.txt          # Python dependencies
├── label_mapping.json        # Label ID → clause type mapping
└── README.md                 # This file
```

---

## 🗂️ Dataset

- **Source:** [CUAD dataset](https://huggingface.co/datasets/theatticusproject/cuad-qa)
  via Hugging Face Datasets
- **Task:** Multi-class sequence classification (41 clause types)
- **Train size:** ~7,930 examples
- **Test size:** 1,983 examples
- **Split strategy:** Stratified 80/20 split (random_state=42)
- **Hosted on Kaggle:**
  [kvmokshithrao/contract-clauses-dataset](https://www.kaggle.com/datasets/kvmokshithrao/contract-clauses-dataset)

---

## 🏗️ Model Architecture

| Property | Value |
|---|---|
| Base model | `nlpaueb/legal-bert-base-uncased` |
| Adapter type | LoRA (PEFT) |
| Task | Multi-class sequence classification |
| Classes | 41 CUAD clause types |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.1 |
| Target modules | `query`, `value` |
| Max sequence length | 256 tokens |

---

## ⚙️ Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 |
| Learning rate | 2e-4 |
| Batch size | 16 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Optimizer | AdamW |
| Hardware | Kaggle GPU (T4) |
| Framework | HuggingFace Transformers + PEFT |
| Experiment tracking | Weights & Biases |

---

## 📈 Training Curve

| Epoch | Train Loss | Val Loss | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| 1 | 5.992 | 4.285 | 43.22% | 0.316 | 0.158 |
| 2 | 2.881 | 2.485 | 65.81% | 0.601 | 0.382 |
| 3 | 2.203 | 2.124 | 69.79% | 0.651 | 0.448 |
| 4 | 1.958 | 2.005 | 71.05% | 0.668 | 0.488 |
| 5 | 1.852 | 1.944 | **71.46%** | **0.677** | **0.502** |

---

## 🧠 General Benchmark — Catastrophic Forgetting Check

Evaluated on a 100-sample subset of MMLU Abstract Algebra
to verify general language ability was retained after
domain-specific fine-tuning:

| Model | MMLU Accuracy |
|---|---|
| Base model (untrained) | 19.00% |
| Fine-tuned model | **24.00%** |

✅ No catastrophic forgetting detected — the fine-tuned
model actually improved by 5% on the general benchmark.

---

## 🔍 Example Predictions

| Clause | Predicted Type | Confidence |
|---|---|---|
| "Either party may terminate this Agreement upon 30 days written notice." | Termination for Convenience | 79.50% ✅ |
| "Licensee shall not transfer or sublicense any rights granted herein." | Anti-Assignment | 61.04% ✅ |
| "This Agreement shall be governed by the laws of California." | Governing Law | 96.87% ✅ |
| "The Company shall maintain insurance coverage of at least $1,000,000." | Insurance | 97.44% ✅ |
| "Neither party shall disclose confidential information to third parties." | Anti-Assignment | 41.98% ⚠️ |

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/legalbert-contract-clause-classification
cd legalbert-contract-clause-classification
pip install -r requirements.txt
```

### Run Inference

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# Load model
base_model_id = "nlpaueb/legal-bert-base-uncased"
adapter_id = "Mokshith31/legalbert-contract-clause-classification"

tokenizer = AutoTokenizer.from_pretrained(base_model_id)
base_model = AutoModelForSequenceClassification.from_pretrained(
    base_model_id, num_labels=41
)
model = PeftModel.from_pretrained(base_model, adapter_id)
model.eval()

# Label mapping
id2label = {
    0: "Document Name", 1: "Parties", 2: "Agreement Date",
    3: "Effective Date", 4: "Expiration Date", 5: "Renewal Term",
    6: "Notice Period to Terminate Renewal", 7: "Governing Law",
    8: "Most Favored Nation", 9: "Non-Compete", 10: "Exclusivity",
    11: "No-Solicit of Customers", 12: "No-Solicit of Employees",
    13: "Non-Disparagement", 14: "Termination for Convenience",
    15: "ROFR / ROFO / ROFN", 16: "Change of Control",
    17: "Anti-Assignment", 18: "Revenue / Profit Sharing",
    19: "Price Restriction", 20: "Minimum Commitment",
    21: "Volume Restriction", 22: "IP Ownership Assignment",
    23: "Joint IP Ownership", 24: "License Grant",
    25: "Non-Transferable License", 26: "Affiliate License-Licensor",
    27: "Affiliate License-Licensee",
    28: "Unlimited / All-You-Can-Eat License",
    29: "Irrevocable or Perpetual License", 30: "Source Code Escrow",
    31: "Post-Termination Services", 32: "Audit Rights",
    33: "Uncapped Liability", 34: "Cap on Liability",
    35: "Liquidated Damages", 36: "Warranty Duration",
    37: "Insurance", 38: "Covenant Not to Sue",
    39: "Third Party Beneficiary", 40: "Other"
}

# Run inference
clause = "This Agreement shall be governed by the laws of California."

inputs = tokenizer(
    clause,
    return_tensors="pt",
    truncation=True,
    max_length=256
)

with torch.no_grad():
    outputs = model(**inputs)

probs = torch.softmax(outputs.logits, dim=1)
pred_id = outputs.logits.argmax(dim=-1).item()
confidence = probs.max().item()

print(f"Predicted clause type : {id2label[pred_id]}")
print(f"Confidence            : {confidence:.2%}")
```

### Reproduce Training

1. Upload your dataset to Kaggle as
   `kvmokshithrao/contract-clauses-dataset`
2. Open `finetuning.ipynb` on Kaggle
3. Enable GPU accelerator (T4)
4. Add your W&B API key in Kaggle Secrets as `WANDB_API_KEY`
5. Run all cells top to bottom

---

## 📦 Dependencies

```
transformers
datasets
accelerate
peft==0.18.1
wandb
scikit-learn
torch
huggingface-hub
tokenizers
numpy
pandas
```

Full pinned versions are in `requirements.txt`.

---

## 🔗 Links

| Resource | Link |
|---|---|
| 🤗 HuggingFace Model | [Mokshith31/legalbert-contract-clause-classification](https://huggingface.co/Mokshith31/legalbert-contract-clause-classification) |
| 📊 W&B Experiment Tracking | [contract-intelligence project](https://wandb.ai/mokshithrao87-international-instute-of-information-techn/contract-intelligence) |
| 📂 Kaggle Dataset | [kvmokshithrao/contract-clauses-dataset](https://www.kaggle.com/datasets/kvmokshithrao/contract-clauses-dataset) |
| 📓 Kaggle Notebook | [kvmokshithrao/finetuning](https://www.kaggle.com/code/kvmokshithrao/finetuning) |
| 📄 CUAD Paper | [arXiv:2103.06268](https://arxiv.org/abs/2103.06268) |

---

## ⚠️ Limitations

- Trained on **English-language commercial contracts** only.
  Performance may degrade on employment, real estate, or
  non-US contract styles.
- Some CUAD classes have very **few training examples**
  (e.g. Agreement Date has only 1 sample). Classes 0, 1, 2,
  7, 9, 21, 22, 27, 37, 38 scored F1 = 0.00 due to
  insufficient data.
- Max sequence length is **256 tokens** — longer clauses
  will be truncated.
- **Not a substitute for legal advice.** Always review
  predictions with qualified legal professionals.

---

## 📜 Citation

```bibtex
@article{hendrycks2021cuad,
  title={CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review},
  author={Hendrycks, Dan and Burns, Collin and Chen, Anya and Ball, Spencer},
  journal={arXiv preprint arXiv:2103.06268},
  year={2021}
}

@inproceedings{chalkidis-etal-2020-legal,
  title={LEGAL-BERT: The Muppets straight out of Law School},
  author={Chalkidis, Ilias and Fergadiotis, Manos and
          Malakasiotis, Prodromos and Aletras, Nikolaos
          and Androutsopoulos, Ion},
  booktitle={Findings of EMNLP},
  year={2020}
}
```

---

## 👤 Author

**K.V. Mokshith Rao**  
LLMED Certification Program — Module 1 Capstone  
Ready Tensor
