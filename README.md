# Scenario-Aware Insider Threat Detection with Transformer-Based Analysis & ECOD

An end-to-end machine learning and full-stack security analytics system that detects insider threats from enterprise activity logs and classifies them into three specific attack scenarios—**Privilege Abuse**, **Identity Theft**, and **Data Leakage**—while providing role-level risk intelligence and a real-time **Threat Analysis Dashboard**.

Developed as our B.E. (CSE) Major Project at **Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad** by **V. Sri Sai Sohan** and **A. Ujwal**, under the supervision of **Smt. B. Deepthi**.

---

## Key Contributions & Innovations

1. **Parameter-Free Anomaly Feature Extraction (ECOD):** Replaces Isolation Forest (which requires guessing a fixed contamination rate in advance) with **Empirical Cumulative Distribution Functions-based Outlier Detection (ECOD)** to score volume and inter-event speed anomalies directly from empirical data distributions.
2. **8-Dimensional Behavioral & Semantic Feature Engineering:** Encodes 32.77 million raw CERT r4.2 events (`logon`, `device`, `file`, `email`, `http`) into 14 time-aware activity codes, domain-expert threat keyword flags, normalized inter-event deltas, security-sensitive after-hours flags (eliminating night-shift HTTP browsing bias), and ECOD anomaly flags.
3. **Scenario-Adaptive Class Balancing (SMOTE):** Preserves 100% of normal user behavioral data while oversampling minority attack sequences (`1:1` for Identity Theft; `0.5` ratio for Privilege Abuse and Data Leakage) strictly on the training split—evaluating on **unmodified, real test sets**.
4. **Hybrid Temporal Windowing & Tiered Decision Rule:**
   - Uses **session-based windows** (`logon` to `logoff`) for Identity Theft, cutting mean detection delay by **71.1%** (from 24.0 hours down to **6.94 hours**).
   - Uses **daily windows** with diverse normal-user negatives for Privilege Abuse and Data Leakage.
   - Replaces standard `argmax` with a **specificity-ordered tiered decision rule** (`Data Leakage > 0.95` → `Privilege Abuse > 0.50` → `Identity Theft`), achieving **70/70 (100%)** scenario classification accuracy across all known attackers in CERT r4.2.
5. **Post-Detection LDAP Role Analysis & Full-Stack Dashboard:** Maps detected threats to organizational roles (identifying `ITAdmin` as exclusively tied to Privilege Abuse) and deploys all three Transformer models into a **FastAPI + React** Threat Analysis Dashboard.

---

## Performance Summary (CERT r4.2 Real Test Sets)

| Threat Scenario | Window Type | Accuracy | F1-Score | ROC AUC | Mean Detection Delay |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Privilege Abuse** | Daily Window | 100.0% | 1.0000 | 1.0000 | 20.89 hrs |
| **Identity Theft** | Session Window | 86.34% | 0.7409 | 0.8977 | **6.94 hrs** (-71.1%) |
| **Data Leakage** | Daily Window | 98.69% | 0.7059 | 0.9955 | 19.59 hrs |
| **70-User Classification** | Tiered Rule | **100.0% (70/70)** | — | — | — |

---

## Repository Structure

```text
├── pipeline/
│   ├── ECOD_V2.3.ipynb          # Complete Colab notebook (preprocessing, ECOD, SMOTE, training, evaluation)
│   ├── pipeline.py              # Standalone 20-cell Python pipeline script
│   └── requirements.txt         # ML pipeline dependencies
├── webapp/
│   ├── generate_data.py         # Synthetic CERT-schema sample log generator
│   ├── sample_test_data/        # Sample test CSVs (run generate_data.py to generate http.csv)
│   ├── backend/                 # FastAPI inference & preprocessing server
│   └── frontend/                # React + Vite Threat Analysis Dashboard
├── assets/                      # Architecture diagram & evaluation plots
├── docs/                        # Project thesis report, defense slides, research paper and other documents
└── HOW_TO_RUN.md                # Step-by-step local setup guide for the web application

```

---

## Quick Start: Running the Threat Analysis Dashboard

*(See `HOW_TO_RUN.md` for full setup details and troubleshooting.)*

### 1. Generate Sample HTTP Log Data

*(Excluded from Git due to GitHub's 100 MB file limit)*

```bash
cd webapp
python generate_data.py
```


### 2. Start the FastAPI Backend (Terminal 1)

*(Requires Python 3.10 or 3.11)*

```bash
cd webapp/backend
python -m venv mpvenv
# Windows: mpvenv\Scripts\activate | macOS/Linux: source mpvenv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```


### 3. Start the React Frontend (Terminal 2)

*(Requires Node.js 18+)*

```bash
cd webapp/frontend
npm install
npm run dev
```


Open **`http://localhost:5173`** in your browser, upload the 5 CSV files from `webapp/sample_test_data/`, and click **Run Detection**.

---

## Dataset Reference

Trained and evaluated on the **CMU CERT Insider Threat Test Dataset v4.2** (32.77M events across 1,000 employees over 17 months), publicly available via [CMU KiltHub](https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247).

