# How to Run — Threat Analysis Dashboard

Follow these steps to run the **Scenario-Aware Insider Threat Detection Web Application** locally.

---

## Prerequisites

- **Python 3.10 or 3.11** *(Required — TensorFlow does not support Python 3.13+)*
- **Node.js 18+** (with `npm`)

---

## Step 1: Verify Trained Models & Sample Test Data

1. **Check Trained Models:** Ensure all three `.keras` model files are present inside `webapp/backend/models/`:
   - `best_data_leakage.keras`
   - `best_identity_theft .keras`
   - `best_privilege_abuse .keras`
   *(Note: Keep the exact filenames as-is, including spacing.)*
2. **Generate Sample HTTP Log Data** *(if `http.csv` is not already inside `webapp/sample_test_data/`)*:
   
```bash
   cd webapp
   python generate_data.py
   

```

---

## Step 2: Start the Backend Server (Terminal 1)

Open a terminal in the project root and run:

```bash
cd webapp/backend
python -m venv mpvenv

```

Activate the virtual environment:

* **Windows (PowerShell):**

```powershell
  mpvenv\Scripts\activate
  

```

* **macOS / Linux:**

```bash
  source mpvenv/bin/activate
  

```

Install dependencies and launch FastAPI:

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

```

---

## Step 3: Start the Frontend Dashboard (Terminal 2)

Open a **second terminal** (keep Terminal 1 running) and run:

```bash
cd webapp/frontend
npm install
npm run dev

```

---

## Step 4: Run Threat Detection in Browser

1. Open **`http://localhost:5173`** in your browser.
2. Upload the 5 CERT-schema CSV files (`logon.csv`, `device.csv`, `file.csv`, `http.csv`, `email(1).csv`) from `webapp/sample_test_data/`.
3. Click **Run Detection** to view per-user threat probability scores across **Data Leakage**, **Identity Theft**, and **Privilege Abuse**.

---

## Troubleshooting

* **Two terminals must stay open simultaneously:** Terminal 1 runs the FastAPI backend (`port 8000`) and Terminal 2 runs the React/Vite frontend (`port 5173`).
* **Windows PowerShell script execution error:** If `mpvenv\Scripts\activate` fails with a permissions error, run:

```powershell
  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
  

```

* **Python version mismatch:** If `pip install -r requirements.txt` fails on `tensorflow`, check `python --version` and switch to **Python 3.10 or 3.11**.

