# Install and run the Vite churn dashboard

## Requirements

- Node.js 20.19+ (or 22.12+)
- Python 3.10+
- The included `models/` and `reports/` directories

## 1. Install Python dependencies

From the project directory:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Then install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Install frontend dependencies

```bash
npm install
```

## 3. Start the model API

Open a terminal in the project directory, activate the Python environment, and run:

```bash
python api.py
```

The API listens on `http://localhost:8765`. Keep this terminal open.

## 4. Start the frontend

Open a second terminal in the project directory and run:

```bash
npm run dev
```

Open the local URL Vite prints, usually `http://localhost:5173`. The Vite server forwards API requests to port `8765`.

To stop either service, press `Ctrl+C` in its terminal. Model artifacts and reports are included in the project archive; retraining is not required to launch the dashboard.
