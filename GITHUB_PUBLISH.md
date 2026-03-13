# GitHub Publish Checklist

## 1) Initialize Local Repo
Run these commands in this folder:

git init
git add .
git commit -m "Hackathon: conversational BI dashboard prototype"

## 2) Create GitHub Repository
- Go to GitHub and create a new public repository.
- Suggested name: conversational-bi-dashboard-hackathon
- Do not initialize with README on GitHub (local project already has one).

## 3) Connect and Push
Replace placeholders and run:

git remote add origin https://github.com/<your-username>/conversational-bi-dashboard-hackathon.git
git branch -M main
git push -u origin main

## 4) Verify Submission Assets
- README includes setup + architecture + demo queries.
- app.py runs with streamlit.
- requirements.txt installs successfully.
- PRESENTATION_SCRIPT.md is ready for your 10-minute demo.

## 5) Final Submission Link
Copy your final public repository URL and submit it.
