Fake News Detection Streamlit App

This folder contains the Streamlit app and inference pipeline for the DistilBERT model trained on the fake and real news dataset.

Contents:
- model folder (trained model files, large)
- tokenizer folder
- inference_pipeline.py
- app.py
- requirements.txt
- .gitignore

Deployment Options:

Option A: Use Hugging Face Hub
Upload model and tokenizer to Hugging Face Hub, then load them inside inference_pipeline.py using AutoModel and AutoTokenizer.

Option B: Use Git LFS
Track large model files using git lfs track "model/*" and push to GitHub.

Option C: Download at Runtime
Upload model to Google Drive or S3 and download on app startup.

Streamlit Cloud Deployment Steps:
1. Push repository to GitHub.
2. On share.streamlit.io create a new app.
3. Set the app entry point to app.py.
4. Deploy.

Notes for Report:
Include GitHub repo link and video link on the first page as required.
