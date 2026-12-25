#!/usr/bin/env bash
# 간호사 화면을 이 PC의 http://localhost:8501 에 띄운다. 먼저 python -m backend.app.nurse_main
# 가상환경 만들기: python3 -m venv venvs/nurse && env -u PYTHONPATH venvs/nurse/bin/pip install -r venvs/nurse.requirements.txt
cd "$(dirname "$0")/.."
exec env -u PYTHONPATH venvs/nurse/bin/python -m streamlit run frontend/nurse.py --server.address localhost --server.headless true --browser.gatherUsageStats false --client.toolbarMode minimal "$@"
