python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip freeze | Out-File -Encoding utf8 requirements-lock.txt
python -m src.utils.capture_env --smoke-test
