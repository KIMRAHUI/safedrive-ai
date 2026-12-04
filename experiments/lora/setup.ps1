# SafeDrive AI - LoRA experiment setup (Windows PowerShell)
# Run in D:\safedrive-ai\experiments\lora :  powershell -ExecutionPolicy Bypass -File setup.ps1
# Creates its own .venv here so the backend environment is untouched.
$ErrorActionPreference = "Stop"
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
# CUDA build of PyTorch for RTX 3060 (about 2.5GB download)
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python -m pip install -r requirements.txt
Write-Host "Setup done. Next: .\.venv\Scripts\python 00_check_gpu.py"
