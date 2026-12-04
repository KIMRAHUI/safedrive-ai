# LoRA 실험: "우리 모델"로 신고 초안 쓰기

서비스(Gemini 초안)와 별개인 실험 폴더입니다. 백엔드 코드와 환경을 건드리지 않습니다.

- 모델: Qwen/Qwen3-1.7B (Apache 2.0)
- 장비: RTX 3060 12GB (데스크톱)
- 학습 데이터: Gemini·Claude 출력은 쓰지 않음(약관). 백엔드의 정해진 틀 함수로 생성 + 사람이 다듬은 예시.
- 비교: T18에서 Gemini 초안과 같은 평가셋·같은 검증 규칙 8개로.

## 실행 순서 (VS Code 터미널, 이 폴더에서)
1. `powershell -ExecutionPolicy Bypass -File setup.ps1`  (처음 한 번, 10~20분)
2. `.\.venv\Scripts\python 00_check_gpu.py`  → "CUDA 사용 가능: True" 확인
3. `.\.venv\Scripts\python 01_zero_shot.py`  → 학습 전 출발점. outputs/zero_shot.jsonl
4. (월요일 추가) 02_make_data.py → 03_train_lora.py → 04_eval.py

## 디스크
PyTorch 약 2.5GB + 모델 약 3.5GB(Hugging Face 캐시, 기본 C:\Users\<이름>\.cache\huggingface) + 기타 1~2GB.
C 드라이브가 부족하면 실행 전에 `$env:HF_HOME="D:\hf_cache"` 를 입력하세요.

## 기록
- 2026-10-18: 폴더와 0~1번 스크립트 작성(Claude). 실행 전.
