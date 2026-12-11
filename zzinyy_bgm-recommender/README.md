# VINYL MOOD (사진 분위기 분석 & BGM 추천기)

## 1. 프로젝트 소개
사진 한 장을 올리면 AI가 사진의 분위기를 분석해서 어울리는 배경음악(BGM)을 추천해 주는 웹 프로그램입니다.

- **7가지 분위기 분석:** OpenAI CLIP 모델(`openai/clip-vit-base-patch32`)이 사진에서 `청량함, 감성, 잔잔함, 우울/쓸쓸함, 신남, 몽환적, 웅장함` 비율을 계산합니다.
- **무드 유형(MBTI) 진단:** 상위 분위기 조합을 바탕으로 사진의 무드 유형 코드와 설명을 보여줍니다.
- **맞춤 노래 3곡 추천:** 120곡이 담긴 플레이리스트(`data/playlist.json`)에서 사진 분위기에 맞는 노래 3곡을 골라주고, 바로 찾을 수 있는 검색 링크(YouTube 등)를 제공합니다.
- **올블랙 바이닐(LP) 화면:** 회전하는 LP 디자인과 7가지 분위기 비율 막대로 결과를 한눈에 볼 수 있습니다.

### 폴더 구성
```text
zzinyy_bgm-recommender/
├── app.py               # Streamlit 웹 화면 실행 메인 파일
├── mood/
│   ├── __init__.py      # 커스텀 패키지 초기화 파일
│   ├── clip_mood.py     # CLIPModel로 사진의 7가지 분위기 점수 계산
│   └── recommend.py     # 무드 유형 진단, 3곡 추천 및 검색 링크 생성
├── data/
│   └── playlist.json    # 24개 분위기/조합별 추천 노래 120곡 목록
├── .streamlit/
│   └── config.toml      # 올블랙 다크 테마, 상단 툴바 및 업로드 설정
├── requirements.txt     # 실행에 필요한 패키지 및 버전 목록
└── README.md            # 프로젝트 설명서
```

---

## 2. 실행 화면 (데모)
<img width="1288" height="882" alt="image" src="https://github.com/user-attachments/assets/64fae41d-472e-43c1-b623-838f64f54d9d" />
<img width="1079" height="433" alt="image" src="https://github.com/user-attachments/assets/c67ea6d0-91e2-4b15-8a27-09948ab60752" />



---

## 3. 사용한 패키지 및 버전
- **실행 환경:** Windows (CPU), Python `3.14.6`

| 패키지 / 모델 | 버전 | 역할 |
| :--- | :--- | :--- |
| `streamlit` | `1.68.0` | 파이썬 기반 웹 화면 구현 |
| `transformers` | `5.27.0` | Hugging Face CLIP 모델 및 프로세서 로드 |
| `torch` | `2.15.0+cpu` | PyTorch CPU 기반 AI 모델 추론 |
| `pillow` | `13.0.0` | 업로드 이미지 파일 열기 및 RGB 변환 |
| `openai/clip-vit-base-patch32` | Pre-trained | 사진 분위기를 판별하는 오픈소스 AI 모델 |

### 패키지 설치 방법
```bash
# 1. 프로젝트 폴더로 이동
cd zzinyy_bgm-recommender

# 2. 가상환경 생성 및 활성화 (Windows Git Bash 기준)
python -m venv .venv
source .venv/Scripts/activate

# 3. 필수 패키지 설치 (PyTorch CPU 전용 인덱스 포함)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

---

## 4. 실행 방법
```bash
# zzinyy_bgm-recommender 폴더(가상환경 활성화 상태)에서 실행
streamlit run app.py
```
1. 위 명령어를 입력하면 브라우저에서 웹 화면이 열립니다.
2. 업로드 칸에 분석할 사진(`JPG`, `PNG`)을 올립니다. *(최초 실행 시 CLIP 모델 다운로드로 1~2분 정도 걸릴 수 있습니다.)*
3. 분석된 무드 유형, 7가지 분위기 스펙트럼, 추천 노래 3곡을 확인하고 `YouTube` 버튼으로 노래를 검색합니다.

---

## 5. 참고 자료 및 AI 활용 내역
- **Hugging Face Transformers 공식 문서:** https://huggingface.co/docs/transformers
- **OpenAI CLIP 모델 페이지:** https://huggingface.co/openai/clip-vit-base-patch32
- **Streamlit 공식 문서:** https://docs.streamlit.io
- **Pillow 공식 문서:** https://pillow.readthedocs.io
- **AI 활용 내역:** Google Gemini를 사용해 코드 구조 설계, 웹 화면(CSS) 디자인, 오류 디버깅 및 설명서 작성을 보조받았습니다.
