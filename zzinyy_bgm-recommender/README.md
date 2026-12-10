# VINYL MOOD (사진 분위기 분석 & BGM 추천기)

## 1. 프로젝트 소개
사진 한 장을 올리면 AI가 사진의 분위기를 분석해서 어울리는 배경음악(BGM)을 추천해 주는 웹 프로그램입니다.

- **7가지 분위기 분석:** AI 모델(CLIP)이 사진에서 청량함, 감성, 잔잔함, 우울/쓸쓸함, 신남, 몽환적, 웅장함 비율을 계산합니다.
- **무드 유형(MBTI) 진단:** 가장 높게 나온 분위기 조합을 바탕으로 사진의 무드 코드(예: BS-C)와 설명을 보여줍니다.
- **맞춤 노래 3곡 추천:** 120곡이 담긴 플레이리스트에서 사진 분위기에 맞는 노래 3곡을 골라주고, 바로 들을 수 있는 유튜브 검색 버튼을 제공합니다.
- **올블랙 바이닐(LP) 화면:** 회전하는 LP 디자인과 분위기 비율 막대로 결과를 한눈에 볼 수 있습니다.

### 폴더 구성
```text
zzinyy_bgm-recommender/
├── app.py               # 웹 화면을 실행하는 메인 파일
├── mood/
│   ├── __init__.py      # 패키지 인식용 파일
│   ├── clip_mood.py     # AI(CLIP)로 사진의 7가지 분위기 점수를 계산
│   └── recommend.py     # 분위기 점수에 맞춰 유형 진단 및 노래 3곡 추천
├── data/
│   └── playlist.json    # 분위기별 추천 노래 120곡 목록 (제목, 가수)
├── .streamlit/
│   └── config.toml      # 올블랙 다크 테마 설정 파일
├── requirements.txt     # 실행에 필요한 패키지 목록
└── README.md            # 프로젝트 설명서
```

---

## 2. 실행 화면 (데모)
*(여기에 최종 실행 화면 캡처 이미지를 올려주세요)*

---

## 3. 사용한 패키지 및 버전
- **실행 환경:** Windows, Python 3.14.6

| 패키지 / 모델 | 버전 | 역할 |
| :--- | :--- | :--- |
| streamlit | 1.68.0 | 파이썬으로 웹 화면 만들기 |
| transformers | 5.27.0 | AI 이미지 분류 모델(CLIP) 불러오기 |
| torch | 2.15.0+cpu | AI 모델 실행 엔진 |
| pillow | 13.0.0 | 업로드한 사진 파일 열기 |
| openai/clip-vit-base-patch32 | Pre-trained | 사진 분위기를 판별하는 오픈소스 AI 모델 |

### 패키지 설치 방법
```bash
# 1. 가상환경 만들기 및 켜기 (Windows Git Bash)
python -m venv .venv
source .venv/Scripts/activate

# 2. 필요한 패키지 한 번에 설치하기
pip install -r requirements.txt
```

---

## 4. 실행 방법
```bash
cd zzinyy_bgm-recommender
streamlit run app.py
```
1. 위 명령어를 입력하면 웹 브라우저가 자동으로 열립니다.
2. 화면의 업로드 칸에 분석하고 싶은 사진(JPG, PNG)을 올립니다. *(처음 실행할 때는 AI 모델을 받느라 1~2분 정도 걸릴 수 있습니다.)*
3. 분석된 무드 유형과 추천 노래 3곡을 확인하고, YouTube 버튼을 눌러 노래를 감상합니다.

---

## 5. 참고 자료 및 AI 활용 내역
- **Hugging Face Transformers 공식 문서:** https://huggingface.co/docs/transformers
- **OpenAI CLIP 모델 페이지:** https://huggingface.co/openai/clip-vit-base-patch32
- **Streamlit 공식 문서:** https://docs.streamlit.io
- **Pillow 공식 문서:** https://pillow.readthedocs.io
- **AI 활용 내역:** Google Gemini를 사용해 코드 구조 설계, 웹 화면(CSS) 디자인, 오류 수정 및 설명서 작성을 보조받았습니다.
