from PIL import Image, UnidentifiedImageError
from transformers import pipeline

# 영어 보기 문장(CLIP에 전달)과 한국어 분위기 이름(화면에 표시) 대응표
MOOD_LABELS = {
    "a calm, peaceful, quiet and relaxing scene": "잔잔함",
    "an energetic, cheerful, bright and exciting party scene": "신남",
    "an emotional, nostalgic, warm and sentimental aesthetic scene": "감성",
    "a grand, epic, majestic and dramatic landscape scene": "웅장함",
}

MODEL_NAME = "openai/clip-vit-base-patch32"


def load_clip_model():
    """CLIP 분위기 분류 AI 모델을 불러오는 함수"""
    try:
        return pipeline("zero-shot-image-classification", model=MODEL_NAME)
    except Exception as e:
        raise RuntimeError(
            "AI 모델을 불러오지 못했습니다. 인터넷 연결을 확인한 뒤 다시 시도해 주세요."
        ) from e


def analyze_mood(image, classifier):
    """사진(Pillow 이미지)을 분석해 대표 분위기와 점수 딕셔너리를 돌려주는 함수"""
    if not isinstance(image, Image.Image):
        raise ValueError("올바른 이미지 파일이 아닙니다.")

    english_labels = list(MOOD_LABELS.keys())
    results = classifier(image, candidate_labels=english_labels)

    # 영어 결과를 한국어 분위기 이름과 점수(0~1)로 정리
    scores = {}
    for item in results:
        ko_label = MOOD_LABELS[item["label"]]
        scores[ko_label] = round(item["score"], 4)

    # 가장 점수가 높은 분위기 1개 찾기
    best_mood = max(scores, key=scores.get)
    return best_mood, scores


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("사용법: python mood/clip_mood.py samples/사진이름.jpg")
        sys.exit(1)

    try:
        img = Image.open(sys.argv[1]).convert("RGB")
        model = load_clip_model()
        top_mood, mood_scores = analyze_mood(img, model)
        print("대표 분위기:", top_mood)
        print("분위기별 점수:", mood_scores)
    except FileNotFoundError:
        print("오류: 지정한 사진 파일을 찾을 수 없습니다.")
    except UnidentifiedImageError:
        print("오류: 이미지 파일이 아니거나 손상된 파일입니다.")
    except Exception as e:
        print("오류:", e)
