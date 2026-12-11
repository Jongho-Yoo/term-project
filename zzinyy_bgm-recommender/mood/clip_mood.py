import sys
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch32"

# 7가지 기본 분위기 및 CLIP 영어 프롬프트 매핑
MOOD_PROMPTS = {
    "잔잔함": "a calm, peaceful, serene, minimalist quiet atmosphere",
    "신남": "an energetic, upbeat, lively, vibrant party atmosphere",
    "감성": "a warm, nostalgic, sentimental, cozy emotional atmosphere",
    "웅장함": "a grand, epic, majestic, dramatic cinematic landscape",
    "몽환적": "a dreamy, surreal, ethereal, liminal neon night atmosphere",
    "청량함": "a refreshing, bright, breezy, clear summer ocean sky",
    "우울/쓸쓸함": "a melancholic, lonely, rainy, moody somber atmosphere",
}


def load_clip_model():
    """CLIP 모델과 전처리기를 불러오는 함수"""
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID)
    model.eval()
    return processor, model


def analyze_mood(image_input, model_bundle=None):
    """이미지에서 7가지 분위기 각각의 비율(합계 1.0)을 반환하는 함수"""
    if isinstance(image_input, (str, bytes)):
        image = Image.open(image_input).convert("RGB")
    else:
        image = image_input.convert("RGB")

    if model_bundle is None:
        processor, model = load_clip_model()
    else:
        processor, model = model_bundle

    labels = list(MOOD_PROMPTS.keys())
    prompts = list(MOOD_PROMPTS.values())

    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0].tolist()

    scores = {label: float(prob) for label, prob in zip(labels, probs)}
    best_mood = max(scores, key=scores.get)
    return best_mood, scores


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python mood/clip_mood.py <이미지경로>")
        sys.exit(1)
    mood, result = analyze_mood(sys.argv[1])
    print("대표 분위기:", mood)
    print("분위기별 비율:", {k: f"{v*100:.1f}%" for k, v in result.items()})
