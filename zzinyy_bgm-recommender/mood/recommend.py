import json
import random
import urllib.parse
from pathlib import Path

# 7가지 분위기별 MBTI식 알파벳 코드 및 설명
MOOD_META = {
    "잔잔함": ("C", "Calm", "고요한 여백을 사랑하는 미니멀리스트", "#64B5F6"),
    "신남": ("E", "Energetic", "리듬과 에너지를 끌어올리는 무드메이커", "#FF7043"),
    "감성": ("S", "Sentimental", "따뜻한 온기와 여운을 기록하는 감성파", "#BA68C8"),
    "웅장함": ("G", "Grand", "압도적 스케일과 서사를 품은 시네마틱", "#FFD54F"),
    "몽환적": ("D", "Dreamy", "현실과 꿈의 경계를 걷는 몽환적 몽상가", "#7986CB"),
    "청량함": ("B", "Breezy", "맑은 공기와 바람을 닮은 청량 스포티", "#4DD0E1"),
    "우울/쓸쓸함": ("M", "Melancholic", "깊은 사색과 새벽 공기에 젖는 고독한 낭만파", "#90A4AE"),
}


def load_playlist(file_path="data/playlist.json"):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError("플레이리스트 파일(data/playlist.json)을 찾을 수 없습니다.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_platform_links(title, artist):
    """유튜브, 스포티파이, 애플뮤직 검색 링크를 동시에 생성"""
    query = urllib.parse.quote(f"{title} {artist}")
    return {
        "youtube": f"https://www.youtube.com/results?search_query={query}",
        "spotify": f"https://open.spotify.com/search/{query}",
        "apple": f"https://music.apple.com/kr/search?term={query}",
    }


def classify_mood_profile(scores):
    """7가지 비율(scores)을 분석해 MBTI식 유형 코드, 결론 문장, 플레이리스트 키를 반환"""
    sorted_moods = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top1_mood, top1_val = sorted_moods[0]
    top2_mood, top2_val = sorted_moods[1]
    top3_mood, _ = sorted_moods[2]

    c1, en1, desc1, color1 = MOOD_META[top1_mood]
    c2, en2, _, _ = MOOD_META[top2_mood]
    c3, _, _, _ = MOOD_META[top3_mood]

    mbti_code = f"{c1}{c2}-{c3}"

    if top1_val >= 0.35:
        preset_key = f"{top1_mood}_단독"
        type_title = f"순수 {top1_mood} ({en1}) 타입"
        conclusion = (
            f"사진에서 '{top1_mood}' 기운이 {top1_val*100:.1f}%로 압도적입니다. "
            f"{desc1} 무드의 사운드가 공간감을 완성해 줍니다."
        )
        curation_reason = (
            f"지배적인 '{top1_mood}({top1_val*100:.1f}%)' 결에 몰입할 수 있도록 "
            f"해당 무드의 정수를 담은 트랙으로 큐레이션했습니다."
        )
    else:
        preset_key = f"{top1_mood}+{top2_mood}"
        type_title = f"{top1_mood} × {top2_mood} ({en1}-{en2}) 타입"
        conclusion = (
            f"'{top1_mood}({top1_val*100:.1f}%)'을 중심으로 '{top2_mood}({top2_val*100:.1f}%)' 색채가 겹쳐 있습니다. "
            f"{desc1} 감각에 은은한 {top2_mood} 뉘앙스를 더한 선곡입니다."
        )
        curation_reason = (
            f"1순위 '{top1_mood}({top1_val*100:.1f}%)'와 2순위 '{top2_mood}({top2_val*100:.1f}%)'의 "
            f"비율 밸런스에 맞춰 두 분위기가 교차하는 곡을 선별했습니다."
        )

    return {
        "mbti_code": mbti_code,
        "type_title": type_title,
        "conclusion": conclusion,
        "curation_reason": curation_reason,
        "accent_color": color1,
        "preset_key": preset_key,
        "fallback_keys": [f"{top2_mood}+{top1_mood}", f"{top1_mood}_단독"],
        "top3": sorted_moods[:3],
    }


def recommend_by_scores(scores, file_path="data/playlist.json", count=3):
    """7가지 비율 분석 결과에 맞는 세부 기준 노래 3곡과 플랫폼 링크, 추천 이유를 반환"""
    playlist = load_playlist(file_path)
    profile = classify_mood_profile(scores)

    candidates = [profile["preset_key"]] + profile["fallback_keys"]
    songs = []
    for key in candidates:
        if key in playlist and playlist[key]:
            songs = playlist[key]
            break

    picked = random.sample(songs, min(count, len(songs)))
    results = []
    for song in picked:
        title = song.get("title", "제목 없음")
        artist = song.get("artist", "가수 미상")
        results.append(
            {
                "title": title,
                "artist": artist,
                "links": make_platform_links(title, artist),
                "tag": f"#{profile['preset_key'].replace('+', ' #')}",
            }
        )
    return profile, results


def fetch_album_cover(title, artist):
    """iTunes 공개 API에서 앨범 커버 썸네일 URL을 가져오는 함수 (없으면 None 반환)"""
    import urllib.request

    query = urllib.parse.quote(f"{title} {artist}")
    url = f"https://itunes.apple.com/search?term={query}&entity=song&limit=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results", [])
            if results and results[0].get("artworkUrl100"):
                return results[0]["artworkUrl100"]
    except Exception:
        pass
    return None


def fetch_album_cover(title, artist):
    """iTunes 공개 API에서 앨범 커버 썸네일 URL을 가져오는 함수 (없으면 None 반환)"""
    import urllib.request

    query = urllib.parse.quote(f"{title} {artist}")
    url = f"https://itunes.apple.com/search?term={query}&entity=song&limit=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results", [])
            if results and results[0].get("artworkUrl100"):
                return results[0]["artworkUrl100"]
    except Exception:
        pass
    return None
