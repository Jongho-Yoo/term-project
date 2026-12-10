import json
import random
import urllib.parse
from pathlib import Path


def load_playlist(file_path="data/playlist.json"):
    """JSON 플레이리스트 파일을 읽어 딕셔너리로 돌려주는 함수"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            "플레이리스트 파일(data/playlist.json)을 찾을 수 없습니다."
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            "플레이리스트 JSON 형식이 올바르지 않습니다. 쉼표와 따옴표를 확인해 주세요."
        ) from e


def make_youtube_link(title, artist):
    """노래 제목과 가수로 유튜브 검색 링크를 만드는 함수"""
    query = urllib.parse.quote(f"{title} {artist}")
    return f"https://www.youtube.com/results?search_query={query}"


def recommend_songs(mood, file_path="data/playlist.json", count=3):
    """선택된 분위기에 맞는 노래 3곡과 유튜브 검색 링크를 추천하는 함수"""
    playlist = load_playlist(file_path)
    songs = playlist.get(mood, [])
    if not songs:
        return []

    # 노래가 3곡 이상이면 무작위로 3곡 뽑고, 적으면 있는 만큼만 선택
    picked = random.sample(songs, min(count, len(songs)))
    results = []
    for song in picked:
        title = song.get("title", "제목 없음")
        artist = song.get("artist", "가수 미상")
        results.append(
            {
                "title": title,
                "artist": artist,
                "url": make_youtube_link(title, artist),
            }
        )
    return results
