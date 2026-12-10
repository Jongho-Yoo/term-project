import plotly.express as px
import streamlit as st
from PIL import Image, UnidentifiedImageError

from mood.clip_mood import analyze_mood, load_clip_model
from mood.recommend import recommend_songs

# 페이지 기본 설정
st.set_page_config(
    page_title="사진 분위기 BGM 추천기",
    page_icon="🎵",
    layout="centered",
)

# 1. 상단 제목 및 설명
st.title("🎵 사진 분위기 BGM 추천기")
st.write("사진을 올리면 AI(CLIP)가 분위기를 분석하고, 어울리는 노래 3곡을 추천해 줍니다.")


@st.cache_resource
def get_model():
    """AI 모델을 한 번만 불러와 메모리에 저장(캐싱)하는 함수"""
    return load_clip_model()


# 2. 사진 업로드 위젯
uploaded_file = st.file_uploader(
    "분위기를 분석할 사진을 선택해 주세요 (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="업로드한 사진", use_container_width=True)

        # 같은 사진을 다시 그릴 때 AI 분석을 반복하지 않도록 세션 상태에 저장
        if st.session_state.get("last_file") != uploaded_file.name:
            with st.spinner("AI가 사진의 분위기를 분석하고 있습니다..."):
                model = get_model()
                best_mood, scores = analyze_mood(image, model)
                st.session_state["last_file"] = uploaded_file.name
                st.session_state["best_mood"] = best_mood
                st.session_state["scores"] = scores
                st.session_state["songs"] = recommend_songs(best_mood, count=3)

        best_mood = st.session_state["best_mood"]
        scores = st.session_state["scores"]

        # 3. 대표 분위기 결과 표시
        st.divider()
        st.subheader(f"✨ 분석된 대표 분위기: **{best_mood}**")

        # 4. 분위기별 AI 신뢰도 트리맵(Treemap) 차트
        treemap_data = {
            "분위기": list(scores.keys()),
            "신뢰도(%)": [round(val * 100, 1) for val in scores.values()],
        }
        fig = px.treemap(
            treemap_data,
            path=["분위기"],
            values="신뢰도(%)",
            color="신뢰도(%)",
            color_continuous_scale="Blues",
        )
        fig.update_traces(
            texttemplate="<b>%{label}</b><br>%{value}%",
            textfont_size=16,
        )
        fig.update_layout(margin=dict(t=10, l=10, r=10, b=10), height=300)
        st.plotly_chart(fig, use_container_width=True)

        # 5. 추천 노래 목록 + 새로고침 버튼
        st.divider()
        col1, col2 = st.columns([3, 1])
        with col1:
            st.subheader(f"🎧 '{best_mood}' 분위기 추천 BGM")
        with col2:
            if st.button("🔄 다른 노래 추천"):
                st.session_state["songs"] = recommend_songs(best_mood, count=3)

        songs = st.session_state.get("songs", [])
        if not songs:
            st.warning("해당 분위기의 추천 노래 목록이 비어 있습니다.")
        else:
            for idx, song in enumerate(songs, start=1):
                with st.container(border=True):
                    c1, c2 = st.columns([3, 1])
                    with c1:
                        st.markdown(f"**{idx}. {song['title']}** - {song['artist']}")
                    with c2:
                        st.link_button("▶ 유튜브 검색", song["url"])

    except UnidentifiedImageError:
        st.error("올바른 이미지 파일이 아닙니다. JPG 또는 PNG 사진을 올려주세요.")
    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")
