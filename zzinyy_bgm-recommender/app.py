import streamlit as st
from PIL import Image, UnidentifiedImageError

from mood.clip_mood import analyze_mood, load_clip_model
from mood.recommend import recommend_by_scores

st.set_page_config(
    page_title="VINYL MOOD",
    page_icon="●",
    layout="wide",
)

# 7가지 무드별 기준 색상 (청량함 #5BC0BE 기준 유사색 + 보색 포인트)
EDITORIAL_COLORS = {
    "청량함": "#5BC0BE",
    "잔잔함": "#4EA8DE",
    "웅장함": "#4361EE",
    "감성": "#5E60CE",
    "몽환적": "#9D4EDD",
    "우울/쓸쓸함": "#3A506B",
    "신남": "#FF6B6B",
}

st.markdown(
    """
    <style>
    /* 올블랙 배경 & 여백 확보 */
    .stApp {
        background-color: #000000;
        color: #F5F5F5;
    }
    .block-container {
        max-width: 1120px;
        padding-top: 3.5rem;
        padding-bottom: 5rem;
    }

    /* 우측 상단 로딩 위젯(아이콘 및 Stop 버튼) 완전 숨김 */
    [data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    /* 모든 기본 텍스트 가독성 보장 */
    h1, h2, h3, h4, p, span, label, div {
        color: #F5F5F5;
    }
    .muted-text {
        color: #8E8E93 !important;
        font-size: 0.92rem;
        line-height: 1.6;
    }

    /* 파일 업로더 올블랙 커스텀 */
    [data-testid="stFileUploader"] {
        background-color: #0A0A0A;
        border: 1px dashed #2C2C2E;
        border-radius: 12px;
        padding: 1.2rem;
    }
    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] small {
        color: #A1A1AA !important;
    }

    /* 상단 브랜드 헤더 */
    .brand-eyebrow {
        font-size: 0.75rem;
        letter-spacing: 0.25em;
        color: #8E8E93 !important;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }
    .brand-title {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        margin: 0 0 0.5rem 0;
        color: #FFFFFF !important;
    }

    /* 회전하는 상단 LP 바이닐 디스크 */
    @keyframes spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    .turntable-wrap {
        display: flex;
        align-items: center;
        gap: 28px;
        padding: 28px 0;
        border-top: 1px solid #1C1C1E;
        border-bottom: 1px solid #1C1C1E;
        margin: 24px 0 36px 0;
    }
    .vinyl-disc {
        width: 112px;
        height: 112px;
        min-width: 112px;
        border-radius: 50%;
        background:
            radial-gradient(circle at center, #000000 0 6px, transparent 6px),
            radial-gradient(circle at center, var(--accent-color) 0 34%, #111111 35% 36%, transparent 36%),
            repeating-radial-gradient(circle at center, #0e0e0e 0px, #0e0e0e 2px, #1c1c1e 3px, #0e0e0e 4px);
        box-shadow: 0 0 0 1px #2C2C2E, 0 12px 30px rgba(0, 0, 0, 0.9);
        animation: spin 10s linear infinite;
        position: relative;
    }
    .vinyl-code {
        font-size: 0.8rem;
        letter-spacing: 0.18em;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .vinyl-headline {
        font-size: 1.65rem;
        font-weight: 600;
        letter-spacing: -0.02em;
        margin: 0 0 8px 0;
        color: #FFFFFF !important;
    }

    /* 스펙트럼 단일 막대 시각화 */
    .spectrum-bar {
        display: flex;
        width: 100%;
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        background: #1C1C1E;
        margin: 14px 0 24px 0;
    }
    .mood-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 10px 0;
        border-bottom: 1px solid #161618;
        font-size: 0.92rem;
    }
    .mood-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 10px;
    }

    /* 트랙 리스트 & 7가지 무드 컬러 미니 LP 커버 */
    .section-label {
        font-size: 0.78rem;
        letter-spacing: 0.2em;
        color: #8E8E93 !important;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .track-row {
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 14px 0;
        border-bottom: 1px solid #1C1C1E;
    }
    .mini-vinyl-cover {
        width: 46px;
        height: 46px;
        min-width: 46px;
        border-radius: 8px;
        background:
            radial-gradient(circle at center, #000000 0 4px, transparent 4px),
            radial-gradient(circle at center, var(--track-color) 0 34%, #141416 35% 100%);
        border: 1px solid #2C2C2E;
    }
    .track-num {
        font-size: 0.82rem;
        color: #636366 !important;
        font-family: monospace;
        margin-right: 4px;
    }
    .track-title {
        font-size: 1.06rem;
        font-weight: 600;
        color: #FFFFFF !important;
    }
    .track-artist {
        font-size: 0.9rem;
        color: #8E8E93 !important;
        margin-left: 8px;
    }
    .note-line {
        font-size: 0.9rem;
        color: #A1A1AA !important;
        border-left: 2px solid #3A3A3C;
        padding-left: 14px;
        margin: 8px 0 24px 0;
    }

    /* 버튼 깔끔하게 통일 */
    .stButton > button, .stLinkButton > a {
        background-color: #111111 !important;
        color: #FFFFFF !important;
        border: 1px solid #2C2C2E !important;
        border-radius: 8px !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        padding: 0.45rem 1rem !important;
        transition: border-color 0.2s ease, background-color 0.2s ease;
    }
    .stButton > button:hover, .stLinkButton > a:hover {
        background-color: #1C1C1E !important;
        border-color: #FFFFFF !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return load_clip_model()


# 상단 헤더
st.markdown('<div class="brand-eyebrow">AI SOUND CURATION</div>', unsafe_allow_html=True)
st.markdown('<div class="brand-title">VINYL MOOD</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted-text">사진의 7가지 분위기를 분석해 무드 코드를 진단하고, 어울리는 바이닐 트랙 3곡을 선곡합니다.</p>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "이미지 업로드 (JPG, PNG)",
    type=["jpg", "jpeg", "png"],
    label_visibility="collapsed",
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        if st.session_state.get("last_file") != uploaded_file.name:
            with st.spinner("사진의 무드 스펙트럼을 읽는 중..."):
                model = get_model()
                _, scores = analyze_mood(image, model)
                profile, songs = recommend_by_scores(scores, count=3)

                st.session_state["last_file"] = uploaded_file.name
                st.session_state["scores"] = scores
                st.session_state["profile"] = profile
                st.session_state["songs"] = songs

        scores = st.session_state["scores"]
        profile = st.session_state["profile"]
        songs = st.session_state["songs"]

        top1_mood = profile["top3"][0][0]
        accent = EDITORIAL_COLORS.get(top1_mood, "#5BC0BE")

        # 1. 회전하는 LP 디스크 + 무드 MBTI 결론 헤더
        st.markdown(
            f"""
            <div class="turntable-wrap" style="--accent-color: {accent};">
                <div class="vinyl-disc"></div>
                <div>
                    <div class="vinyl-code" style="color: {accent} !important;">MOOD TYPE · {profile['mbti_code']}</div>
                    <div class="vinyl-headline">{profile['type_title']}</div>
                    <div class="muted-text">{profile['conclusion']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. 메인 2단 구조: 좌측(원본 비율 이미지) / 우측(미니멀 스펙트럼 바 + 수치)
        col_img, col_spec = st.columns([1.15, 1], gap="large")

        with col_img:
            st.markdown('<div class="section-label">ORIGINAL PHOTO</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)

        with col_spec:
            st.markdown('<div class="section-label">MOOD SPECTRUM</div>', unsafe_allow_html=True)

            sorted_moods = sorted(scores.items(), key=lambda x: x[1], reverse=True)

            segments_html = "".join(
                f'<div style="width:{val*100:.2f}%; background:{EDITORIAL_COLORS.get(label, "#888")};"></div>'
                for label, val in sorted_moods
            )
            st.markdown(f'<div class="spectrum-bar">{segments_html}</div>', unsafe_allow_html=True)

            rows_html = ""
            for idx, (label, val) in enumerate(sorted_moods):
                pct = val * 100
                color = EDITORIAL_COLORS.get(label, "#888")
                weight = "600" if idx < 2 else "400"
                text_color = "#FFFFFF" if idx < 2 else "#A1A1AA"
                rows_html += f"""
                <div class="mood-row">
                    <span style="color:{text_color} !important; font-weight:{weight};">
                        <span class="mood-dot" style="background:{color};"></span>{label}
                    </span>
                    <span style="color:{text_color} !important; font-family:monospace; font-weight:{weight};">
                        {pct:5.1f}%
                    </span>
                </div>
                """
            st.markdown(rows_html, unsafe_allow_html=True)

        # 3. 하단 트랙리스트 (7가지 무드 기준 색상의 미니 LP 커버 + YouTube 단일 버튼)
        st.markdown("<br><br>", unsafe_allow_html=True)
        t_left, t_right = st.columns([4, 1])
        with t_left:
            st.markdown('<div class="section-label">CURATED TRACKLIST</div>', unsafe_allow_html=True)
        with t_right:
            if st.button("↻ 다른 곡 추천", use_container_width=True):
                _, new_songs = recommend_by_scores(scores, count=3)
                st.session_state["songs"] = new_songs
                st.rerun()

        st.markdown(f'<div class="note-line">{profile["curation_reason"]}</div>', unsafe_allow_html=True)

        for idx, song in enumerate(st.session_state["songs"], start=1):
            c_info, c_btn = st.columns([4.5, 1])
            with c_info:
                st.markdown(
                    f"""
                    <div class="track-row">
                        <span class="track-num">0{idx}</span>
                        <div class="mini-vinyl-cover" style="--track-color: {accent};"></div>
                        <div>
                            <span class="track-title">{song['title']}</span>
                            <span class="track-artist">{song['artist']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_btn:
                st.markdown("<div style='padding-top:16px;'></div>", unsafe_allow_html=True)
                st.link_button("YouTube ↗", song["links"]["youtube"], use_container_width=True)

    except UnidentifiedImageError:
        st.error("올바른 이미지 파일이 아닙니다. JPG 또는 PNG 사진을 올려주세요.")
    except Exception as e:
        st.error(f"오류가 발생했습니다: {e}")
