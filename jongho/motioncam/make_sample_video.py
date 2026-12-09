"""샘플 영상 생성기: 카메라가 없어도 프로젝트를 실행해 볼 수 있게 가짜 영상을 만든다.

조용한 방 배경 위에 '사람'을 닮은 사각형이 지나가는 장면을 만든다.
(움직임 없음 → 움직임 → 다시 움직임 없음 → 움직임 순서)

사용: python make_sample_video.py   → sample.mp4 생성
"""

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 640, 360, 20
OUTPUT = "sample.mp4"


def make_background():
    """바닥, 벽, 창문이 있는 단순한 방 배경."""
    rng = np.random.default_rng(0)
    img = np.full((HEIGHT, WIDTH, 3), (200, 190, 180), dtype=np.uint8)  # 벽
    img[250:, :] = (120, 140, 160)                                      # 바닥
    cv2.rectangle(img, (60, 60), (200, 170), (230, 220, 180), -1)       # 창문
    cv2.rectangle(img, (60, 60), (200, 170), (90, 90, 90), 3)
    cv2.rectangle(img, (440, 140), (560, 250), (80, 110, 150), -1)      # 가구
    noise = rng.integers(-3, 4, img.shape, dtype=np.int16)              # 카메라 잡음
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def draw_person(frame, x):
    """x 위치에 사람 모양(머리 + 몸통)을 그린다."""
    cv2.rectangle(frame, (x, 150), (x + 60, 290), (40, 40, 120), -1)    # 몸통
    cv2.circle(frame, (x + 30, 125), 25, (90, 140, 200), -1)            # 머리


def main():
    writer = cv2.VideoWriter(
        OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    background = make_background()
    rng = np.random.default_rng(1)

    total_frames = FPS * 20  # 20초
    for i in range(total_frames):
        t = i / FPS
        frame = background.copy()

        # 매 프레임 약한 잡음 (실제 카메라처럼)
        noise = rng.integers(-2, 3, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        if 4 <= t < 9:       # 4~9초: 왼쪽 → 오른쪽으로 걸어감
            x = int(-60 + (t - 4) / 5 * (WIDTH + 60))
            draw_person(frame, x)
        elif 13 <= t < 18:   # 13~18초: 오른쪽 → 왼쪽으로 걸어감
            x = int(WIDTH - (t - 13) / 5 * (WIDTH + 60))
            draw_person(frame, x)

        writer.write(frame)

    writer.release()
    print(f"{OUTPUT} 생성 완료 ({total_frames}프레임, {total_frames // FPS}초)")


if __name__ == "__main__":
    main()
