"""스마트 움직임 감지 카메라 실행 파일.

사용 예)
    python main.py                          # 웹캠으로 실행 (종료: q 키)
    python main.py --source sample.mp4      # 영상 파일로 실행
    python main.py --source sample.mp4 --no-display   # 화면 없이 기록만
"""

import argparse
import sys
import time
from datetime import datetime, timedelta

import cv2

from event_logger import EventLogger
from motion_detector import MotionDetector


def parse_args():
    parser = argparse.ArgumentParser(description="스마트 움직임 감지 카메라")
    parser.add_argument("--source", default="0",
                        help="웹캠 번호(0, 1, ...) 또는 영상 파일 경로 (기본: 0)")
    parser.add_argument("--min-area", type=int, default=500,
                        help="이보다 작은 움직임은 무시 (기본: 500)")
    parser.add_argument("--threshold", type=int, default=25,
                        help="밝기 변화 민감도, 작을수록 민감 (기본: 25)")
    parser.add_argument("--cooldown", type=float, default=3.0,
                        help="기록 사이 최소 간격(초) (기본: 3)")
    parser.add_argument("--output-dir", default="events",
                        help="사진과 로그 저장 폴더 (기본: events)")
    parser.add_argument("--no-display", action="store_true",
                        help="화면 창을 띄우지 않음 (서버나 테스트용)")
    return parser.parse_args()


def open_source(source):
    """'0' 같은 숫자면 웹캠, 아니면 영상 파일로 연다."""
    capture = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not capture.isOpened():
        print(f"[오류] 영상 소스를 열 수 없습니다: {source}")
        if source.isdigit():
            print("  - Mac이라면 '시스템 설정 > 개인정보 보호 및 보안 > 카메라'에서")
            print("    터미널(또는 사용 중인 앱)의 카메라 권한을 허용했는지 확인하세요.")
            print("  - 카메라가 없다면 --source sample.mp4 로 샘플 영상을 사용하세요.")
        sys.exit(1)
    return capture


def main():
    args = parse_args()
    is_file = not args.source.isdigit()

    capture = open_source(args.source)
    detector = MotionDetector(min_area=args.min_area, threshold=args.threshold)
    logger = EventLogger(output_dir=args.output_dir, cooldown=args.cooldown)

    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    start = datetime.now()
    frame_index = 0

    print("감지를 시작합니다. 종료하려면 화면에서 q 키를 누르세요 (Ctrl+C도 가능).")

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break  # 영상 파일이 끝났거나 카메라 오류

            boxes, score = detector.detect(frame)
            annotated = MotionDetector.draw(
                frame, boxes, label="MOTION" if boxes else None
            )

            if boxes:
                # 영상 파일이면 영상 속 시간으로 기록해서 쿨다운이 정상 동작하게 한다
                now = start + timedelta(seconds=frame_index / fps) if is_file else None
                saved = logger.log(annotated, boxes, score, now=now)
                if saved:
                    print(f"[감지] 점수={score}  저장: {saved}")

            frame_index += 1

            if not args.no_display:
                cv2.imshow("Smart Motion Camera (q: quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif not is_file:
                time.sleep(0.01)  # 웹캠을 화면 없이 돌릴 때 CPU 사용 줄이기
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"종료: 총 {frame_index}프레임 처리, 감지 기록 {logger.count}건 "
          f"(폴더: {args.output_dir})")


if __name__ == "__main__":
    main()
