"""감지 기록 모듈: 움직임이 잡힐 때 사진을 저장하고 CSV 로그를 남긴다."""

import csv
import os
from datetime import datetime

import cv2


class EventLogger:
    def __init__(self, output_dir="events", cooldown=3.0):
        """
        output_dir : 사진과 로그를 저장할 폴더
        cooldown   : 한 번 기록한 뒤 이 시간(초) 동안은 다시 기록하지 않음
                     (같은 움직임으로 사진이 수백 장 쌓이는 것을 방지)
        """
        self.output_dir = output_dir
        self.cooldown = cooldown
        self.log_path = os.path.join(output_dir, "log.csv")
        self._last_time = None
        self.count = 0

        os.makedirs(output_dir, exist_ok=True)
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["time", "score", "boxes", "image"])

    def log(self, frame, boxes, score, now=None):
        """쿨다운이 지났으면 사진을 저장하고 로그 한 줄을 추가한다.

        기록했으면 사진 경로를, 쿨다운 중이라 건너뛰었으면 None을 돌려준다.
        now 는 테스트용으로 시각을 직접 넣을 때 쓴다 (보통은 비워 둔다).
        """
        now = now or datetime.now()
        if self._last_time is not None:
            if (now - self._last_time).total_seconds() < self.cooldown:
                return None

        self._last_time = now
        self.count += 1

        filename = f"event_{now.strftime('%Y%m%d_%H%M%S')}_{self.count:03d}.jpg"
        path = os.path.join(self.output_dir, filename)
        cv2.imwrite(path, frame)

        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [now.strftime("%Y-%m-%d %H:%M:%S"), score, len(boxes), filename]
            )
        return path
