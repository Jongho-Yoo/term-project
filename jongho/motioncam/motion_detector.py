"""움직임 감지 모듈.

핵심 아이디어: 지금 화면과 '배경'을 비교해서 많이 달라진 부분을 움직임으로 본다.
배경은 시간이 지나면서 천천히 갱신되므로, 해가 지거나 조명이 바뀌는 것 같은
느린 변화에는 반응하지 않는다.
"""

import cv2
import numpy as np


class MotionDetector:
    def __init__(self, min_area=500, threshold=25, blur_size=21, bg_alpha=0.02):
        """
        min_area  : 이 픽셀 수보다 작은 움직임은 노이즈로 보고 무시
        threshold : 배경과 밝기 차이가 이 값보다 커야 '변했다'고 판단 (0~255)
        blur_size : 흐림 정도(홀수). 작은 잡음을 없애기 위해 사용
        bg_alpha  : 배경 갱신 속도 (클수록 배경이 빨리 바뀜)
        """
        self.min_area = min_area
        self.threshold = threshold
        self.blur_size = blur_size
        self.bg_alpha = bg_alpha
        self._background = None  # 배경 이미지 (float32)

    def _preprocess(self, frame):
        """흑백으로 바꾸고 흐리게 만들어 잡음을 줄인다."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, (self.blur_size, self.blur_size), 0)

    def detect(self, frame):
        """프레임 한 장을 받아 (움직임 박스 목록, 움직임 점수)를 돌려준다.

        박스는 (x, y, w, h) 형태이고, 점수는 움직인 영역의 총 면적(픽셀)이다.
        """
        gray = self._preprocess(frame)

        # 첫 프레임은 그대로 배경으로 삼는다
        if self._background is None:
            self._background = gray.astype("float32")
            return [], 0

        # 1) 현재 화면과 배경의 차이를 구한다
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self._background))

        # 2) 차이가 큰 부분만 흰색(255)으로 만든다
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)

        # 3) 흰 영역을 부풀려서 끊어진 부분을 이어 붙인다
        mask = cv2.dilate(mask, None, iterations=2)

        # 4) 덩어리(윤곽선)를 찾고, 너무 작은 것은 버린다
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        score = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            boxes.append(cv2.boundingRect(contour))
            score += int(area)

        # 5) 배경을 조금씩 현재 화면 쪽으로 갱신한다
        cv2.accumulateWeighted(gray, self._background, self.bg_alpha)

        return boxes, score

    @staticmethod
    def draw(frame, boxes, label=None):
        """감지된 영역에 초록색 박스를 그린 새 이미지를 돌려준다."""
        output = frame.copy()
        for (x, y, w, h) in boxes:
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if label:
            cv2.putText(output, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 255), 2)
        return output
