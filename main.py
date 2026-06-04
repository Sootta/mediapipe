import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import time

model_path = './hand_landmarker.task'

# 非同期処理の結果を保持するためのグローバル変数
detection_result = None

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# 手のランドマーク間の接続定義（21点の骨格構造）
HAND_CONNECTIONS = [
    # 親指
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 人差し指
    (0, 5), (5, 6), (6, 7), (7, 8),
    # 中指
    (5, 9), (9, 10), (10, 11), (11, 12),
    # 薬指
    (9, 13), (13, 14), (14, 15), (15, 16),
    # 小指
    (13, 17), (17, 18), (18, 19), (19, 20),
    # 手のひら
    (0, 17),
]


# 検出が完了したタイミングで裏側で自動的に呼ばれる関数
def result_callback(result: vision.HandLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global detection_result
    detection_result = result


def draw_landmarks_on_image(frame, result):
    """検出結果のランドマークをフレーム上にOpenCVで描画する"""
    if result is None or not result.hand_landmarks:
        return frame

    annotated = frame.copy()
    h, w, _ = annotated.shape

    for idx, hand_landmarks in enumerate(result.hand_landmarks):
        # 正規化座標をピクセル座標に変換
        points = []
        for lm in hand_landmarks:
            px = int(lm.x * w)
            py = int(lm.y * h)
            points.append((px, py))

        # 接続線を描画（緑）
        for start, end in HAND_CONNECTIONS:
            cv2.line(annotated, points[start], points[end], (0, 255, 0), 2)

        # 各ランドマーク点を描画
        for i, (px, py) in enumerate(points):
            if i in (4, 8):  # 親指の先・人差し指の先は大きく描画
                cv2.circle(annotated, (px, py), 12, (0, 0, 255), -1)
            else:
                cv2.circle(annotated, (px, py), 5, (0, 0, 255), -1)

        # 左右の判定を表示
        if result.handedness and idx < len(result.handedness):
            label = result.handedness[idx][0].category_name
            cx, cy = points[0]  # 手首の位置
            cv2.putText(
                annotated, label, (cx, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA,
            )

    # 両手が検出されている場合、4つの指先を結ぶ四角形を描画
    if len(result.hand_landmarks) >= 2:
        h, w, _ = annotated.shape
        # 各手の親指先(4)と人差し指先(8)のピクセル座標を取得
        hand1 = result.hand_landmarks[0]
        hand2 = result.hand_landmarks[1]
        pts = np.array([
            [int(hand1[4].x * w), int(hand1[4].y * h)],   # 手1 親指先
            [int(hand1[8].x * w), int(hand1[8].y * h)],   # 手1 人差し指先
            [int(hand2[8].x * w), int(hand2[8].y * h)],   # 手2 人差し指先
            [int(hand2[4].x * w), int(hand2[4].y * h)],   # 手2 親指先
        ], dtype=np.int32)
        cv2.polylines(annotated, [pts], isClosed=True, color=(255, 255, 0), thickness=3)

    return annotated


# HandLandmarkerの設定
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.LIVE_STREAM,
    num_hands=2,
    result_callback=result_callback,
)


with HandLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("エラー: カメラを開けませんでした。カメラ権限を確認してください。")
        exit(1)

    print("カメラを起動しました。'q' キーで終了します。")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("カメラのフレームを読み込めませんでした。")
            continue

        # 鏡像反転
        frame = cv2.flip(frame, 1)

        # OpenCVのBGRをMediaPipeが要求するRGBに変換
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # MediaPipeのImageオブジェクトを作成して非同期検出
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int(time.time() * 1000)
        landmarker.detect_async(mp_image, timestamp_ms)

        # ランドマークを描画
        annotated_frame = draw_landmarks_on_image(frame, detection_result)

        cv2.imshow("Hand Landmark Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

cv2.destroyAllWindows()
