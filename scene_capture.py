#!/usr/bin/env python3
"""
scene_capture.py — MP4カット替わり検出 & フレームキャプチャーツール

使い方:
    python3 scene_capture.py <入力MP4ファイル> [オプション]

例:
    python3 scene_capture.py input.mp4
    python3 scene_capture.py input.mp4 -o output_dir -t 30.0 -d 1.0
"""

import cv2
import numpy as np
import os
import sys
import argparse
import json
from pathlib import Path


def compute_frame_diff(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """
    2フレーム間の差分スコアを計算する（0〜100）。
    ヒストグラム差分 + ピクセル差分の複合スコア。
    """
    # ピクセル絶対差分の平均（0〜255 → 0〜100にスケール）
    pixel_diff = np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)))
    pixel_score = pixel_diff / 255.0 * 100.0

    # ヒストグラム相関（1=同一, -1=逆相関 → 差分として 0〜100 に変換）
    hist_prev = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    hist_curr = cv2.calcHist([curr_gray], [0], None, [64], [0, 256])
    cv2.normalize(hist_prev, hist_prev)
    cv2.normalize(hist_curr, hist_curr)
    corr = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
    hist_score = (1.0 - corr) / 2.0 * 100.0  # 0〜100

    # 重み付き複合スコア
    return pixel_score * 0.6 + hist_score * 0.4


def detect_scenes(video_path: str, threshold: float = 30.0,
                  min_scene_len_sec: float = 0.5) -> list[float]:
    """
    MP4からカット替わりのタイムスタンプ（秒）リストを返す。

    Parameters
    ----------
    video_path      : 入力動画ファイルパス
    threshold       : カット判定スコア閾値（0〜100、デフォルト30）
    min_scene_len_sec : 連続カット間の最短間隔（秒）
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"動画ファイルを開けません: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    print(f"  FPS        : {fps:.2f}")
    print(f"  総フレーム : {total_frames}")
    print(f"  長さ       : {duration_sec:.2f} 秒")

    min_frame_gap = int(fps * min_scene_len_sec)
    cut_timestamps = []   # カット替わりの秒数
    last_cut_frame = -min_frame_gap  # 初回カットをすぐ検出できるよう

    ret, frame = cap.read()
    if not ret:
        cap.release()
        return []

    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_idx = 0

    print(f"\n[検出中] 閾値={threshold:.1f}  最短シーン間隔={min_scene_len_sec:.1f}秒")
    print("-" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = compute_frame_diff(prev_gray, curr_gray)

        if score >= threshold and (frame_idx - last_cut_frame) >= min_frame_gap:
            ts = frame_idx / fps
            cut_timestamps.append(ts)
            last_cut_frame = frame_idx
            print(f"  カット検出  フレーム={frame_idx:6d}  時刻={ts:8.3f}秒  スコア={score:.1f}")

        prev_gray = curr_gray

        # 進捗表示（10%ごと）
        if total_frames > 0 and frame_idx % max(1, total_frames // 10) == 0:
            pct = frame_idx / total_frames * 100
            print(f"  ... {pct:.0f}% 完了", end="\r", flush=True)

    cap.release()
    print()
    return cut_timestamps


def capture_frames(video_path: str, cut_timestamps: list[float],
                   offset_sec: float = 1.0, output_dir: str = "captured_frames",
                   jpeg_quality: int = 95) -> list[str]:
    """
    各カット替わりの offset_sec 秒後のフレームをJPEGで保存する。

    Returns
    -------
    保存したファイルパスのリスト
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"動画ファイルを開けません: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    saved_files = []
    print(f"\n[キャプチャー] {len(cut_timestamps)} カット → 各+{offset_sec:.1f}秒後を保存")
    print("-" * 50)

    for idx, cut_ts in enumerate(cut_timestamps, start=1):
        target_ts = cut_ts + offset_sec

        # 動画の長さを超える場合は末尾フレームを使用
        if target_ts > duration_sec:
            target_ts = duration_sec - 1.0 / fps
            target_ts = max(cut_ts, target_ts)

        target_frame = int(target_ts * fps)
        target_frame = min(target_frame, total_frames - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret:
            print(f"  [{idx:04d}] フレーム取得失敗 (ts={target_ts:.3f}秒)")
            continue

        out_filename = os.path.join(output_dir, f"scene_{idx:04d}.jpg")
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        cv2.imwrite(out_filename, frame, encode_params)
        saved_files.append(out_filename)
        print(f"  [{idx:04d}] 保存: {out_filename}  (カット@{cut_ts:.3f}秒 → +{offset_sec}秒後)")

    cap.release()
    return saved_files


def save_metadata(cut_timestamps: list[float], saved_files: list[str],
                  output_dir: str, offset_sec: float):
    """カット情報をJSONで保存する。"""
    meta = {
        "offset_sec": offset_sec,
        "scene_count": len(cut_timestamps),
        "scenes": [
            {
                "index": i + 1,
                "cut_timestamp_sec": round(ts, 4),
                "capture_timestamp_sec": round(ts + offset_sec, 4),
                "file": os.path.basename(f)
            }
            for i, (ts, f) in enumerate(zip(cut_timestamps, saved_files))
        ]
    }
    meta_path = os.path.join(output_dir, "scenes.json")
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    print(f"\nメタデータ保存: {meta_path}")


def main():
    parser = argparse.ArgumentParser(
        description="MP4カット替わり検出 & フレームキャプチャーツール",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
例:
  python3 scene_capture.py input.mp4
  python3 scene_capture.py input.mp4 -o frames/ -t 25.0 -d 1.5
  python3 scene_capture.py input.mp4 -t 20.0 --no-meta
        """
    )
    parser.add_argument("input",
                        help="入力MP4ファイルのパス")
    parser.add_argument("-o", "--output", default="captured_frames",
                        help="出力ディレクトリ（デフォルト: captured_frames）")
    parser.add_argument("-t", "--threshold", type=float, default=30.0,
                        help="カット検出スコア閾値 0〜100（デフォルト: 30.0）\n"
                             "  低い値 → より多くのカットを検出\n"
                             "  高い値 → 明確なカットのみ検出")
    parser.add_argument("-d", "--delay", type=float, default=1.0,
                        help="カット後のキャプチャー遅延秒数（デフォルト: 1.0秒）")
    parser.add_argument("-m", "--min-scene", type=float, default=0.5,
                        help="連続カット検出の最短間隔秒数（デフォルト: 0.5秒）")
    parser.add_argument("-q", "--quality", type=int, default=95,
                        choices=range(1, 101), metavar="1-100",
                        help="JPEG品質 1〜100（デフォルト: 95）")
    parser.add_argument("--no-meta", action="store_true",
                        help="scenes.json の保存をスキップ")

    args = parser.parse_args()

    # 入力ファイルの確認
    if not os.path.isfile(args.input):
        print(f"エラー: ファイルが見つかりません → {args.input}", file=sys.stderr)
        sys.exit(1)

    print("=" * 60)
    print("  MP4 カット替わり検出 & フレームキャプチャー")
    print("=" * 60)
    print(f"  入力ファイル : {args.input}")
    print(f"  出力ディレクトリ: {args.output}")
    print(f"  検出閾値     : {args.threshold}")
    print(f"  キャプチャー遅延: {args.delay} 秒")
    print(f"  JPEG品質     : {args.quality}")
    print()

    # ① カット検出
    cut_timestamps = detect_scenes(
        video_path=args.input,
        threshold=args.threshold,
        min_scene_len_sec=args.min_scene
    )

    if not cut_timestamps:
        print("\n⚠  カット替わりが検出されませんでした。")
        print("   --threshold の値を下げてみてください（例: -t 15.0）")
        sys.exit(0)

    print(f"\n✓ {len(cut_timestamps)} 個のカットを検出しました")

    # ② フレームキャプチャー
    saved_files = capture_frames(
        video_path=args.input,
        cut_timestamps=cut_timestamps,
        offset_sec=args.delay,
        output_dir=args.output,
        jpeg_quality=args.quality
    )

    # ③ メタデータ保存
    if not args.no_meta and saved_files:
        save_metadata(cut_timestamps, saved_files, args.output, args.delay)

    print()
    print("=" * 60)
    print(f"  完了！ {len(saved_files)} 枚のJPEGを保存しました")
    print(f"  出力先: {os.path.abspath(args.output)}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
