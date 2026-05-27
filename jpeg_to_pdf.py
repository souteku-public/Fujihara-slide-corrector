#!/usr/bin/env python3
"""
jpeg_to_pdf.py — フォルダ内の連番JPEGをPDFに変換するツール

使い方:
    python jpeg_to_pdf.py <JPEGフォルダ> [オプション]

例:
    python jpeg_to_pdf.py captured_frames
    python jpeg_to_pdf.py captured_frames -o output.pdf
    python jpeg_to_pdf.py captured_frames -o output.pdf --a4
"""

import os
import sys
import argparse
import glob
import re
from pathlib import Path
from PIL import Image


def natural_sort_key(path: str) -> list:
    """
    ファイル名を自然順（連番）でソートするためのキー。
    例: scene_2.jpg < scene_10.jpg（辞書順だと逆になる）
    """
    parts = re.split(r'(\d+)', os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def collect_images(folder: str) -> list[str]:
    """フォルダ内のJPEGファイルを連番順に収集する。"""
    extensions = ['*.jpg', '*.jpeg', '*.JPG', '*.JPEG']
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(folder, ext)))

    # 重複除去 & 自然順ソート
    files = list(set(files))
    files.sort(key=natural_sort_key)
    return files


def convert_to_pdf(image_files: list[str], output_pdf: str,
                   fit_to_a4: bool = False, margin_px: int = 0):
    """
    JPEGファイルのリストをPDF1ファイルに変換して保存する。

    Parameters
    ----------
    image_files : JPEGファイルパスのリスト（順番通り）
    output_pdf  : 出力PDFファイルパス
    fit_to_a4   : Trueのとき A4サイズに拡縮して配置
    margin_px   : 各画像に追加する余白（ピクセル）
    """
    if not image_files:
        print("エラー: JPEGファイルが見つかりません。", file=sys.stderr)
        sys.exit(1)

    # A4 サイズ（72 dpi 換算: 595×842 pt）
    A4_W, A4_H = 595, 842

    images_to_save = []
    print(f"\n[変換中] {len(image_files)} 枚のJPEGを読み込みます")
    print("-" * 50)

    for i, path in enumerate(image_files, start=1):
        print(f"  [{i:04d}/{len(image_files):04d}] {os.path.basename(path)}")
        img = Image.open(path).convert("RGB")

        if margin_px > 0:
            new_w = img.width + margin_px * 2
            new_h = img.height + margin_px * 2
            canvas = Image.new("RGB", (new_w, new_h), (255, 255, 255))
            canvas.paste(img, (margin_px, margin_px))
            img = canvas

        if fit_to_a4:
            # A4に収まるようアスペクト比を保ちながらリサイズ
            img.thumbnail((A4_W, A4_H), Image.LANCZOS)
            # 白背景のA4キャンバスに中央配置
            canvas = Image.new("RGB", (A4_W, A4_H), (255, 255, 255))
            x = (A4_W - img.width) // 2
            y = (A4_H - img.height) // 2
            canvas.paste(img, (x, y))
            img = canvas

        images_to_save.append(img)

    # PDF保存（先頭画像 + 残りを append）
    os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
    first = images_to_save[0]
    rest  = images_to_save[1:]

    first.save(
        output_pdf,
        format="PDF",
        save_all=True,
        append_images=rest,
        resolution=150
    )
    return len(images_to_save)


def main():
    parser = argparse.ArgumentParser(
        description="フォルダ内の連番JPEGをPDFに変換するツール",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
例:
  python jpeg_to_pdf.py captured_frames
  python jpeg_to_pdf.py captured_frames -o slides.pdf
  python jpeg_to_pdf.py captured_frames -o slides.pdf --a4
  python jpeg_to_pdf.py captured_frames -o slides.pdf --margin 20
        """
    )
    parser.add_argument("folder",
                        help="JPEGファイルが入ったフォルダのパス")
    parser.add_argument("-o", "--output", default=None,
                        help="出力PDFファイル名（デフォルト: <フォルダ名>.pdf）")
    parser.add_argument("--a4", action="store_true",
                        help="A4サイズに拡縮して配置する")
    parser.add_argument("--margin", type=int, default=0, metavar="ピクセル",
                        help="各画像の周囲に追加する白余白（ピクセル, デフォルト: 0）")

    args = parser.parse_args()

    # フォルダ確認
    if not os.path.isdir(args.folder):
        print(f"エラー: フォルダが見つかりません → {args.folder}", file=sys.stderr)
        sys.exit(1)

    # 出力ファイル名（未指定ならフォルダ名.pdf）
    if args.output is None:
        folder_name = os.path.basename(os.path.abspath(args.folder))
        args.output = os.path.join(args.folder, f"{folder_name}.pdf")

    # JPEG収集
    image_files = collect_images(args.folder)

    print("=" * 60)
    print("  JPEG → PDF 変換ツール")
    print("=" * 60)
    print(f"  入力フォルダ : {os.path.abspath(args.folder)}")
    print(f"  JPEGファイル : {len(image_files)} 枚")
    print(f"  出力PDF      : {os.path.abspath(args.output)}")
    print(f"  A4フィット   : {'あり' if args.a4 else 'なし（元サイズ）'}")
    print(f"  余白         : {args.margin} ピクセル")

    if not image_files:
        print("\n⚠  JPEGファイルが見つかりませんでした。")
        sys.exit(0)

    # 変換実行
    count = convert_to_pdf(
        image_files=image_files,
        output_pdf=args.output,
        fit_to_a4=args.a4,
        margin_px=args.margin
    )

    size_kb = os.path.getsize(args.output) / 1024
    print()
    print("=" * 60)
    print(f"  完了！ {count} ページのPDFを保存しました")
    print(f"  出力先: {os.path.abspath(args.output)}")
    print(f"  ファイルサイズ: {size_kb:.1f} KB")
    print("=" * 60)


if __name__ == "__main__":
    main()
