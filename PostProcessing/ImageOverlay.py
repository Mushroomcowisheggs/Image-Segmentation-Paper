import argparse
import os
import pathlib
import cv2

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Overlay blended segmentation masks onto original WSI patches.")
    parser.add_argument(
        "--base-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "patches",
        help="Directory containing original patch images.",
    )
    parser.add_argument(
        "--mask-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "blended",
        help="Directory containing blended mask images.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "overlay",
        help="Directory to save overlay images.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.4,
        help="Overlay transparency weight for the mask.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_dir = str(args.base_dir)
    mask_dir = str(args.mask_dir)
    output_dir = str(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(base_dir):
        if file.lower().endswith((".tif", ".tiff")):
            base_path = os.path.join(base_dir, file)
            mask_path = os.path.join(mask_dir, "mask_" + file)

            if not os.path.exists(mask_path):
                print(f"Mask not found for {file}, skipping.")
                continue

            base_img = cv2.imread(base_path)
            mask_img = cv2.imread(mask_path)

            if base_img is None or mask_img is None or base_img.shape != mask_img.shape:
                print(f"Size mismatch or unreadable image for {file}, skipping.")
                continue

            overlay = cv2.addWeighted(base_img, 1 - args.alpha, mask_img, args.alpha, 0)

            out_path = os.path.join(output_dir, f"overlay_{file}")
            cv2.imwrite(out_path, overlay)


if __name__ == "__main__":
    main()
