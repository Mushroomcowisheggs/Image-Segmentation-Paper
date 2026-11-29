import argparse
import os
import logging
import pathlib
import PIL.Image
import numpy

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Blend vessel and lobule segmentation masks.")
    parser.add_argument(
        "--vessel-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "vessel_pred",
        help="Directory containing predicted vessel masks.",
    )
    parser.add_argument(
        "--lobule-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "lobule_pred",
        help="Directory containing predicted lobule masks.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "blended",
        help="Directory to save blended mask images.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    path1 = str(args.vessel_dir)
    path2 = str(args.lobule_dir)
    output_path = str(args.output_dir)

    os.makedirs(output_path, exist_ok=True)

    processed_count = 0
    skipped_count = 0

    for filename in os.listdir(path1):
        if filename.lower().endswith(".tiff") and os.path.exists(os.path.join(path2, filename)):
            file1 = os.path.join(path1, filename)
            file2 = os.path.join(path2, filename)

            try:
                # Open and convert to RGB
                img1 = PIL.Image.open(file1).convert("RGB")
                img2 = PIL.Image.open(file2).convert("RGB")
                if img1.size != img2.size:
                    logger.warning(f"Skipping {filename}: Image sizes do not match")
                    skipped_count += 1
                    continue

                arr1 = numpy.array(img1)
                arr2 = numpy.array(img2)

                mask = ~numpy.all(arr1 == [255, 255, 255], axis=-1)

                blended = numpy.where(mask[..., None], arr1, arr2)

                result_img = PIL.Image.fromarray(blended.astype('uint8'))
                result_img.save(os.path.join(output_path, filename))

                processed_count += 1

            except Exception as e:
                logger.error(f"Error processing {filename}: {e}")
                skipped_count += 1

    logger.info(f"Blending complete. Processed: {processed_count}, Skipped: {skipped_count}")


if __name__ == "__main__":
    main()