import argparse
import os
import sys
import pathlib
import torch
import PIL.Image
import numpy
import torchvision.transforms

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASET_ROOT = (
    PROJECT_ROOT.parents[1]
    / "materials"
    / "dataset"
    / "Automated Segmentation of Hepatic Vessels and Lobules in Whole-Slide Images Using U-Net Models"
)
DATA_MODELING_DIR = PROJECT_ROOT / "Data Modeling"
VESSEL_MODEL_DIR = DATA_MODELING_DIR / "Vessel Model"
for _dir in (DATA_MODELING_DIR, VESSEL_MODEL_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

import model_factory

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class_to_rgb = {
    0: (0, 0, 0),        # Background
    1: (0, 0, 255),      # Portal vein (blue)
    2: (0, 255, 0),      # Central vein (green)
    3: (255, 0, 0),      # Artery (red)
    4: (128, 0, 128),    # Bile duct (purple)
}

def save_colored_masks(predicted_mask, original_size, output_dir, file_name):
    os.makedirs(output_dir, exist_ok=True)
    h, w = predicted_mask.shape
    rgb_mask = numpy.zeros((h, w, 3), dtype=numpy.uint8)

    for class_idx, rgb in class_to_rgb.items():
        rgb_mask[predicted_mask == class_idx] = rgb

    mask_image = PIL.Image.fromarray(rgb_mask).resize(original_size, resample=PIL.Image.NEAREST)
    mask_image.save(os.path.join(output_dir, file_name), format="TIFF")

def is_mostly_white(image, threshold=0.8):
    img_np = numpy.array(image.convert("RGB"))
    white_pixels = numpy.sum((img_np[:,:,0] > 210) & (img_np[:,:,1] > 210) & (img_np[:,:,2] > 210))
    total_pixels = img_np.shape[0] * img_np.shape[1]
    white_ratio = white_pixels / total_pixels
    print(white_ratio)
    return white_ratio > threshold

def modify_mask(pred_mask, convert_blue_green_to_white=False):
    h, w = pred_mask.shape
    rgb_mask = numpy.zeros((h, w, 3), dtype=numpy.uint8)

    for class_idx, rgb in class_to_rgb.items():
        rgb_mask[pred_mask == class_idx] = rgb

    if convert_blue_green_to_white:
        blue_pixels = numpy.all(rgb_mask == [0, 0, 255], axis=-1)
        green_pixels = numpy.all(rgb_mask == [0, 255, 0], axis=-1)
        rgb_mask[blue_pixels] = [255, 255, 255]
        rgb_mask[green_pixels] = [255, 255, 255]
    else:
        has_red = numpy.any(numpy.all(rgb_mask == [255, 0, 0], axis=-1))
        has_purple = numpy.any(numpy.all(rgb_mask == [128, 0, 128], axis=-1))

        if has_red or has_purple:
            green_pixels = numpy.all(rgb_mask == [0, 255, 0], axis=-1)
            rgb_mask[green_pixels] = [0, 0, 255]
        else:
            mask_colors = numpy.unique(rgb_mask.reshape(-1, rgb_mask.shape[2]), axis=0)
            mask_colors = [tuple(color) for color in mask_colors if tuple(color) != (0, 0, 0)]

            if set(mask_colors).issubset({(0, 0, 255), (0, 255, 0)}):
                blue_count = numpy.sum(numpy.all(rgb_mask == [0, 0, 255], axis=-1))
                green_count = numpy.sum(numpy.all(rgb_mask == [0, 255, 0], axis=-1))

                if blue_count > green_count:
                    green_pixels = numpy.all(rgb_mask == [0, 255, 0], axis=-1)
                    rgb_mask[green_pixels] = [0, 0, 255]
                else:
                    blue_pixels = numpy.all(rgb_mask == [0, 0, 255], axis=-1)
                    rgb_mask[blue_pixels] = [0, 255, 0]

    modified_mask = numpy.zeros((h, w), dtype=numpy.uint8)
    for class_idx, rgb in class_to_rgb.items():
        mask = numpy.all(rgb_mask == rgb, axis=-1)
        modified_mask[mask] = class_idx

    return modified_mask





def parse_args():
    parser = argparse.ArgumentParser(description="Run vessel segmentation U-Net inference on WSI patches.")
    parser.add_argument(
        "--input-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "patches",
        help="Directory containing input patch images.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "vessel_pred",
        help="Directory to save predicted vessel mask images.",
    )
    parser.add_argument(
        "--model-path",
        type=pathlib.Path,
        default=DATASET_ROOT / "Models" / "VascularStructure.pth",
        help="Path to the trained vessel model checkpoint.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help="Optional architecture override (auto-detected from checkpoint metadata when omitted; defaults to 'simple_unet').",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        help="Optional encoder override for SMP checkpoints.",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=None,
        help="Optional base channels override for native U-Net checkpoints.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    images_test_path = str(args.input_dir)
    output_masks_path = str(args.output_dir)
    model_path = str(args.model_path)

    if not os.path.exists(model_path):
        print(f"Model path not found: {model_path}")
        return
    if not os.path.exists(images_test_path):
        print(f"Input directory not found: {images_test_path}")
        return

    os.makedirs(output_masks_path, exist_ok=True)

    try:
        model, loaded_cfg = model_factory.load_model_from_checkpoint(
            checkpoint_path=model_path,
            default_arch="simple_unet",
            default_classes=5,
            device=device,
            in_channels=3,
            arch_override=args.arch,
            encoder_override=args.encoder,
            base_channels_override=args.base_channels,
        )
        print(f"Loaded vessel model: {loaded_cfg}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    model.eval()

    test_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    try:
        image_files = [f for f in os.listdir(images_test_path)
                       if f.endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff'))]
        image_paths = [os.path.join(images_test_path, f) for f in image_files]
        if not image_paths:
            return
    except Exception as e:
        return

    images_to_convert = set()
    
    def is_mostly_white_file(path):
        try:
            img = PIL.Image.open(path)
            img_np = numpy.array(img.convert("RGB"))
            white_pixels = numpy.sum((img_np[:,:,0] > 210) & (img_np[:,:,1] > 210) & (img_np[:,:,2] > 210))
            total_pixels = img_np.shape[0] * img_np.shape[1]
            white_ratio = white_pixels / total_pixels
            return white_ratio > 0.8
        except:
            return False
    
    try:
        image_indices = {}
        for f in image_files:
            try:
                patch_num = int(f.split("_")[-1].split(".")[0])
                image_indices[patch_num] = f
            except:
                continue
                
        if image_indices:
            sorted_indices = sorted(image_indices.keys())
            
            for i, patch_num in enumerate(sorted_indices):
                current_path = os.path.join(images_test_path, image_indices[patch_num])
                
                if is_mostly_white_file(current_path):
                    continue

                preceding_white = True
                if i >= 3:
                    for j in range(i-3, i):
                        prev_patch_num = sorted_indices[j]
                        prev_path = os.path.join(images_test_path, image_indices[prev_patch_num])
                        if not is_mostly_white_file(prev_path):
                            preceding_white = False
                            break
                else:
                    preceding_white = False
                    
                succeeding_white = True
                if i + 3 < len(sorted_indices):
                    for j in range(i+1, i+4):
                        next_patch_num = sorted_indices[j]
                        next_path = os.path.join(images_test_path, image_indices[next_patch_num])
                        if not is_mostly_white_file(next_path):
                            succeeding_white = False
                            break
                else:
                    succeeding_white = False
                    
                if preceding_white or succeeding_white:
                    images_to_convert.add(current_path)
                    
    except Exception as e:
        print(f"Error in pre-computing conversion list: {e}")

    with torch.no_grad():
        for image_path in image_paths:
            try:
                print(image_path)
                original_image = PIL.Image.open(image_path)
                original_size = original_image.size

                base_name = os.path.basename(image_path)
                file_name = f"mask_{base_name}"
                if not file_name.endswith('.tiff'):
                    file_name = file_name.rsplit('.', 1)[0] + '.tiff'
                output_path = os.path.join(output_masks_path, file_name)

                if is_mostly_white(original_image):
                    white_image = PIL.Image.new("RGB", original_size, color=(255, 255, 255))
                    white_image.save(output_path, format="TIFF")
                else:
                    convert_blue_green = image_path in images_to_convert
                    
                    image = original_image.convert("RGB")
                    image_tensor = test_transform(image).unsqueeze(0).to(device)
                    output = model(image_tensor)
                    pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

                    pred_mask = modify_mask(pred_mask, convert_blue_green_to_white=convert_blue_green)
                    save_colored_masks(pred_mask, original_size, output_masks_path, file_name)

            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                continue

    mask_files = [f for f in os.listdir(output_masks_path) if f.endswith(".tiff")]
    for f in mask_files:
        path = os.path.join(output_masks_path, f)
        try:
            img = PIL.Image.open(path).convert("RGB")
            arr = numpy.array(img)
            arr[(arr == [0, 0, 0]).all(axis=-1)] = [255, 255, 255]
            PIL.Image.fromarray(arr).save(path, format="TIFF")
        except Exception as e:
            print(f"Error converting black to white in {f}: {e}")

    print("Post-processing complete.")

if __name__ == "__main__":
    main()
