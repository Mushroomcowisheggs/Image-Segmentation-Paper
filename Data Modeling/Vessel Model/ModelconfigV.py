import argparse
import json
import sys
import os
import pathlib
import traceback

sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_MODELING_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATASET_ROOT = (
    PROJECT_ROOT.parents[1]
    / "materials"
    / "dataset"
    / "Automated Segmentation of Hepatic Vessels and Lobules in Whole-Slide Images Using U-Net Models"
)
for _dir in (SCRIPT_DIR, DATA_MODELING_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

try:
    import torch
    import torch.nn
    import torch.nn.functional
    import torch.optim
    import torch.utils.data
    import torchvision.transforms
    import torchvision.transforms.functional
    import model_factory
    import PIL.Image
    import numpy
    import random
    import sklearn.model_selection
    import matplotlib.pyplot
    import tqdm
    import warnings
    import seaborn
    import typing
    
except Exception as e:
    traceback.print_exc()
    sys.exit(1)

class LiverDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, augment=True):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.augment = augment
        self.rgb_to_class = {
            (0, 0, 0): 0,        
            (0, 0, 255): 1,      
            (0, 255, 0): 2,      
            (255, 0, 0): 3,      
            (128, 0, 128): 4     
        }

    def __len__(self):
        return len(self.image_paths)

    def apply_augmentation(self, image, mask):
        if random.random() > 0.5:
            image = torchvision.transforms.functional.hflip(image)
            mask = torchvision.transforms.functional.hflip(mask)
        
        if random.random() > 0.5:
            image = torchvision.transforms.functional.vflip(image)
            mask = torchvision.transforms.functional.vflip(mask)
        
        if random.random() > 0.5:
            angle = random.randint(-30, 30)
            image = torchvision.transforms.functional.rotate(image, angle, fill=0)
            mask = torchvision.transforms.functional.rotate(mask, angle, fill=0)
        
        return image, mask

    def __getitem__(self, idx):
        image = PIL.Image.open(self.image_paths[idx]).convert("RGB")
        mask = PIL.Image.open(self.mask_paths[idx]).convert("RGB")
        
        if self.augment:
            image, mask = self.apply_augmentation(image, mask)
        
        mask = numpy.array(mask)
        mask_class = numpy.zeros((mask.shape[0], mask.shape[1]), dtype=numpy.uint8)
        for rgb, class_idx in self.rgb_to_class.items():
            mask_class[(mask == rgb).all(axis=-1)] = class_idx
        
        image = torchvision.transforms.ToTensor()(image)
        mask = torch.tensor(mask_class, dtype=torch.long)
        
        if self.transform:
            image = self.transform(image)
        
        return image, mask

def load_data(data_dir, batch_size, transform=None, val_split=0.2):
    image_paths = sorted([os.path.join(data_dir, "images", f) for f in os.listdir(os.path.join(data_dir, "images"))])
    mask_paths = sorted([os.path.join(data_dir, "masks", f) for f in os.listdir(os.path.join(data_dir, "masks"))])
    dataset = LiverDataset(image_paths, mask_paths, transform=transform)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=16)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=16)
    return train_loader, val_loader

def dice_loss(pred, target, class_weights=None, smooth=1e-5):
    pred = torch.nn.functional.softmax(pred, dim=1)
    target_one_hot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2)
    
    intersection = torch.sum(pred * target_one_hot, dim=(2, 3)) + smooth
    union = torch.sum(pred, dim=(2, 3)) + torch.sum(target_one_hot, dim=(2, 3)) + smooth
    
    device = pred.device
    if class_weights is None:
        class_weights = torch.tensor([0.1, 1.5, 2.5, 4.5, 4.5], device=device).view(1, -1)
    elif not class_weights.dim() == 2:
        class_weights = class_weights.view(1, -1)
    
    dice = torch.clamp(2.0 * intersection / union, min=0.0, max=1.0)
    weighted_dice = dice * class_weights
    return 1.0 - torch.mean(weighted_dice)

def focal_loss(pred, target, class_weights=None, alpha=0.25, gamma=2.0, smooth=1e-5):
    pred = torch.nn.functional.softmax(pred, dim=1)
    target_one_hot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2)
    
    pred = torch.clamp(pred, min=smooth, max=1.0 - smooth)
    
    device = pred.device
    
    if class_weights is None:
        gamma_values = torch.tensor([1.0, 2.0, 2.5, 3.5, 3.5], device=device).view(1, -1, 1, 1)
        alpha_values = torch.tensor([0.1, 0.6, 0.7, 0.9, 0.9], device=device).view(1, -1, 1, 1)
    else:
        base_gamma = torch.tensor([1.0, 2.0, 2.5, 3.0, 3.0], device=device)
        base_alpha = torch.tensor([0.1, 0.6, 0.7, 0.8, 0.8], device=device)
        
        norm_weights = class_weights.clone()
        if norm_weights.dim() == 1:
            norm_weights = norm_weights / torch.max(norm_weights)
            gamma_values = (base_gamma * (1 + 0.5 * norm_weights)).view(1, -1, 1, 1)
            alpha_values = (base_alpha * (1 + 0.2 * norm_weights)).view(1, -1, 1, 1)
        else:
            norm_weights = norm_weights / torch.max(norm_weights)
            gamma_values = (base_gamma * (1 + 0.5 * norm_weights.view(-1))).view(1, -1, 1, 1)
            alpha_values = (base_alpha * (1 + 0.2 * norm_weights.view(-1))).view(1, -1, 1, 1)
    
    focal = -alpha_values * ((1 - pred) ** gamma_values) * target_one_hot * torch.log(pred)
    return torch.mean(focal)

def ce_loss(pred, target, class_weights=None):
    device = pred.device
    if class_weights is None:
        class_weights = torch.tensor([0.1, 1.5, 2.5, 4.5, 4.5], device=device)
    
    return torch.nn.functional.cross_entropy(pred, target, weight=class_weights)

def combined_loss(pred, target, class_weights=None):
    device = pred.device
    if class_weights is None:
        class_weights = torch.tensor([0.1, 1.5, 2.5, 4.5, 4.5], device=device)
    
    ce = ce_loss(pred, target, class_weights)
    dice = dice_loss(pred, target, class_weights)
    focal = focal_loss(pred, target, class_weights)
    
    return 0.2*ce + 0.6*dice + 0.2*focal

def dice_coefficient_per_class(pred, target, n_classes):
    if pred.dim() == 4:
        pred = torch.argmax(torch.softmax(pred, dim=1), dim=1)
    
    dice_scores = {}
    for class_idx in range(n_classes):
        pred_mask = (pred == class_idx)
        target_mask = (target == class_idx)
        
        intersection = torch.sum(pred_mask * target_mask)
        union = torch.sum(pred_mask) + torch.sum(target_mask)
        
        if union == 0:
            dice_scores[class_idx] = torch.tensor(1.0, device=pred.device)
        else:
            dice_scores[class_idx] = (2.0 * intersection) / (union + 1e-8)
    
    return dice_scores

def post_process_predictions(prediction, ground_truth):
    processed_pred = prediction.clone()
    
    if torch.any(prediction == 3) or torch.any(prediction == 4):
        processed_pred[prediction == 2] = 1
    
    return processed_pred

def calculate_metrics_per_class(pred, target, n_classes):
    pred = torch.argmax(torch.softmax(pred, dim=1), dim=1)
    
    dice_scores = {}
    tpr_scores = {}
    iou_scores = {}
    
    for c in range(n_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum() - intersection
        
        if union > 0:
            dice_scores[c] = (2 * intersection / (pred_c.sum() + target_c.sum())).item()
            iou_scores[c] = (intersection / union).item()
        else:
            dice_scores[c] = 1.0
            iou_scores[c] = 1.0
        
        true_positives = ((pred_c == 1) & (target_c == 1)).sum().item()
        total_positives = (target_c == 1).sum().item()
        if total_positives > 0:
            tpr_scores[c] = true_positives / total_positives
        else:
            tpr_scores[c] = 1.0
    
    return dice_scores, tpr_scores, iou_scores

def train(model, train_loader, val_loader, device, epochs=250, lr=5e-4, n_classes=5, fold=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, eps=1e-7, weight_decay=2e-4, betas=(0.9, 0.999))
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,            
        total_steps=epochs,
        pct_start=0.3,        
        div_factor=10.0,      
        final_div_factor=50,  
        anneal_strategy='cos',
    )
    
    model.to(device)
    best_mean_vessel_dice = 0.0
    best_model = None
    best_epoch = 0
    scaler = torch.amp.GradScaler('cuda')
    
    base_weights = torch.tensor([0.1, 1.5, 2.5, 4.5, 4.5], device=device)
    current_class_weights = base_weights.clone()
    
    max_weight_caps = torch.tensor([0.1, 8.0, 10.0, 15.0, 15.0], device=device)
    
    class_performances = {i: [] for i in range(1, n_classes)}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        batch_count = 0
        
        if epoch % 10 == 0 and epoch > 0:
            avg_performances = {}
            for class_idx in range(1, n_classes):
                if class_performances[class_idx]:
                    avg_performance = sum(class_performances[class_idx]) / len(class_performances[class_idx])
                    avg_performances[class_idx] = avg_performance
                else:
                    avg_performances[class_idx] = 0.0
            
            for class_idx in range(1, n_classes):
                class_score = avg_performances.get(class_idx, 0)
                
                if class_score < 0.2:
                    boost_factor = 1.3
                elif class_score < 0.4:
                    boost_factor = 1.2
                elif class_score < 0.6:
                    boost_factor = 1.1
                else:
                    boost_factor = 1.0
                
                if boost_factor > 1.0:
                    old_weight = current_class_weights[class_idx].item()
                    current_class_weights[class_idx] *= boost_factor
                    
                    current_class_weights[class_idx] = torch.min(
                        current_class_weights[class_idx], 
                        max_weight_caps[class_idx]
                    )
    
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
                loss = combined_loss(outputs, masks, current_class_weights)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            batch_count += 1
        
        avg_train_loss = running_loss / batch_count
        
        model.eval()
        val_loss = 0.0
        val_batch_count = 0
        
        val_dice_scores = {i: [] for i in range(n_classes)}
        val_tpr_scores = {i: [] for i in range(n_classes)}
        val_iou_scores = {i: [] for i in range(n_classes)}
        
        with torch.no_grad():
            for val_images, val_masks in val_loader:
                val_images = val_images.to(device)
                val_masks = val_masks.to(device)
                
                val_outputs = model(val_images)
                val_loss += combined_loss(val_outputs, val_masks, current_class_weights).item()
                val_batch_count += 1
                
                dice_scores, tpr_scores, iou_scores = calculate_metrics_per_class(val_outputs, val_masks, n_classes)
                
                for c in range(n_classes):
                    val_dice_scores[c].append(dice_scores[c])
                    val_tpr_scores[c].append(tpr_scores[c])
                    val_iou_scores[c].append(iou_scores[c])
        
        avg_val_loss = val_loss / val_batch_count
        
        mean_dice_scores = {c: numpy.mean(val_dice_scores[c]) for c in range(n_classes)}
        mean_tpr_scores = {c: numpy.mean(val_tpr_scores[c]) for c in range(n_classes)}
        mean_iou_scores = {c: numpy.mean(val_iou_scores[c]) for c in range(n_classes)}
        
        mean_vessel_dice = numpy.mean([mean_dice_scores[c] for c in range(1, n_classes)])
        
        for c in range(1, n_classes):
            class_performances[c].append(mean_dice_scores[c])
        
        scheduler.step()
        
        if mean_vessel_dice > best_mean_vessel_dice:
            best_mean_vessel_dice = mean_vessel_dice
            best_model = model.state_dict().copy()
            best_epoch = epoch + 1
            
    return best_model, best_epoch

def split_test_data(image_paths, mask_paths, test_ratio=0.1, random_seed=42):
    total_samples = len(image_paths)
    test_size = int(total_samples * test_ratio)
    
    indices = list(range(total_samples))
    random.seed(random_seed)
    random.shuffle(indices)
    
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    
    train_images = [image_paths[i] for i in train_indices]
    train_masks = [mask_paths[i] for i in train_indices]
    test_images = [image_paths[i] for i in test_indices]
    test_masks = [mask_paths[i] for i in test_indices]
    
    return train_images, train_masks, test_images, test_masks

def parse_args():
    parser = argparse.ArgumentParser(description="Train 5-fold vessel segmentation U-Net.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=DATASET_ROOT / "VascularModelDataset" / "Training",
        help="Root directory containing image and mask subdirectories.",
    )
    parser.add_argument(
        "--img-subdir",
        type=str,
        default="patches",
        help="Subdirectory name for input image patches inside data-dir.",
    )
    parser.add_argument(
        "--mask-subdir",
        type=str,
        default="masks",
        help="Subdirectory name for segmentation masks inside data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "vessel_training",
        help="Directory to save trained checkpoints and testset.txt.",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of K-Fold splits.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per GPU.")
    parser.add_argument("--epochs", type=int, default=250, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0 if os.name == "nt" else 8,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="simple_unet",
        help="Model architecture ('simple_unet' or any SMP architecture such as 'Unet', 'FPN', 'MAnet').",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="resnet34",
        help="Encoder backbone name when using an SMP architecture.",
    )
    parser.add_argument(
        "--encoder-weights",
        type=str,
        default="imagenet",
        help="Pretrained encoder weights for SMP architectures ('imagenet' or 'none').",
    )
    parser.add_argument(
        "--base-channels",
        type=int,
        default=64,
        help="Base channel count for native U-Net architectures.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print available architectures/encoders as JSON and exit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_models:
        print(json.dumps(model_factory.list_available_options(), indent=2))
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_dir = str(args.data_dir)
    output_dir = str(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    img_dir = os.path.join(data_dir, args.img_subdir)
    mask_dir = os.path.join(data_dir, args.mask_subdir)
    image_paths = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir)])
    mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])

    train_images, train_masks, test_images, test_masks = split_test_data(image_paths, mask_paths, test_ratio=0.1)

    with open(os.path.join(output_dir, 'testset.txt'), 'w') as f:
        f.write(f"# Total training samples: {len(train_images)}\n")
        f.write(f"# Total test samples: {len(test_images)}\n")
        f.write("# Test images:\n")
        for img_path in test_images:
            f.write(f"{os.path.basename(img_path)}\n")

    k_fold_cross_validation(
        train_images=train_images,
        train_masks=train_masks,
        device=device,
        n_splits=args.n_splits,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        output_dir=output_dir,
        num_workers=args.num_workers,
        arch=args.arch,
        encoder=args.encoder,
        encoder_weights=args.encoder_weights,
        base_channels=args.base_channels,
    )

def evaluate_model_with_metrics(model, data_loader, device):
    model.eval()
    dice_scores = {i: [] for i in range(5)}
    tpr_scores = {i: [] for i in range(5)}
    iou_scores = {i: [] for i in range(5)}
    
    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            pred = torch.argmax(torch.softmax(outputs, dim=1), dim=1)
            
            for i in range(pred.size(0)):
                pred[i] = post_process_predictions(pred[i], masks[i])
            
            for c in range(5):
                pred_c = (pred == c).float()
                target_c = (masks == c).float()
                
                intersection = (pred_c * target_c).sum()
                union = pred_c.sum() + target_c.sum() - intersection
                
                if union > 0:
                    dice_scores[c].append((2 * intersection / (pred_c.sum() + target_c.sum())).item())
                    iou_scores[c].append((intersection / union).item())
                else:
                    dice_scores[c].append(1.0)
                    iou_scores[c].append(1.0)
                
                true_positives = ((pred_c == 1) & (target_c == 1)).sum().item()
                total_positives = (target_c == 1).sum().item()
                if total_positives > 0:
                    tpr_scores[c].append(true_positives / total_positives)
                else:
                    tpr_scores[c].append(1.0)
    
    final_dice = {c: numpy.mean(scores) for c, scores in dice_scores.items()}
    final_tpr = {c: numpy.mean(scores) for c, scores in tpr_scores.items()}
    final_iou = {c: numpy.mean(scores) for c, scores in iou_scores.items()}
    
    return final_dice, final_tpr, final_iou

def k_fold_cross_validation(
    train_images,
    train_masks,
    device,
    n_splits=5,
    batch_size=4,
    epochs=250,
    lr=5e-4,
    output_dir=".",
    num_workers=0,
    arch="simple_unet",
    encoder="resnet34",
    encoder_weights="imagenet",
    base_channels=64,
):
    dataset = LiverDataset(train_images, train_masks)
    
    kfold = sklearn.model_selection.KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(dataset)):
        print(f"\nTraining Fold {fold + 1}/{n_splits}")
        
        train_subsampler = torch.utils.data.SubsetRandomSampler(train_idx)
        val_subsampler = torch.utils.data.SubsetRandomSampler(val_idx)
        
        num_gpus = torch.cuda.device_count()
        effective_batch_size = batch_size * num_gpus if num_gpus > 0 else batch_size
        
        train_loader = torch.utils.data.DataLoader(dataset, batch_size=effective_batch_size, sampler=train_subsampler, num_workers=num_workers)
        val_loader = torch.utils.data.DataLoader(dataset, batch_size=effective_batch_size, sampler=val_subsampler, num_workers=num_workers)
        
        model, model_config = model_factory.build_model(
            arch=arch,
            in_channels=3,
            classes=5,
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            base_channels=base_channels,
        )
        if torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        model.to(device)
        
        best_model, best_epoch = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            n_classes=5,
            fold=fold
        )
        
        model_factory.save_checkpoint(
            os.path.join(output_dir, f'best_model_{fold+1}.pth'),
            state_dict=best_model,
            model_config=model_config,
            extra={'best_epoch': best_epoch, 'fold': fold + 1},
            write_sidecar_config=True,
        )
        
        model.load_state_dict(best_model)
        model.eval()
        
        val_dice, val_tpr, val_iou = evaluate_model_with_metrics(model, val_loader, device)
        
        print(f"\nFold {fold + 1} - Best Model Results:")
        print("\nClass          Dice     TPR      IoU")
        print("-------------------------------------------")
        mean_vessel_metrics = {"dice": 0, "tpr": 0, "iou": 0, "count": 0}
        
        for c in range(5):
            class_name = ["Background", "Portal Vein", "Central Vein", "Artery", "Bile Duct"][c]
            print(f"{class_name:<13} {val_dice[c]:.4f}    {val_tpr[c]:.4f}    {val_iou[c]:.4f}")
            
            if c > 0:  # If not background
                mean_vessel_metrics["dice"] += val_dice[c]
                mean_vessel_metrics["tpr"] += val_tpr[c]
                mean_vessel_metrics["iou"] += val_iou[c]
                mean_vessel_metrics["count"] += 1
        
        print("\nMean Vessel Metrics:")
        print(f"Dice: {mean_vessel_metrics['dice'] / mean_vessel_metrics['count']:.4f}")
        print(f"TPR: {mean_vessel_metrics['tpr'] / mean_vessel_metrics['count']:.4f}")
        print(f"IoU: {mean_vessel_metrics['iou'] / mean_vessel_metrics['count']:.4f}")
        
        fold_results.append({
            'fold': fold + 1,
            'best_epoch': best_epoch,
            'dice': val_dice,
            'tpr': val_tpr,
            'iou': val_iou
        })
    
    return fold_results

if __name__ == '__main__':
    main()
