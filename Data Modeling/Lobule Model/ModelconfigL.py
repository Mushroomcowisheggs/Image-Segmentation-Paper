import argparse
import json
import os
import sys
import pathlib
import torch
import torch.nn
import torch.nn.functional
import torch.optim
import torch.utils.data
import torchvision.transforms
import torchvision.transforms.functional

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

import model_factory
import PIL.Image
import numpy
import random
import torch.multiprocessing
import sklearn.model_selection
import time
import datetime

class LobuleDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, augment=True):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.augment = augment
        self.yellow_rgb = (255, 255, 0)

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
        binary_mask = numpy.zeros((mask.shape[0], mask.shape[1]), dtype=numpy.float32)

        yellow_pixels = numpy.logical_and(
            mask[:,:,0] == 255,  # Red channel = 255
            numpy.logical_and(
                mask[:,:,1] == 255,  # Green channel = 255
                mask[:,:,2] == 0     # Blue channel = 0
            )
        )
        binary_mask[yellow_pixels] = 1.0
        
        image = torchvision.transforms.ToTensor()(image)
        mask = torch.tensor(binary_mask, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        
        if self.transform:
            image = self.transform(image)
        
        return image, mask

def create_kfold_loaders(dataset, k=5, batch_size=1, num_workers=16):
    kfold = sklearn.model_selection.KFold(n_splits=k, shuffle=True, random_state=42)
    
    fold_loaders = []
    
    for fold, (train_ids, val_ids) in enumerate(kfold.split(range(len(dataset)))):
        train_sampler = torch.utils.data.SubsetRandomSampler(train_ids)
        val_sampler = torch.utils.data.SubsetRandomSampler(val_ids)
        
        train_loader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            pin_memory=True
        )
        
        fold_loaders.append((train_loader, val_loader))
    
    return fold_loaders

def binary_dice_loss(pred, target, smooth=1e-5):
    pred = torch.sigmoid(pred)
    
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    dice = (2.0 * intersection + smooth) / (union + smooth)
    
    return 1.0 - dice

def binary_ce_loss(pred, target):
    return torch.nn.functional.binary_cross_entropy_with_logits(pred, target)

def combined_binary_loss(pred, target):
    bce = binary_ce_loss(pred, target)
    dice = binary_dice_loss(pred, target)
    return 0.5 * bce + 0.5 * dice

def iou_score(pred, target, threshold=0.5, smooth=1e-5):
    pred = (torch.sigmoid(pred) > threshold).float()
    
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou

def train_fold(model, train_loader, val_loader, fold, device, epochs=100, lr=1e-4, output_dir=".", model_config=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='max',          # Monitor validation IoU (higher is better)
        factor=0.5,          # Reduce LR by half when plateau
        patience=10,         # Wait 10 epochs before reducing LR
        verbose=True,
        min_lr=1e-6
    )
    
    model.to(device)
    best_val_iou = 0.0
    
    patience = 20
    patience_counter = 0
    
    fold_results = {
        'train_losses': [],
        'val_losses': [],
        'val_ious': [],
        'best_val_iou': 0.0,
        'best_epoch': 0
    }
    
    print(f"\n{'='*50}")
    print(f"STARTING FOLD {fold+1} TRAINING")
    print(f"{'='*50}\n")
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        model.train()
        running_loss = 0.0
        batch_count = 0
        
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            loss = combined_binary_loss(outputs, masks)
            
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            batch_count += 1
        
        train_loss = running_loss / batch_count
        fold_results['train_losses'].append(train_loss)
        
        model.eval()
        val_running_loss = 0.0
        val_batch_count = 0
        val_iou_scores = []
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                val_loss = combined_binary_loss(outputs, masks)
                val_running_loss += val_loss.item()
                val_batch_count += 1
                
                batch_iou = iou_score(outputs, masks)
                val_iou_scores.append(batch_iou.item())
        
        val_loss = val_running_loss / val_batch_count
        val_iou = sum(val_iou_scores) / len(val_iou_scores)

        fold_results['val_losses'].append(val_loss)
        fold_results['val_ious'].append(val_iou)

        scheduler.step(val_iou)

        epoch_duration = time.time() - epoch_start_time
        epoch_mins = int(epoch_duration // 60)
        epoch_secs = int(epoch_duration % 60)

        print(f"Fold {fold+1}, Epoch {epoch+1}/{epochs} - Time: {epoch_mins}m {epoch_secs}s")
        print(f"Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, Val IoU={val_iou:.4f}")
        print(f"Current LR: {optimizer.param_groups[0]['lr']:.2e}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            fold_results['best_val_iou'] = val_iou
            fold_results['best_epoch'] = epoch + 1

            if isinstance(model, torch.nn.DataParallel):
                model_state_dict = model.module.state_dict()
            else:
                model_state_dict = model.state_dict()
                
            if model_config is not None:
                model_factory.save_checkpoint(
                    os.path.join(output_dir, f'best_binary_model_fold_{fold+1}.pth'),
                    state_dict=model_state_dict,
                    model_config=model_config,
                    extra={'fold': fold + 1, 'epoch': epoch + 1, 'val_iou': val_iou},
                    write_sidecar_config=True,
                )
            else:
                torch.save(model_state_dict, os.path.join(output_dir, f'best_binary_model_fold_{fold+1}.pth'))
            print(f"New best model saved! IoU: {val_iou:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            if isinstance(model, torch.nn.DataParallel):
                model_state_dict = model.module.state_dict()
            else:
                model_state_dict = model.state_dict()
                
            ckpt_extra = {
                'epoch': epoch,
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_iou': val_iou,
            }
            if model_config is not None:
                model_factory.save_checkpoint(
                    os.path.join(output_dir, f'binary_checkpoint_fold_{fold+1}_epoch_{epoch+1}.pth'),
                    state_dict=model_state_dict,
                    model_config=model_config,
                    extra=ckpt_extra,
                )
            else:
                ckpt_extra['model_state_dict'] = model_state_dict
                torch.save(ckpt_extra, os.path.join(output_dir, f'binary_checkpoint_fold_{fold+1}_epoch_{epoch+1}.pth'))

        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    return fold_results

def parse_args():
    parser = argparse.ArgumentParser(description="Train 5-fold lobule segmentation BinaryUNet.")
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=DATASET_ROOT / "LobuleModelDataset" / "Training",
        help="Root directory containing lobule patch and mask subdirectories.",
    )
    parser.add_argument(
        "--img-subdir",
        type=str,
        default="lobule_patches",
        help="Subdirectory name for input lobule patches inside data-dir.",
    )
    parser.add_argument(
        "--mask-subdir",
        type=str,
        default="lobule_masks",
        help="Subdirectory name for lobule masks inside data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=PROJECT_ROOT / "outputs" / "lobule_training",
        help="Directory to save fold checkpoints, metrics, and final model.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs per fold.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument("--num-folds", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0 if os.name == "nt" else 8,
        help="Number of DataLoader worker processes.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="binary_unet",
        help="Model architecture ('binary_unet' or any SMP architecture such as 'Unet', 'FPN', 'MAnet').",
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

    data_dir = str(args.data_dir)
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr
    num_folds = args.num_folds
    num_workers = args.num_workers

    if not torch.cuda.is_available():
        print("No GPU available, using CPU")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        print(f"Using device: {device}")
        print(f"Number of GPUs available: {torch.cuda.device_count()}")

    torch.backends.cudnn.benchmark = True

    transform = torchvision.transforms.Compose([
        torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    output_dir = str(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    img_dir = os.path.join(data_dir, args.img_subdir)
    mask_dir = os.path.join(data_dir, args.mask_subdir)
    image_paths = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir)])
    mask_paths = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir)])

    dataset = LobuleDataset(image_paths, mask_paths, transform=transform)

    fold_loaders = create_kfold_loaders(dataset, k=num_folds, batch_size=batch_size, num_workers=num_workers)

    all_fold_results = []

    start_time = time.time()

    for fold, (train_loader, val_loader) in enumerate(fold_loaders):
        print(f"\n{'='*50}")
        print(f"FOLD {fold+1}/{num_folds}")
        print(f"{'='*50}")
        print(f"Training samples: {len(train_loader.sampler)}")
        print(f"Validation samples: {len(val_loader.sampler)}")

        model, model_config = model_factory.build_model(
            arch=args.arch,
            in_channels=3,
            classes=1,
            encoder_name=args.encoder,
            encoder_weights=args.encoder_weights,
            base_channels=args.base_channels,
        )
        
        def init_weights(m):
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)
                torch.nn.init.constant_(m.bias, 0)
        
        if not model_config["uses_pretrained_weights"]:
            model.apply(init_weights)

        model.to(device)

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs for training")
            model = torch.nn.DataParallel(model)

        fold_result = train_fold(
            model,
            train_loader,
            val_loader,
            fold,
            device,
            epochs,
            lr,
            output_dir=output_dir,
            model_config=model_config,
        )
        all_fold_results.append(fold_result)

        torch.save(fold_result, os.path.join(output_dir, f'fold_{fold+1}_results.pth'))

    all_best_ious = [result['best_val_iou'] for result in all_fold_results]
    avg_best_iou = sum(all_best_ious) / len(all_best_ious)
    std_best_iou = numpy.std(all_best_ious)

    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print("\n" + "="*50)
    print("CROSS-VALIDATION RESULTS")
    print("="*50)
    print(f"Total training time: {hours}h {minutes}m {seconds}s")
    print(f"Average best IoU: {avg_best_iou:.4f} ± {std_best_iou:.4f}")
    print("Individual fold best IoUs:")
    
    for fold, result in enumerate(all_fold_results):
        print(f"Fold {fold+1}: {result['best_val_iou']:.4f} (epoch {result['best_epoch']})")

    summary = {
        'fold_best_ious': all_best_ious,
        'avg_best_iou': avg_best_iou,
        'std_best_iou': std_best_iou,
        'total_training_time': total_time,
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    torch.save(summary, os.path.join(output_dir, 'cross_validation_summary.pth'))

    print("\n" + "="*50)
    print("TRAINING FINAL MODEL ON ALL DATA")
    print("="*50)

    full_train_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    final_model, final_model_config = model_factory.build_model(
        arch=args.arch,
        in_channels=3,
        classes=1,
        encoder_name=args.encoder,
        encoder_weights=args.encoder_weights,
        base_channels=args.base_channels,
    )
    if not final_model_config["uses_pretrained_weights"]:
        final_model.apply(init_weights)

    final_model.to(device)
    if torch.cuda.device_count() > 1:
        final_model = torch.nn.DataParallel(final_model)

    optimizer = torch.optim.Adam(final_model.parameters(), lr=lr, weight_decay=1e-5)
    
    final_model.train()
    for epoch in range(30):  # Train for 30 epochs (adjust as needed)
        running_loss = 0.0
        batch_count = 0
        
        for images, masks in full_train_loader:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = final_model(images)
            loss = combined_binary_loss(outputs, masks)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), max_norm=1.0)
            optimizer.step()
            
            running_loss += loss.item()
            batch_count += 1
        
        print(f"Final Model - Epoch {epoch+1}/30, Loss: {running_loss/batch_count:.4f}")

    if isinstance(final_model, torch.nn.DataParallel):
        model_state_dict = final_model.module.state_dict()
    else:
        model_state_dict = final_model.state_dict()
        
    model_factory.save_checkpoint(
        os.path.join(output_dir, "binary_unet_lobule_segmentation_final.pth"),
        state_dict=model_state_dict,
        model_config=final_model_config,
        extra={'cross_validation_results': summary},
        write_sidecar_config=True,
    )
    
    print("\nK-fold cross-validation and final model training completed!")

if __name__ == "__main__":
    main()