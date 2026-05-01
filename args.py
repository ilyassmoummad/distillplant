import argparse


parser = argparse.ArgumentParser(description="Training and Evaluation Configuration")


# General Settings
parser.add_argument("--device", type=str, default='cuda', help="Device to use for training (e.g., 'cuda', 'cpu')")
parser.add_argument("--data_dir", type=str, help="Data folder")
parser.add_argument("--dataset", type=str, choices=["plantnet300k", "deepplantdisease"], help="Dataset name")
parser.add_argument("--task", type=str, required=True, choices=["probe", "train", "distill"], help="Training task")
parser.add_argument("--model", type=str, choices=['cnxs', 'vitsplus', 'vits', 'cnxt'], help="Architecture to train")
parser.add_argument("--teacher", type=str, choices=['bioclip2', 'dinov3l'], help="Select the teacher")
parser.add_argument("--ckpt_dir", type=str, default='./models', help="Directory to save model checkpoints")
parser.add_argument("--ckpt_teacher", type=str, default='', help="Path for linear probed teacher checkpoint")


# WandB Settings
parser.add_argument("--wandb", action='store_true', help="Enable Weights & Biases logging")
parser.add_argument("--wandb_tmpdir", type=str, default='./tmp', help="Temporary directory for WandB logs")
parser.add_argument("--wandb_projname", type=str, default='', help="WandB project name")
parser.add_argument("--wandb_entity", type=str, default='', help="WandB entity name")


# Data Transformation
parser.add_argument("--crop_size", type=int, default=224, help="Size of the crop for data augmentation")
parser.add_argument("--resize_size", type=int, default=224, help="Resize size before center crop")
parser.add_argument("--scale_min", type=float, default=0.4, help="Minimum scale for random resizing")


# Training Hyperparameters
parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
parser.add_argument("--num_workers", type=int, default=32, help="Number of workers")
parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum learning rate for scheduling")
parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay (L2 regularization)")
parser.add_argument("--T", type=int, default=2, help="Temperature for logits")
parser.add_argument("--alpha", type=float, default=5e-1, help="Tradeoff for distillation")


# Training Settings
parser.add_argument("--encoder_frozen_epochs", type=int, default=0, help="Number of epochs to freeze the encoder during training")
parser.add_argument("--warmup_epochs", type=int, default=0, help="Number of warmup epochs for learning rate schedule")
parser.add_argument("--epochs", type=int, default=30, help="Total number of training epochs")
parser.add_argument("--eval_freq", type=int, default=1, help="Frequency (in epochs) to evaluate the model during training")


args = parser.parse_args()