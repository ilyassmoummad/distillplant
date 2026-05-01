import torch
import torch.nn as nn
from model import get_model
from transforms import TrainTransform, ValTransform
from train import train_epoch, distill_epoch
from utils import cosine_scheduler
from dataset import get_dataloaders
from eval import evaluate
from args import args
import os


def build_run_name(args):

    name = f"{args.dataset}_"

    if args.task == "train":
        name += f"{args.model}_train"
    elif args.task == "probe":
        name += f"{args.teacher}_probe"
    elif args.task == "distill":
        name += f"{args.model}_distill_from_{args.teacher}"
    else:
        raise ValueError(f"Unknown task: {args.task}")

    return name


def main(args):

    run_name = build_run_name(args)
    model_name = run_name + ".pth"

    if args.wandb:
        import wandb
        os.makedirs(args.wandb_tmpdir, exist_ok=True)
        wandb.init(project=args.wandb_projname, entity=args.wandb_entity, dir=args.wandb_tmpdir, name=run_name)
        wandb.config.update(vars(args))

    train_transform = TrainTransform(crop_size=args.crop_size, scale_min=args.scale_min)
    eval_transform = ValTransform(resize_size=args.resize_size, crop_size=args.crop_size)

    train_loader, val_loader, test_loader, num_classes = get_dataloaders(args, train_transform, eval_transform)

    if args.task == "train":
        encoder, classifier = get_model(args, num_classes)

    elif args.task == "probe":
        encoder, classifier = get_model(args, num_classes)

        for p in encoder.parameters():
            p.requires_grad = False

    elif args.task == "distill":
        encoder, classifier, teacher_encoder, teacher_classifier = get_model(args, num_classes)

        teacher_encoder.eval()
        teacher_classifier.eval()
        for p in teacher_encoder.parameters():
            p.requires_grad = False

    trainable_params = list(classifier.parameters())

    if args.task != "probe":
        trainable_params += list(encoder.parameters())

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.wd)
    lr_scheduler = cosine_scheduler(args.lr, args.min_lr, args.epochs, len(train_loader), args.warmup_epochs)
    scheduler = {'lr': lr_scheduler}
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler()

    best_val_acc = 0.0
    best_encoder_state_dict = None
    best_classifier_state_dict = None

    for epoch in range(args.epochs):

        if args.task == "distill":
            train_loss = distill_epoch(
                encoder, classifier, teacher_encoder, teacher_classifier, train_loader, 
                optimizer, criterion, scaler, scheduler, epoch, args
            )
        else:
            train_loss = train_epoch(
                encoder, classifier, train_loader, optimizer, 
                criterion, scaler, scheduler, epoch, args
            )

        print(f"Epoch [{epoch+1}/{args.epochs}] - Train Loss: {train_loss:.4f}")
        epoch_metrics = {"Train Loss": train_loss}

        if epoch % args.eval_freq == 0:

            val_loss, val_acc = evaluate(encoder, classifier, val_loader, criterion, args)

            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            epoch_metrics.update({"Val Loss": val_loss, "Val Acc": val_acc})

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_encoder_state_dict = encoder.state_dict()
                best_classifier_state_dict = classifier.state_dict()

        if args.wandb:
            wandb.log(epoch_metrics)

    print(f"Best Val Acc: {best_val_acc:.4f}")

    _, test_acc = evaluate(encoder, classifier, test_loader, criterion, args)
    print(f"Test Acc: {test_acc:.4f}")
    
    if args.wandb:
        wandb.log({"Best Val Acc": best_val_acc, "Test Acc": test_acc})

    os.makedirs(args.ckpt_dir, exist_ok=True)
    model_dict = {"encoder": best_encoder_state_dict, "classifier": best_classifier_state_dict}
    checkpoint_path = os.path.join(args.ckpt_dir, model_name)
    torch.save(model_dict, checkpoint_path)
    print(f"Model saved to: {checkpoint_path}")

    if args.wandb:
        wandb.finish()


if __name__ == "__main__":
    main(args)