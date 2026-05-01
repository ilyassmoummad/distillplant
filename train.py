import torch
import torch.nn as nn
from tqdm import tqdm


def extract_features(model, images, args, is_teacher=False):

    if args.teacher == "bioclip2" and is_teacher:
        return model.encode_image(images)

    outputs = model(images)

    if (is_teacher and args.teacher in ["vitb", "vitl"]):
        return outputs["x_norm_clstoken"]

    if hasattr(outputs, "pooler_output"):
        return outputs.pooler_output

    if isinstance(outputs, torch.Tensor):
        return outputs

    raise ValueError("Unknown model output format")


def train_epoch(encoder, classifier, train_loader, optimizer, criterion, scaler, scheduler, epoch, args):

    if args.task == "probe":
        encoder.eval()
    else:
        encoder.train()
    classifier.train()

    train_loss = 0.0
    n_batches = 0
    
    for idx, (images, labels) in enumerate(tqdm(train_loader, desc="Training Iteration")):

        images = images.to(args.device)
        labels = labels.to(args.device)

        it = len(train_loader) * epoch + idx
        for idx, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = scheduler['lr'][it]

        optimizer.zero_grad()

        with torch.autocast(device_type='cuda', dtype=torch.float16):

            if args.task == "probe":
                with torch.no_grad():
                    feat = extract_features(encoder, images, args, is_teacher=True)
            else:
                feat = extract_features(encoder, images, args)

            logits = classifier(feat)
            loss = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        n_batches += 1

    avg_loss = train_loss / n_batches
    return avg_loss


def distill_epoch(encoder, classifier, teacher_encoder, teacher_classifier, train_loader, optimizer, criterion, scaler, scheduler, epoch, args):

    teacher_encoder.eval()
    teacher_classifier.eval()

    encoder.train()
    classifier.train()

    train_loss = 0.0
    n_batches = 0
    
    for idx, (images, labels) in enumerate(tqdm(train_loader, desc="Training Iteration")):

        images = images.to(args.device)
        labels = labels.to(args.device)

        it = len(train_loader) * epoch + idx
        for idx, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = scheduler['lr'][it]

        optimizer.zero_grad()

        with torch.autocast(device_type='cuda', dtype=torch.float16):

            feat = extract_features(encoder, images, args)
            logits = classifier(feat)

            task_loss = criterion(logits, labels)
            
            with torch.no_grad():
                teacher_feat = extract_features(teacher_encoder, images, args, is_teacher=True)
                teacher_logits = teacher_classifier(teacher_feat)

            prob = nn.functional.log_softmax(logits / args.T, dim=-1)
            teacher_targets = nn.functional.softmax(teacher_logits / args.T, dim=-1)
            distill_loss = torch.sum(teacher_targets * (teacher_targets.log() - prob)) / prob.size()[0] * (args.T**2)

            loss = (1 - args.alpha) * task_loss + args.alpha * distill_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item()
        n_batches += 1

    avg_loss = train_loss / n_batches
    return avg_loss