import torch
from tqdm import tqdm
from train import extract_features


def evaluate(encoder, classifier, eval_loader, criterion, args):

    encoder.eval()
    classifier.eval()

    eval_loss = 0.0
    correct_preds = 0
    total_samples = 0
    n_batches = 0

    device_type = "cuda" if "cuda" in args.device else "cpu"

    with torch.no_grad():
        for idx, (images, labels) in enumerate(tqdm(eval_loader, desc="Evaluation")):

            images = images.to(args.device, non_blocking=True)
            labels = labels.to(args.device, non_blocking=True)

            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=(device_type=="cuda")):

                is_teacher = True if args.task == "probe" else False
                feat = extract_features(encoder, images, args, is_teacher)

                logits = classifier(feat)
                loss = criterion(logits, labels)

            eval_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct_preds += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            n_batches += 1

    avg_loss = eval_loss / n_batches
    avg_accuracy = correct_preds / total_samples
    return avg_loss, avg_accuracy