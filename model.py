import re
import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
import open_clip


def remap_key(k):
    return re.sub(r"blocks\.\d+\.(?=\d+)", "blocks.", k)


def load_state_dict(weights_path, key="teacher"):
    checkpoint = torch.load(weights_path, map_location="cpu")

    if key in checkpoint:
        checkpoint = checkpoint[key]

    state_dict = {k.removeprefix("backbone."): v for k, v in checkpoint.items() if k.startswith("backbone.")}

    return {remap_key(k): v for k, v in state_dict.items()}


def load_teacher(args, num_classes):
    teacher_name = args.teacher

    if teacher_name == "bioclip2":
        model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
        dim = 768

    elif teacher_name == "dinov3l":
        model = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m")
        dim = 1024

    else:
        raise ValueError(f"Unknown teacher: {teacher_name}")

    classifier = nn.Linear(dim, num_classes)

    if args.task == "distill":

        print(f"Loading teacher from {args.ckpt_teacher}")

        ckpt = torch.load(args.ckpt_teacher, map_location="cpu")
        model.load_state_dict(ckpt["encoder"], strict=True)
        classifier.load_state_dict(ckpt["classifier"], strict=True)

    return model.to(args.device), classifier.to(args.device)


STUDENT_MODEL_REGISTRY = {
    "cnxt": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", 768),
    "cnxs": ("facebook/dinov3-convnext-small-pretrain-lvd1689m", 768),
    "cnxb": ("facebook/dinov3-convnext-base-pretrain-lvd1689m", 1024),
    "vits": ("facebook/dinov3-vits16-pretrain-lvd1689m", 384),
    "vitsplus": ("facebook/dinov3-vits16plus-pretrain-lvd1689m", 384),
    "vitb": ("facebook/dinov3-vitb16-pretrain-lvd1689m", 768),
}


def load_student(args, num_classes):
    if args.model not in STUDENT_MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {args.model}")

    model_name, dim = STUDENT_MODEL_REGISTRY[args.model]

    encoder = AutoModel.from_pretrained(model_name)
    classifier = nn.Linear(dim, num_classes)

    return encoder.to(args.device), classifier.to(args.device)


def get_model(args, num_classes):

    student_model = student_classifier = None
    teacher_model = teacher_classifier = None

    if args.task in ["train", "distill"]:
        student_model, student_classifier = load_student(args, num_classes)

    if args.task in ["probe", "distill"]:
        teacher_model, teacher_classifier = load_teacher(args, num_classes)

    if args.task == "train":
        return student_model, student_classifier

    elif args.task == "probe":
        return teacher_model, teacher_classifier

    elif args.task == "distill":
        return (
            student_model,
            student_classifier,
            teacher_model,
            teacher_classifier,
        )

    else:
        raise ValueError(f"Unknown task: {args.task}")