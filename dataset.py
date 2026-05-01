import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


class PlantNet300KDataset(Dataset):

    def __init__(self, df, image_root, class_to_idx, transform=None):

        self.df = df
        self.image_root = image_root
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        species_id = int(row["species_id"])
        split = row["split"]
        pn_hash = row["PN_hash"]

        species_folder = f"{species_id:04d}"

        img_path = os.path.join(self.image_root, split, species_folder, f"{pn_hash}.jpg")

        image = Image.open(img_path).convert("RGB")
        label = self.class_to_idx[species_id]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
    

def get_pn300k_dataloaders(args, train_transform, eval_transform):

    metadata_path = os.path.join(args.data_dir, "plantnet300K_metadata.csv")
    image_root = os.path.join(args.data_dir, "images")

    df = pd.read_csv(metadata_path)

    train_species = sorted(df[df["split"] == "train"]["species_id"].unique())
    class_to_idx = {int(species_id): idx for idx, species_id in enumerate(train_species)}
    num_classes = len(class_to_idx)

    df_train = df[df["split"] == "train"]
    df_val = df[df["split"] == "val"]
    df_test = df[df["split"] == "test"]

    df_val = df_val[df_val["species_id"].isin(class_to_idx.keys())]
    df_test = df_test[df_test["species_id"].isin(class_to_idx.keys())]

    train_dataset = PlantNet300KDataset(df_train, image_root, class_to_idx, train_transform)
    val_dataset = PlantNet300KDataset(df_val, image_root, class_to_idx, eval_transform)
    test_dataset = PlantNet300KDataset(df_test, image_root, class_to_idx, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=True,
    )

    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader, num_classes


class DeepPlantDiseaseDataset(Dataset):

    def __init__(self, df, image_dir, class_to_idx, transform=None):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.class_to_idx = class_to_idx
        self.transform = transform
        self.df.columns = ["image", "col1", "col2", "crop", "col4", "disease", "crop_disease"]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_name = row["image"]
        disease_name = row["disease"]

        img_path = os.path.join(self.image_dir, img_name)

        image = Image.open(img_path).convert("RGB")
        label = self.class_to_idx[disease_name]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)
    

def get_dpd_dataloaders(args, train_transform, eval_transform):

    csv_root = os.path.join(args.data_dir, "csv/default")
    image_dir = os.path.join(args.data_dir, "A5_DPD_dataset_images")

    train_csv = os.path.join(csv_root, "train.csv")
    test_csv = os.path.join(csv_root, "test.csv")

    df_train = pd.read_csv(train_csv, encoding="latin1", header=None)
    df_test = pd.read_csv(test_csv, encoding="latin1", header=None)

    diseases = sorted(df_train[5].unique())
    class_to_idx = {cls: i for i, cls in enumerate(diseases)}
    num_classes = len(class_to_idx)

    train_dataset = DeepPlantDiseaseDataset(df_train, image_dir, class_to_idx, train_transform)
    test_dataset = DeepPlantDiseaseDataset(df_test, image_dir, class_to_idx, eval_transform)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers, pin_memory=True,
    )

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers, pin_memory=True,
    )

    val_loader = test_loader

    return train_loader, val_loader, test_loader, num_classes
    

def get_dataloaders(args, train_transform, eval_transform):
    
    if args.dataset == "plantnet300k":
        return get_pn300k_dataloaders(args, train_transform, eval_transform)
    elif args.dataset == "deepplantdisease":
        return get_dpd_dataloaders(args, train_transform, eval_transform)
    else:
        raise ValueError("Unknown dataset")