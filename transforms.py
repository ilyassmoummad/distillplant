import torchvision.transforms as T


def PLT_normalize_transform():
    mean = [0.4425, 0.4695, 0.3266]
    std = [0.2353, 0.2219, 0.2325]
    return T.Normalize(mean=mean, std=std)


class TrainTransform(object):
    def __init__(self, crop_size=224, scale_min=0.4, num_views=2):
    
        self.num_views = num_views
        self.crop_size = crop_size
        self.scale_min = scale_min

    def __call__(self, x):
            
        train_transform = T.Compose([
            T.RandomResizedCrop(self.crop_size, scale=(self.scale_min, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            T.ToTensor(),  
            PLT_normalize_transform(),
        ])
     
        return train_transform(x)
    

class ValTransform(object):
    def __init__(self, resize_size=224, crop_size=224):
        
        self.resize_size = resize_size
        self.crop_size = crop_size

    def __call__(self, x):
            
        val_transform = T.Compose([
            T.Resize((self.resize_size, self.resize_size), interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(self.crop_size),
            T.ToTensor(),
            PLT_normalize_transform(),
        ])
        
        return val_transform(x)