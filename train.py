import h5py
import os
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision.transforms import transforms
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from einops import rearrange
import argparse
from torch.utils.data import DataLoader
import torch.optim as optim
import sys
import random
import setproctitle

# Get absolute path of current script
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get parent directory path
parent_dir = os.path.dirname(current_dir)
# Add parent directory to module search path
sys.path.append(parent_dir)
from msdkmamba import *

# Four MRI modality names
modalities = ('flair', 't1ce', 't1', 't2')

# Training dataset configuration
train_set = {
        'root': '',  # Root directory storing four modality MRI data
        'out': '',  # Output directory for preprocessed h5 files
        'flist': 'train.txt',  # Text file listing training samples with segmentation labels
}

def process_h5(path, out_path):
    """
    Save preprocessed MRI data with float32 precision.
    Z-score normalization is applied only to non-background voxels (background remains zero).
    """
    # SimpleITK reads volume as D x H x W by default; transpose to H x W x D
    label = sitk.GetArrayFromImage(sitk.ReadImage(path + 'seg.nii.gz')).transpose(1,2,0)
    # Stack four modalities into a single array: 4 x (H,W,D) -> (4,H,W,D)
    images = np.stack([sitk.GetArrayFromImage(sitk.ReadImage(path + modal + '.nii.gz')).transpose(1,2,0) for modal in modalities], 0)  # Original volume shape [240,240,155]
    # Convert data types
    label = label.astype(np.uint8)
    images = images.astype(np.float32)
    case_name = path.split('/')[-1]
    # case_name = os.path.split(path)[-1]  # Path splitting differs between Windows and Linux

    output_folder = os.path.join(out_path, case_name)
    output_file = output_folder + 'mri_norm2.h5'

    # Create foreground mask: sum all 4 modalities, mark voxels with non-zero signal as foreground
    mask = images.sum(0) > 0
    for k in range(4):
        x = images[k, ...]
        y = x[mask]
        # Perform z-score normalization only on foreground voxels
        x[mask] -= y.mean()
        x[mask] /= y.std()
        images[k, ...] = x

    # Write compressed h5 file
    f = h5py.File(output_file, 'w')
    f.create_dataset('image', data=images, compression="gzip")
    f.create_dataset('label', data=label, compression="gzip")
    f.close()

def doit(dset):
    """Batch execute preprocessing for all samples in dataset list"""
    root, out_path = dset['root'], dset['out']
    file_list_path = os.path.join(root, dset['flist'])
    subjects = open(file_list_path).read().splitlines()
    subject_names = [sub for sub in subjects]
    sample_paths = [os.path.join(root, name, name + '_') for name in subject_names]
    # Iterate all patient samples with progress bar
    for path in tqdm(sample_paths):
        process_h5(path, out_path)
        # break
    print('Preprocessing Finished')

def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0):
    """
    Generate learning rate schedule combining linear warmup and cosine annealing decay.

    Args:
        base_value (float): Peak learning rate after warmup phase
        final_value (float): Minimum learning rate at the end of training
        epochs (int): Total training epochs
        niter_per_ep (int): Number of training iterations per epoch
        warmup_epochs (int, optional): Number of warmup epochs, default = 0
        start_warmup_value (float, optional): Initial LR at warmup start, default = 0
    
    Returns:
        list: Learning rate value for every single training iteration
    """
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        # Linear warmup from start value to peak LR
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    # Cosine annealing decay segment
    total_decay_iters = epochs * niter_per_ep - warmup_iters
    iters = np.arange(total_decay_iters)
    cosine_curve = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / total_decay_iters))

    # Concatenate warmup and cosine decay segments
    full_schedule = np.concatenate((warmup_schedule, cosine_curve))
    assert len(full_schedule) == epochs * niter_per_ep
    return full_schedule

class RandomCrop(object):
    """
    Randomly crop 3D volumetric sample
    Args:
        output_size (tuple): Target cropped volume dimension (H, W, D)
    """
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        (c, w, h, d) = image.shape
        # Random crop starting coordinates
        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = np.random.randint(0, d - self.output_size[2])
        # Crop label and multi-modal image
        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[:,w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        return {'image': image, 'label': label}

class CenterCrop(object):
    """Center crop 3D volume to fixed target size"""
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        (c,w, h, d) = image.shape
        # Calculate central crop offset
        w1 = int(round((w - self.output_size[0]) / 2.))
        h1 = int(round((h - self.output_size[1]) / 2.))
        d1 = int(round((d - self.output_size[2]) / 2.))
        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[:,w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        return {'image': image, 'label': label}

class RandomRotFlip(object):
    """Random 90-degree rotation + axis flip for 3D volumetric data augmentation"""
    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        # Random rotation 0/90/180/270 degrees
        k = np.random.randint(0, 4)
        image = np.stack([np.rot90(x,k) for x in image],axis=0)
        label = np.rot90(label, k)
        # Random spatial axis flip
        axis = np.random.randint(1, 4)
        image = np.flip(image, axis=axis).copy()
        label = np.flip(label, axis=axis-1).copy()
        return {'image': image, 'label': label}

def augment_gaussian_noise(data_sample, noise_variance=(0, 0.1)):
    """Add Gaussian noise to volumetric image for data augmentation"""
    if noise_variance[0] == noise_variance[1]:
        variance = noise_variance[0]
    else:
        variance = random.uniform(noise_variance[0], noise_variance[1])
    data_sample = data_sample + np.random.normal(0.0, variance, size=data_sample.shape)
    return data_sample

class GaussianNoise(object):
    """Transform wrapper for random Gaussian noise augmentation"""
    def __init__(self, noise_variance=(0, 0.1), p=0.5):
        self.prob = p
        self.noise_variance = noise_variance

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        if np.random.uniform() < self.prob:
            image = augment_gaussian_noise(image, self.noise_variance)
        return {'image': image, 'label': label}

def augment_contrast(data_sample, contrast_range=(0.75, 1.25), preserve_range=True, per_channel=True):
    """Random contrast adjustment augmentation for MRI volumes"""
    if not per_channel:
        mn = data_sample.mean()
        if preserve_range:
            minm = data_sample.min()
            maxm = data_sample.max()
        # Random contrast scaling factor
        if np.random.random() < 0.5 and contrast_range[0] < 1:
            factor = np.random.uniform(contrast_range[0], 1)
        else:
            factor = np.random.uniform(max(contrast_range[0], 1), contrast_range[1])
        data_sample = (data_sample - mn) * factor + mn
        # Clip values to original intensity range
        if preserve_range:
            data_sample[data_sample < minm] = minm
            data_sample[data_sample > maxm] = maxm
    else:
        # Apply contrast shift independently per modality channel
        for c in range(data_sample.shape[0]):
            mn = data_sample[c].mean()
            if preserve_range:
                minm = data_sample[c].min()
                maxm = data_sample[c].max()
            if np.random.random() < 0.5 and contrast_range[0] < 1:
                factor = np.random.uniform(contrast_range[0], 1)
            else:
                factor = np.random.uniform(max(contrast_range[0], 1), contrast_range[1])
            data_sample[c] = (data_sample[c] - mn) * factor + mn
            if preserve_range:
                data_sample[c][data_sample[c] < minm] = minm
                data_sample[c][data_sample[c] > maxm] = maxm
    return data_sample

class ContrastAugmentationTransform(object):
    """Transform wrapper for random contrast adjustment augmentation"""
    def __init__(self, contrast_range=(0.75, 1.25), preserve_range=True, per_channel=True,p_per_sample=1.):
        self.p_per_sample = p_per_sample
        self.contrast_range = contrast_range
        self.preserve_range = preserve_range
        self.per_channel = per_channel

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        for b in range(len(image)):
            if np.random.uniform() < self.p_per_sample:
                image[b] = augment_contrast(image[b], contrast_range=self.contrast_range,
                                            preserve_range=self.preserve_range, per_channel=self.per_channel)
        return {'image': image, 'label': label}

def augment_brightness_additive(data_sample, mu:float, sigma:float , per_channel:bool=True, p_per_channel:float=1.):
    """Random additive brightness shift augmentation"""
    if not per_channel:
        rnd_nb = np.random.normal(mu, sigma)
        for c in range(data_sample.shape[0]):
            if np.random.uniform() <= p_per_channel:
                data_sample[c] += rnd_nb
    else:
        for c in range(data_sample.shape[0]):
            if np.random.uniform() <= p_per_channel:
                rnd_nb = np.random.normal(mu, sigma)
                data_sample[c] += rnd_nb
    return data_sample

class BrightnessTransform(object):
    """Transform wrapper for random additive brightness augmentation"""
    def __init__(self, mu, sigma, per_channel=True, p_per_sample=1., p_per_channel=1.):
        self.p_per_sample = p_per_sample
        self.mu = mu
        self.sigma = sigma
        self.per_channel = per_channel
        self.p_per_channel = p_per_channel

    def __call__(self, sample):
        data, label = sample['image'], sample['label']
        for b in range(data.shape[0]):
            if np.random.uniform() < self.p_per_sample:
                data[b] = augment_brightness_additive(data[b], self.mu, self.sigma, self.per_channel,
                                                      p_per_channel=self.p_per_channel)
        return {'image': data, 'label': label}

class ToTensor(object):
    """Convert numpy arrays in sample to PyTorch tensor format"""
    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).long()
        return {'image': image, 'label': label}

class BraTS(Dataset):
    """3D BraTS brain tumor segmentation dataset loading class"""
    def __init__(self,data_path, file_path,transform=None):
        with open(file_path, 'r') as f:
            # Load full absolute paths of preprocessed h5 samples
            self.paths = [os.path.join(data_path, x.strip()) for x in f.readlines()]
        self.transform = transform

    def __getitem__(self, item):
        h5f = h5py.File(self.paths[item], 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        # Remap label values: original [0,1,2,4] -> unified [0,1,2,3]
        label[label == 4] = 3
        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        return sample['image'], sample['label']

    def __len__(self):
        return len(self.paths)

    def collate(self, batch):
        return [torch.cat(v) for v in zip(*batch)]

class Loss(nn.Module):
    """Combined weighted CrossEntropy + SoftDice hybrid loss for BraTS segmentation"""
    def __init__(self, n_classes, weight=None, alpha=0.5):
        super(Loss, self).__init__()
        self.n_classes = n_classes
        self.weight = weight.cuda()
        self.alpha = alpha

    def forward(self, input, target):
        smooth = 0.01  # Prevent division by zero in Dice calculation
        input1 = F.softmax(input, dim=1)
        target1 = F.one_hot(target,self.n_classes)
        # Flatten spatial dimensions for batch-wise Dice computation
        input1 = rearrange(input1,'b n h w s -> b n (h w s)')
        target1 = rearrange(target1,'b h w s n -> b n (h w s)')
        # Ignore background channel (channel 0) for tumor region Dice
        input1 = input1[:, 1:, :]
        target1 = target1[:, 1:, :].float()

        inter = torch.sum(input1 * target1)
        union = torch.sum(input1) + torch.sum(target1) + smooth
        dice = 2.0 * inter / union

        # Weighted cross entropy loss
        ce_loss = F.cross_entropy(input,target, weight=self.weight)
        # Weighted sum of CE loss and Dice loss
        total_loss = (1 - self.alpha) * ce_loss + (1 - dice) * self.alpha
        return total_loss

def Dice(output, target, eps=1e-3):
    """Calculate single-class Dice coefficient for 3D volume batch"""
    inter = torch.sum(output * target,dim=(1,2,3)) + eps
    union = torch.sum(output,dim=(1,2,3)) + torch.sum(target,dim=(1,2,3)) + eps * 2
    single_dice = 2 * inter / union
    dice_mean = torch.mean(single_dice)
    return dice_mean

def cal_dice(output, target):
    """
    Compute Dice for three official BraTS tumor sub-regions:
    dice1: ET (Enhancing Tumor, original label 4 -> mapped to 3)
    dice2: TC (Tumor Core, label 1 + label 3)
    dice3: WT (Whole Tumor, all non-background voxels)
    """
    output = torch.argmax(output,dim=1)
    dice1 = Dice((output == 3).float(), (target == 3).float())
    dice2 = Dice(((output == 1) | (output == 3)).float(), ((target == 1) | (target == 3)).float())
    dice3 = Dice((output != 0).float(), (target != 0).float())
    return dice1, dice2, dice3

class DiceLoss(nn.Module):
    """Standard Dice loss for segmentation training"""
    def __init__(self, smooth=1e-5):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        intersection = torch.sum(pred * target, dim=(1, 2, 3, 4))  # Sum over all spatial dimensions per batch & class
        union = torch.sum(pred + target, dim=(1, 2, 3, 4))
        dice_coeff = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice_coeff.mean()

class CrossEntropyLoss(nn.Module):
    """Cross entropy loss for self-distillation knowledge transfer"""
    def __init__(self):
        super(CrossEntropyLoss, self).__init__()

    def forward(self, student, teacher):
        # Compute KL divergence equivalent cross entropy between student logits and teacher soft labels
        student_log_probs = F.log_softmax(student, dim=1)
        teacher_probs = F.softmax(teacher.detach(), dim=1)  # Stop gradient on teacher branch
        return -torch.mean(torch.sum(teacher_probs * student_log_probs, dim=1))

class SelfDistillationLoss(nn.Module):
    """Hybrid loss combining distillation cross entropy and Dice loss for self-supervised knowledge distillation"""
    def __init__(self, alpha=0.5, smooth=1e-5):
        super(SelfDistillationLoss, self).__init__()
        self.alpha = alpha
        self.ce_loss = CrossEntropyLoss()
        self.dice_loss = DiceLoss(smooth=smooth)

    def forward(self, student, teacher):
        student_probs = F.softmax(student, dim=1)
        teacher_probs = F.softmax(teacher, dim=1)
        ce = self.ce_loss(student, teacher)
        dice = self.dice_loss(student_probs, teacher_probs)
        return ce*self.alpha + dice*(1-self.alpha)

def train_loop(model,optimizer,scheduler,criterion,train_loader,device,epoch):
    """Single epoch training loop with self-distillation loss and learning rate scheduling"""
    model.train()
    running_loss = 0
    dice1_train = 0
    dice2_train = 0
    dice3_train = 0
    pbar = tqdm(train_loader)
    distill_criterion = SelfDistillationLoss()

    for it,(images,masks) in enumerate(pbar):
        # Update learning rate per iteration following precomputed cosine schedule
        global_iter = len(train_loader) * epoch + it
        optimizer.param_groups[0]['lr'] = scheduler[global_iter]
        # Move data to target GPU device
        images, masks = images.to(device),masks.to(device)
        # Model forward pass: output segmentation logits, student multi-scale features, teacher multi-scale features
        outputs,student_features,teacher_features = model(images)
        # Accumulate self-distillation loss across all 4 encoder stages
        distill_loss = 0.0
        for i in range(4):
            distill_loss += distill_criterion(student_features[i], teacher_features[i])*0.25
        # Total loss = segmentation main loss + weighted self-distillation auxiliary loss
        total_loss = criterion(outputs, masks) + distill_loss*0.4
        # Calculate training Dice metrics
        dice1, dice2, dice3 = cal_dice(outputs,masks)
        pbar.desc = "loss: {:.3f} ".format(total_loss.item())
        # Accumulate statistics for epoch average
        running_loss += total_loss.item()
        dice1_train += dice1.item()
        dice2_train += dice2.item()
        dice3_train += dice3.item()
        # Backward propagation and optimizer update
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
    # Compute average metrics for full training epoch
    avg_loss = running_loss / len(train_loader)
    avg_dice1 = dice1_train / len(train_loader)
    avg_dice2 = dice2_train / len(train_loader)
    avg_dice3 = dice3_train / len(train_loader)
    return {'loss':avg_loss,'dice1':avg_dice1,'dice2':avg_dice2,'dice3':avg_dice3}

def val_loop(model,criterion,val_loader,device):
    """Single epoch validation loop with no gradient computation"""
    model.eval()
    running_loss = 0
    dice1_val = 0
    dice2_val = 0
    dice3_val = 0
    pbar = tqdm(val_loader)
    with torch.no_grad():
        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)
            outputs,_,_ = model(images)
            loss = criterion(outputs, masks)
            dice1, dice2, dice3 = cal_dice(outputs, masks)
            running_loss += loss.item()
            dice1_val += dice1.item()
            dice2_val += dice2.item()
            dice3_val += dice3.item()
    # Average validation metrics
    avg_loss = running_loss / len(val_loader)
    avg_dice1 = dice1_val / len(val_loader)
    avg_dice2 = dice2_val / len(val_loader)
    avg_dice3 = dice3_val / len(val_loader)
    return {'loss':avg_loss,'dice1':avg_dice1,'dice2':avg_dice2,'dice3':avg_dice3}

def train(model,optimizer,scheduler,criterion,train_loader,
          val_loader,epochs,device,train_log,valid_loss_min=999.0, valid_dice=0.0001):
    """Full training pipeline with checkpoint saving based on average validation Dice"""
    for e in range(epochs):
        # Execute training for current epoch
        train_metrics = train_loop(model,optimizer,scheduler,criterion,train_loader,device,e)
        # Execute validation for current epoch
        val_metrics = val_loop(model,criterion,val_loader,device)
        # Format log information
        info_epoch = "Epoch:[{}/{}] train_loss: {:.3f} valid_loss: {:.3f} ".format(e+1,epochs,train_metrics["loss"],val_metrics["loss"])
        info_train_dice = "Train--ET: {:.3f} TC: {:.3f} WT: {:.3f} ".format(train_metrics['dice1'],train_metrics['dice2'],train_metrics['dice3'])
        info_val_dice = "Valid--ET: {:.3f} TC: {:.3f} WT: {:.3f} ".format(val_metrics['dice1'],val_metrics['dice2'],val_metrics['dice3'])
        print(info_epoch)
        print(info_train_dice)
        print(info_val_dice)
        # Write logs to text file
        with open(train_log,'a') as f:
            f.write(info_epoch + '\n' + info_train_dice + ' ' + info_val_dice + '\n')
        # Create checkpoint directory if not exists
        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path)
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }
        # Compute average Dice of three tumor regions for model selection
        avg_val_dice = (val_metrics['dice1']+val_metrics['dice2']+val_metrics['dice3']) / 3
        # Save best checkpoint when validation Dice improves
        if avg_val_dice > valid_dice:
            valid_dice = avg_val_dice
            torch.save(checkpoint, 'results/best_HGCNcpam1_brats2019.pth')
            print("Saved new best checkpoint at epoch: ",e)
    print("Training Finished!")

def main(args):
    """Main training entry function"""
    # Fix random seeds for reproducibility
    torch.manual_seed(args.seed)  # CPU random seed
    torch.cuda.manual_seed_all(args.seed)  # All GPU random seeds
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    # Select computing device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Fixed training patch size
    patch_size = (128,128,128)
    # Build training dataset with heavy augmentation
    train_dataset = BraTS(args.data_path,args.train_txt,transform=transforms.Compose([
        RandomRotFlip(),
        RandomCrop(patch_size),
        GaussianNoise(p=0.1),
        ToTensor()
    ]))
    # Validation & test datasets only use center crop without random augmentation
    val_dataset = BraTS(args.data_path,args.valid_txt,transform=transforms.Compose([
        CenterCrop(patch_size),
        ToTensor()
    ]))
    test_dataset = BraTS(args.data_path,args.test_txt,transform=transforms.Compose([
        CenterCrop(patch_size),
        ToTensor()
    ]))
    # Construct data loaders
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, num_workers=4,
                              shuffle=True, pin_memory=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size, num_workers=4, shuffle=False,
                            pin_memory=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, num_workers=4, shuffle=False,
                             pin_memory=True)
    print("Running on device: {}".format(device))
    print("Training samples: {}, Validation samples: {}".format(len(train_dataset), len(val_dataset)))
    # BraTS tumor label mapping description
    # Label 0: Background; Label1: Peritumoral Edema (ED); Label2: Necrotic/Non-enhancing Tumor Core (NT); Label4: Enhancing Tumor (ET)
    # Evaluation metrics definition:
    # ET = Label4; TC = Label1 + Label4; WT = Label1 + Label2 + Label4
    # Initialize MSDKMamba segmentation model
    model = MSDKMamba(in_channels=4, num_classes=4).to(device)
    # Weighted hybrid loss function
    criterion = Loss(n_classes=4, weight=torch.tensor([0.2, 0.3, 0.25, 0.25])).to(device)
    # SGD optimizer with momentum and weight decay
    optimizer = optim.SGD(model.parameters(),momentum=0.9, lr=0, weight_decay=5e-4)
    # Precompute full learning rate schedule
    scheduler = cosine_scheduler(base_value=args.lr,final_value=args.min_lr,epochs=args.epochs,
                                 niter_per_ep=len(train_loader),warmup_epochs=args.warmup_epochs,start_warmup_value=5e-4)
    # Load pretrained checkpoint if file exists
    if os.path.exists(args.weights):
        weight_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(weight_dict['model'])
        optimizer.load_state_dict(weight_dict['optimizer'])
        print('Successfully loaded training checkpoint.')
    # Start full training pipeline
    train(model,optimizer,scheduler,criterion,train_loader,val_loader,args.epochs,device,train_log=args.train_log)
    # Evaluate final model on validation and test set
    metrics_val = val_loop(model, criterion, val_loader, device)
    metrics_test = val_loop(model, criterion, test_loader, device)
    print("Valid -- loss: {:.3f} ET: {:.3f} TC: {:.3f} WT: {:.3f}".format(metrics_val['loss'], metrics_val['dice1'], metrics_val['dice2'], metrics_val['dice3']))
    print("Test  -- loss: {:.3f} ET: {:.3f} TC: {:.3f} WT: {:.3f}".format(metrics_test['loss'], metrics_test['dice1'], metrics_test['dice2'], metrics_test['dice3']))

if __name__ == '__main__':
    # setproctitle.setproctitle('new_process')
    # Initialize command line argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=0.004)
    parser.add_argument('--min_lr', type=float, default=0.002)
    parser.add_argument('--data_path', type=str, default='dataset')
    parser.add_argument('--train_txt', type=str, default='train.txt')
    parser.add_argument('--valid_txt', type=str, default='valid.txt')
    parser.add_argument('--test_txt', type=str, default='test.txt')
    parser.add_argument('--train_log', type=str, default='results/.txt')
    parser.add_argument('--weights', type=str, default='results/.pth')
    parser.add_argument('--save_path', type=str, default='checkpoint/')
    args = parser.parse_args()

    # ---------------- Training Execution Block ----------------
    # os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    # args.weights = ''
    # main(args)

    # ---------------- Standalone Test Execution Block ----------------
    # Load best saved checkpoint for inference evaluation
    args.weights = 'results/.pth'
    # Fix random seed for test reproducibility
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    # Specify target GPU device
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    patch_size = (128,128,128)
    # Build test dataset and dataloader
    test_dataset = BraTS(args.data_path,args.test_txt,transform=transforms.Compose([
        CenterCrop(patch_size),
        ToTensor()
    ]))
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, num_workers=4, shuffle=False,
                             pin_memory=True)
    # Initialize segmentation model
    model = MSDKMamba(in_channels=4, num_classes=4).to(device)
    criterion = Loss(n_classes=4, weight=torch.tensor([0.2, 0.3, 0.25, 0.25])).to(device)
    optimizer = optim.SGD(model.parameters(),momentum=0.9, lr=0, weight_decay=5e-4)
    # Load saved model weights
    if os.path.exists(args.weights):
        weight_dict = torch.load(args.weights, map_location=device)
        model.load_state_dict(weight_dict['model'], strict=False)
        print('Successfully loaded best checkpoint for testing.')
    # Run full test set evaluation
    test_metrics = val_loop(model, criterion, test_loader, device)
    print("Test  -- loss: {:.3f} ET: {:.3f} TC: {:.3f} WT: {:.3f}".format(test_metrics['loss'], test_metrics['dice1'], test_metrics['dice2'], test_metrics['dice3']))
