import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
import random
import time
import argparse

# Check if DISPLAY is available, otherwise use Agg for matplotlib
if not os.environ.get('DISPLAY', ''):
    matplotlib.use('Agg')

# ==============================================================================
# ENVIRONMENT & HARDWARE CONFIGURATION
# ==============================================================================
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    print("Running in Google Colab environment. Checking Google Drive...")
    from google.colab import drive
    if not os.path.exists('/content/drive'):
        drive.mount('/content/drive')
    else:
        print("Google Drive is already mounted.")

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

print(f"Using device: {device}")

# Set num_workers to 0 on macOS (MPS) to avoid multi-processing socket errors
NUM_WORKERS = 0 if device.type == 'mps' else 2

def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

set_seed(42)
os.makedirs('saved', exist_ok=True)
os.makedirs('figures', exist_ok=True)
os.makedirs('data', exist_ok=True)

# ==============================================================================
# MODEL 1 — VANILLA GAN (MNIST)
# ==============================================================================
class Generator(nn.Module):
    """Fully-connected generator: noise z -> fake 28x28 image."""
    def __init__(self, z_dim=100, img_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512),   nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),  nn.LeakyReLU(0.2),
            nn.Linear(1024, img_dim), nn.Tanh()
        )
    def forward(self, z):
        return self.net(z)

class Discriminator(nn.Module):
    """Fully-connected discriminator: image -> real/fake probability."""
    def __init__(self, img_dim=784):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 1024), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(1024, 512),     nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256),      nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 1),        nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# ==============================================================================
# PRETRAINED MNIST CLASSIFIER FOR MODE COLLAPSE EVALUATION
# ==============================================================================
class MNISTClassifier(nn.Module):
    """Simple CNN Classifier to evaluate GAN mode collapse."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(-1, 32 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

def train_classifier():
    """Train a simple MNIST classifier to classify generated GAN images."""
    clf_path = 'saved/mnist_classifier.pt'
    classifier = MNISTClassifier().to(device)
    
    # Check if weights already exist
    if os.path.exists(clf_path):
        print(f"Loading pretrained MNIST classifier from {clf_path}")
        classifier.load_state_dict(torch.load(clf_path, map_location=device))
        classifier.eval()
        return classifier

    print("Training MNIST classifier for evaluation...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=NUM_WORKERS)
    
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    classifier.train()
    for epoch in range(2):  # 2 epochs is enough for >98% accuracy
        running_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = classifier(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Classifier Epoch {epoch+1} Loss: {running_loss/len(loader):.4f}")
        
    torch.save(classifier.state_dict(), clf_path)
    print(f"Classifier saved to {clf_path}")
    classifier.eval()
    return classifier

# ==============================================================================
# MODEL 2 — CYCLEGAN (CELEBA STYLE TRANSFER)
# ==============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(ch, ch, 3),
            nn.InstanceNorm2d(ch),
        )
    def forward(self, x):
        return x + self.block(x)

class CycleGenerator(nn.Module):
    """ResNet generator for CycleGAN (64x64 images, 6 residual blocks)."""
    def __init__(self, in_ch=3, out_ch=3, ngf=64, n_res=6):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True),
            # Downsample x2
            nn.Conv2d(ngf,   ngf*2, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
            nn.Conv2d(ngf*2, ngf*4, 3, stride=2, padding=1), nn.InstanceNorm2d(ngf*4), nn.ReLU(True),
        ]
        for _ in range(n_res):
            layers.append(ResidualBlock(ngf * 4))
        layers += [\
            # Upsample x2
            nn.ConvTranspose2d(ngf*4, ngf*2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf*2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*2, ngf,   3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(ngf), nn.ReLU(True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, out_ch, 7), nn.Tanh(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator: judges 70x70 patches as real/fake."""
    def __init__(self, in_ch=3, ndf=64):
        super().__init__()
        def block(in_c, out_c, norm=True):
            layers = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_ch, ndf, norm=False),
            *block(ndf,   ndf*2),
            *block(ndf*2, ndf*4),
            nn.ZeroPad2d(1),
            nn.Conv2d(ndf*4, 1, 4, padding=1),  # patch output
        )

    def forward(self, x):
        return self.model(x)

# ==============================================================================
# MODEL 3 — DDPM (DENOISING DIFFUSION PROBABILISTIC MODEL ON MNIST)
# ==============================================================================
class SinusoidalEmbedding(nn.Module):
    """Encodes scalar timestep t into a fixed-size vector using sinusoidal frequencies."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -torch.arange(half, device=t.device).float() * (torch.log(torch.tensor(10000.0)) / (half - 1))
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class ResBlock(nn.Module):
    """Residual block with timestep conditioning."""
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_ch))
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)

    def forward(self, x, t_emb):
        h = self.norm1(F.silu(self.conv1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]  # add time embedding
        h = self.norm2(F.silu(self.conv2(h)))
        return h + self.residual(x)

class SimpleUNet(nn.Module):
    """Lightweight U-Net for DDPM on MNIST."""
    def __init__(self, in_ch=1, base_ch=64, time_dim=256):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim)
        )
        # Encoder
        self.enc1 = ResBlock(in_ch, base_ch, time_dim)
        self.enc2 = ResBlock(base_ch, base_ch*2, time_dim)
        self.down  = nn.MaxPool2d(2)
        # Bottleneck
        self.bot   = ResBlock(base_ch*2, base_ch*4, time_dim)
        # Decoder
        self.up    = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2  = ResBlock(base_ch*4 + base_ch*2, base_ch*2, time_dim)
        self.dec1  = ResBlock(base_ch*2 + base_ch, base_ch, time_dim)
        self.out   = nn.Conv2d(base_ch, in_ch, 1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        # Encode
        e1 = self.enc1(x, t_emb)          # (B, 64, 28, 28)
        e2 = self.enc2(self.down(e1), t_emb)  # (B, 128, 14, 14)
        # Bottleneck
        b  = self.bot(self.down(e2), t_emb)   # (B, 256, 7, 7)
        # Decode with skip connections
        d2 = self.dec2(torch.cat([self.up(b), e2], dim=1), t_emb)   # (B, 128, 14, 14)
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1), t_emb)  # (B, 64, 28, 28)
        return self.out(d1)  # predict noise ε, same shape as input

# ==============================================================================
# NOISE SCHEDULES FOR DDPM
# ==============================================================================
def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps, s=0.008):
    t = torch.linspace(0, timesteps, timesteps + 1)
    alphas_bar = torch.cos(((t / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_bar = alphas_bar / alphas_bar[0]
    betas = 1 - (alphas_bar[1:] / alphas_bar[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)

# ==============================================================================
# CORE WORKLOAD RUNNERS
# ==============================================================================

# ----------------- GAN -----------------
def run_gan(args):
    # Data Setup
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=NUM_WORKERS)
    
    Z_DIM = 100
    G_gan = Generator(Z_DIM).to(device)
    D_gan = Discriminator().to(device)
    
    lr_d = args.lr_d if args.lr_d else 2e-4
    opt_G = torch.optim.Adam(G_gan.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D_gan.parameters(), lr=lr_d, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    
    fixed_noise = torch.randn(64, Z_DIM).to(device)
    
    if args.train:
        print(f"Training GAN on MNIST for {args.epochs} epochs... (D LR = {lr_d})")
        g_losses, d_losses = [], []
        epoch_times = []
        
        for epoch in range(args.epochs):
            t0 = time.time()
            g_ep, d_ep = [], []
            for real_imgs, _ in tqdm(loader, desc=f"GAN Epoch {epoch+1}/{args.epochs}"):
                B = real_imgs.size(0)
                real_imgs = real_imgs.view(B, -1).to(device)
                real_labels = torch.ones(B, 1).to(device)
                fake_labels = torch.zeros(B, 1).to(device)
                
                # --- Train Discriminator ---
                z = torch.randn(B, Z_DIM).to(device)
                fake_imgs = G_gan(z).detach()
                d_loss = criterion(D_gan(real_imgs), real_labels) + criterion(D_gan(fake_imgs), fake_labels)
                opt_D.zero_grad()
                d_loss.backward()
                opt_D.step()
                
                # --- Train Generator ---
                z = torch.randn(B, Z_DIM).to(device)
                g_loss = criterion(D_gan(G_gan(z)), real_labels)
                opt_G.zero_grad()
                g_loss.backward()
                opt_G.step()
                
                g_ep.append(g_loss.item())
                d_ep.append(d_loss.item())
                
            ep_time = time.time() - t0
            epoch_times.append(ep_time)
            g_losses.append(np.mean(g_ep))
            d_losses.append(np.mean(d_ep))
            print(f"Epoch {epoch+1:02d} | G Loss: {g_losses[-1]:.3f} | D Loss: {d_losses[-1]:.3f} | Time: {ep_time:.1f}s")
            
        suffix = "_collapsed" if lr_d > 3e-4 else ""
        torch.save(G_gan.state_dict(), f"saved/gan_mnist{suffix}.pt")
        print(f"Saved generator weights to saved/gan_mnist{suffix}.pt")
        
        # Save training loss plots
        plt.figure(figsize=(10, 4))
        plt.plot(g_losses, label='Generator Loss')
        plt.plot(d_losses, label='Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'GAN Training Loss (D LR = {lr_d})')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'figures/gan_loss{suffix}.png')
        plt.close()
        
    else:
        # Load weights
        suffix = "_collapsed" if lr_d > 3e-4 else ""
        weights_path = args.weights if args.weights else f"saved/gan_mnist{suffix}.pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at {weights_path}. Please train first.")
        G_gan.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
        
    # Mode collapse evaluation
    evaluate_gan_mode_collapse(G_gan, lr_d > 3e-4)

def evaluate_gan_mode_collapse(generator, is_collapsed):
    print("Evaluating mode collapse...")
    generator.eval()
    classifier = train_classifier()
    
    # Generate 1000 images
    with torch.no_grad():
        z = torch.randn(1000, 100).to(device)
        fake_flat = generator(z)
        fake_imgs = fake_flat.view(-1, 1, 28, 28)
        
        # Classify generated images
        outputs = classifier(fake_imgs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        
    # Count occurrences
    counts = np.bincount(preds, minlength=10)
    print("\nDigit classification distribution out of 1000 generated images:")
    print("Digit | Count")
    print("------|------")
    for digit, count in enumerate(counts):
        print(f"  {digit}   |  {count}")
        
    # Plot bar chart
    plt.figure(figsize=(8, 4))
    plt.bar(range(10), counts, color='coral' if is_collapsed else 'steelblue', edgecolor='black')
    plt.xticks(range(10))
    plt.xlabel('Digit')
    plt.ylabel('Count (out of 1000)')
    title_suffix = "(Collapsed, D LR = 6e-4)" if is_collapsed else "(Normal, D LR = 2e-4)"
    plt.title(f'GAN Digit Generation Distribution {title_suffix}')
    plt.grid(True, axis='y', linestyle='--')
    file_name = f'figures/gan_mode_distribution{"_collapsed" if is_collapsed else ""}.png'
    plt.savefig(file_name)
    plt.close()
    print(f"Saved distribution plot to {file_name}")
    
    # Save a sample grid of 64 images
    with torch.no_grad():
        grid_noise = torch.randn(64, 100).to(device)
        fake_grid = generator(grid_noise).view(-1, 1, 28, 28).cpu()
    grid = torchvision.utils.make_grid(fake_grid, nrow=8, normalize=True)
    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis('off')
    plt.title(f'Generated Samples {"(Collapsed)" if is_collapsed else "(Normal)"}')
    grid_name = f'figures/gan_generated_grid{"_collapsed" if is_collapsed else ""}.png'
    plt.savefig(grid_name)
    plt.close()
    print(f"Saved generated sample grid to {grid_name}")

# ----------------- CycleGAN -----------------
def run_cyclegan(args):
    IMG_SIZE = 64
    lambda_cyc = args.lambda_cyc if args.lambda_cyc is not None else 10.0
    lambda_idt = 5.0 if lambda_cyc > 0 else 0.0
    suffix = f"_cyc_{int(lambda_cyc)}"
    
    G = CycleGenerator().to(device)  # X (dark) -> Y (blonde)
    F_gen = CycleGenerator().to(device)  # Y (blonde) -> X (dark)
    
    # If not training and we have a test image, we can run inference directly without loading datasets
    if not args.train and args.test_image:
        weights_path = args.weights if args.weights else f"saved/cyclegan_celeba{suffix}.pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at {weights_path}.")
        ckpt = torch.load(weights_path, map_location=device)
        G.load_state_dict(ckpt['G'])
        F_gen.load_state_dict(ckpt['F'])
        print(f"Loaded weights from {weights_path} for testing own face.")
        test_own_face(G, F_gen, args.test_image, suffix)
        return

    # Data Setup
    transform = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    print("Loading CelebA dataset...")
    BLONDE_ATTR = 9
    orig_check_integrity = torchvision.datasets.CelebA._check_integrity
    try:
        # Try loading local files first by bypassing the integrity check (which requires the zip file)
        torchvision.datasets.CelebA._check_integrity = lambda self: True
        celeba = torchvision.datasets.CelebA('./data', split='train', target_type='attr', download=False, transform=transform)
        print("Successfully loaded CelebA dataset from local files.")
        dark_idx = [i for i, (_, attr) in enumerate(celeba) if attr[BLONDE_ATTR] == 0][:5000]
        blonde_idx = [i for i, (_, attr) in enumerate(celeba) if attr[BLONDE_ATTR] == 1][:5000]
        dark_subset = torch.utils.data.Subset(celeba, dark_idx)
        blonde_subset = torch.utils.data.Subset(celeba, blonde_idx)
    except Exception as e:
        torchvision.datasets.CelebA._check_integrity = orig_check_integrity
        try:
            print("Local CelebA files not found or incomplete. Trying to download...")
            celeba = torchvision.datasets.CelebA('./data', split='train', target_type='attr', download=True, transform=transform)
            dark_idx = [i for i, (_, attr) in enumerate(celeba) if attr[BLONDE_ATTR] == 0][:5000]
            blonde_idx = [i for i, (_, attr) in enumerate(celeba) if attr[BLONDE_ATTR] == 1][:5000]
            dark_subset = torch.utils.data.Subset(celeba, dark_idx)
            blonde_subset = torch.utils.data.Subset(celeba, blonde_idx)
        except Exception as e2:
            print(f"\n[WARNING] Could not load CelebA dataset: {e2}")
            print("This is a known Google Drive quota limit issue on CelebA torchvision downloader.")
            print("If you are running locally, we will use a fallback Dummy CelebA dataset (random tensors) so the script doesn't crash.")
            print("When you run on Google Colab or AIT Puffer, torchvision download will work automatically.")
            
            class DummyCelebA(Dataset):
                def __init__(self, size=1000):
                    self.size = size
                def __len__(self):
                    return self.size
                def __getitem__(self, idx):
                    img = torch.randn(3, IMG_SIZE, IMG_SIZE)
                    attr = torch.zeros(40, dtype=torch.long)
                    attr[BLONDE_ATTR] = 1 if idx % 2 == 0 else 0
                    return img, attr
            
            celeba = DummyCelebA()
            dark_subset = celeba
            blonde_subset = celeba
    finally:
        torchvision.datasets.CelebA._check_integrity = orig_check_integrity
    
    loader_dark = DataLoader(dark_subset, batch_size=16, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
    loader_blonde = DataLoader(blonde_subset, batch_size=16, shuffle=True, num_workers=NUM_WORKERS, drop_last=True)
    
    D_X = PatchDiscriminator().to(device)
    D_Y = PatchDiscriminator().to(device)
    
    opt_G = torch.optim.Adam(list(G.parameters()) + list(F_gen.parameters()), lr=2e-4, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(list(D_X.parameters()) + list(D_Y.parameters()), lr=2e-4, betas=(0.5, 0.999))
    
    adv_loss = nn.MSELoss()
    cyc_loss = nn.L1Loss()
    
    if args.train:
        print(f"Training CycleGAN for {args.epochs} epochs (lambda_cyc = {lambda_cyc})...")
        g_losses, d_losses = [], []
        epoch_times = []
        
        for epoch in range(args.epochs):
            t0 = time.time()
            g_ep, d_ep = [], []
            dark_iter = iter(loader_dark)
            blonde_iter = iter(loader_blonde)
            n_batches = min(len(loader_dark), len(loader_blonde))
            
            for _ in tqdm(range(n_batches), desc=f"CycleGAN Epoch {epoch+1}/{args.epochs}"):
                try:
                    real_x, _ = next(dark_iter)
                    real_y, _ = next(blonde_iter)
                except StopIteration:
                    break
                real_x, real_y = real_x.to(device), real_y.to(device)
                
                # ---- Train Generators G and F ----
                opt_G.zero_grad()
                
                fake_y = G(real_x)
                fake_x = F_gen(real_y)
                
                # Cycle consistency
                cycle_x = F_gen(fake_y)
                cycle_y = G(fake_x)
                
                # Identity
                idt_x = F_gen(real_x)
                idt_y = G(real_y)
                
                patch_shape = D_Y(fake_y).shape
                real_label = torch.ones(patch_shape, device=device)
                fake_label = torch.zeros(patch_shape, device=device)
                
                loss_G_adv = adv_loss(D_Y(fake_y), real_label) + adv_loss(D_X(fake_x), real_label)
                loss_cycle = cyc_loss(cycle_x, real_x) + cyc_loss(cycle_y, real_y)
                loss_idt = cyc_loss(idt_x, real_x) + cyc_loss(idt_y, real_y)
                
                loss_G_total = loss_G_adv + lambda_cyc * loss_cycle + lambda_idt * loss_idt
                loss_G_total.backward()
                opt_G.step()
                
                # ---- Train Discriminators ----
                opt_D.zero_grad()
                loss_DX = adv_loss(D_X(real_x), real_label) + adv_loss(D_X(fake_x.detach()), fake_label)
                loss_DY = adv_loss(D_Y(real_y), real_label) + adv_loss(D_Y(fake_y.detach()), fake_label)
                loss_D_total = (loss_DX + loss_DY) * 0.5
                loss_D_total.backward()
                opt_D.step()
                
                g_ep.append(loss_G_total.item())
                d_ep.append(loss_D_total.item())
                
            ep_time = time.time() - t0
            epoch_times.append(ep_time)
            g_losses.append(np.mean(g_ep))
            d_losses.append(np.mean(d_ep))
            print(f"Epoch {epoch+1:02d} | G Loss: {g_losses[-1]:.3f} | D Loss: {d_losses[-1]:.3f} | Time: {ep_time:.1f}s")
            
        torch.save({'G': G.state_dict(), 'F': F_gen.state_dict()}, f"saved/cyclegan_celeba{suffix}.pt")
        print(f"Saved weights to saved/cyclegan_celeba{suffix}.pt")
        
        # Save plots
        plt.figure(figsize=(10, 4))
        plt.plot(g_losses, label='Generator Loss')
        plt.plot(d_losses, label='Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'CycleGAN Training Loss (lambda_cyc = {lambda_cyc})')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'figures/cyclegan_loss{suffix}.png')
        plt.close()
        
    else:
        weights_path = args.weights if args.weights else f"saved/cyclegan_celeba{suffix}.pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at {weights_path}. Please train first.")
        ckpt = torch.load(weights_path, map_location=device)
        G.load_state_dict(ckpt['G'])
        F_gen.load_state_dict(ckpt['F'])
        print(f"Loaded weights from {weights_path}")
        
    # Handle Test Image (your face)
    if args.test_image:
        test_own_face(G, F_gen, args.test_image, suffix)
    else:
        # Generate translations grid
        generate_cyclegan_grid(G, F_gen, dark_subset, blonde_subset, suffix)

def denorm(t):
    return (t * 0.5 + 0.5).clamp(0, 1)

def generate_cyclegan_grid(G, F_gen, dark_subset, blonde_subset, suffix):
    G.eval()
    F_gen.eval()
    with torch.no_grad():
        batch_x, _ = next(iter(DataLoader(dark_subset, batch_size=4, shuffle=True)))
        batch_y, _ = next(iter(DataLoader(blonde_subset, batch_size=4, shuffle=True)))
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        fake_y = G(batch_x).cpu()
        fake_x = F_gen(batch_y).cpu()
        
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    row_labels = ['Real Dark', 'Dark -> Blonde', 'Real Blonde', 'Blonde -> Dark']
    imgs_list  = [batch_x.cpu(), fake_y, batch_y.cpu(), fake_x]
    
    for row in range(4):
        for col in range(4):
            axes[row, col].imshow(denorm(imgs_list[row][col]).permute(1, 2, 0))
            axes[row, col].axis('off')
        axes[row, 0].set_ylabel(row_labels[row], fontsize=9)
        
    plt.suptitle(f'CycleGAN Translation Grid (lambda_cyc={suffix.split("_")[-1]})', fontsize=13)
    plt.tight_layout()
    grid_name = f'figures/cyclegan_translation_grid{suffix}.png'
    plt.savefig(grid_name)
    plt.close()
    print(f"Saved translation grid to {grid_name}")

def test_own_face(G, F_gen, image_path, suffix):
    if not os.path.exists(image_path):
        print(f"Test image file '{image_path}' not found! Skipping own face test.")
        return
        
    print(f"Running style transfer on face: {image_path}")
    face_transform = transforms.Compose([
        transforms.CenterCrop(min(Image.open(image_path).size)),
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    img_pil = Image.open(image_path).convert('RGB')
    img_tensor = face_transform(img_pil).unsqueeze(0).to(device)
    
    G.eval()
    F_gen.eval()
    with torch.no_grad():
        to_blonde = G(img_tensor).squeeze(0).cpu()
        to_dark = F_gen(img_tensor).squeeze(0).cpu()
        
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    titles = ['Original', 'G: → Blonde Hair', 'F: → Dark Hair']
    imgs = [img_tensor.squeeze(0).cpu(), to_blonde, to_dark]
    for ax, title, img in zip(axes, titles, imgs):
        ax.imshow(denorm(img).permute(1, 2, 0))
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    plt.suptitle(f'CycleGAN — Your Face (lambda_cyc={suffix.split("_")[-1]})', fontsize=14)
    plt.tight_layout()
    output_path = f'figures/own_face_transfer{suffix}.png'
    plt.savefig(output_path)
    plt.close()
    print(f"Saved own face test result to {output_path}")

# ----------------- DDPM -----------------
def run_ddpm(args):
    T = 1000
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    mnist = torchvision.datasets.MNIST('./data', train=True, download=True, transform=transform)
    loader = DataLoader(mnist, batch_size=128, shuffle=True, num_workers=NUM_WORKERS)
    
    schedule_name = args.schedule if args.schedule else 'linear'
    print(f"Initializing DDPM with {schedule_name} schedule...")
    
    if schedule_name == 'linear':
        betas = linear_beta_schedule(T).to(device)
    elif schedule_name == 'cosine':
        betas = cosine_beta_schedule(T).to(device)
    else:
        raise ValueError(f"Unknown schedule: {schedule_name}")
        
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    sqrt_alpha_bar = torch.sqrt(alpha_bar)
    sqrt_one_minus_ab = torch.sqrt(1.0 - alpha_bar)
    
    unet = SimpleUNet().to(device)
    opt_ddpm = torch.optim.Adam(unet.parameters(), lr=2e-4)
    
    def q_sample(x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        return sqrt_alpha_bar[t][:, None, None, None] * x0 + \
               sqrt_one_minus_ab[t][:, None, None, None] * noise
               
    suffix = f"_{schedule_name}"
    
    if args.train:
        print(f"Training DDPM for {args.epochs} epochs with {schedule_name} schedule...")
        losses = []
        for epoch in range(args.epochs):
            unet.train()
            ep_loss = []
            for x0, _ in tqdm(loader, desc=f"DDPM Epoch {epoch+1}/{args.epochs}"):
                x0 = x0.to(device)
                B = x0.size(0)
                
                t = torch.randint(0, T, (B,), device=device)
                noise = torch.randn_like(x0)
                x_t = q_sample(x0, t, noise)
                
                pred_noise = unet(x_t, t)
                loss = F.mse_loss(pred_noise, noise)
                
                opt_ddpm.zero_grad()
                loss.backward()
                opt_ddpm.step()
                
                ep_loss.append(loss.item())
                
            losses.append(np.mean(ep_loss))
            print(f"Epoch {epoch+1:03d} | Loss: {losses[-1]:.4f}")
            
        torch.save(unet.state_dict(), f"saved/ddpm_mnist{suffix}.pt")
        print(f"Saved weights to saved/ddpm_mnist{suffix}.pt")
        
        # Save plots
        plt.figure(figsize=(10, 4))
        plt.plot(losses, label='Denoising MSE Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'DDPM Training Loss ({schedule_name} schedule)')
        plt.grid(True)
        plt.savefig(f'figures/ddpm_loss{suffix}.png')
        plt.close()
        
    else:
        weights_path = args.weights if args.weights else f"saved/ddpm_mnist{suffix}.pt"
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Weights not found at {weights_path}. Please train first.")
        unet.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights from {weights_path}")
        
    # Generate / Denoising outputs
    unet.eval()
    
    # Precompute values for reverse process
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    posterior_variance = betas * (1.0 - F.pad(alpha_bar[:-1], (1, 0), value=1.0)) / (1.0 - alpha_bar)
    
    @torch.no_grad()
    def p_sample(x_t, t_scalar):
        t_batch = torch.full((x_t.size(0),), t_scalar, device=device, dtype=torch.long)
        pred_noise = unet(x_t, t_batch)
        coeff = betas[t_scalar] / sqrt_one_minus_ab[t_scalar]
        mean = sqrt_recip_alphas[t_scalar] * (x_t - coeff * pred_noise)
        if t_scalar == 0:
            return mean
        noise = torch.randn_like(x_t)
        return mean + torch.sqrt(posterior_variance[t_scalar]) * noise

    if args.generate:
        n_samples = args.n if args.n else 64
        print(f"Generating {n_samples} DDPM samples...")
        x = torch.randn(n_samples, 1, 28, 28).to(device)
        for t in tqdm(reversed(range(T)), total=T, desc='Sampling'):
            x = p_sample(x, t)
            
        grid = torchvision.utils.make_grid(x, nrow=8, normalize=True)
        plt.figure(figsize=(10, 10))
        plt.imshow(grid.permute(1, 2, 0).cpu())
        plt.axis('off')
        plt.title(f'DDPM Generated MNIST Samples ({schedule_name} schedule)')
        grid_name = f'figures/ddpm_generated_samples{suffix}.png'
        plt.savefig(grid_name)
        plt.close()
        print(f"Saved generated samples to {grid_name}")
        
    else:
        # Generate with trajectory
        print("Generating reverse diffusion denoising trajectory...")
        n_traj = 8
        x = torch.randn(n_traj, 1, 28, 28).to(device)
        snapshots = []
        show_at = {999, 800, 600, 400, 200, 100, 50, 0}
        
        for t in reversed(range(T)):
            x = p_sample(x, t)
            if t in show_at:
                snapshots.append((t, x.cpu().clone()))
                
        fig, axes = plt.subplots(8, len(snapshots), figsize=(len(snapshots)*1.5, 12))
        for col, (t_val, imgs) in enumerate(snapshots):
            for row in range(8):
                ax = axes[row][col]
                ax.imshow(imgs[row].squeeze().numpy(), cmap='gray')
                ax.axis('off')
                if row == 0:
                    ax.set_title(f't={t_val}', fontsize=9)
                    
        plt.suptitle(f'Reverse Diffusion Process: Noise → Digit ({schedule_name})', fontsize=13)
        plt.tight_layout()
        traj_name = f'figures/ddpm_denoising_trajectory{suffix}.png'
        plt.savefig(traj_name)
        plt.close()
        print(f"Saved denoising trajectory to {traj_name}")

# ----------------- Noise Schedule Plotting Utility -----------------
def plot_noise_schedules():
    T = 1000
    linear_betas = linear_beta_schedule(T)
    cosine_betas = cosine_beta_schedule(T)
    
    linear_alphas_bar = torch.cumprod(1.0 - linear_betas, dim=0)
    cosine_alphas_bar = torch.cumprod(1.0 - cosine_betas, dim=0)
    
    plt.figure(figsize=(8, 5))
    plt.plot(linear_alphas_bar.numpy(), label=r'Linear Schedule $\bar{\alpha}_t$', color='steelblue')
    plt.plot(cosine_alphas_bar.numpy(), label=r'Cosine Schedule $\bar{\alpha}_t$', color='orange')
    plt.xlabel('Timesteps t')
    plt.ylabel(r'Signal Retention $\bar{\alpha}_t$')
    plt.title(r'Noise Schedule Signal Retention Comparison ($\bar{\alpha}_t$ Curves)')
    plt.legend()
    plt.grid(True)
    plt.savefig('figures/noise_schedule_comparison.png')
    plt.close()
    print("Saved noise schedule comparison plot to figures/noise_schedule_comparison.png")

# ==============================================================================
# MAIN ROUTER
# ==============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Deep Learning Assignment 4: Generative Models (GAN, CycleGAN, DDPM)")
    parser.add_argument('--model', type=str, choices=['gan', 'cyclegan', 'ddpm', 'utils'], required=True,
                        help="Model family to run: gan, cyclegan, ddpm or utils (for general plotting)")
    parser.add_argument('--dataset', type=str, choices=['mnist', 'celeba'], help="Dataset to use: mnist or celeba")
    parser.add_argument('--epochs', type=int, default=20, help="Number of training epochs")
    parser.add_argument('--train', action='store_true', help="Flag to train the model")
    parser.add_argument('--lr-d', type=float, help="Learning rate for discriminator (GAN mode collapse ablation)")
    parser.add_argument('--lambda-cyc', type=float, help="Cycle consistency loss weight (CycleGAN ablation)")
    parser.add_argument('--schedule', type=str, choices=['linear', 'cosine'], help="DDPM noise schedule: linear or cosine")
    parser.add_argument('--generate', action='store_true', help="Flag to generate samples")
    parser.add_argument('--n', type=int, default=64, help="Number of samples to generate")
    parser.add_argument('--weights', type=str, help="Path to custom model weights")
    parser.add_argument('--test-image', type=str, help="Path to a custom image for CycleGAN inference (e.g. my_face.jpg)")
    
    args = parser.parse_args()
    
    if args.model == 'gan':
        run_gan(args)
    elif args.model == 'cyclegan':
        run_cyclegan(args)
    elif args.model == 'ddpm':
        run_ddpm(args)
    elif args.model == 'utils':
        plot_noise_schedules()
