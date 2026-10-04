import torch
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from models import *


# hyperparameters
latent_dim = 100
image_size = 128 # accepts only 2^n | n <= 7
batch_size = 32
lr = 0.0002
beta1 = 0.5
beta2 = 0.999
num_epochs = 6


def main():
    # ensure python is using gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    torch.backends.cudnn.enabled = False
    
    # define data transform
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    # load dataset
    train_dataset = datasets.Flowers102(root='./data',
                                       split='test',
                                       download=True,
                                       transform=transform)

    dataloader = torch.utils.data.DataLoader(train_dataset,
                                             batch_size=batch_size,
                                             shuffle=True,
                                             num_workers=4,
                                             pin_memory=True)
    
    # initialize GAN components
    generator = Generator(latent_dim, image_size).to(device)
    discriminator = Discriminator(image_size).to(device)

    adversarial_loss = nn.BCELoss()

    optimizer_G = optim.Adam(generator.parameters(),
                             lr=lr,
                             betas=(beta1, beta2))

    optimizer_D = optim.Adam(discriminator.parameters(),
                             lr=lr,
                             betas=(beta1, beta2))
    
    # train
    for epoch in range(num_epochs):
        for i, batch in enumerate(dataloader):
        
            real_images = batch[0].to(device)
        
            valid = torch.ones(real_images.size(0), 1, device=device)
            fake = torch.zeros(real_images.size(0), 1, device=device)

            optimizer_D.zero_grad()
        
            z = torch.randn(real_images.size(0), latent_dim, device=device)
        
            fake_images = generator(z)

            real_loss = adversarial_loss(discriminator(real_images), valid)
            fake_loss = adversarial_loss(discriminator(fake_images.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
        
            d_loss.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
        
            gen_images = generator(z)
            
            g_loss = adversarial_loss(discriminator(gen_images), valid)
            g_loss.backward()
            optimizer_G.step()
        
            if (i + 1) % 20 == 0:
                print(
                    f"Epoch [{epoch+1}/{num_epochs}] "
                    + f" Batch {i+1}/{len(dataloader)} "
                    + f"Discriminator Loss: {d_loss.item():.4f} "
                    + f"Generator Loss: {g_loss.item():.4f}"
                )


        #save model
        torch.save(generator.state_dict(), f"models/progression/generator_flowers64_epoch{epoch+1}.pth")


if __name__ == '__main__':
    main()
