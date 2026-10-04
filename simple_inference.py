from models import *
import torch
import matplotlib.pyplot as plt

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    latent_dim = 100
    image_size = 128

    model = Generator(latent_dim, image_size).to(device)
    model.load_state_dict(torch.load("generator_flowers64.pth", map_location=device))
    model.eval()

    def get_image():
        with torch.no_grad():
            z = torch.randn(1, latent_dim, device=device)
            img = model(z).squeeze(0).cpu()
            img = (img * 0.5 + 0.5).clamp(0, 1)
            return img.permute(1, 2, 0).numpy()

    fig, ax = plt.subplots()
    ax.axis('off')
    im = ax.imshow(get_image())

    def on_key(event):
        if event.key == ' ':
            im.set_data(get_image())
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key)
    plt.show()

if __name__ == '__main__':
    main()
