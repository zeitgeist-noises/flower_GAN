import math
import torch
import torch.nn.functional as F

class HypersphereWalker:
    def __init__(self, dimension: int, speed: float, perturb: float, truncation: float, device: torch.device = torch.device('cpu')):
        self.dimension = dimension
        self.speed = speed
        self.perturb = perturb
        self.device = device
        self.R = math.sqrt(dimension) * truncation

        self.z = None
        self.v = None
        self.reset()

    def reset(self) -> None:
        """Reseeds random position and velocity along hypersphere"""
        z_raw = torch.randn(1, self.dimension, device=self.device)
        self.z = self.R * F.normalize(z_raw, dim=-1)

        v_raw = torch.randn(1, self.dimension, device=self.device)
        v_tangent = v_raw - (v_raw * self.z).sum() * (self.z / (self.R * self.R))
        self.v = self.speed * F.normalize(v_tangent, dim=-1)

    def step(self, dt: float, c_speed=1.0, c_perturb=1.0) -> torch.Tensor:
        """Steps along surface of hypersphere with random velocity perturbation"""
        speed_scaled = self.speed * c_speed
        perturb_rate = self.perturb * c_perturb
        
        # update position on sphere
        d_theta = (speed_scaled * dt) / self.R
        z_hat = self.z / self.R
        v_hat = self.v / speed_scaled

        z_new_hat = math.cos(d_theta) * z_hat + math.sin(d_theta) * v_hat
        self.z = self.R * F.normalize(z_new_hat, dim=-1)

        # update velocity to sphere tangent space
        v_hat = -math.sin(d_theta) * z_hat + math.cos(d_theta) * v_hat

        # perturb velocity
        noise = torch.randn(1, self.dimension, device=self.device)
        noise_tangent = noise - (noise * z_new_hat).sum() * z_new_hat
        noise_hat = F.normalize(noise_tangent, dim=-1)

        theta_perturbed = perturb_rate * dt
        v_pertrubed_hat = math.cos(theta_perturbed) * v_hat + math.sin(theta_perturbed) * noise_hat

        self.v = speed_scaled * F.normalize(v_pertrubed_hat, dim=-1)

        return self.z
