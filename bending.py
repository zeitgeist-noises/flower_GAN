import torch

class NetworkBender:
    def __init__(self, model: torch.nn.Module, target_layer_idx: int, stride: int, shift: int):
        conv_layers = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        self.target_layer = conv_layers[target_layer_idx]

        self.stride = stride
        self.shift = shift

        self.active = True
        self.hook_handle = None

        self.attach()

    def _hook(self, module, input, output: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return output

        output[:, 0::self.stride] = torch.roll(output[:, 0::self.stride], shifts=self.shift, dims=1)

        return output

    def toggle(self) -> None:
        self.active = not self.active

    def attach(self) -> None:
        if self.hook_handle is None:
            self.hook_handle = self.target_layer.register_forward_hook(self._hook)

    def remove(self) -> None:
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
