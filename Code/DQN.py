import torch
from torch import nn
import numpy as np

class AgentNN(nn.Module):
    def __init__(self, input_shape, num_actions, freeze=False):
        super(AgentNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.network = nn.Sequential(
            self.conv_layers,
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

        if freeze:
            self._freeze()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)


    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def _freeze(self):
        for param in self.network.parameters():
            param.requires_grad = False

    def forward(self, s):
        return self.network(s)


class MarioEncoder(nn.Module):
    def __init__(self, input_shape):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc(x)
        return x

    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))


class DiversityActor(nn.Module):
    def __init__(self, input_shape, num_actions, len_Z, freeze=False):
        super(DiversityActor, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.fc_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU()
        )

        self.z_layers = nn.Sequential(
            nn.Linear(len_Z, 512),
            nn.ReLU(),
        )

        self.fc = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, num_actions)
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)


    def forward(self, s, z):
        s = self.conv_layers(s)
        s = self.fc_encoder(s)

        z = self.z_layers(z)

        x = torch.cat((s, z), dim=1)
        x = self.fc(x)
        return x

    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def load_pretrained_encoder(self, path):
        sd = torch.load(path)

        # Conv layers overnemen
        self.conv_layers.load_state_dict({
            k[len("conv_layers."):]: v
            for k, v in sd.items() if k.startswith("conv_layers.")
        })

        # Eerste FC-layer (fc_encoder[1]) overnemen
        self.fc_encoder[1].load_state_dict({
            k[len("fc.1."):]: v
            for k, v in sd.items() if k.startswith("fc.1.")
        })

    def conv_parameters(self):
        return list(self.conv_layers.parameters())

    def nonconv_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("conv_layers")]

    def numel(self):
        return sum(p.numel() for p in self.parameters())


class DiversityDiscriminator(nn.Module):
    def __init__(self, input_shape, len_Z, freeze=False):
        super(DiversityDiscriminator, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        conv_out_size = self._get_conv_out(input_shape)

        self.fc_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(conv_out_size, 512),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, len_Z)
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.to(self.device)


    def forward(self, s):
        s = self.conv_layers(s)
        s = self.fc_encoder(s)

        pred_z = self.fc(s)
        return pred_z

    def _get_conv_out(self, shape):
        o = self.conv_layers(torch.zeros(1, *shape))
        return int(np.prod(o.size()))

    def load_pretrained_encoder(self, path):
        sd = torch.load(path)

        # Conv layers overnemen
        self.conv_layers.load_state_dict({
            k[len("conv_layers."):]: v
            for k, v in sd.items() if k.startswith("conv_layers.")
        })

        # Eerste FC-layer (fc_encoder[1]) overnemen
        self.fc_encoder[1].load_state_dict({
            k[len("fc.1."):]: v
            for k, v in sd.items() if k.startswith("fc.1.")
        })

    def conv_parameters(self):
        return list(self.conv_layers.parameters())

    def nonconv_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("conv_layers")]

    def numel(self):
        return sum(p.numel() for p in self.parameters())




