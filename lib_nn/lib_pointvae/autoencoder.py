"""JAX/Flax-NNX port of VSIGD's BetaVAE over tri-plane features.

Faithful port of the original VSIGD ``lib_nn/lib_pointvae/autoencoder.py``. At
inference the encoder/decoder run in eval mode (BatchNorm uses running stats);
``reparameterize`` is stochastic (sampled with an explicit key) but can be forced
to the mean for deterministic parity checks. Frozen (pretrained) at inference.
"""
import jax
import jax.numpy as jnp
from flax import nnx

from lib_nn.lib_pointvae import jax_ops as ops
from lib_nn.lib_pointvae.conv_pointnet import Linear, Conv2d, ConvTranspose2d


class BatchNorm2d(nnx.Module):
    """nn.BatchNorm2d, eval mode only (running statistics)."""

    def __init__(self, num_features, eps=1e-5, rngs=None):
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((num_features,)))
        self.bias = nnx.Param(jnp.zeros((num_features,)))
        self.running_mean = nnx.Param(jnp.zeros((num_features,)))
        self.running_var = nnx.Param(jnp.ones((num_features,)))

    def __call__(self, x):
        return ops.batchnorm2d_eval(
            x,
            self.running_mean.value,
            self.running_var.value,
            self.weight.value,
            self.bias.value,
            self.eps,
        )


class BetaVAE(nnx.Module):
    def __init__(
        self,
        in_channels,
        latent_dim,
        conv_out_size=(2, 2),
        hidden_dims=None,
        rngs=None,
    ):
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        conv_out = int(conv_out_size[0] * conv_out_size[1])
        if hidden_dims is None:
            hidden_dims = [512, 512, 512, 512, 512]
        self.hidden_dims = list(hidden_dims)

        # encoder: [Conv2d(stride2,pad1), BN, LeakyReLU] x len(hidden_dims)
        enc = []
        cin = in_channels
        for h in hidden_dims:
            enc += [Conv2d(cin, h, 3, stride=2, padding=1, rngs=rngs),
                    BatchNorm2d(h, rngs=rngs)]
            cin = h
        self.encoder = nnx.List(enc)

        self.fc_mu = Linear(hidden_dims[-1] * conv_out, latent_dim, rngs=rngs)
        self.fc_var = Linear(hidden_dims[-1] * conv_out, latent_dim, rngs=rngs)
        self.decoder_input = Linear(latent_dim, hidden_dims[-1] * 4, rngs=rngs)

        rev = list(reversed(hidden_dims))
        dec = []
        for i in range(len(rev) - 1):
            dec += [ConvTranspose2d(rev[i], rev[i + 1], 3, stride=2, padding=1,
                                    output_padding=1, rngs=rngs),
                    BatchNorm2d(rev[i + 1], rngs=rngs)]
        self.decoder = nnx.List(dec)

        self.final_convT = ConvTranspose2d(rev[-1], rev[-1], 3, stride=2, padding=1,
                                           output_padding=1, rngs=rngs)
        self.final_bn = BatchNorm2d(rev[-1], rngs=rngs)
        self.final_conv = Conv2d(rev[-1], in_channels, 3, stride=1, padding=1, rngs=rngs)

    def encode(self, x):
        for i in range(0, len(self.encoder), 2):
            x = ops.leaky_relu(self.encoder[i + 1](self.encoder[i](x)))
        x = x.reshape(x.shape[0], -1)  # flatten [B, D*4]
        return self.fc_mu(x), self.fc_var(x)

    def decode(self, z):
        x = self.decoder_input(z)
        x = x.reshape(-1, x.shape[-1] // 4, 2, 2)
        for i in range(0, len(self.decoder), 2):
            x = ops.leaky_relu(self.decoder[i + 1](self.decoder[i](x)))
        x = ops.leaky_relu(self.final_bn(self.final_convT(x)))
        x = jnp.tanh(self.final_conv(x))
        return x

    def reparameterize(self, mu, log_var, key=None):
        if key is None:  # deterministic (parity / mean)
            return mu
        std = jnp.exp(0.5 * log_var)
        eps = jax.random.normal(key, std.shape)
        return eps * std + mu

    def __call__(self, x, key=None):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var, key=key)
        return self.decode(z), x, mu, log_var, z
