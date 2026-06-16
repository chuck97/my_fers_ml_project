import numpy as np
import keras
import tensorflow as tf

from keras.layers import (
    Layer, Input, Conv1D, AveragePooling1D,
    UpSampling1D, Concatenate
)
from keras.models import Model


class CyclicPadding1D(Layer):
    """
    Periodic / cyclic padding for 1D fields.

    Input shape : (batch, space, channels)
    Output shape: (batch, space + 2 * padding, channels)
    """

    def __init__(self, padding, **kwargs):
        super().__init__(**kwargs)
        self.padding = int(padding)

    def call(self, inputs):
        if self.padding == 0:
            return inputs

        left = inputs[:, -self.padding:, :]
        right = inputs[:, :self.padding, :]
        return tf.concat([left, inputs, right], axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({"padding": self.padding})
        return config


class UNet1D:
    """
    Simple 1D U-Net for Lorenz-96 DA.

    Interface is intentionally similar to NeuralNet from NeuralNet.py:
      - make_input()
      - maketargets()
      - buildmodel()
      - train()
      - assimilate()

    Important:
    Every Conv1D is preceded by CyclicPadding1D.
    No Conv1D uses zero-padding.
    """

    def __init__(
        self,
        nlayers=None,
        filter_size=3,
        N=40,
        base_filters=8,
        depth=2,
    ):
        self.ytest = None
        self.ytrain = None
        self.xtest = None
        self.xtrain = None
        self.model = None

        self.nlayers = nlayers
        self.filter_size = int(filter_size)
        self.N = int(N)
        self.base_filters = int(base_filters)
        self.depth = int(depth)

        if self.filter_size % 2 == 0:
            raise ValueError("filter_size must be odd for symmetric cyclic padding.")

        if self.N % (2 ** self.depth) != 0:
            raise ValueError(
                f"N={self.N} must be divisible by 2**depth={2**self.depth} "
                "so that U-Net down/up sampling returns exactly length N."
            )

    def make_input(self, xin, yin):
        """
        Create model input from forecast mean and observations.

        Input:
          xin: forecast mean, shape (nsamples, N) or (N,)
          yin: observations, shape (nsamples, N) or (N,)

        Output:
          X: shape (nsamples, N, 2)
             channel 0 = forecast
             channel 1 = observation innovation = y - forecast

        Cyclic padding is NOT applied here.
        It is applied inside the model before every Conv1D.
        """

        xf = np.asarray(xin, dtype=np.float32)
        y = np.asarray(yin, dtype=np.float32)

        if xf.ndim == 1:
            xf = xf.reshape(1, -1)
            y = y.reshape(1, -1)

        if xf.shape[1] != self.N:
            raise ValueError(f"Expected xin.shape[1] = {self.N}, got {xf.shape[1]}.")

        innovation = y - xf
        X = np.stack([xf, innovation], axis=-1)

        return X.astype(np.float32)

    def maketargets(self, x):
        """
        Create targets with shape (nsamples, N, 1).
        """

        arr = np.asarray(x, dtype=np.float32)

        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        return arr[..., np.newaxis].astype(np.float32)

    def _cyclic_conv(self, x, filters, kernel_size=None, activation="relu", name=None):
        """
        Conv1D with cyclic padding.

        This is the key part: every convolution gets periodic padding first,
        then Conv1D uses padding='valid', never zero-padding.
        """

        if kernel_size is None:
            kernel_size = self.filter_size

        pad = kernel_size // 2
        x = CyclicPadding1D(pad, name=None if name is None else name + "_cycpad")(x)

        return Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding="valid",
            activation=activation,
            name=name,
        )(x)

    def _conv_block(self, x, filters, block_name):
        x = self._cyclic_conv(
            x, filters, activation="relu", name=f"{block_name}_conv1"
        )
        x = self._cyclic_conv(
            x, filters, activation="relu", name=f"{block_name}_conv2"
        )
        return x

    def buildmodel(self):
        """
        Build a simple 1D U-Net.

        For N=40 and depth=2:
          40 -> 20 -> 10 -> 20 -> 40
        """

        inputs = Input(shape=(self.N, 2), name="forecast_and_innovation")

        skips = []
        x = inputs

        # Encoder
        for level in range(self.depth):
            filters = self.base_filters * (2 ** level)
            x = self._conv_block(x, filters, block_name=f"enc{level + 1}")
            skips.append(x)
            x = AveragePooling1D(pool_size=2, name=f"down{level + 1}")(x)

        # Bottleneck
        filters = self.base_filters * (2 ** self.depth)
        x = self._conv_block(x, filters, block_name="bottleneck")

        # Decoder
        for level in reversed(range(self.depth)):
            filters = self.base_filters * (2 ** level)
            x = UpSampling1D(size=2, name=f"up{level + 1}")(x)
            x = Concatenate(name=f"skip{level + 1}")([x, skips[level]])
            x = self._conv_block(x, filters, block_name=f"dec{level + 1}")

        # Final projection to analysis estimate
        outputs = self._cyclic_conv(
            x,
            filters=1,
            kernel_size=self.filter_size,
            activation=None,
            name="analysis_output",
        )

        self.model = Model(inputs=inputs, outputs=outputs, name="UNet1D_L96")
        return self.model

    def _as_dataset(self, experiment):
        """
        Accept either:
          - an Experiment object with .ds
          - an xarray Dataset directly
        """
        if hasattr(experiment, "ds"):
            return experiment.ds
        return experiment

    def train(self, training_fraction, nepochs, optimizer, experiment):
        """
        Train U-Net using the same data layout as NeuralNet.train().
        """

        if self.model is None:
            self.buildmodel()

        self.model.compile(
            optimizer=optimizer,
            loss="mean_squared_error",
            metrics=[keras.metrics.RootMeanSquaredError()],
        )

        ds = self._as_dataset(experiment)

        xa = ds.xaens.data.mean(axis=1).transpose()[1:, :]
        xf = ds.xfens.data.mean(axis=1).transpose()[1:, :]
        xx = ds.xx.data[:, 1:].transpose()
        yy = ds.yy.data[:, 1:].transpose()

        nsamples = xx.shape[0]
        ntrain = int(nsamples * training_fraction)

        xtrain = self.make_input(xf[:ntrain, :], yy[:ntrain, :])
        ytrain = self.maketargets(xa[:ntrain, :])

        xtest = self.make_input(xf[ntrain:, :], yy[ntrain:, :])
        ytest = self.maketargets(xx[ntrain:, :])

        self.xtrain = xtrain
        self.xtest = xtest
        self.ytrain = ytrain
        self.ytest = ytest

        history = self.model.fit(
            xtrain,
            ytrain,
            epochs=nepochs,
            validation_data=(xtest, ytest),
            verbose=1,
        )

        return history

    def assimilate(self, xf, y):
        """
        Assimilate one forecast mean and observation vector using trained U-Net.

        Input:
          xf: shape (N,)
          y : shape (N,)

        Output:
          analysis mean, shape (N,)
        """

        if self.model is None:
            raise RuntimeError("Model has not been built/trained yet.")

        xin = self.make_input(xf, y)
        yout = self.model.predict(xin, verbose=0).reshape(self.N)

        return yout