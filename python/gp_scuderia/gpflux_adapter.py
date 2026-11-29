"""GPflux adapter: models.deep_gp (CIP-0008) realised with GPflux GPLayers.

GPflux is a deep-GP layer library over GPflow, so this adapter claims only models.deep_gp.
Every layer is a whitened GPLayer: its kernel is a SharedIndependent GPflow kernel, its
inducing points are shared across outputs, its mean map is a GPflow Linear, and its KL is
GPLayer.prior_kl. The estimator (ELBO, frozen hidden noise, predictions) is _common.deep_reference,
which the GPyTorch adapter also uses, so the two frameworks differ only in their layer code.

GPflow adds a jitter to K_uu inside its conditional; the reference runs under the same
jitter as the GPflow adapter (1e-10), which is negligible at the golden tolerances.
"""
import numpy as np
import gpflow
import tensorflow as tf
from gpflux.layers import GPLayer
from ._common import UnsupportedByFramework, deep_reference

VI_JITTER = 1e-10


def _kern(node, d):
    if node.get("active_dims") is not None:
        raise UnsupportedByFramework("GPflux adapter: active_dims in a deep_gp kernel")
    t = node["type"]
    if t == "kern.add":
        return gpflow.kernels.Sum([_kern(p, d) for p in node["parts"]])
    if t == "kern.rbf":
        ls = node["lengthscale"]
        ls = np.array(ls, float) if isinstance(ls, list) else float(ls)
        return gpflow.kernels.SquaredExponential(variance=float(node["variance"]), lengthscales=ls)
    if t == "kern.bias":
        return gpflow.kernels.Constant(variance=float(node["variance"]))
    raise UnsupportedByFramework("GPflux adapter: %s" % t)


def _layer(spec, din, num_data):
    dout = spec["output_dim"]
    Z = np.array(spec["inducing"]["z"], float)
    kernel = gpflow.kernels.SharedIndependent(_kern(spec["kernel"], din), output_dim=dout)
    inducing = gpflow.inducing_variables.SharedIndependentInducingVariables(
        gpflow.inducing_variables.InducingPoints(Z))
    mean = gpflow.mean_functions.Linear(A=np.array(spec["mean_map"]["weight"], float), b=np.zeros(dout))
    layer = GPLayer(kernel, inducing, num_data=num_data, mean_function=mean,
                    num_latent_gps=dout, whiten=True, verbose=False)
    v = spec["variational"]
    layer.q_mu.assign(np.array(v["q_mean"], float))
    layer.q_sqrt.assign(np.array(v["q_chol"], float))   # [Q, M, M], lower triangular per output
    return layer


def reference(doc, Xnew):
    if doc.get("type") != "models.deep_gp":
        raise UnsupportedByFramework("GPflux adapter realises models.deep_gp only (got %s)" % doc.get("type"))
    num_data = len(doc["data"]["X"])
    dims = [doc["input_dim"]] + [layer["output_dim"] for layer in doc["layers"][:-1]]
    with gpflow.config.as_context(gpflow.config.Config(jitter=VI_JITTER)):
        layers = [_layer(spec, d, num_data) for spec, d in zip(doc["layers"], dims)]

        def marginals(ell, H):
            mu, var = layers[ell].predict(tf.constant(H, dtype=tf.float64), full_cov=False, full_output_cov=False)
            return mu.numpy(), var.numpy()

        def kl(ell):
            return float(layers[ell].prior_kl().numpy())

        return deep_reference(doc, Xnew, marginals, kl)
