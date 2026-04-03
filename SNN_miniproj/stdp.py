import numpy as np


class STDPLearner:
    def __init__(self, tau_pre=20.0, tau_post=20.0, learning_rate=0.01, w_max=1.0):
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.lr = learning_rate
        self.w_max = w_max

        self.trace_pre = 0.0
        self.trace_post = 0.0
        self.w = 0.5

    def update(self, pre_spike, post_spike, dt=1.0):
        dw = 0

        decay_pre = np.exp(-dt / self.tau_pre)
        decay_post = np.exp(-dt / self.tau_post)

        self.trace_pre *= decay_pre
        self.trace_post *= decay_post

        if pre_spike:
            self.trace_pre += 1
            self.w -= self.lr * self.trace_post

        if post_spike:
            self.trace_post += 1
            self.w += self.lr * self.trace_pre

        self.w = np.clip(self.w, 0, self.w_max)

        return dw


def generate_input_data(T_total=30000, n_in=200, dt=1.0, num_patterns=1, p_insert=0.5):
    """
    生成包含重复模式的泊松脉冲流
    """
    steps = int(T_total / dt)

    noise_rate = 30.0
    prob_noise = noise_rate * (dt / 1000.0)
    spike_train = np.random.rand(n_in, steps) < prob_noise
    pattern_times = []

    for i in range(num_patterns):
        pattern_duration = 50
        pattern_steps = int(pattern_duration / dt)
        pattern_matrix = np.random.rand(n_in, pattern_steps) < (30.0 * dt / 1000.0)

        for t in range(i * 200, steps - pattern_steps, num_patterns * 200):
            if np.random.rand() < p_insert:
                spike_train[:, t:t + pattern_steps] = pattern_matrix
                pattern_times.append(t * dt)

    pattern_times.sort()

    return spike_train, pattern_times, pattern_matrix


class PatternDetector:
    def __init__(self, n_in, n_neurons, v_inhib=10, lr_ltp=0.008, lr_ltd_rate=1.35):
        self.n_in = n_in
        self.n_neurons = n_neurons
        self.w = np.random.uniform(0.0, 0.5, size=(n_in, n_neurons))
        self.w_max = 1.0

        self.tau_m = 20.0
        self.v_rest = -65.0
        self.v_th = -50.0
        self.v = self.v_rest * np.ones(n_neurons)

        self.v_inhib = v_inhib

        self.lr_ltp = lr_ltp
        self.lr_ltd = self.lr_ltp * lr_ltd_rate
        self.trace_pre = np.zeros(n_in)
        self.trace_post = np.zeros(n_neurons)
        self.tau_trace = 20.0

    def step(self, input_spikes, dt=1.0):
        """
        One step simulation
        input_spikes: array of shape (n_in,) - bool or 0/1
        """
        i_syn = input_spikes @ self.w * 10

        dv = (-(self.v - self.v_rest) + i_syn) / self.tau_m * dt
        self.v += dv

        fired = np.zeros(self.n_neurons)
        if (self.v >= self.v_th).any():
            winner_idx = np.argmax(self.v)
            fired[winner_idx] = 1
            self.v[winner_idx] -= (self.v_th - self.v_rest)
            inhib_mask = np.arange(self.n_neurons) != winner_idx
            self.v[inhib_mask] -= self.v_inhib

        d_trace = np.exp(-dt / self.tau_trace)
        self.trace_pre *= d_trace
        self.trace_post *= d_trace

        active_inputs = np.where(input_spikes)[0]
        if len(active_inputs) > 0:
            self.trace_pre[active_inputs] += 1.0
            self.w[active_inputs, :] -= self.lr_ltd * self.trace_post

        if fired.any():
            self.trace_post[fired == 1] += 1.0
            self.w[:, fired == 1] += self.lr_ltp * self.trace_pre.reshape(-1, 1)

        self.w = np.clip(self.w, 0, self.w_max)

        return fired


try:
    from sklearn.datasets import fetch_openml
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def load_mnist_7_8():
    """Load MNIST and keep only digits 7 and 8."""
    print('???? MNIST ??????????????????...')

    if HAS_SKLEARN:
        mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto', data_home='sklearn_data')
        X = mnist.data.astype(np.float32) / 255.0
        y = mnist.target.astype(int)
    else:
        try:
            import tensorflow.keras as keras
            (x_tr, y_tr), (x_te, y_te) = keras.datasets.mnist.load_data()
            X = np.concatenate([x_tr.reshape(-1, 784), x_te.reshape(-1, 784)], axis=0).astype(np.float32) / 255.0
            y = np.concatenate([y_tr, y_te], axis=0).astype(int)
        except ImportError:
            raise ImportError('??? scikit-learn?pip install scikit-learn')

    mask = (y == 7) | (y == 8)
    X_f, y_f = X[mask], y[mask]

    n_total = len(y_f)
    idx = np.random.permutation(n_total)
    X_f, y_f = X_f[idx], y_f[idx]

    n_train = int(n_total * 0.8)
    X_train, y_train = X_f[:n_train], y_f[:n_train]
    X_test, y_test = X_f[n_train:], y_f[n_train:]

    print('???????')
    print(f'  ???: {len(y_train)} ?  (7: {(y_train==7).sum()}, 8: {(y_train==8).sum()})')
    print(f'  ???: {len(y_test)} ?  (7: {(y_test==7).sum()}, 8: {(y_test==8).sum()})')
    return X_train, y_train, X_test, y_test


def image_to_spike_train(image, T_present=50, dt=1.0, max_rate=200.0):
    """Convert a normalized image to a Poisson spike train."""
    steps = int(T_present / dt)
    norm_image = image * (100.0 / (image.sum() + 1e-6))
    probs = np.clip(norm_image * max_rate * (dt / 1000.0), 0, 1)
    spikes = np.random.rand(len(image), steps) < probs[:, np.newaxis]
    return spikes


class MNISTClassifierSNN:
    def __init__(self, n_in=784, n_neurons=10,
                 tau_m=20.0, v_rest=-65.0, v_th=-52.0,
                 v_inhib=100.0, lr_ltp=0.01, lr_ltd_rate=1.2,
                 tau_trace=20.0, adaptive_th_incr=0.1, tau_adaptive=10000.0,
                 use_weight_norm=True, target_weight_sum_ratio=0.12):
        self.n_in = n_in
        self.n_neurons = n_neurons

        self.w = np.random.uniform(0.0, 0.3, size=(n_in, n_neurons))
        self.w_max = 1.0

        self.tau_m = tau_m
        self.v_rest = v_rest
        self.v_th = v_th
        self.v = np.full(n_neurons, v_rest)

        self.adaptive_th_incr = adaptive_th_incr
        self.tau_adaptive = tau_adaptive
        self.adaptive_th = np.zeros(n_neurons)

        self.v_inhib = v_inhib

        self.lr_ltp = lr_ltp
        self.lr_ltd = lr_ltp * lr_ltd_rate
        self.trace_pre = np.zeros(n_in)
        self.trace_post = np.zeros(n_neurons)
        self.tau_trace = tau_trace

        self.use_weight_norm = use_weight_norm
        self.target_w_sum = n_in * target_weight_sum_ratio

        self.spike_counts = np.zeros(n_neurons, dtype=int)

    def reset_state(self):
        self.v = np.full(self.n_neurons, self.v_rest)
        self.trace_pre = np.zeros(self.n_in)
        self.trace_post = np.zeros(self.n_neurons)
        self.spike_counts = np.zeros(self.n_neurons, dtype=int)

    def step(self, input_spikes, dt=1.0, learn=True):
        i_syn = (input_spikes @ self.w) * 10.0
        dv = (-(self.v - self.v_rest) + i_syn) / self.tau_m * dt
        self.v += dv

        self.adaptive_th *= np.exp(-dt / self.tau_adaptive)
        effective_th = self.v_th + self.adaptive_th

        fired = np.zeros(self.n_neurons)
        above = self.v - effective_th
        if (above >= 0).any():
            winner = int(np.argmax(above))
            fired[winner] = 1
            self.v[winner] -= (self.v_th - self.v_rest)
            self.adaptive_th[winner] += self.adaptive_th_incr
            mask = np.arange(self.n_neurons) != winner
            self.v[mask] -= self.v_inhib
            self.spike_counts[winner] += 1

        self.v = np.clip(self.v, self.v_rest - 20, self.v_th + 10)

        if learn:
            decay = np.exp(-dt / self.tau_trace)
            self.trace_pre *= decay
            self.trace_post *= decay

            active = np.where(input_spikes)[0]
            if active.size > 0:
                self.trace_pre[active] += 1.0
                self.w[active, :] -= self.lr_ltd * self.trace_post[np.newaxis, :]

            if fired.any():
                fired_idx = np.where(fired)[0]
                self.trace_post[fired_idx] += 1.0
                self.w[:, fired_idx] += self.lr_ltp * self.trace_pre[:, np.newaxis]

            self.w = np.clip(self.w, 0, self.w_max)

            if self.use_weight_norm:
                s = np.sum(self.w, axis=0)
                s[s == 0] = 1.0
                self.w = np.clip(self.w * (self.target_w_sum / s), 0, self.w_max)

        return fired

    def process_image(self, spikes, learn=True, dt=1.0):
        self.reset_state()
        for t in range(spikes.shape[1]):
            self.step(spikes[:, t], dt=dt, learn=learn)
        return self.spike_counts.copy()


def assign_labels(model, X_val, y_val, n_samples=500, T_present=50, max_rate=200.0, dt=1.0):
    classes = np.unique(y_val)
    n_cls = len(classes)
    resp_sum = np.zeros((model.n_neurons, n_cls))
    resp_cnt = np.zeros((model.n_neurons, n_cls))

    val_idx = np.random.choice(len(y_val), min(n_samples, len(y_val)), replace=False)

    for idx in val_idx:
        img, lbl = X_val[idx], y_val[idx]
        ci = np.where(classes == lbl)[0][0]
        spk = image_to_spike_train(img, T_present=T_present, dt=dt, max_rate=max_rate)
        cnt = model.process_image(spk, learn=False, dt=dt)
        resp_sum[:, ci] += cnt
        resp_cnt[:, ci] += 1

    resp_mat = resp_sum / np.maximum(resp_cnt, 1)

    n2l = {}
    for ni in range(model.n_neurons):
        best = int(np.argmax(resp_mat[ni, :]))
        if resp_mat[ni, best] > 0:
            n2l[ni] = classes[best]

    return n2l, resp_mat, classes


def evaluate(model, n2l, X_data, y_data, T_present=50, max_rate=200.0, dt=1.0, n_samples=None):
    if n_samples and n_samples < len(y_data):
        idx = np.random.choice(len(y_data), n_samples, replace=False)
        X_data, y_data = X_data[idx], y_data[idx]

    preds, trues = [], list(y_data)
    correct = 0

    for img, lbl in zip(X_data, y_data):
        spk = image_to_spike_train(img, T_present=T_present, dt=dt, max_rate=max_rate)
        cnt = model.process_image(spk, learn=False, dt=dt)
        pred_n = int(np.argmax(cnt)) if cnt.sum() > 0 else 0
        pred = n2l.get(pred_n, -1)
        preds.append(pred)
        if pred == lbl:
            correct += 1

    acc = correct / len(y_data)
    return acc, np.array(preds), np.array(trues)
