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
