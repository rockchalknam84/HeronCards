"""Make rhythm-game charts for the Heron Cards music tracks.
Usage: python3 -I chart.py <raw dir>  (raw = mono float32 22050 Hz from ffmpeg)
Prints JSON: { track: [lengthMs, notes] } for CHARTS in index.html.
notes: 4 chars per note. 3 = time in 1/100 s (base 36). 1 = lane * 8 + difficulty bits (1 Chill, 2 Merry, 4 Blizzard).
"""
import sys, json, os
import numpy as np

SR, N, HOP = 22050, 2048, 256
TRACKS = ['jingle-bells', 'snowy-puzzle-loop', 'deck-the-halls', 'we-wish-you', 'silent-night']


def analyze(path):
    x = np.fromfile(path, dtype=np.float32)
    nfr = 1 + (len(x) - N) // HOP
    win = np.hanning(N).astype(np.float32)
    frames = np.lib.stride_tricks.as_strided(x, shape=(nfr, N), strides=(x.strides[0] * HOP, x.strides[0]))
    S = np.abs(np.fft.rfft(frames * win, axis=1))
    freqs = np.fft.rfftfreq(N, 1 / SR)
    L = np.log1p(100 * S)
    flux = np.maximum(0, np.diff(L, axis=0)).sum(axis=1)
    flux = np.concatenate([[0], flux])
    # remove slow trend, normalize
    k = 16
    trend = np.convolve(flux, np.ones(2 * k + 1) / (2 * k + 1), mode='same')
    env = np.maximum(0, flux - trend)
    env /= env.max() + 1e-9
    fps = SR / HOP
    # tempo by autocorrelation
    ac = np.correlate(env, env, mode='full')[len(env) - 1:]
    best, bp = 0, 0
    for bpm in np.arange(70, 180, 0.25):
        lag = 60 * fps / bpm
        score = 0
        for m, w in ((1, 1.0), (2, 0.6), (4, 0.4), (0.5, 0.3)):
            l = lag * m
            i = int(l)
            if i + 1 >= len(ac):
                continue
            score += w * (ac[i] * (1 - (l - i)) + ac[i + 1] * (l - i))
        # gentle preference for 90-150
        score *= 1.0 if 90 <= bpm <= 150 else 0.85
        if score > best:
            best, bp = score, bpm
    period = 60 / bp
    # phase: maximize onset energy at beat times
    t_env = np.arange(len(env)) / fps
    def val(t):
        i = t * fps
        lo, hi = int(max(0, i - 2)), int(min(len(env) - 1, i + 2))
        return env[lo:hi + 1].max() if hi >= lo else 0
    dur = len(x) / SR
    bestph, bs = 0, -1
    for ph in np.arange(0, period, 0.005):
        ts = np.arange(ph, dur, period)
        s = sum(val(t) for t in ts)
        if s > bs:
            bs, bestph = s, ph
    # notes = real onset peaks, snapped to the 8th-note grid when close
    half = period / 2
    pk = [i for i in range(2, len(env) - 2) if env[i] >= env[i - 1] and env[i] >= env[i + 1] and env[i] >= env[i-2] and env[i] >= env[i+2] and env[i] > 0.08]
    cand = []
    for i in pk:
        t = i / fps
        r = (t - bestph) / half
        g = bestph + round(r) * half
        if abs(g - t) < 0.04: t = g
        if t < 0.3 or t > dur - 0.2: continue
        cand.append([t, env[max(0,i-2):i+3].max(), i])
    # merge near-duplicates
    cand.sort()
    merged = []
    for c in cand:
        if merged and c[0] - merged[-1][0] < 0.1:
            if c[1] > merged[-1][1]: merged[-1] = c
        else: merged.append(c)
    strength = np.array([c[1] for c in merged])
    band = (freqs > 180) & (freqs < 1800)
    pitch = np.array([np.log2(freqs[band][int(np.argmax(S[min(c[2] + 2, len(S) - 1), band]))]) for c in merged])
    q = np.quantile(pitch, [0.25, 0.5, 0.75])
    lanes = np.digitize(pitch, q)
    order = np.argsort(-strength)
    import bisect
    mask = [0] * len(merged)
    for bit, gap, frac in ((1, 0.55, 1.0), (2, 0.25, 0.7), (4, 0.16, 1.0)):
        taken = []
        for i in order[:max(1, int(len(order) * frac))]:
            t = merged[i][0]
            j = bisect.bisect(taken, t)
            if (j == 0 or t - taken[j-1] >= gap) and (j == len(taken) or taken[j] - t >= gap):
                mask[i] |= bit; taken.insert(j, t)
    notes = [[merged[i][0], int(lanes[i]), mask[i]] for i in range(len(merged)) if mask[i]]
    # avoid same lane 4 times in a row; spread a bit
    run = 0
    for j in range(1, len(notes)):
        if notes[j][1] == notes[j - 1][1]:
            run += 1
            if run >= 2:
                notes[j][1] = (notes[j][1] + (1 if j % 2 else 3)) % 4; run = 0
        else:
            run = 0
    return bp, bestph, dur, notes


def b36(n, w):
    s = ''
    for _ in range(w):
        s = '0123456789abcdefghijklmnopqrstuvwxyz'[n % 36] + s; n //= 36
    return s


out = {}
for t in TRACKS:
    bpm, ph, dur, notes = analyze(os.path.join(sys.argv[1], t + '.raw'))
    enc = ''.join(b36(int(round(n[0] * 100)), 3) + b36(n[1] * 8 + n[2], 1) for n in notes)
    out[t] = [round(dur * 1000), enc]
    c = [sum(1 for n in notes if n[2] & l) for l in (1, 2, 4)]
    print('//', t, 'bpm %.2f phase %.3f dur %.1f notes by level' % (bpm, ph, dur), c, 'per sec', [round(v / dur, 2) for v in c], file=sys.stderr)
print(json.dumps(out, separators=(',', ':')))
