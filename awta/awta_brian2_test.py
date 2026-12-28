"""
Egitilmis bir A-WTA aginin giris agirliklari ve esikleri dosyadan yuklenir,
etiketleme ve test goruntuleri sunulur, uyarici noronlarin spike sayilarindan dogruluk hesaplanir. Test boyunca hicbir
sey ogrenilmez: agirliklar ve esikler sabittir (STDP, agirlik normalizasyonu ve esik uyarlamasi yoktur).

Yapi (N = grup sayisi x uye sayisi uyarici (E) noron, N kisitlayici (I) noron, 784 giris):
  giris -> E   tam baglanti, egitilmis agirliklar W (dosyadan)
  E -> I       bire bir: her E noronunun kendi I noronu vardir (agirlik 10.4)
  I -> E       I noronu kendi grubu DISINDAKI butun E noronlarini kisitlar (agirlik 17)
  E -> E       ayni grubun uyeleri birbirini uyarir (agirlik w_rec, dosyadan)
  esik         lam * theta_n + (1 - lam) * theta_g - 72 mV. theta_n norona, theta_g gruba aittir; testte
               ikisi de sabit oldugu icin her noronun esigi tek bir sabit sayidir (dosyada v_thresh)
Noronlar iletkenlik tabanli LIF'tir (Diehl & Cook 2015 ile ayni model ve sabitler).

Bir adimda (0,5 ms) islem sirasi:
  1. zar potansiyeli o anki iletkenliklerle guncellenir (ustel Euler); spike'tan sonraki 5 ms (I: 2 ms) boyunca sabit kalir
  2. iletkenlikler azalir: ge 0,5 ile, gi 0,75 ile carpilir
  3. esigini asan noron spike atar; E noronu ayrica son spike'indan sonra 50 ms gecmeden yeniden spike atamaz
  4. spike'lar hedef noronlarin iletkenligine eklenir (etkisi bir sonraki adimda baslar)
  5. spike atan noronun zari sifirlanir (E: -65 mV, I: -45 mV)

Kullanim:  python awta_brian2_test.py awta_100x10_s25.npz
           python awta_brian2_test.py awta_500x5_s21.npz
Ag dosyasi ve goruntu dosyasi bu betikle ayni klasorde aranmaktadir. En azindan ben bu sekilde olusturdum, istege gore degistirilebilir. Uzun test yerine 1000 resim ile kisa bir test gerceklestirilebilir, dogruluk az ciksa da, kisa surede deneme yapma imkani olur (komutun sonuna etiketleme ve test goruntusu sayisi yazilir: python awta_brian2_test.py awta_100x10_s25.npz 1000 1000).
"""
import os
import sys
import time

import numpy as np
from brian2 import *

# ------------------------------------------------------------------ AYARLAR
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else "awta_100x10_s25.npz"   # egitilmis ag
N_LABEL = int(sys.argv[2]) if len(sys.argv) > 2 else 10000   # etiketleme goruntusu (dosyadaki son N_LABEL goruntu)
N_TEST = int(sys.argv[3]) if len(sys.argv) > 3 else 10000    # test goruntusu (dosyadaki ilk N_TEST goruntu)
IMAGES = "mnist_etiketleme_test.npz"   # X_label (10000, 784) uint8, y_label, X_test (10000, 784) uint8, y_test
SEED = 11                       # yalnizca Poisson girdisinin rastgele sayilari icin
PROGRESS_EVERY = 500
prefs.codegen.target = "cython"  # derleyici yoksa Brian2 uyarir ve numpy hedefine doner

# ------------------------------------------------------------------ SABITLER
DT_STEP = 0.5 * ms
T_ON, T_OFF = 699 * DT_STEP, 300 * DT_STEP   # uyarim 349,5 ms (699 adim), dinlenme 150 ms (300 adim)
tau_e, tau_i = 100 * ms, 10 * ms
E_rest_e, E_rest_i = -65 * mV, -60 * mV
E_inh_e, E_inh_i = -100 * mV, -85 * mV
d_ge = 1 - 0.5 / 1.0            # iletkenliklerin adim basina carpani: 1 - dt / tau (ge icin tau 1 ms, gi icin 2 ms)
d_gi = 1 - 0.5 / 2.0
w_exc_inh, w_inh_exc = 10.4, 17.0
INTENSITY = 2.0
MIN_SPIKES = 5

seed(SEED)
np.random.seed(SEED)
defaultclock.dt = DT_STEP

# ------------------------------------------------------------------ EGITILMIS AG VE GORUNTULER
f = np.load(os.path.join(HERE, WEIGHTS))
W = f["W"]                              # (784, N): W[p, n] = p pikselinden n noronuna giden agirlik
grp = f["grp"].astype(int)              # (N,): her noronun grubu
THETA_N = f["theta_n"]                  # (N,) volt: noronun kendi esigi
THETA_G = f["theta_g"]                  # (grup sayisi,) volt: grubun ortak esigi
N_GROUPS, GROUP_SIZE = int(f["n_groups"]), int(f["group_size"])
lam = float(f["lam"])                   # esikte noronun kendi payi (0,25 = %25 kendi esigi, %75 grup esigi)
w_rec = float(f["w_rec"])               # grup ici uyarim: bir uyenin spike'i oteki uyelerin her birine bu kadar ekler
N = N_GROUPS * GROUP_SIZE
if (W.shape != (784, N) or not np.array_equal(grp, np.repeat(np.arange(N_GROUPS), GROUP_SIZE))
        or float(f["w_exc_inh"]) != w_exc_inh or float(f["w_inh_exc"]) != w_inh_exc or float(f["intensity"]) != INTENSITY):
    sys.exit(f"CHECK-FAIL {WEIGHTS}: dizilerin boyutu, grup dizini ya da sabit agirliklar bu betikle uyusmuyor")

d = np.load(os.path.join(HERE, IMAGES))
X_label, y_label = d["X_label"][len(d["X_label"]) - N_LABEL:].astype(float), d["y_label"][len(d["y_label"]) - N_LABEL:]
X_test, y_test = d["X_test"][:N_TEST].astype(float), d["y_test"][:N_TEST]

# ------------------------------------------------------------------ AG
eqs_e = """
dv/dt = ((E_rest_e - v) + ge * (0*mV - v) + gi * (E_inh_e - v)) / tau_e : volt (unless refractory)
ge : 1
gi : 1
theta_n : volt (constant)
theta_g : volt (constant)
dtimer/dt = 1 : second
grp : integer (constant)
"""
# refrakter sure: zar, spike adimindan SONRAKI 10 (E) ve 4 (I) adim boyunca sabit tutulur;
# Brian2 spike adimini da saydigi icin refractory = 5 ms + dt ve 2 ms + dt yazilir
exc = NeuronGroup(N, eqs_e, method="exponential_euler", refractory=5 * ms + DT_STEP,
                  threshold="v > lam * theta_n + (1 - lam) * theta_g - 72*mV and timer > 50*ms",
                  reset="v = -65*mV; timer = 0*ms", name="exc")
exc.v = E_rest_e
exc.theta_n = THETA_N * volt
exc.theta_g = THETA_G[grp] * volt       # her noron kendi grubunun esigini tasir
exc.timer = 100 * ms
exc.grp = grp
# iletkenlikler her adimda, zar guncellendikten sonra ve yeni spike'lar eklenmeden once azalir
exc.run_regularly("ge = ge * d_ge; gi = gi * d_gi", dt=DT_STEP, when="groups", order=1)

eqs_i = """
dv/dt = ((E_rest_i - v) + ge * (0*mV - v) + gi * (E_inh_i - v)) / tau_i : volt (unless refractory)
ge : 1
gi : 1
grp : integer (constant)
"""
inh = NeuronGroup(N, eqs_i, method="exponential_euler", refractory=2 * ms + DT_STEP,
                  threshold="v > -40*mV", reset="v = -45*mV", name="inh")
inh.v = E_rest_i
inh.grp = grp
inh.run_regularly("ge = ge * d_ge; gi = gi * d_gi", dt=DT_STEP, when="groups", order=1)

# giris: 784 Poisson kaynagi, hiz = piksel / 8 * yogunluk (Hz)
inp = PoissonGroup(784, rates=0 * Hz, name="inp")

S = Synapses(inp, exc, model="w : 1", on_pre="ge_post += w", name="inp_exc")      # giris -> E, egitilmis agirliklar
S.connect()                                           # tam baglanti: 784 x N
S.w = W[S.i[:], S.j[:]]

s_ei = Synapses(exc, inh, on_pre="ge_post += w_exc_inh", name="exc_inh")          # E -> I, bire bir
s_ei.connect(j="i")
s_ie = Synapses(inh, exc, on_pre="gi_post += w_inh_exc", name="inh_exc")          # I -> DIGER gruplarin E'leri
s_ie.connect("grp_pre != grp_post")
s_ee = Synapses(exc, exc, on_pre="ge_post += w_rec", name="exc_exc")              # grup ici uyarim
s_ee.connect("grp_pre == grp_post and i != j")

mon = SpikeMonitor(exc, record=False)                 # yalnizca spike sayilari
net = Network(exc, inh, inp, S, s_ei, s_ie, s_ee, mon)
print(f"ag: {WEIGHTS}, {N_GROUPS} grup x {GROUP_SIZE} = {N} E + {N} I noron; lam {lam:g}, w_rec {w_rec:g}; sinaps: "
      f"giris {len(S)}, I->E {len(s_ie)}, E->E {len(s_ee)}; hedef {prefs.codegen.target}", flush=True)


# ------------------------------------------------------------------ YARDIMCI ISLEVLER
def present(img):
    """Bir goruntuyu 349,5 ms goster, 150 ms dinlendir; E spike sayilarini dondur.
    Uyarim penceresinde 5'ten az spike olursa yogunlugu 1 artirip yeniden sun (en fazla 6 deneme)."""
    for attempt in range(6):
        inp.rates = img / 8.0 * (INTENSITY + attempt) * Hz
        before = mon.count[:].copy()
        net.run(T_ON)
        counts = mon.count[:] - before
        inp.rates = 0 * Hz
        net.run(T_OFF)
        if counts.sum() >= MIN_SPIKES:
            break
    return counts


def reset_dynamics():
    """Hizli durumu sifirla (zar, iletkenlikler, refrakter sayaclar); agirliklar ve esikler degismez."""
    exc.v = E_rest_e; exc.ge = 0; exc.gi = 0; exc.timer = 100 * ms; exc.lastspike = -1e4 * second
    inh.v = E_rest_i; inh.ge = 0; inh.gi = 0; inh.lastspike = -1e4 * second


def respond(X):
    """Her goruntu icin E spike sayilari (satir = goruntu). Her gecisin (etiketleme, test) basinda hizli durum
    sifirlanir; goruntuler arasinda sifirlanmaz."""
    R = np.zeros((len(X), N), dtype=int)
    reset_dynamics()
    t_pass = time.time()
    for k in range(len(X)):
        R[k] = present(X[k])
        if (k + 1) % PROGRESS_EVERY == 0:
            el = time.time() - t_pass
            print(f"{k + 1:6d}/{len(X)}  {R[k + 1 - PROGRESS_EVERY:k + 1].sum(1).mean():5.1f} spike/goruntu  "
                  f"[{el / 60:.0f} dk, bu gecis ~{el / (k + 1) * len(X) / 60:.0f} dk]", flush=True)
    return R


def class_means(V, y):
    return np.array([V[y == c].mean(0) if np.any(y == c) else np.zeros(V.shape[1]) for c in range(10)])


def readouts(R_obs, y_obs, R_te, y_te):
    """Uc okuma: grup oyu, oran agirlikli oy, class-mean (Diehl & Cook'un noron duzeyi okumasi).
    Etiketlemede hic spike atmayan grup ya da noron etiketsiz kalir (-1): oy vermez, bir rakamin ortalamasina girmez."""
    Go = R_obs.reshape(len(R_obs), N_GROUPS, GROUP_SIZE).sum(2)
    Gt = R_te.reshape(len(R_te), N_GROUPS, GROUP_SIZE).sum(2)
    rc = class_means(Go, y_obs)                         # (10, grup): her grubun rakamlara ortalama tepkisi
    group_label = np.where(rc.max(0) > 0, rc.argmax(0), -1)
    vote = (group_label[Gt.argmax(1)] == y_te).mean()
    P = rc / np.maximum(rc.sum(0, keepdims=True), 1e-12)
    prop = ((Gt @ P.T).argmax(1) == y_te).mean()
    means = class_means(R_obs, y_obs)
    neuron_label = np.where(means.max(0) > 0, means.argmax(0), -1)
    S_cm = np.full((len(R_te), 10), -np.inf)
    for c in range(10):
        if np.any(neuron_label == c):
            S_cm[:, c] = R_te[:, neuron_label == c].mean(1)
    cm = (S_cm.argmax(1) == y_te).mean()
    return vote, prop, cm


# ------------------------------------------------------------------ TEST (ogrenme yok)
t0 = time.time()
print(f"etiketleme ({len(X_label)} goruntu)...", flush=True)
R_obs = respond(X_label)
print(f"test ({len(X_test)} goruntu)...", flush=True)
R_te = respond(X_test)
vote, prop, cm = readouts(R_obs, y_label, R_te, y_test)
print(f"SONUC  grup oyu {vote:.4f}  oran {prop:.4f}  class-mean {cm:.4f}  "
      f"({R_te.sum(1).mean():.1f} spike/test goruntusu)  [{(time.time() - t0) / 60:.0f} dk]", flush=True)

out = os.path.join(HERE, f"sonuc_{os.path.splitext(os.path.basename(WEIGHTS))[0]}_{len(X_label)}_{len(X_test)}.npz")
np.savez_compressed(out, R_label=R_obs.astype(np.uint8), y_label=y_label, R_test=R_te.astype(np.uint8), y_test=y_test,
                    vote=vote, prop=prop, class_mean=cm)
print("kaydedildi:", out)
