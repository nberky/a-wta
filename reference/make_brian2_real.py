"""Gerçek ağın Brian2 referansı: awta_brian2_test.py'nin KENDİSİNİ çalıştırır.

Betiğin ağı kuran ve görüntü sunan kısmı dosyadan okunup olduğu gibi çalıştırılır,
hiçbir satırı burada yeniden yazılmaz. Eklenen tek şey spike'ları kaydeden üç izleyici.
Betik, awta_100x10_s25.npz ve mnist_etiketleme_test.npz ../awta klasöründe olmalı.

İlk 100 test görüntüsü sunulur. Testi çalıştırmak için gerekmez, sonuç
brian2_real.npz içinde duruyor.
"""
import os
import sys

BURASI = os.path.dirname(os.path.abspath(__file__))
BETIK = os.path.abspath(os.path.join(BURASI, "..", "awta", "awta_brian2_test.py"))
GORUNTU = 100

kaynak = open(BETIK, encoding="utf-8").read()
SINIR = "# ------------------------------------------------------------------ TEST (ogrenme yok)"
assert kaynak.count(SINIR) == 1, "Betik değişmiş, TEST bölümünün başlığı bulunamadı."

sys.argv = [BETIK, "awta_100x10_s25.npz", "10", str(max(10, GORUNTU))]
__file__ = BETIK                                     # betik dosyaları kendi klasöründe arar
exec(compile(kaynak[:kaynak.index(SINIR)], BETIK, "exec"))

kayitlar = {"inp": SpikeMonitor(inp), "exc": SpikeMonitor(exc), "inh": SpikeMonitor(inh)}
net.add(*kayitlar.values())
R = respond(X_test[:GORUNTU])                          # betiğin kendi işlevi

toplam = int(np.rint(net.t / DT_STEP))
veri = {}
for ad, m in kayitlar.items():
    tablo = np.zeros((m.source.N, toplam), dtype=bool)
    tablo[m.i[:], np.rint(m.t / DT_STEP).astype(int)] = True
    veri[ad] = tablo

# Hangi sunum hangi görüntüye ait? Betiğin kuralı: ilk 699 adımda 5'ten az spike
# varsa aynı görüntü yeniden sunulur (en fazla 6 deneme).
goruntu, k, deneme = [], 0, 0
for s in range(toplam // 999):
    sayim = veri["exc"][:, s * 999:s * 999 + 699].sum(1)
    goruntu.append(k)
    deneme += 1
    if sayim.sum() >= 5 or deneme == 6:
        assert np.array_equal(sayim, R[k]), "Sunumlar görüntülerle eşleşmedi."
        k, deneme = k + 1, 0
assert k == GORUNTU
np.savez_compressed(os.path.join(BURASI, "brian2_real.npz"), y=y_test[:GORUNTU], goruntu=goruntu, **veri)
print(f"{GORUNTU} görüntü, {toplam // 999} sunum, E {veri['exc'].sum()} spike, I {veri['inh'].sum()} spike")
