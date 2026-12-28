"""Gerçek ağın Brian2 referansı: awta_brian2_test.py'nin KENDİSİNİ çalıştırır.

Betiğin ağı kuran ve görüntü sunan kısmı dosyadan okunup olduğu gibi çalıştırılır,
hiçbir satırı burada yeniden yazılmaz. Eklenen tek şey spike'ları kaydeden üç izleyici.
Betik, awta_100x10_s25.npz ve mnist_etiketleme_test.npz ../awta klasöründe olmalı.

Testi çalıştırmak için gerekmez, sonuç brian2_real.npz içinde duruyor.
"""
import os
import sys

BURASI = os.path.dirname(os.path.abspath(__file__))
BETIK = os.path.abspath(os.path.join(BURASI, "..", "awta", "awta_brian2_test.py"))
GORUNTU = 3

kaynak = open(BETIK, encoding="utf-8").read()
SINIR = "# ------------------------------------------------------------------ TEST (ogrenme yok)"
assert kaynak.count(SINIR) == 1, "Betik değişmiş, TEST bölümünün başlığı bulunamadı."

sys.argv = [BETIK, "awta_100x10_s25.npz", "10", "10"]
__file__ = BETIK                                     # betik dosyaları kendi klasöründe arar
exec(compile(kaynak[:kaynak.index(SINIR)], BETIK, "exec"))

kayitlar = {"inp": SpikeMonitor(inp), "exc": SpikeMonitor(exc), "inh": SpikeMonitor(inh)}
net.add(*kayitlar.values())
respond(X_test[:GORUNTU])                            # betiğin kendi işlevi

toplam = int(np.rint(net.t / DT_STEP))
veri = {}
for ad, m in kayitlar.items():
    tablo = np.zeros((m.source.N, toplam), dtype=bool)
    tablo[m.i[:], np.rint(m.t / DT_STEP).astype(int)] = True
    veri[ad] = tablo
np.savez_compressed(os.path.join(BURASI, "brian2_real.npz"), y=y_test[:GORUNTU], **veri)
print(f"{GORUNTU} görüntü, {toplam // 999} sunum, E {veri['exc'].sum()} spike, I {veri['inh'].sum()} spike")
