"""Kurulum testi: 3 nöronluk bir Lava ağı kurar, 10 adım koşturur, çıktıyı kontrol eder."""
import os
import platform
import sys
import time

import numpy as np
from lava.magma.core.run_conditions import RunSteps
from lava.magma.core.run_configs import Loihi1SimCfg
from lava.proc.dense.process import Dense
from lava.proc.io.sink import RingBuffer as Sink
from lava.proc.io.source import RingBuffer as Source


def main():
    print("Python  :", sys.version.split()[0])
    print("Sistem  :", platform.system(), platform.machine())
    if platform.system() == "Darwin":
        print("Fork ayarı:", os.environ.get("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YOK (README, adım 3)"))

    kaynak = Source(data=np.ones((3, 10)))       # 3 nöron, 10 adım, hep spike
    sinaps = Dense(weights=np.eye(3))            # birebir bağlantı
    cikis = Sink(shape=(3,), buffer=10)
    kaynak.s_out.connect(sinaps.s_in)
    sinaps.a_out.connect(cikis.a_in)

    print("Ağ kuruldu, çalıştırılıyor...", flush=True)
    t0 = time.time()
    kaynak.run(condition=RunSteps(num_steps=10),
               run_cfg=Loihi1SimCfg(select_tag="floating_pt"))
    veri = cikis.data.get()
    kaynak.stop()

    # Dense bir adım geciktirir: ilk adım 0, kalan 9 adım 1 olmalı
    beklenen = np.ones((3, 10))
    beklenen[:, 0] = 0
    if np.array_equal(veri, beklenen):
        print(f"TAMAM: Lava çalışıyor ({time.time() - t0:.1f} sn)")
    else:
        sys.exit(f"HATA: beklenmeyen çıktı\n{veri}")


if __name__ == "__main__":
    main()
