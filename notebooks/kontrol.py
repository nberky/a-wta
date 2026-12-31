"""Test notebook'larının ortak kontrolleri: beklenen ve çıkan değeri yazar, kararı verir."""
import numpy as np

sonuclar = []


def karar(ad, tuttu, kaydet=True):
    print("  sonuç   :", "TUTTU" if tuttu else "TUTMADI  <<<<<<", "\n")
    if kaydet:
        sonuclar.append((ad, bool(tuttu)))
    return bool(tuttu)


def esit(ad, beklenen, cikan, kaydet=True):
    """Birebir aynı olması gereken liste ve sayılar için."""
    print(ad)
    print("  beklenen:", beklenen)
    print("  çıkan   :", cikan)
    return karar(ad, beklenen == cikan, kaydet)


def yakin(ad, beklenen, cikan, tolerans, kaydet=True):
    """Ondalıklı diziler için: bütün elemanlar arasındaki en büyük farka bakar."""
    beklenen, cikan = np.asarray(beklenen), np.asarray(cikan)
    print(ad)
    print(f"  boyut   : beklenen {beklenen.shape}, çıkan {cikan.shape}")
    if beklenen.shape != cikan.shape:
        return karar(ad, False, kaydet)
    fark = np.abs(beklenen - cikan)
    yer = tuple(int(k) for k in np.unravel_index(fark.argmax(), fark.shape))
    print(f"  aralık  : beklenen {beklenen.min():.4f} ile {beklenen.max():.4f}, "
          f"çıkan {cikan.min():.4f} ile {cikan.max():.4f}")
    print(f"  en büyük fark {fark.max():.2g}, yeri {yer} (izin verilen {tolerans:.2g})")
    return karar(ad, fark.max() <= tolerans, kaydet)


def hata(ad, aranan, kur):
    """İçinde 'aranan' geçen bir ValueError bekler."""
    print(ad)
    print(f"  beklenen: ValueError, içinde '{aranan}'")
    try:
        kur()
        cikan = "hata gelmedi"
    except ValueError as h:
        cikan = f"ValueError, {h}"
    print("  çıkan   :", cikan)
    return karar(ad, cikan.startswith("ValueError") and aranan in cikan)


def kendini_sina():
    """Bilerek yanlış değer verir: ikisi de TUTMADI demeli."""
    a = esit("DENEME, bilerek yanlış", [1, 2], [1, 3], kaydet=False)
    b = yakin("DENEME, bilerek yanlış", [0.0, 1.0], [0.0, 1.5], 0.1, kaydet=False)
    assert not a and not b, "Kontrol yanlış değere TUTTU dedi, testlere güvenmeyin!"
    print("Kontrol yanlış değerleri yakalıyor, testlere geçilebilir.")


def ozet():
    for ad, tuttu in sonuclar:
        print("TUTTU  " if tuttu else "TUTMADI", ad)
    print(f"\n{sum(t for _, t in sonuclar)}/{len(sonuclar)} test tuttu")
