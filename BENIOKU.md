# A-WTA: eğitilmiş ağlar ve Brian2 test kodu

## Dosyalar

| dosya | içerik |
|---|---|
| `awta_100x10_s25.npz` | eğitilmiş ağın ağırlıkları ve eşikleri: 100 grup × 10 üye = 1.000 uyarıcı nöron; seed 25 |
| `awta_500x5_s21.npz` | eğitilmiş ağın ağırlıkları ve eşikleri: 500 grup × 5 üye = 2.500 uyarıcı nöron; seed 21 |
| `mnist_etiketleme_test.npz` | 10.000 etiketleme görüntüsü (MNIST eğitim setinin son 10.000'i) ve 10.000 test görüntüsü |
| `awta_brian2_test.py` | ağı dosyadan yükleyip test eden Brian2 betiği (öğrenme yok) |

Betik şöyle çalışır (ağ ve görüntü dosyaları betikle aynı klasörde olmalı):

```
python awta_brian2_test.py awta_100x10_s25.npz
python awta_brian2_test.py awta_500x5_s21.npz
```

Kullanılan sürümler: Python 3.13, Brian2 2.10.1, numpy 2.5.

## Ağ dosyasındaki diziler

N = uyarıcı nöron sayısı, G = grup sayısı.

| ad | boyut | anlam |
|---|---|---|
| `W` | (784, N) | giriş ağırlıkları; `W[p, n]` = p pikselinden n nöronuna. 0 ile 1 arasında, float64 |
| `grp` | (N,) | her nöronun grubu (0 … G−1); bir grubun üyeleri ardışık nöronlardır |
| `theta_n` | (N,) | nöronun kendi eşik terimi, volt |
| `theta_g` | (G,) | grubun ortak eşik terimi, volt |
| `v_thresh` | (N,) | nöronun ateşleme eşiği, volt (aşağıdaki formülün sonucu; testte sabit) |
| `n_groups`, `group_size` | sayı | G ve üye sayısı |
| `lam` | sayı | eşikte nöronun kendi payı (0,25) |
| `w_rec` | sayı | grup içi uyarma ağırlığı (100 × 10 için 1,0; 500 × 5 için 2,25) |
| `w_exc_inh`, `w_inh_exc` | sayı | sabit ağırlıklar: 10,4 ve 17 |
| `intensity` | sayı | giriş yoğunluğu (2) |
| `acc_vote`, `acc_prop`, `acc_class_mean` | sayı | 640.000 sunumluk koşunun kendi testindeki doğruluklar |

## Ağın yapısı

784 giriş, N uyarıcı (E) nöron, N inhibitör (I) nöron. Dört bağlantı var; yalnız ilki eğitilmiştir, ötekiler sabittir
ve `grp` dizisinden kurulur:

```
giris -> E :  W                                              (784 x N, dosyadan)
E -> I     :  10.4 * birim matris                            (her E noronunun kendi I noronu)
I -> E     :  17 * (grp[:, None] != grp[None, :])            (I noronu kendi grubu disindaki butun E noronlarina)
E -> E     :  w_rec * ((grp[:, None] == grp[None, :]) & ~eye(N))   (ayni grubun uyeleri birbirine)
```

Bir nöronun ateşleme eşiği:

```
v_thresh[n] = lam * theta_n[n] + (1 - lam) * theta_g[grp[n]] - 0.072      (volt)
```

Test sırasında eşikler değişmez; her nöronun eşiği tek bir sabit sayıdır (`v_thresh`).

## Nöron ve sinaps modeli

İletkenlik tabanlı LIF; zaman adımı 0,5 ms.

```
E noronu:  tau_e * dv/dt = (E_rest_e - v) + ge * (0 - v) + gi * (E_inh_e - v)
I noronu:  tau_i * dv/dt = (E_rest_i - v) + ge * (0 - v) + gi * (E_inh_i - v)
```

| sabit | E nöronu | I nöronu |
|---|---|---|
| zar zaman sabiti (tau) | 100 ms | 10 ms |
| dinlenme potansiyeli (E_rest) | −65 mV | −60 mV |
| uyarıcı sinapsın tersinme potansiyeli | 0 mV | 0 mV |
| inhibitör sinapsın tersinme potansiyeli (E_inh) | −100 mV | kullanılmıyor (I nöronuna inhibitör bağlantı yok) |
| eşik | `v_thresh` (nöron başına) | −40 mV |
| spike sonrası zar | −65 mV | −45 mV |
| spike'tan sonra zarın sabit tutulduğu süre | 5 ms | 2 ms |
| aynı nöronun iki spike'ı arasındaki en kısa aralık | 50 ms | ayrı bir sınır yok |
| uyarıcı iletkenliğin (ge) zaman sabiti | 1 ms | 1 ms |
| inhibitör iletkenliğin (gi) zaman sabiti | 2 ms | kullanılmıyor |

İletkenlikler birimsizdir (kaçak iletkenliğe oranla). Bir spike, hedef nöronun iletkenliğine bağlantının ağırlığı
kadar eklenir. Sayısal ayrıntılar (adım içindeki işlem sırası, integrasyon) betikte açıklamalarıyla yazılıdır.

## Giriş ve sunum

- Her piksel bir Poisson kaynağıdır: hız = piksel değeri / 8 × yoğunluk (Hz); yoğunluk 2, en yüksek hız 63,75 Hz.
- Bir görüntü 349,5 ms sunulur, ardından 150 ms giriş verilmez.
- Sunum penceresinde uyarıcı nöronların toplam spike sayısı 5'in altında kalırsa yoğunluk 1 artırılır ve görüntü
  yeniden sunulur (en çok 6 deneme); son denemenin spike sayıları kullanılır.
- Durum (zar potansiyelleri, iletkenlikler) etiketleme geçişinin ve test geçişinin başında sıfırlanır; görüntüler
  arasında sıfırlanmaz.

## Okuma (doğruluğun hesabı)

Her görüntü için kaydedilen, her uyarıcı nöronun sunum penceresindeki spike sayısıdır. Betik üç okuma verir; A-WTA'nın
okuması class-mean'dir:

1. Etiketleme: her nöron, etiketleme görüntülerinde ortalama spike sayısının en yüksek olduğu rakamla etiketlenir.
2. Test: bir test görüntüsünde, her rakam için o rakamla etiketli nöronların ortalama spike sayısı alınır; en yüksek
   ortalamanın rakamı ağın cevabıdır.
