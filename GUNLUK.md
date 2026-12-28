# Günlük

## Neredeyim?

- **Son biten adım:** 0, saf LIF
- **Sıradaki adım:** 1, gerçek voltajlar (dinlenme ve reset -65 mV)
- **Açık soru:** yok

Her merge'den önce bu bölümü güncelle, aşağıya bir kayıt ekle.

## Adımlar

- [x] 0. Saf Lava LIF
- [ ] 1. Gerçek voltajlar (mV)
- [ ] 2. Üstel zar güncellemesi
- [ ] 3. Uyarıcı iletkenlik `ge`
- [ ] 4. Bastırıcı iletkenlik `gi` ve ikinci giriş portu
- [ ] 5. Refrakter (E 5 ms, I 2 ms)
- [ ] 6. 50 ms ateşleme kilidi
- [ ] 7. Nöron başına sabit eşik (`v_thresh`)

## Kayıtlar

### Adım 0: Saf LIF (28.12.2026)

- **Ne eklendi:** Lava'nın hazır `LIF` nöronu, tek nöron, düzenli giriş spike'ları.
- **Neden:** Sonraki her eklemeyi karşılaştıracağımız başlangıç noktası.
- **Nasıl test edildi:** 20 adımda bir spike verildi, zar potansiyeli ve çıkış spike'ları çizildi.
- **Sonuç:** 15 giriş spike'ına karşı 3 çıkış spike'ı (91, 191 ve 291. adımlar). Zar 5. giriş spike'ında eşiği geçiyor.
- **Dikkat:** Lava'da `du` varsayılan olarak 0'dır, yani akım hiç sönmez. Bu yüzden `du=1.0` verdik.
- **Dosya:** `notebooks/00_saf_lif.ipynb`
