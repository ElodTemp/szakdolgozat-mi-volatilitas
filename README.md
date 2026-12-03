# MI-szektor volatilitás-elemzése

Tempfli Előd szakdolgozatához tartozó Python-kód és adatok.
Budapesti Corvinus Egyetem, Gazdaságinformatikus BSc, 2026. Konzulens: Kovács László.

## Mit vizsgál a dolgozat?

A dolgozat hat, a mesterséges intelligenciához (MI) kötődő tőzsdei cég napi volatilitásának átgyűrűzését vizsgálja 2021 októberétől 2026 szeptemberéig:

| Réteg | Cégek |
|---|---|
| Hardver: chiptervezés | Nvidia (NVDA), AMD (AMD) |
| Hardver: bérgyártás | TSMC (TSM) |
| Szoftver és platform | Alphabet (GOOGL), Meta (META), Oracle (ORCL) |

A volatilitást a Parkinson-féle becslővel méri. Az átgyűrűzést egy VAR-modellre épülő Diebold–Yilmaz-féle összekapcsoltsági mutatókkal (teljes összekapcsoltság, nettó szerepek, páronkénti nettó értékek, hálózat, gördülő ablak) vizsgálja. Kiegészítő futtatásként a piaci volatilitási index (VIX) is bekerül a modellbe.

## Fájlok

| Fájl | Tartalom |
|---|---|
| `szamitasok.py` | A dolgozat összes számítása és ábrája, lépésről lépésre |
| `adatok_nyers.csv` | Napi nyitó-, maximum-, minimum- és záróár a hat cégre és a VIX-re (Yahoo Finance, osztalékkal és részvényfelosztással korrigálva, 2021.10.01. – 2026.09.30.) |
| `requirements.txt` | A szükséges Python-csomagok |

## Futtatás

```bash
pip install -r requirements.txt
python szamitasok.py
```

A program a lépések eredményeit a konzolra írja. Az ábrákat és az összesítő Excel-fájlt (`eredmenyek_v4.xlsx`) az `eredmenyek` mappába menti.

Ha az `adatok_nyers.csv` hiányzik, a program a `yfinance` csomaggal újra letölti az adatokat a Yahoo Finance-ről. Az utólag letöltött adatok a Yahoo Finance korrekciói miatt kis mértékben eltérhetnek a dolgozatban használtaktól.

## A program lépései

1. Adatok beolvasása és a Parkinson-volatilitás
2. Leíró statisztika, hisztogramok és korreláció
3. Stacionaritás (ADF-teszt)
4. A VAR-modell késleltetésének kiválasztása és stabilitása
5. Diebold–Yilmaz-féle összekapcsoltság, rétegek, páronkénti nettó értékek
6. Robusztusság (késleltetés és horizont)
7. Gördülő ablak és hálózati ábra
8. Kiegészítő futtatás: a VIX a VAR-modellben
9. Mentés

## Adatforrás

Yahoo Finance, https://finance.yahoo.com/. Az adatok csak oktatási és kutatási célra szerepelnek a repóban.
