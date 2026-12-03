# -*- coding: utf-8 -*-
"""
Szakdolgozat: MI-szektor volatilitás-elemzése
Számítások, v4 (a konzulensi visszajelzés után: VAR + Diebold–Yilmaz fókusz)

A kód a Statisztika II. Python-jegyzetek felépítését követi:
lépésről lépésre halad, minden lépés eredményét kiírja, az ábrákat
pedig az "eredmenyek" mappába menti.

  1. Adatok beolvasása és a Parkinson-volatilitás
  2. Leíró statisztika, hisztogramok és korreláció
  3. Stacionaritás (ADF-teszt)
  4. A VAR-modell késleltetésének kiválasztása és stabilitása
  5. Diebold–Yilmaz-féle összekapcsoltság, rétegek, páronkénti nettó értékek
  6. Robusztusság (késleltetés és horizont)
  7. Gördülő ablak és hálózati ábra
  8. Kiegészítő futtatás: a VIX a VAR-modellben
  9. Mentés

A v3-hoz képest kimaradt: konfidencia-intervallumok, egynapos (lag-1)
OLS-regressziók, útelemzés és Granger-okság.

Szükséges csomagok:  pip install pandas numpy scipy statsmodels matplotlib networkx openpyxl yfinance
"""

# Elemzéshez és ábrázoláshoz szükséges csomagok betöltése
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
import statsmodels.api as sm
import networkx as nx
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.api import VAR

CEGEK = ["NVDA", "AMD", "TSM", "GOOGL", "META", "ORCL"]
HARDVER = ["NVDA", "AMD", "TSM"]
SZOFTVER = ["GOOGL", "META", "ORCL"]
H = 10            # előrejelzési horizont (nap)
ABLAK = 200       # gördülő ablak hossza (nap)
KEK, NARANCS, PIROS, SZURKE = "#2a78d6", "#eb6834", "#e34948", "#8a8984"
SOTETNARANCS = "#c2410c"
os.makedirs("eredmenyek", exist_ok=True)

###########################################################################
# 1. ADATOK BEOLVASÁSA ÉS A PARKINSON-VOLATILITÁS
###########################################################################
# Az első futáskor letöltjük az adatokat a Yahoo Finance-ről, utána a CSV-ből olvasunk.
if os.path.exists("adatok_nyers.csv"):
    Nyers = pd.read_csv("adatok_nyers.csv", parse_dates=["Date"])
else:
    import yfinance as yf
    darabok = []
    for ticker in CEGEK + ["^VIX"]:
        df = yf.download(ticker, start="2021-10-01", end="2026-10-01",
                         auto_adjust=True, progress=False)
        df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df["Ticker"] = ticker
        darabok.append(df[["Date", "Ticker", "Open", "High", "Low", "Close"]])
    Nyers = pd.concat(darabok, ignore_index=True)
    Nyers.to_csv("adatok_nyers.csv", index=False)

Reszveny = Nyers[Nyers.Ticker.isin(CEGEK)].copy()

# Adattisztítás: hibás (High < Low) vagy nulla sávú (High = Low) napok kiszűrése
Hibas = Reszveny.High <= Reszveny.Low
print("Hibás vagy nulla sávú napok száma:", Hibas.sum())
Reszveny = Reszveny[~Hibas]

# Parkinson (1980): sigma = ln(High / Low) / gyök(4 * ln 2)
Reszveny["Parkinson"] = np.log(Reszveny.High / Reszveny.Low) / np.sqrt(4 * np.log(2))

# Széles tábla: sor = nap, oszlop = cég; csak a közös kereskedési napok maradnak
Vol = Reszveny.pivot(index="Date", columns="Ticker", values="Parkinson")[CEGEK].dropna()
lnVol = np.log(Vol)   # log-volatilitás: ezzel dolgoznak a modellek

# A VIX logaritmusa ugyanazokra a napokra (a 8. lépés hetedik változója)
VIX = Nyers[Nyers.Ticker == "^VIX"].set_index("Date").Close.reindex(Vol.index)
lnVIX = np.log(VIX).ffill()

N = len(Vol)
print("Megfigyelések száma:", N, "| időszak:", Vol.index.min().date(), "-", Vol.index.max().date())


###########################################################################
# 2. LEÍRÓ STATISZTIKA, HISZTOGRAMOK ÉS KORRELÁCIÓ
###########################################################################
def leiro(adat):
    """Átlag, korrigált szórás, medián, kvartilisek és alakmutatók."""
    return pd.DataFrame({
        "Atlag": adat.mean(),
        "Szoras": adat.std(ddof=1),      # korrigált mintaszórás
        "Median": adat.median(),
        "Q1": adat.quantile(0.25),
        "Q3": adat.quantile(0.75),
        "alfa3": adat.skew(),            # ferdeség
        "alfa4": adat.kurt(),            # csúcsosság (normális eloszlásnál 0)
    })

LeiroSzint = leiro(Vol * 100)        # százalékban
LeiroLog = leiro(lnVol)
print("\nLeíró statisztika - napi volatilitás (%):\n", LeiroSzint.round(2))
print("\nLeíró statisztika - log-volatilitás:\n", LeiroLog.round(2))

Korrelacio = lnVol.corr()
print("\nKorrelációs mátrix (log-volatilitás):\n", Korrelacio.round(2))

# Osztályközök száma a 2^k >= N szabállyal
k = 1
while 2 ** k < N:
    k += 1
print("\nOsztályközök száma (2^k >= N):", k)

fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, ceg in zip(axes.ravel(), CEGEK):
    x = lnVol[ceg]
    ax.hist(x, bins=k, density=True, color=KEK, alpha=0.7, edgecolor="white")
    x_tengely = np.linspace(x.min(), x.max(), 300)
    y_tengely = stats.norm.pdf(x=x_tengely, loc=x.mean(), scale=x.std(ddof=1))
    ax.plot(x_tengely, y_tengely, color=NARANCS, lw=2)
    ax.set_title(ceg)
fig.suptitle("A log-volatilitás hisztogramja és az illesztett normális sűrűségfüggvény")
plt.tight_layout()
plt.savefig("eredmenyek/abra1_hisztogram.png", dpi=200)
plt.show()


###########################################################################
# 3. STACIONARITÁS (ADF-TESZT)
###########################################################################
# H0: az idősor nem stacionárius. p < 0,05 esetén elvetjük -> stacionárius.
# A 8. lépés miatt a VIX logaritmusát is teszteljük.
ADF = pd.DataFrame(index=CEGEK + ["VIX"], columns=["ADF_stat", "p_ertek", "Kesleltetes"], dtype=float)
for nev, idosor in list(lnVol.items()) + [("VIX", lnVIX)]:
    eredmeny = adfuller(idosor, regression="c", autolag="AIC")
    ADF.loc[nev] = [eredmeny[0], eredmeny[1], eredmeny[2]]
print("\nADF-teszt (5%-os kritikus érték kb. -2,86):\n", ADF.round(3))


###########################################################################
# 4. A VAR-MODELL KÉSLELTETÉSÉNEK KIVÁLASZTÁSA ÉS STABILITÁSA
###########################################################################
# A késleltetést nem rögzítjük előre: p = 1, ..., 10 közül a BIC legkisebb értéke dönt.
VarModell = VAR(lnVol.values)
Rend = VarModell.select_order(maxlags=10)
p = Rend.selected_orders["bic"]
p_aic = Rend.selected_orders["aic"]
Kesleltetes = pd.DataFrame({"AIC": Rend.ics["aic"], "BIC": Rend.ics["bic"]})
Kesleltetes = Kesleltetes.iloc[1:]          # a 0. sor a késleltetés nélküli modell
Kesleltetes.index.name = "p"
print("\nInformációs kritériumok:\n", Kesleltetes.round(3))
print(f"VAR késleltetés: BIC szerint p = {p}, AIC szerint p = {p_aic}")

VarEredmeny = VarModell.fit(p)

def legnagyobb_gyok(eredmeny):
    """A kísérőmátrix sajátértékeinek legnagyobb abszolút értéke.
    Ha 1-nél kisebb, a modell stabil: egy sokk hatása idővel elhal (Lütkepohl, 2005)."""
    A = eredmeny.coefs                      # alak: (p, k, k)
    p_, k_ = A.shape[0], A.shape[1]
    Kiseromatrix = np.zeros((k_ * p_, k_ * p_))
    Kiseromatrix[:k_, :] = np.hstack(list(A))
    if p_ > 1:
        Kiseromatrix[k_:, :-k_] = np.eye(k_ * (p_ - 1))
    return np.abs(np.linalg.eigvals(Kiseromatrix)).max()

print(f"A kísérőmátrix legnagyobb sajátértéke: {legnagyobb_gyok(VarEredmeny):.3f}",
      "| stabil:", VarEredmeny.is_stable())


###########################################################################
# 5. DIEBOLD–YILMAZ-FÉLE ÖSSZEKAPCSOLTSÁG
###########################################################################
def gfevd(eredmeny, h=H):
    """Előrejelzési hiba felbontása (Pesaran & Shin, 1998; Diebold & Yilmaz, 2012).
    theta[i, j]: i cég h napos előrejelzési hibájának hányad része ered j cég sokkjaiból."""
    A = eredmeny.ma_rep(h - 1)                 # egy sokk hatása 0, 1, ..., h-1 nap múlva
    Sigma = np.asarray(eredmeny.sigma_u)       # a hibatagok kovarianciamátrixa
    szamlalo = sum((Ah @ Sigma) ** 2 for Ah in A) / np.diag(Sigma)
    nevezo = sum(np.diag(Ah @ Sigma @ Ah.T) for Ah in A)
    theta = szamlalo / nevezo[:, None]
    return theta / theta.sum(axis=1, keepdims=True)   # soronként 1-re normalizálva

def spillover(theta, nevek=CEGEK):
    """FROM = sorösszeg, TO = oszlopösszeg a főátló nélkül, NET = TO - FROM."""
    Tabla = pd.DataFrame(theta * 100, index=nevek, columns=nevek)
    Kulso = Tabla.values - np.diag(np.diag(Tabla.values))
    FROM = pd.Series(Kulso.sum(axis=1), index=nevek)
    TO = pd.Series(Kulso.sum(axis=0), index=nevek)
    S = Kulso.sum() / len(nevek)                       # teljes index = a FROM értékek átlaga
    ParosNet = pd.DataFrame(Kulso.T - Kulso, index=nevek, columns=nevek)   # sor -> oszlop nettó
    return Tabla, TO, FROM, TO - FROM, S, ParosNet

def retegek(Tabla):
    """Rétegek közötti és rétegeken belüli átgyűrűzés, a fogadó cégekre átlagolva (%)."""
    hw_sw = Tabla.loc[SZOFTVER, HARDVER].values.sum() / len(SZOFTVER)
    sw_hw = Tabla.loc[HARDVER, SZOFTVER].values.sum() / len(HARDVER)
    hw_hw = (Tabla.loc[HARDVER, HARDVER].values.sum() - np.trace(Tabla.loc[HARDVER, HARDVER].values)) / 3
    sw_sw = (Tabla.loc[SZOFTVER, SZOFTVER].values.sum() - np.trace(Tabla.loc[SZOFTVER, SZOFTVER].values)) / 3
    return pd.Series({"hardver->szoftver": hw_sw, "szoftver->hardver": sw_hw,
                      "hardveren belül": hw_hw, "szoftveren belül": sw_sw,
                      "nettó hardver->szoftver": hw_sw - sw_hw})

DY, TO, FROM, NET, S, ParosNet = spillover(gfevd(VarEredmeny))
print(f"\nDiebold–Yilmaz tábla (VAR({p}), H = {H}), %:\n", DY.round(1))
print("\nTO, FROM, NET:\n", pd.DataFrame({"TO": TO, "FROM": FROM, "NET": NET}).round(1))
print(f"\nTeljes összekapcsoltsági index: S = {S:.1f}%")
print("\nPáronkénti nettó átgyűrűzés (sor -> oszlop):\n", ParosNet.round(2))
print("Hány cég felé nettó terjesztő:\n", (ParosNet > 0).sum(axis=1))
Retegek = retegek(DY)
print("\nRétegek:\n", Retegek.round(1))

# Színek: piros = nettó terjesztő, kék = nettó befogadó, szürke = semleges (-1 és +1 százalékpont között)
def net_szin(v):
    if v >= 1:
        return PIROS
    if v <= -1:
        return KEK
    return SZURKE

plt.figure(figsize=(7, 4))
plt.bar(CEGEK, NET, color=[net_szin(v) for v in NET])
for i, v in enumerate(NET):
    plt.text(i, v, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top")
plt.axhline(0, color="black", lw=0.8)
plt.ylim(NET.min() - 2, NET.max() + 2)
plt.ylabel("százalékpont")
plt.title("NET = TO - FROM (piros: terjesztő, kék: befogadó, szürke: semleges)")
plt.tight_layout()
plt.savefig("eredmenyek/abra2_net.png", dpi=200)
plt.show()


###########################################################################
# 6. ROBUSZTUSSÁG: A BIC ÉS AZ AIC SZERINTI KÉSLELTETÉS, 5, 10 ÉS 15 NAPOS HORIZONT
###########################################################################
Robusztus = []
for p_r in [p, p_aic]:
    eredmeny = VAR(lnVol.values).fit(p_r)
    for h_r in [5, 10, 15]:
        _, _, _, net_r, s_r, _ = spillover(gfevd(eredmeny, h_r))
        Robusztus.append({"p": p_r, "H": h_r, "S": s_r, **net_r})
Robusztus = pd.DataFrame(Robusztus)
print("\nRobusztusság:\n", Robusztus.round(1))


###########################################################################
# 7. GÖRDÜLŐ ABLAK ÉS HÁLÓZATI ÁBRA
###########################################################################
# 200 napos ablak, naponta egy nappal továbblépve
Gordulo = []
for veg in range(ABLAK, N + 1):
    eredmeny = VAR(lnVol.values[veg - ABLAK:veg]).fit(p)
    tabla_g, _, _, net_g, s_g, _ = spillover(gfevd(eredmeny))
    Gordulo.append({"Datum": lnVol.index[veg - 1], "S": s_g,
                    "Reteg_net": retegek(tabla_g)["nettó hardver->szoftver"], **net_g})
Gordulo = pd.DataFrame(Gordulo).set_index("Datum")
print("\nGördülő index: min", round(Gordulo.S.min(), 1), "(", Gordulo.S.idxmin().date(), ")",
      "| max", round(Gordulo.S.max(), 1), "(", Gordulo.S.idxmax().date(), ")")

# A nettó szerepek gyakorisága az ablakokban (terjesztő: NET >= 1, befogadó: NET <= -1)
Szerepek = pd.DataFrame({
    "terjeszto_%": (Gordulo[CEGEK] >= 1).mean() * 100,
    "semleges_%": (Gordulo[CEGEK].abs() < 1).mean() * 100,
    "befogado_%": (Gordulo[CEGEK] <= -1).mean() * 100,
    "atlag": Gordulo[CEGEK].mean(),
    "min": Gordulo[CEGEK].min(),
    "max": Gordulo[CEGEK].max(),
})
print("\nNettó szerepek a gördülő ablakokban:\n", Szerepek.round(1))
print("A hardveroldal nettó terjesztő az ablakok", round(100 * (Gordulo.Reteg_net > 0).mean(), 1), "%-ában")

fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
axes[0].plot(Gordulo.index, Gordulo.S, color=KEK)
axes[0].set_ylabel("%")
axes[0].set_title("Teljes összekapcsoltsági index (200 napos gördülő ablak)")
axes[1].plot(Gordulo.index, Gordulo.NVDA, color=PIROS, label="NVDA")
axes[1].plot(Gordulo.index, Gordulo.GOOGL, color=KEK, label="GOOGL")
axes[1].plot(Gordulo.index, Gordulo.TSM, color=NARANCS, label="TSM")
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_ylabel("százalékpont")
axes[1].set_title("Nettó átgyűrűzés (> 0: nettó terjesztő)")
axes[1].legend(frameon=False)
plt.tight_layout()
plt.savefig("eredmenyek/abra4_gordulo.png", dpi=200)
plt.show()

plt.figure(figsize=(10, 3.8))
plt.plot(Gordulo.index, Gordulo.Reteg_net, color=NARANCS, lw=1.8)
plt.fill_between(Gordulo.index, Gordulo.Reteg_net, 0, where=Gordulo.Reteg_net > 0,
                 color=NARANCS, alpha=0.15, lw=0)
plt.axhline(0, color="black", lw=0.8)
plt.ylabel("százalékpont")
plt.title("Hardverréteg → szoftverréteg nettó átgyűrűzés (> 0: a hardveroldal ad többet), 200 napos gördülő ablak")
plt.tight_layout()
plt.savefig("eredmenyek/abra5_reteg_gordulo.png", dpi=200)
plt.show()

# Hálózat: csúcs = cég, él = páronkénti nettó átgyűrűzés; csak a medián feletti élek
Kuszob = np.median(ParosNet.values[ParosNet.values > 0])
G = nx.DiGraph()
G.add_nodes_from(CEGEK)
for i in CEGEK:
    for j in CEGEK:
        if ParosNet.loc[i, j] > Kuszob:
            G.add_edge(i, j, weight=round(ParosNet.loc[i, j], 1))
print(f"\nHálózat: küszöb = {Kuszob:.2f}; élek:", list(G.edges(data="weight")))
print("Kimenő élek:", dict(G.out_degree()), "| bejövő élek:", dict(G.in_degree()))

pos = {"NVDA": (0, 1), "AMD": (-1.2, 0), "TSM": (-0.6, -1.2),      # hardver: bal oldal
       "META": (1.2, 1.2), "GOOGL": (1.2, 0), "ORCL": (0.6, -1.2)}   # szoftver: jobb oldal
plt.figure(figsize=(8, 6))
nx.draw_networkx(G, pos, node_size=2600, font_size=10, font_color="white", font_weight="bold",
                 node_color=[net_szin(NET[c]) for c in G.nodes],
                 arrowsize=20, connectionstyle="arc3,rad=0.1")
nx.draw_networkx_edge_labels(G, pos, edge_labels=nx.get_edge_attributes(G, "weight"),
                             label_pos=0.5)
plt.title("Páronkénti nettó átgyűrűzés (piros: terjesztő, kék: befogadó, szürke: semleges)")
plt.margins(0.12)
plt.axis("off")
plt.tight_layout()
plt.savefig("eredmenyek/abra3_halozat.png", dpi=200)
plt.show()

###########################################################################
# 8. KIEGÉSZÍTŐ FUTTATÁS: A VIX A VAR-MODELLBEN
###########################################################################
# A VIX logaritmusa hetedik változóként, a fő modellel azonos késleltetéssel (p = 2).
NEVEK7 = CEGEK + ["VIX"]
lnVol7 = lnVol.copy()
lnVol7["VIX"] = lnVIX
Var7 = VAR(lnVol7.values)
p7_bic = Var7.select_order(maxlags=10).selected_orders["bic"]
Var7Eredmeny = Var7.fit(p)
print(f"\nVIX-es modell: BIC szerint p = {p7_bic}; a fő modellel azonos p = {p} alapján számolunk")
print(f"A kísérőmátrix legnagyobb sajátértéke: {legnagyobb_gyok(Var7Eredmeny):.3f}")

DY7, TO7, FROM7, NET7, S7, ParosNet7 = spillover(gfevd(Var7Eredmeny), NEVEK7)
Kulso7 = DY7.loc[CEGEK, CEGEK].values - np.diag(np.diag(DY7.loc[CEGEK, CEGEK].values))
S_cegek7 = Kulso7.sum() / len(CEGEK)      # a cégek egymás közötti része, a VIX hatása nélkül
print(f"\nDiebold–Yilmaz tábla VIX-szel (VAR({p}), H = {H}), %:\n", DY7.round(1))
print("\nTO, FROM, NET:\n", pd.DataFrame({"TO": TO7, "FROM": FROM7, "NET": NET7}).round(1))
print(f"S (7 változó) = {S7:.1f}% | cégek egymás közötti része = {S_cegek7:.1f}%")
print("A VIX részesedése a cégek hibájából (%):\n", DY7.loc[CEGEK, "VIX"].round(1))
print("\nRétegek a VIX-es modellben:\n", retegek(DY7).round(1))

# Egyenletenként: javít-e a VIX két késleltetett értéke a cég egyenletén? (R² és BIC)
VixHatas = []
for ceg in CEGEK:
    X = pd.DataFrame(index=lnVol.index)
    for c in CEGEK:
        for l in range(1, p + 1):
            X[f"{c}_lag{l}"] = lnVol[c].shift(l)
    adat = pd.concat([lnVol[ceg].rename("Y"), X], axis=1).dropna()
    alap = sm.OLS(adat.Y, sm.add_constant(adat.drop(columns="Y"))).fit()
    Xv = adat.drop(columns="Y").copy()
    for l in range(1, p + 1):
        Xv[f"VIX_lag{l}"] = lnVIX.shift(l).reindex(Xv.index)
    bovitett = sm.OLS(adat.Y, sm.add_constant(Xv)).fit()
    VixHatas.append({"Ceg": ceg, "R2_alap": alap.rsquared, "R2_VIX": bovitett.rsquared,
                     "BIC_alap": alap.bic, "BIC_VIX": bovitett.bic,
                     "BIC_valtozas": bovitett.bic - alap.bic})
VixHatas = pd.DataFrame(VixHatas).set_index("Ceg")
print("\nA VIX hatása egyenletenként (negatív BIC-változás: a VIX javít a modellen):\n", VixHatas.round(3))

x = np.arange(len(NEVEK7))
w = 0.38
plt.figure(figsize=(8, 4.2))
plt.bar(x[:6] - w / 2, NET, w, color=KEK, label=f"alapmodell (6 cég, VAR({p}))")
plt.bar(x + w / 2, NET7, w, color=SOTETNARANCS, label=f"VIX-szel bővített modell (VAR({p}))")
plt.axhline(0, color="black", lw=0.8)
plt.xticks(x, NEVEK7)
plt.ylabel("NET (százalékpont)")
plt.legend(frameon=False, loc="upper left")
plt.tight_layout()
plt.savefig("eredmenyek/abra6_net_vix.png", dpi=200)
plt.show()

###########################################################################
# 9. MENTÉS
###########################################################################
with pd.ExcelWriter("eredmenyek/eredmenyek_v4.xlsx") as iro:
    LeiroSzint.to_excel(iro, sheet_name="Leiro_volatilitas")
    LeiroLog.to_excel(iro, sheet_name="Leiro_log")
    Korrelacio.to_excel(iro, sheet_name="Korrelacio")
    ADF.to_excel(iro, sheet_name="ADF")
    Kesleltetes.to_excel(iro, sheet_name="VAR_kesleltetes")
    DY.to_excel(iro, sheet_name="DY_tabla")
    ParosNet.to_excel(iro, sheet_name="DY_paros_net")
    Retegek.to_frame("ertek").to_excel(iro, sheet_name="Retegek")
    Robusztus.to_excel(iro, sheet_name="Robusztussag", index=False)
    Gordulo.to_excel(iro, sheet_name="Gordulo")
    Szerepek.to_excel(iro, sheet_name="Szerepek_gordulo")
    DY7.to_excel(iro, sheet_name="DY_tabla_VIX")
    VixHatas.to_excel(iro, sheet_name="VIX_egyenletenkent")
print("\nMinden eredmény elmentve az 'eredmenyek' mappába.")
