
# %% Importuri

import yfinance as yf            # descarca preturi de pe Yahoo Finance
import numpy as np               # calcule matematice
import pandas as pd              # tabele (un fel de Excel in Python)
import matplotlib.pyplot as plt  # grafice


# %% Descarcare preturi
# Lista cu codurile actiunilor pe Yahoo (.RO = Bursa Bucuresti):
# TLV = Banca Transilvania, SNP = OMV Petrom, TGN = Transgaz,
# SNG = Romgaz, BRD = BRD Groupe Societe Generale
actiuni = ["TLV.RO", "SNP.RO", "TGN.RO", "SNG.RO", "BRD.RO"]

# Cerem de la Yahoo preturile zilnice intre cele doua date.
# auto_adjust=True -> preturi corectate pentru dividende (Adj Close pe site)
# ["Close"]        -> pastram doar pretul de inchidere al fiecarei zile
preturi = yf.download(actiuni, start="2022-01-01", end="2026-12-01", auto_adjust=True)["Close"]

# Stergem zilele in care lipseste pretul vreunei actiuni
preturi = preturi.dropna()

# Verificare: ultimele 5 zile, prima/ultima zi si numarul total de zile
print(preturi.tail())
print("Prima zi:", preturi.index.min())
print("Ultima zi:", preturi.index.max())
print("Numar de zile:", len(preturi))


# %% Randamente zilnice

randamente = preturi.pct_change().dropna()

# Cat la suta din bani punem in fiecare actiune: 20% in fiecare (suma = 1)
ponderi = np.array([0.2, 0.2, 0.2, 0.2, 0.2])

# Randamentul portofoliului in fiecare zi 
randament_portofoliu = randamente @ ponderi


print("Randament mediu zilnic:", round(randament_portofoliu.mean() * 100, 3), "%")
print("Volatilitate zilnica:", round(randament_portofoliu.std() * 100, 3), "%")


# %% VaR istoric 95% (portofoliu)
# Valoarea sub care se afla cele mai proaste 5% zile
var_95 = np.percentile(randament_portofoliu, 5)

# Presupunem ca am investit 10.000 lei
investitie = 10000

print("VaR 95% (1 zi):", round(var_95 * 100, 2), "%")
# Minusul transforma pierderea (numar negativ) in suma pozitiva, in lei
print("Pierdere maxima intr-o zi normala (95% din zile):", round(-var_95 * investitie, 2), "lei")


# %% CVaR 95% (media celor mai proaste 5% zile)

zile_proaste = randament_portofoliu[randament_portofoliu <= var_95]


cvar_95 = zile_proaste.mean()

print("Numar de zile proaste:", len(zile_proaste))
print("CVaR 95%:", round(cvar_95 * 100, 2), "%")
print("Pierdere medie in zilele proaste:", round(-cvar_95 * investitie, 2), "lei")


# %% Riscul fiecarei actiuni
# Construim un tabel: cate un rand pentru fiecare actiune, 3 coloane
tabel_risc = pd.DataFrame({
    "Randament mediu (%)": randamente.mean() * 100,
    "Volatilitate (%)": randamente.std() * 100,
    "VaR 95% (%)": randamente.quantile(0.05) * 100,
})


tabel_risc.loc["PORTOFOLIU"] = [
    randament_portofoliu.mean() * 100,
    randament_portofoliu.std() * 100,
    var_95 * 100,
]

# Rotunjim si ordonam de la cea mai riscanta la cea mai putin riscanta
print(tabel_risc.round(3).sort_values("Volatilitate (%)", ascending=False))


# %% Grafic 1: evolutia actiunilor (start = 100)

preturi_normalizate = preturi / preturi.iloc[0] * 100

preturi_normalizate.plot(figsize=(10, 5), title="Evolutia actiunilor (start = 100)")
plt.ylabel("Valoare (prima zi = 100)")
plt.xlabel("Data")
plt.grid(alpha=0.3)   # caroiaj discret in fundal


plt.savefig("grafic_evolutie.png", dpi=150, bbox_inches="tight")
plt.show()            # afiseaza graficul


# %% Grafic 2: distributia randamentelor + VaR si CVaR
plt.figure(figsize=(10, 5))   # foaie noua pentru grafic


plt.hist(randament_portofoliu * 100, bins=50, color="steelblue", edgecolor="white")


plt.axvline(var_95 * 100, color="red", linestyle="--", label=f"VaR 95% = {var_95 * 100:.2f}%")
plt.axvline(cvar_95 * 100, color="darkred", linestyle=":", label=f"CVaR 95% = {cvar_95 * 100:.2f}%")

plt.xlabel("Randament zilnic (%)")
plt.ylabel("Numar de zile")
plt.title("Distributia randamentelor zilnice ale portofoliului")
plt.legend()   # caseta cu explicatiile liniilor


plt.savefig("grafic_distributie.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
