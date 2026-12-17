"""
ZARA SMART DEMAND & STOCK AI
Optimizarea predicției vânzărilor și a stocurilor în industria fast-fashion
prin metode de algebră liniară, analiză matematică și inteligență artificială.

Student: Istrate Marius-Bogdan
Profesor coordonator: Covei Dragoș Pătru
ASE București - CSIE, Anul I, Disciplina: Matematică
"""

import numpy as np


def calculeaza_metrici(y_real, y_pred):
    """Calculează MAE, RMSE și coeficientul de determinație R^2."""
    erori = y_real - y_pred
    mae = np.mean(np.abs(erori))
    rmse = np.sqrt(np.mean(erori ** 2))
    ss_res = np.sum(erori ** 2)
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    return mae, rmse, r2


def main():
    print("=" * 65)
    print("         ZARA SMART DEMAND & STOCK AI - PROTOTIP PYTHON")
    print("=" * 65)

    # ------------------------------------------------------------------
    # 1. DATE ISTORICE SIMULATE (5 săptămâni / lansări anterioare)
    # Coloane X: [termen_liber (1), scor_trend (1-5), indice_sezon_pret (1-3)]
    # Vector y:  număr de unități vândute săptămânal
    # ------------------------------------------------------------------
    X = np.array([
        [1, 1, 1],
        [1, 2, 2],
        [1, 3, 3],
        [1, 4, 2],
        [1, 5, 3]
    ], dtype=float)

    y = np.array([95, 150, 205, 195, 255], dtype=float)

    # ------------------------------------------------------------------
    # 2. ALGEBRĂ LINIARĂ: MATRICEA GRAM, DETERMINANTUL ȘI INVERSA
    # ------------------------------------------------------------------
    G = X.T @ X
    det_G = np.linalg.det(G)

    print("\n1. Matricea Gram G = X^T * X:")
    print(G)
    print(f"   Determinantul det(G) = {det_G:.2f}")

    if np.isclose(det_G, 0):
        raise ValueError("Matricea Gram este singulară (det = 0) și nu poate fi inversată.")

    G_inv = np.linalg.inv(G)
    beta = G_inv @ X.T @ y

    print("\n2. Coeficienții regresiei liniare (Metoda celor mai mici pătrate - OLS):")
    print(f"   beta_0 (termen liber)      = {beta[0]:.2f}")
    print(f"   beta_1 (impact trend)      = {beta[1]:.2f}")
    print(f"   beta_2 (impact sezon/preț) = {beta[2]:.2f}")
    print(f"   Ecuația modelului: y_hat = {beta[0]:.2f} + {beta[1]:.2f}*x1 + {beta[2]:.2f}*x2")

    # ------------------------------------------------------------------
    # 3. MEDIA ARITMETICĂ ȘI MEDIA MOBILĂ PONDERATĂ (WMA)
    # ------------------------------------------------------------------
    medie_simpla = np.mean(y)
    ponderi = np.array([1, 2, 3, 4, 5], dtype=float)
    y_wma = np.sum(ponderi * y) / np.sum(ponderi)

    print("\n3. Indicatori statistici de bază:")
    print(f"   Media aritmetică a vânzărilor     = {medie_simpla:.2f} unități/săpt.")
    print(f"   Media mobilă ponderată (WMA)      = {y_wma:.2f} unități/săpt.")

    # ------------------------------------------------------------------
    # 4. MODELUL HIBRID ȘI PREDICȚIA PENTRU O LANSARE NOUĂ (PREVINE STOCK-OUT)
    # Produs nou viral: scor_trend = 5, indice_sezon_pret = 3
    # ------------------------------------------------------------------
    alpha = 0.70  # 70% regresie OLS + 30% inerție recentă WMA
    x_nou = np.array([1, 5, 3], dtype=float)

    y_ols_nou = float(x_nou @ beta)
    y_hibrid_nou = alpha * y_ols_nou + (1 - alpha) * y_wma

    print("\n4. Predicție pentru un produs nou lansat (trend=5, sezon=3):")
    print(f"   Predicție Model 1 (Medie simplă)  = {medie_simpla:.2f} unități")
    print(f"   Predicție Model 2 (Regresie OLS)  = {y_ols_nou:.2f} unități")
    print(f"   Predicție Model 3 (Hibrid, a=0.7) = {y_hibrid_nou:.2f} unități")

    # ------------------------------------------------------------------
    # 5. VALIDAREA ȘI COMPARAREA CELOR 3 MODELE PE UN SET DE TEST
    # ------------------------------------------------------------------
    X_test = np.array([
        [1, 4, 3],
        [1, 5, 2],
        [1, 2, 3]
    ], dtype=float)
    y_test_real = np.array([220, 215, 190], dtype=float)

    pred_m1 = np.full_like(y_test_real, medie_simpla)
    pred_m2 = X_test @ beta
    pred_m3 = alpha * pred_m2 + (1 - alpha) * y_wma

    print("\n5. Evaluarea performanței pe setul de test (MAE, RMSE, R^2):")
    print(f"   {'Model':<28} | {'MAE':>7} | {'RMSE':>7} | {'R^2':>7}")
    print("   " + "-" * 58)
    for nume, pred in [
        ("Model 1: Medie aritmetică", pred_m1),
        ("Model 2: Regresie OLS", pred_m2),
        ("Model 3: Model Hibrid AI", pred_m3),
    ]:
        mae, rmse, r2 = calculeaza_metrici(y_test_real, pred)
        print(f"   {nume:<28} | {mae:7.2f} | {rmse:7.2f} | {r2:7.4f}")

    # ------------------------------------------------------------------
    # 6. OPTIMIZAREA STOCURILOR: STOC DE SIGURANȚĂ (SS) ȘI EOQ (Q*)
    # ------------------------------------------------------------------
    sigma = np.std(y, ddof=1)       # deviația standard a cererii
    z_95 = 1.65                     # factor nivel de serviciu 95%
    lead_time = 2                   # timp de reaprovizionare (săptămâni)
    stoc_siguranta = z_95 * sigma * np.sqrt(lead_time)
    stoc_recomandat_lansare = int(np.ceil(y_hibrid_nou + stoc_siguranta))

    # Modelul EOQ pentru un sezon de 12 săptămâni
    D_sezon = y_hibrid_nou * 12     # cererea totală estimată pe sezon
    S_comanda = 450.0               # cost fix per comandă logistică (EUR)
    H_stocare = 6.0                 # cost de stocare / unitate / sezon (EUR)
    eoq = np.sqrt((2 * D_sezon * S_comanda) / H_stocare)

    print("\n6. Decizii de optimizare a stocurilor:")
    print(f"   Deviația standard a cererii (sigma) = {sigma:.2f} unități")
    print(f"   Stoc de siguranță (SS, 95%)         = {stoc_siguranta:.2f} unități")
    print(f"   Stoc total recomandat la lansare    = {stoc_recomandat_lansare} unități")
    print(f"   Cantitatea optimă de comandă (EOQ)  = {eoq:.2f} unități")

    # ------------------------------------------------------------------
    # 7. SIMULARE IMPACT ECONOMIC (SCENARIU DIDACTIC ÎNAINTE VS. DUPĂ)
    # ------------------------------------------------------------------
    pret_unitar = 60.0              # EUR / articol
    marja_bruta = 0.55              # 55% marjă
    unitati_pierdute_inainte = 120  # pierderi din lipsă de stoc (stock-out)
    unitati_pierdute_dupa = 25

    pierdere_inainte = unitati_pierdute_inainte * pret_unitar * marja_bruta
    pierdere_dupa = unitati_pierdute_dupa * pret_unitar * marja_bruta
    economie = pierdere_inainte - pierdere_dupa

    print("\n7. Simularea impactului economic (scenariu didactic / colecție):")
    print(f"   Pierdere estimată din stock-out (Înainte): {pierdere_inainte:,.2f} EUR")
    print(f"   Pierdere estimată din stock-out (După AI): {pierdere_dupa:,.2f} EUR")
    print(f"   Profit salvat prin optimizarea stocului:   +{economie:,.2f} EUR")
    print("=" * 65)


if __name__ == "__main__":
    main()
