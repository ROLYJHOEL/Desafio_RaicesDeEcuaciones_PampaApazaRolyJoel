import numpy as np
import matplotlib.pyplot as plt

# ===========================
#   MÉTODOS NUMÉRICOS para encontrar RAICES
#   BISECCION, NEWTON-RAPHSON y SECANTE
#   Pampa Apaza Roly Joel
# ===========================

def metodo_biseccion(fun, x_inf, x_sup, toler=1e-6, max_it=200):
    historial = []
    if fun(x_inf) * fun(x_sup) > 0:
        return None, "Intervalo inválido"

    for paso in range(1, max_it + 1):
        xm = (x_inf + x_sup) / 2
        fm = fun(xm)
        err = abs(x_sup - x_inf)

        historial.append((paso, xm, fm, err))

        if abs(fm) < toler or err < toler:
            return xm, historial

        if fun(x_inf) * fm < 0:
            x_sup = xm
        else:
            x_inf = xm

    return xm, historial


def metodo_newton(fun, dfun, x_ini, toler=1e-6, max_it=200):
    historial = []
    x = x_ini

    for paso in range(1, max_it + 1):
        fx = fun(x)
        dfx = dfun(x)

        if abs(dfx) < 1e-12:
            return None, "Derivada muy pequeña"

        x_next = x - fx / dfx
        err = abs(x_next - x)

        historial.append((paso, x_next, fx, err))

        if err < toler:
            return x_next, historial

        x = x_next

    return x, historial


def metodo_secante(fun, xa, xb, toler=1e-6, max_it=200):
    historial = []

    for paso in range(1, max_it + 1):
        fa = fun(xa)
        fb = fun(xb)

        if abs(fb - fa) < 1e-12:
            return None, "División por cero"

        x_new = xb - fb * (xb - xa) / (fb - fa)
        err = abs(x_new - xb)

        historial.append((paso, x_new, fb, err))

        xa, xb = xb, x_new

        if err < toler:
            return x_new, historial

    return x_new, historial


# ===========================
#   EJERCICIOS a RESOLVER
# ===========================

problemas = [
    {
        "titulo": "Ejercicio 1: x^3 - e^(0.8x) - 20 = 0",
        "f": lambda x: x ** 3 - np.exp(0.8 * x) - 20,
        "df": lambda x: 3 * x ** 2 - 0.8 * np.exp(0.8 * x),
        "intervalos": [(0, 5), (6, 8)],
        "newton_x0": [3, 7],
        "secante_x0": [(3, 4), (7, 8)],
        "grafica": (0, 8)
    },

    {
        "titulo": "Ejercicio 2: 3 sin(0.5 x) - 0.5x + 2 = 0",
        "f": lambda x: 3 * np.sin(0.5 * x) - 0.5 * x + 2,
        "df": lambda x: 1.5 * np.cos(0.5 * x) - 0.5,
        "intervalos": [(4, 8)],
        "newton_x0": [2],
        "secante_x0": [(2, 4)],
        "grafica": (0, 10)
    },

    {
        "titulo": "Ejercicio 3: x^3 - x^2 e^{-0.5x} - 3x + 1 = 0",
        "f": lambda x: x ** 3 - x ** 2 * np.exp(-0.5 * x) - 3 * x + 1,
        "df": lambda x: 3 * x ** 2 - (2 * x * np.exp(-0.5 * x) - 0.5 * x ** 2 * np.exp(-0.5 * x)) - 3,
        "intervalos": [(-2, -0.5), (0.2, 0.5), (1.2, 2.0)],
        "newton_x0": [-2, 0.3, 1.5],
        "secante_x0": [(-2.5, -2), (0.2, 0.4), (1.2, 2.0)],
        "grafica": (-3, 3)
    },

    {
        "titulo": "Ejercicio 4: cos²(x) - 0.5x e^{0.3x} + 5 = 0",
        "f": lambda x: np.cos(x) ** 2 - 0.5 * x * np.exp(0.3 * x) + 5,
        "df": lambda x: -2 * np.cos(x) * np.sin(x) - 0.5 * (np.exp(0.3 * x) + 0.3 * x * np.exp(0.3 * x)),
        "intervalos": [(3, 4)],
        "newton_x0": [3],
        "secante_x0": [(3, 4)],
        "grafica": (0, 6)
    }
]

# ===========================
#   PROGRAMA PRINCIPAL
# ===========================

print("\n===============================================")
print("   DESAFIO - RAICES DE ECUACIONES")
print("===============================================\n")

for p in problemas:
    print("\n************************************************")
    print(p["titulo"])
    print("************************************************")

    f = p["f"]
    df = p["df"]

    for i, intervalo in enumerate(p["intervalos"]):
        a, b = intervalo
        print(f"\n● Raíz #{i + 1}")

        # Bisección
        r_bis, hist_bis = metodo_biseccion(f, a, b)
        print(f"  - Bisección: {r_bis}")

        # Newton
        r_new, hist_new = metodo_newton(f, df, p["newton_x0"][i])
        print(f"  - Newton: {r_new}")

        # Secante
        x0, x1 = p["secante_x0"][i]
        r_sec, hist_sec = metodo_secante(f, x0, x1)
        print(f"  - Secante: {r_sec}")

    # ----- Graficar -----
    xs = np.linspace(p["grafica"][0], p["grafica"][1], 400)
    ys = f(xs)

    plt.figure(figsize=(8, 5))
    plt.plot(xs, ys, lw=2)
    plt.axhline(0, color="black", lw=1)
    plt.title(p["titulo"])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()
