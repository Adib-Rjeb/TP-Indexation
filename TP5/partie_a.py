import math
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None
    plt = None


def tf_sat(tf, k1=1.2, b=0.75, dl=None, avgdl=None):
    if tf < 0:
        raise ValueError("tf cannot be negative")
    if k1 < 0:
        raise ValueError("k1 cannot be negative")
    if not 0 <= b <= 1:
        raise ValueError("b must be between 0 and 1")

    if dl is None or avgdl is None:
        K = k1
    else:
        if dl < 0:
            raise ValueError("dl cannot be negative")
        if avgdl <= 0:
            raise ValueError("avgdl must be positive")
        K = k1 * (1 - b + b * dl / avgdl)

    if tf == 0:
        return 0.0
    return tf * (k1 + 1) / (tf + K)


def a1():
    print("=" * 60)
    print("A1 — Test de tf_sat")
    print("=" * 60)
    for tf in (0, 1, 3, 10, 50):
        print(f"  tf_sat({tf:>2}) = {tf_sat(tf):.4f}")
    print(f"  tf_sat(3, dl=50,  avgdl=100) = {tf_sat(3, dl=50, avgdl=100):.4f}")
    print(f"  tf_sat(3, dl=200, avgdl=100) = {tf_sat(3, dl=200, avgdl=100):.4f}")


def a2():
    print("\n" + "=" * 60)
    print("A2 — Tableau TF_sat (k1 = 1.2, borne = k1 + 1 = 2.2)")
    print("=" * 60)
    k1, bound = 1.2, 2.2
    print(f"{'tf':>4} {'TF_sat':>10} {'gain':>10} {'% borne':>10}")
    prev = 0.0
    for tf in (1, 2, 3, 5, 10, 20, 50):
        s = tf_sat(tf, k1=k1)
        print(f"{tf:>4} {s:>10.4f} {s - prev:>10.4f} {s / bound * 100:>9.2f}%")
        prev = s


def a3():
    print("\n" + "=" * 60)
    print("A3 — Graphique TF_sat vs tf")
    print("=" * 60)
    tfs = list(range(31))
    k1s = [0.5, 1.2, 2.0, 10]
    fig, ax = plt.subplots(figsize=(8, 5))
    for k1 in k1s:
        ax.plot(tfs, [tf_sat(tf, k1=k1) for tf in tfs], label=f"k1={k1}")
        ax.axhline(k1 + 1, ls="--", lw=0.6, alpha=0.4)
    ax.plot(tfs, tfs, "k:", lw=1.5, label="TF brut (y=tf)")
    ax.set_xlabel("tf")
    ax.set_ylabel("TF_sat")
    ax.set_title("Saturation du TF selon k1 (|D|=avgdl)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("a3_tf_sat.png", dpi=120); plt.close(fig)
    print("  Graphique enregistré : a3_tf_sat.png")
    print(f"  Vérification k1=0.01 : tf_sat(1)  = {tf_sat(1,  k1=0.01):.6f}")
    print(f"                          tf_sat(5)  = {tf_sat(5,  k1=0.01):.6f}")
    print(f"                          tf_sat(20) = {tf_sat(20, k1=0.01):.6f}")
    print("  → quand k1 → 0, TF_sat → 1 pour tf ≥ 1 (modèle booléen).")


def a4():
    print("\n" + "=" * 60)
    print("A4 — Demi-borne et fraction p")
    print("=" * 60)
    k1 = 1.2
    print("  Démonstration : TF_sat = (k1+1)/2  ⇔  tf = K_D")
    print("                  TF_sat = p(k1+1)    ⇔  tf = K_D · p/(1-p)")
    for p in (0.5, 0.9):
        tf_theo = k1 * p / (1 - p)
        actual = tf_sat(tf_theo, k1=k1)
        target = p * (k1 + 1)
        ok = "OK" if abs(actual - target) < 1e-6 else "FAIL"
        print(f"  p={p} : tf = {tf_theo:.4f}, TF_sat = {actual:.4f}, "
              f"cible = {target:.4f}  [{ok}]")


def a5():
    print("\n" + "=" * 60)
    print("A5 — Court (|D|=50) vs long (|D|=200), avgdl=100, tf=3")
    print("=" * 60)
    for label, dl in (("court", 50), ("long", 200)):
        K = 1.2 * (1 - 0.75 + 0.75 * dl / 100)
        s = tf_sat(3, k1=1.2, b=0.75, dl=dl, avgdl=100)
        print(f"  {label:<6} |D|={dl:<4} K_D={K:.4f} "
              f"TF_sat={s:.4f} ({s / 2.2 * 100:.1f}% de la borne)")


if __name__ == "__main__":
    a1(); a2(); a3(); a4(); a5()