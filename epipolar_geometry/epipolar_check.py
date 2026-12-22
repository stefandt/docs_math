"""Перевірка чисел і тотожностей з epipolar_ukr.tex (потрібен лише numpy).

Угода: X2 = R X1 + t,  p2^T F p1 = 0.  Запуск: python epipolar_check.py
"""
import numpy as np

np.set_printoptions(precision=5, suppress=True)


def cross(a):
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], float)


def hom(p):
    return np.column_stack([p, np.ones(len(p))])


def rot(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    A = cross(a)
    return np.eye(3) + np.sin(ang) * A + (1 - np.cos(ang)) * A @ A


def project(K, R, t, X):
    q = (K @ (R @ X.T + t[:, None])).T
    return q[:, :2] / q[:, 2:]


def normalizer(p):
    c = p.mean(0)
    s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])


def design(p1, p2):
    a, b = hom(p1), hom(p2)
    return np.einsum("ni,nj->nij", b, a).reshape(len(a), 9)


def eight_point(p1, p2, normalize=True):
    T1, T2 = (normalizer(p1), normalizer(p2)) if normalize else (np.eye(3),) * 2
    q1, q2 = (hom(p1) @ T1.T)[:, :2], (hom(p2) @ T2.T)[:, :2]
    F = np.linalg.svd(design(q1, q2))[2][-1].reshape(3, 3)
    U, s, Vt = np.linalg.svd(F)
    F = T2.T @ (U @ np.diag([s[0], s[1], 0]) @ Vt) @ T1
    return F / np.linalg.norm(F)


def line_dist(F, p1, p2):
    l = hom(p1) @ F.T
    return np.abs((l * hom(p2)).sum(1)) / np.hypot(l[:, 0], l[:, 1])


def decompose(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    if np.linalg.det(Vt) < 0:
        Vt[2] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    u3 = U[:, 2]
    return [(U @ Q @ Vt, s * u3) for Q in (W.T, W) for s in (1, -1)]


def depths(R, t, x1, x2):
    """lam2 x2 = lam1 R x1 + t"""
    return np.linalg.lstsq(np.column_stack([-R @ x1, x2]), t, rcond=None)[0]


def triangulate(P1, P2, p1, p2):
    A = np.array([p1[0] * P1[2] - P1[0], p1[1] * P1[2] - P1[1],
                  p2[0] * P2[2] - P2[0], p2[1] * P2[2] - P2[1]])
    X = np.linalg.svd(A)[2][-1]
    return X[:3] / X[3]


def example():
    print("== числовий приклад")
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.0]])
    R = np.array([[.96, 0, .28], [0, 1, 0], [-.28, 0, .96]])
    C2 = np.array([1.0, 0, 0])
    t = -R @ C2
    E = cross(t) @ R
    Ki = np.linalg.inv(K)
    F = Ki.T @ E @ Ki
    X1 = np.array([1.0, .4, 4.0])
    X2 = R @ X1 + t
    x1, x2 = X1 / X1[2], X2 / X2[2]
    p1, p2 = K @ x1, K @ x2
    print("t", t, "\nE\n", E, "\nX2", X2, "\nx1", x1, "x2", x2, "\np1", p1, "p2", p2)
    print("F*1e6\n", F * 1e6)
    l2 = F @ p1
    l2n = l2 / np.hypot(*l2[:2])
    print("l2 norm", l2n, " нахил", -l2n[0] / l2n[1], " p2.l2", l2n @ p2)
    print("v на лінії при u=0, 1280:", [-(l2n[0] * u + l2n[2]) / l2n[1] for u in (0, 1280)])
    e2 = K @ t
    print("e2", e2 / e2[2], " e1 ~", K @ C2, " F e1", F @ K @ C2, " e2 F", e2 @ F)
    print("sv E", np.linalg.svd(E)[1], " кубічна умова",
          np.abs(2 * E @ E.T @ E - np.trace(E @ E.T) * E).max())
    for Rk, tk in decompose(E):
        print("R0:", Rk[0], "det", round(np.linalg.det(Rk), 6), "t", tk,
              "глибини", depths(Rk, tk, x1, x2))
    P1 = K @ np.eye(3, 4)
    P2 = K @ np.column_stack([R, t])
    print("триангуляція", triangulate(P1, P2, p1, p2))
    # похибка глибини при зсуві однієї точки на 1 піксель уздовж лінії
    print("зсув 1 px:", triangulate(P1, P2, p1, p2 + np.array([l2n[1], -l2n[0], 0])))
    # ректифікація
    r1 = C2 / np.linalg.norm(C2)
    r2 = np.cross([0, 0, 1.0], r1); r2 /= np.linalg.norm(r2)
    Rr = np.stack([r1, r2, np.cross(r1, r2)])
    q1, q2 = K @ Rr @ Ki @ p1, K @ Rr @ R.T @ Ki @ p2
    q1, q2 = q1 / q1[2], q2 / q2[2]
    print("ректифіковані", q1, q2, "Z = f b / d =", 800 * 1 / (q1[0] - q2[0]))


def identities(rng):
    print("== тотожності на випадкових даних (мають бути ~0)")
    M, a = rng.normal(size=(3, 3)), rng.normal(size=3)
    Mi = np.linalg.inv(M)
    print("[Ma]x", np.abs(cross(M @ a) - np.linalg.det(M) * Mi.T @ cross(a) @ Mi).max())
    R, t = rot(rng.normal(size=3), 1.1), rng.normal(size=3)
    K1 = np.array([[700, 0, 300], [0, 720, 250], [0, 0, 1.0]])
    K2 = np.array([[900, 0, 610], [0, 880, 340], [0, 0, 1.0]])
    E = cross(t) @ R
    F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    F2 = cross(K2 @ t) @ K2 @ R @ np.linalg.inv(K1) / np.linalg.det(K2)
    print("F = [e2]x Hinf / det K2", np.abs(F - F2).max() / np.abs(F).max())
    e2 = K2 @ t
    P2 = np.column_stack([cross(e2) @ F, e2])       # канонічна пара
    G = cross(P2[:, 3]) @ P2[:, :3]
    G /= -(e2 @ e2)
    print("канонічна пара дає ту саму F", np.abs(G - F).max() / np.abs(F).max())
    n = t / np.linalg.norm(t)
    s = decompose(E)
    print("дві R відрізняються поворотом на 180 навколо t",
          np.abs(s[2][0] @ s[0][0].T - (2 * np.outer(n, n) - np.eye(3))).max())


def scene(rng, n, planar=False):
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.6, 1.6, n), rng.uniform(4, 10, n)])
    if planar:
        X[:, 2] = 6 + 0.3 * X[:, 0] - 0.2 * X[:, 1]
    return X


def experiments(rng):
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.0]])
    R = rot([.2, 1, .1], .1)
    t = -R @ np.array([1, .1, .2])
    F = np.linalg.inv(K).T @ cross(t) @ R @ np.linalg.inv(K)
    cond, err = {0: [], 1: []}, {0: [], 1: []}
    for _ in range(1000):
        X = scene(rng, 50)
        a, b = project(K, np.eye(3), np.zeros(3), X), project(K, R, t, X)
        an, bn = a + rng.normal(size=a.shape), b + rng.normal(size=b.shape)
        for k in (0, 1):
            G = eight_point(an, bn, bool(k))
            err[k].append(np.sqrt((line_dist(G, a, b) ** 2).mean()))
            q = [(hom(z) @ (normalizer(z) if k else np.eye(3)).T)[:, :2] for z in (an, bn)]
            s = np.linalg.svd(design(*q))[1]
            cond[k].append(s[0] / s[7])
    print("== 8 точок, шум 1 px, 50 точок, 1000 спроб")
    for k in (0, 1):
        print("нормалізація", k, " медіана s1/s8 %.3g" % np.median(cond[k]),
              " медіана СКВ відстані до лінії %.3g px" % np.median(err[k]),
              " 95%% %.3g px" % np.quantile(err[k], .95))
    print("== сингулярні числа матриці A (нормалізованої), без шуму")
    for name, X, RR, tt in (("загальна сцена", scene(rng, 50), R, t),
                            ("площина", scene(rng, 50, True), R, t),
                            ("чистий поворот", scene(rng, 50), R, 0 * t)):
        a, b = project(K, np.eye(3), np.zeros(3), X), project(K, RR, tt, X)
        q = [(hom(z) @ normalizer(z).T)[:, :2] for z in (a, b)]
        s = np.linalg.svd(design(*q))[1]
        print(name, "ранг", (s > 1e-9 * s[0]).sum())
    print("== RANSAC, p = 0.99")
    for s in (4, 5, 7, 8):
        print(s, [int(np.ceil(np.log(.01) / np.log(1 - w ** s))) for w in (.8, .6, .5, .4)])


def pose_residual(R, t, x1, x2):
    """Помилка Сампсона для нормалізованих координат, рядок на пару."""
    E = cross(t) @ R
    l2, l1 = x1 @ E.T, x2 @ E
    return (x2 * l2).sum(1) / np.sqrt((l2[:, :2] ** 2).sum(1) + (l1[:, :2] ** 2).sum(1))


def refine_pose(R, t, x1, x2, iters=15):
    """Гаусс-Ньютон з демпфуванням: 3 параметри повороту, 2 напряму зсуву."""
    lam, r = 1e-3, pose_residual(R, t, x1, x2)
    for _ in range(iters):
        B = np.linalg.svd(t[None])[2][1:]            # базис, перпендикулярний до t
        def step(d):
            w = d[:3]
            a = np.linalg.norm(w)
            Rn = (rot(w, a) if a > 1e-15 else np.eye(3)) @ R
            tn = t + d[3:] @ B
            return Rn, tn / np.linalg.norm(tn)
        h = 1e-6
        J = np.column_stack([(pose_residual(*step(h * e), x1, x2) - r) / h for e in np.eye(5)])
        H = J.T @ J
        d = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), J.T @ r)
        Rn, tn = step(d)
        rn = pose_residual(Rn, tn, x1, x2)
        if rn @ rn < r @ r:
            R, t, r, lam = Rn, tn, rn, lam / 5
        else:
            lam *= 10
    return R, t


def near_far(rng, trials=400, n=100, sigma=0.5):
    """Що дають близькі й далекі точки: рух уперед-убік 0.5 м, поворот 3 градуси."""
    f = 800.0
    R = rot([.1, 1, .2], np.radians(3))
    C = np.array([.4, 0, .3])
    t = -R @ C
    td = t / np.linalg.norm(t)
    print("== близькі та далекі точки, n = %d, шум %.1f px" % (n, sigma))
    for name, share in (("близькі", 1.0), ("далекі", 0.0), ("порівну", 0.5)):
        eR, et = [], []
        for _ in range(trials):
            m = int(round(share * n))
            Z = np.concatenate([rng.uniform(3, 10, m), rng.uniform(200, 1000, n - m)])
            x1 = np.column_stack([rng.uniform(-.7, .7, n), rng.uniform(-.4, .4, n), np.ones(n)])
            X2 = (R @ (x1 * Z[:, None]).T).T + t
            x2 = X2 / X2[:, 2:]
            a, b = x1.copy(), x2.copy()
            a[:, :2] += rng.normal(size=(n, 2)) * sigma / f
            b[:, :2] += rng.normal(size=(n, 2)) * sigma / f
            Rh, th = refine_pose(R, td, a, b)
            eR.append(np.degrees(np.arccos(np.clip((np.trace(Rh @ R.T) - 1) / 2, -1, 1))))
            et.append(np.degrees(np.arccos(np.clip(abs(th @ td), -1, 1))))
        print("%-8s поворот, медіана %.4f град; напрям зсуву, медіана %.2f град"
              % (name, np.median(eR), np.median(et)))
    print("зсув точки від руху, f = 800, b = 0.2 м:",
          {Z: round(800 * .2 / Z, 2) for Z in (2, 5, 20, 100, 500)},
          " від повороту на 1 град: %.1f px" % (800 * np.tan(np.radians(1))))


def corner_matrix(rng):
    """Власні числа M для рівного місця, краю та кута; похибка положення."""
    n, sig = 10, 2.0                                   # піввікно, шум яскравості
    g = np.arange(-n - 1, n + 2, dtype=float)
    u, v = np.meshgrid(g, g)
    s = lambda z: 1 / (1 + np.exp(-1.7 * z))           # розмитий перепад
    img = {"рівне": 100 + 0 * u, "край": 50 + 100 * s(u), "кут": 50 + 100 * s(u) * s(v)}
    grad = lambda I: ((I[1:-1, 2:] - I[1:-1, :-2]) / 2, (I[2:, 1:-1] - I[:-2, 1:-1]) / 2)
    print("== матриця M, вікно 21x21, перепад 100, шум %.0f" % sig)
    for name, I in img.items():
        gx, gy = grad(I)
        M = np.array([[(gx * gx).sum(), (gx * gy).sum()], [(gx * gy).sum(), (gy * gy).sum()]])
        mu = np.linalg.eigvalsh(M)[::-1]
        line = "%-6s mu1 = %.0f  mu2 = %.0f" % (name, *mu)
        if mu[1] > 1:
            A = np.column_stack([gx.ravel(), gy.ravel()])
            d = np.linalg.lstsq(A, rng.normal(size=(A.shape[0], 5000)) * sig, rcond=None)[0]
            ev = np.linalg.eigh(M)[1][:, 0]
            line += "  sigma/sqrt(mu2) = %.4f px, на моделі %.4f px" % (sig / np.sqrt(mu[1]), (ev @ d).std())
        print(line)


def kabsch(b1, b2):
    """Поворот, що найкраще переводить одиничні напрями b1 у b2."""
    U, _, Vt = np.linalg.svd(b2.T @ b1)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def two_groups(rng, trials=400, n=100, sigma=0.5):
    """Два кроки (далекі: R, близькі: t) проти спільного уточнення."""
    f = 800.0
    R = rot([.1, 1, .2], np.radians(3))
    t = -R @ np.array([.4, 0, .3])
    td = t / np.linalg.norm(t)
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    angR = lambda A: np.degrees(np.arccos(np.clip((np.trace(A @ R.T) - 1) / 2, -1, 1)))
    angt = lambda v: np.degrees(np.arccos(np.clip(abs(v @ td), -1, 1)))
    print("== два кроки проти спільної оцінки, порівну близьких (3-10 м) і далеких")
    for lo, hi in ((50, 200), (200, 1000), (2000, 10000)):
        res = []
        for _ in range(trials):
            m = n // 2
            Z = np.concatenate([rng.uniform(3, 10, m), rng.uniform(lo, hi, n - m)])
            x1 = np.column_stack([rng.uniform(-.7, .7, n), rng.uniform(-.4, .4, n), np.ones(n)])
            X2 = (R @ (x1 * Z[:, None]).T).T + t
            x2 = X2 / X2[:, 2:]
            a, b = x1.copy(), x2.copy()
            a[:, :2] += rng.normal(size=(n, 2)) * sigma / f
            b[:, :2] += rng.normal(size=(n, 2)) * sigma / f
            R0 = kabsch(unit(a[m:]), unit(b[m:]))
            t0 = np.linalg.svd(np.cross(a[:m] @ R0.T, b[:m]))[2][-1]
            R1, t1 = refine_pose(R0, t0, a, b, 25)
            res.append([angR(R0), angt(t0), angR(R1), angt(t1)])
        print("далекі %d-%d м: два кроки R %.3f t %.2f | разом R %.3f t %.2f"
              % (lo, hi, *np.median(res, axis=0)))


def orientation(rng, trials=300):
    """Кут за центром мас яскравості та 256 порівнянь (як в ORB), радіус 15."""
    g = np.arange(-15, 16, dtype=float)
    u, v = np.meshgrid(g, g)
    disk = u ** 2 + v ** 2 <= 15 ** 2
    pairs = rng.uniform(-10, 10, (256, 4))
    ham = {k: [] for k in ("без", "з", "чужі")}
    ang = []

    def texture():
        c, w, a = rng.uniform(-22, 22, (60, 2)), rng.uniform(2, 5, 60), rng.uniform(-60, 60, 60)
        return lambda x, y: 120 + sum(
            ai * np.exp(-((x - ci[0]) ** 2 + (y - ci[1]) ** 2) / (2 * wi ** 2))
            for ci, wi, ai in zip(c, w, a))

    def describe(L, turn):
        I = L(u, v) + rng.normal(size=u.shape) * 2
        th = np.arctan2((v * I)[disk].sum(), (u * I)[disk].sum())
        out = []
        for q in (0.0, th):
            c, s_ = np.cos(q), np.sin(q)
            P = [L(c * x - s_ * y, s_ * x + c * y) for x, y in
                 ((pairs[:, 0], pairs[:, 1]), (pairs[:, 2], pairs[:, 3]))]
            P = [p_ + rng.normal(size=256) * 2 for p_ in P]
            out.append(P[0] < P[1])
        return th, out

    prev = None
    for _ in range(trials):
        L, al = texture(), rng.uniform(-np.pi, np.pi)
        c, s_ = np.cos(al), np.sin(al)
        Lr = lambda x, y: L(c * x + s_ * y, -s_ * x + c * y)     # знімок повернуто на al
        t1, d1 = describe(L, 0)
        t2, d2 = describe(Lr, al)
        ang.append(np.degrees(abs((t2 - t1 - al + np.pi) % (2 * np.pi) - np.pi)))
        ham["без"].append((d1[0] != d2[0]).sum())
        ham["з"].append((d1[1] != d2[1]).sum())
        if prev is not None:
            ham["чужі"].append((d1[1] != prev).sum())
        prev = d1[1]
    print("== напрям околиці, довільний поворот: похибка кута, медіана %.2f град, 95%% %.2f"
          % (np.median(ang), np.quantile(ang, .95)))
    print("різних бітів з 256, медіана:", {k: float(np.median(x)) for k, x in ham.items()},
          " 95%% з поворотом: %.0f" % np.quantile(ham["з"], .95))


def axis_checks():
    K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1.0]])
    a = np.array([.3, -.1, 1]) / np.linalg.norm([.3, -.1, 1])
    R = rot(a, np.radians(35))
    q = K @ a
    h = K @ R @ np.linalg.inv(K) @ q
    print("== нерухома точка повороту:", q / q[2], h / h[2])
    p = np.radians(20)
    print("поворот убік на 20 град, розтяг околиці: %.2f x %.2f" % (1 / np.cos(p) ** 2, 1 / np.cos(p)))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    example()
    identities(rng)
    experiments(rng)
    corner_matrix(rng)
    near_far(rng)
    two_groups(rng)
    axis_checks()
    orientation(rng)
