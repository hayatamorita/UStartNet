# U*分布から荷重伝達パスを描く方法

## 1. 基本的な考え方

U* index は、構造内部における荷重点と各点との相対的な剛性・荷重伝達の強さを表す指標である。

U*分布を2次元場として、

$$
U^* = U^*(x,y)
$$

と表す。

このとき、U*の等高線図は、構造内部の荷重伝達の様子を可視化するために使われる。

主荷重伝達パスは、単に等高線そのものではなく、また等高線に垂直な線をすべて描いたものでもない。

正確には、

> U*分布の等高線図における尾根線（ridgeline）を、荷重点から拘束点へ向かってたどった線

として描く。

---

## 2. stiffness decay vector

U* index theory では、荷重伝達方向を考えるために stiffness decay vector を定義する。

$$
\boldsymbol{\lambda}
=
-\nabla U^*
$$

ここで、

$$
\nabla U^*
=
\begin{bmatrix}
\frac{\partial U^*}{\partial x} \\
\frac{\partial U^*}{\partial y}
\end{bmatrix}
$$

である。

したがって、

$$
\boldsymbol{\lambda}
=
-
\begin{bmatrix}
\frac{\partial U^*}{\partial x} \\
\frac{\partial U^*}{\partial y}
\end{bmatrix}
=
\begin{bmatrix}
-\frac{\partial U^*}{\partial x} \\
-\frac{\partial U^*}{\partial y}
\end{bmatrix}
$$

である。

このベクトルは、U*が最も急激に減少する方向を表す。

---

## 3. 等高線との関係

U*の等高線は、

$$
U^*(x,y) = c
$$

を満たす点の集合である。

勾配ベクトル

$$
\nabla U^*
$$

は、等高線に対して垂直である。

したがって、

$$
-\nabla U^*
$$

も等高線に対して垂直である。

つまり、stiffness decay vector は U*等高線に垂直な方向を向く。

ただし、主荷重伝達パスは、

> 等高線に垂直な線を全領域で描いたもの

ではない。

主荷重伝達パスは、

> U*分布の尾根線を、荷重点から拘束点へ向かって追跡したもの

である。

---

## 4. 尾根線としての荷重パス

U*分布において、荷重が強く伝わる領域は、周囲よりも相対的にU*値が高い領域として現れる。

この高いU*値が連続する線状領域を、U*等高線図上の尾根線とみなす。

主荷重伝達パスは、この尾根線に沿って描く。

概念的には、

$$
\text{Load path}
=
\text{ridgeline of } U^*(x,y)
$$

である。

論文中の表現に合わせると、主荷重伝達パスは、

$$
\boldsymbol{\lambda}
=
-\nabla U^*
$$

の値が小さい経路、すなわち U* contour graph の ridgeline に沿って描かれる。

---

## 5. 実装上の描き方

Python等でU*分布から荷重パスを描く場合、以下の手順を使う。

### Step 1: U* field を格子データとして用意する

U*分布を格子上のスカラー場として持つ。

$$
U^*_{i,j}
=
U^*(x_i, y_j)
$$

ここで、

- \(i\)：x方向インデックス
- \(j\)：y方向インデックス

である。

---

### Step 2: U*の勾配を計算する

有限差分などにより、

$$
\frac{\partial U^*}{\partial x}
$$

および

$$
\frac{\partial U^*}{\partial y}
$$

を計算する。

たとえば格子間隔を \(\Delta x, \Delta y\) とすると、中心差分では、

$$
\frac{\partial U^*}{\partial x}
\approx
\frac{
U^*_{i+1,j}
-
U^*_{i-1,j}
}{
2\Delta x
}
$$

$$
\frac{\partial U^*}{\partial y}
\approx
\frac{
U^*_{i,j+1}
-
U^*_{i,j-1}
}{
2\Delta y
}
$$

である。

その後、

$$
\boldsymbol{\lambda}
=
-\nabla U^*
$$

を計算する。

---

### Step 3: 荷重点を開始点にする

荷重点を、

$$
A = (x_A, y_A)
$$

とする。

荷重パス追跡は、この点から開始する。

---

### Step 4: 近傍点から次の点を選ぶ

現在点を \(p_k\) とする。

次の点 \(p_{k+1}\) は、現在点の近傍候補集合

$$
\mathcal{N}(p_k)
$$

の中から選ぶ。

単純な方法では、以下のようなスコアを定義する。

$$
S(q)
=
\alpha U^*(q)
-
\beta \|\boldsymbol{\lambda}(q)\|
-
\gamma d(q, B)
$$

ここで、

- \(q \in \mathcal{N}(p_k)\)：候補点
- \(U^*(q)\)：候補点のU*値
- \(\|\boldsymbol{\lambda}(q)\|\)：stiffness decay vector の大きさ
- \(d(q,B)\)：候補点から拘束点または拘束領域 \(B\) までの距離
- \(\alpha, \beta, \gamma\)：重み係数

である。

次の点は、

$$
p_{k+1}
=
\arg\max_{q \in \mathcal{N}(p_k)} S(q)
$$

として選ぶ。

この考え方では、

- U*値が高い点を優先する
- stiffness decay が小さい点を優先する
- 拘束点へ近づく点を優先する

ことになる。

---

## 6. より単純な尾根追跡アルゴリズム

初期実装では、以下の簡易ルールでよい。

現在点 \(p_k\) の8近傍を調べる。

次の点 \(p_{k+1}\) は、

1. まだ訪問していない
2. 固定点に近づく
3. U*値がなるべく高い

という条件を満たす点とする。

すなわち、

$$
p_{k+1}
=
\arg\max_{q \in \mathcal{N}(p_k)}
U^*(q)
$$

ただし、

$$
d(q,B) < d(p_k,B)
$$

を満たす候補に限定する。

ここで、

$$
d(p,B)
$$

は点 \(p\) と拘束領域 \(B\) の距離である。

この方法により、荷重点から固定点へ向かって、U*が高い領域をたどることができる。

---

## 7. 注意：勾配方向だけでは不十分

単純に

$$
\frac{d\mathbf{x}}{ds}
=
-\nabla U^*(\mathbf{x})
$$

として積分すると、U*が低い谷方向へ落ちてしまう可能性がある。

そのため、荷重パスを描くときは、単なる勾配降下線ではなく、

> U*の高い尾根を維持しながら拘束点へ向かう線

として追跡する必要がある。

つまり、実装上は、

$$
-\nabla U^*
$$

の方向情報と、

$$
U^*(x,y)
$$

の局所的な大きさを組み合わせる。

---

## 8. 実装上の擬似コード

```text
Input:
    Ustar_field
    load_node
    fixed_nodes

Output:
    load_path_nodes

Procedure:
    current = load_node
    path = [current]

    while current is not close to fixed_nodes:

        neighbors = get_8_neighbors(current)

        candidates = []
        for q in neighbors:
            if q is outside structure:
                continue
            if q has already been visited:
                continue
            if distance(q, fixed_nodes) >= distance(current, fixed_nodes):
                continue

            score = alpha * Ustar[q] \
                    - beta * norm(lambda[q]) \
                    - gamma * distance(q, fixed_nodes)

            candidates.append((score, q))

        if candidates is empty:
            break

        next_node = candidate with maximum score
        path.append(next_node)
        current = next_node

    return path
```

---

## 9. 荷重パスの描画

得られた荷重パス節点列を、

$$
p_0, p_1, p_2, \dots, p_m
$$

とする。

ここで、

- \(p_0\)：荷重点
- \(p_m\)：拘束点近傍

である。

各点の座標を、

$$
p_k = (x_k, y_k)
$$

とすると、荷重パスは以下の折れ線として描画できる。

$$
(x_0,y_0)
\rightarrow
(x_1,y_1)
\rightarrow
(x_2,y_2)
\rightarrow
\dots
\rightarrow
(x_m,y_m)
$$

matplotlibでは、たとえば以下のように描く。

```python
plt.contourf(X, Y, Ustar, levels=30)
plt.contour(X, Y, Ustar, levels=20, colors="k", linewidths=0.5)
plt.plot(path_x, path_y, linewidth=2.5)
plt.scatter([load_x], [load_y], marker="o")
plt.scatter(fixed_x, fixed_y, marker="s")
plt.axis("equal")
plt.show()
```

---

## 10. まとめ

U*荷重パスの描き方は、以下のように整理できる。

$$
\boldsymbol{\lambda}
=
-\nabla U^*
$$

は、U*等高線に垂直な stiffness decay vector である。

しかし、主荷重伝達パスは、

$$
-\nabla U^*
$$

を全領域で描いたベクトル場そのものではない。

主荷重伝達パスは、

$$
U^*(x,y)
$$

の等高線図上に現れる尾根線を、荷重点から拘束点へ向かって追跡した線である。

したがって、実装では、

1. U*分布を計算する
2. U*等高線を描く
3. \(-\nabla U^*\) を計算する
4. U*が高い尾根線を荷重点から固定点へ追跡する
5. その線を矢印付きで描く

という流れにする。