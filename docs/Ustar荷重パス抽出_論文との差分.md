# U*荷重パス抽出: 論文記述と実装方針

## 参照した論文内の扱い

対象論文 `docs/U-Net_U*2020.pdf` では、Ground Truth は荷重パスの
ポリラインではなく、FEMとinspection loading methodで計算された
U*分布である。

論文の説明では、U*分布を contour graph として描き、その contour graph
の ridgeline に沿って主荷重伝達経路を白い矢印線として重ねている。
また stiffness decay vector を次のように定義している。

```text
lambda = -grad(U*)
```

ここでの荷重パスは、U* contour graph 上の尾根線を視覚的にたどる解釈で
あり、論文中に skeletonization、Dijkstra、greedy search などの詳細な
自動抽出アルゴリズムは提示されていない。

## Ground Truth の意味

論文で学習ターゲットになっている Ground Truth は、FEAから得たU* field
である。白い矢印の荷重パス自体を独立した教師ラベルとして学習している
わけではない。

そのため、論文風の荷重パス可視化をこのコードで行う場合は、まずU* field
を2Dスカラー場として扱い、その contour graph の ridgeline を抽出または
近似して描画するのが自然である。

## 以前の実装との差分

以前の実装では、U* field を格子へ補間した後、次のようなコスト場を作り、
荷重点から固定境界近傍まで Dijkstra で低コスト経路を探索していた。

```text
cost =
  U*が低いことへのペナルティ
  + |lambda| へのペナルティ
  + 高U*領域外へのペナルティ
  + 固定境界から遠いことへのペナルティ
  + 上下自由端に近いことへのペナルティ
  - ridge bonus
```

この方法はFEM節点グラフ上のgreedy searchよりは改善されているが、実質的
には「固定境界までの最小コスト経路探索」である。論文の「U* contour graph
の ridgeline をたどる」という説明とは完全には一致しない。

特に、上下自由端ペナルティや固定境界までの距離ペナルティが強いと、穴あり
板で上側・下側に分かれるべきパスが、左端中央へ同じ終点として吸い寄せられ
ることがある。

## 今回の論文風近似方針

論文は詳細な自動抽出手順を示していないため、本実装では次の近似を採る。

1. 節点U*を2D regular gridへ補間する。
2. U* field を軽く平滑化する。
3. 平滑化したU*から `RectBivariateSpline` による連続場 `U*(x,y)` を作る。
4. 各x断面で `dU*/dy = 0` となる横断方向の停留点を連続 root finding
   で求め、これを contour graph の ridge point 候補とみなす。
5. 抽出された荷重パス点はFEM節点やregular-grid頂点には固定しない。
6. 穴境界や代表固定点から幾何学的な目標行を作らない。
7. `apex_row` のような穴回避用ガイド、荷重点と固定端を結ぶ直線からの
   offset penalty、代表固定点への最短経路化は使わない。
8. 穴あり板では、荷重点から上側・下側のbranchを持たせるが、各ステップの
   次点は連続U*場の局所尾根候補だけから選ぶ。
9. 分岐後は単一固定点へ再合流させず、fixed boundary 上の到達点まで保持する。
10. 抽出したbranchをU* contour上に白線・赤線で重ねる。

この処理は、論文の「main load transfer path follows the ridgeline of
the U* contour graph」という記述を近似的に実装するものである。論文は
詳細な自動抽出アルゴリズムまでは提示していないため、抽出された線は
厳密な論文再現ではなく、論文の可視化解釈に合わせた近似である。

なお、この連続 contour-ridgeline 抽出では、U* field 自体に外縁や
補間由来の停留線がある場合、それも尾根候補として現れる。見た目を
論文図にさらに近づけるには、U* field の厳密化、ノイズ除去、contour
graph の接続成分解析、自由端アーティファクト除去を別途検討する必要がある。

## 今後の改善候補

- 厳密なinspection loading methodでU* fieldを計算する。
- contour lineそのものからridge graphを構築する。
- ridge graphの分岐点、端点、固定境界交点を明示的に抽出する。
- 穴あり・複数穴・任意固定境界に対してbranch selectionを一般化する。
- 論文図のような白矢印表示を、パス線とは別に矢印注釈として整える。
